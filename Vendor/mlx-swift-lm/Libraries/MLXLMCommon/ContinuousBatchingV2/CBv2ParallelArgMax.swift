// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXFast

/// MLX's `argMax(logits.asType(.float32), axis: -1)` and
/// `CBv2NonFiniteLogits.flags(logits)` of each row of `logits [rows, vocab]`
/// across many threadgroups. MLX computes both as single-threadgroup
/// reductions over the row (about 54 us and 18 us a decode step at a
/// 248,320-wide vocabulary on sd2).
///
/// `pick` computes the same two values on `vocab / chunk` threadgroups per
/// row and one SIMD group to combine them:
///   - the token: MLX's `ArgMax` comparator (`arg_reduce.metal`): a NaN
///     beats any number and the lower index wins between NaNs; otherwise the
///     greater value wins and the lower index wins a tie (`==`, so -0 ties
///     +0). That is a strict total order on (value, index) pairs, so its
///     maximum does not depend on how the reduction is grouped. Values are
///     read as FP32 (`asType(.float32)` is exact for BF16 / FP16);
///   - the flag: 1 exactly when some element is not finite, which is when
///     `sum(x - x)` is NaN (every finite `x - x` is +0).
///
/// Model-agnostic. A model opts in explicitly (Qwen4's certified greedy pick,
/// `Qwen4ExpGreedyPick`); nothing here reads a model type. The kernels keep
/// their names and sources, so their compiled libraries are the same.
public enum CBv2ParallelArgMax {
    public static let threads = 256
    /// Values per threadgroup of the first pass (32 per thread).
    public static let chunk = 8_192
    public static let maxRows = 65_535

    /// Scoped opt-in for callers whose returned logits are strictly internal
    /// and immediately reduced by `CBv2ParallelArgMax.pick` (never exposed to
    /// diagnostics, constraints, logprobs, or external samplers). When set by a
    /// model whose reserved tail slots would otherwise be overwritten with
    /// lowest-finite, `pick` scans only `0 ..< limit` without copying the full
    /// vocabulary.
    public final class DeferredValidVocab: @unchecked Sendable {
        public var limit: Int?
        public init() {}
    }

    @TaskLocal public static var deferredValidVocab: DeferredValidVocab?

    /// `(argMax(logits.asType(.float32), axis: -1).asType(.int32),
    /// CBv2NonFiniteLogits.flags(logits))` for `logits [rows, vocab]`, or nil
    /// where not covered. When `validVocab` is provided (`1 ... vocab`), scans
    /// only columns `0 ..< validVocab` while preserving the full row stride
    /// `vocab` — mathematically bit-identical to overwriting columns
    /// `validVocab ..< vocab` with lowest-finite before greedy argmax and
    /// non-finite checking.
    public static func pick(
        _ logits: MLXArray, validVocab: Int? = nil
    ) -> (tokens: MLXArray, nonFinite: MLXArray)? {
        guard Device.defaultDevice().deviceType == .gpu, logits.ndim == 2,
            [.bfloat16, .float16, .float32].contains(logits.dtype),
            logits.dim(0) >= 1, logits.dim(0) <= maxRows,
            logits.dim(1) >= 1, logits.dim(1) < Int(Int32.max) - chunk
        else { return nil }
        let rows = logits.dim(0)
        let vocab = logits.dim(1)
        let limit = validVocab ?? vocab
        guard limit >= 1, limit <= vocab else { return nil }
        let parts = (limit + chunk - 1) / chunk
        let partial = partialKernel(
            [logits, MLXArray([Int32(vocab), Int32(limit)])],
            template: [("T", logits.dtype), ("TPB", threads), ("CHUNK", chunk)],
            grid: (threads, parts, rows), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, parts], [rows, parts], [rows, parts]],
            outputDTypes: [.uint32, .float32, .int32])
        let final = finalKernel(
            [partial[0], partial[1], partial[2], MLXArray([Int32(parts)])],
            grid: (32, 1, rows), threadGroup: (32, 1, 1),
            outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32])
        return (final[0], final[1])
    }

    private static let header = """
        // MLX ArgMax's `reduce` (arg_reduce.metal): whether `(cv, ci)`
        // replaces the best `(bv, bi)`.
        inline bool qwen4_pick_takes(float bv, uint bi, float cv, uint ci) {
          return (metal::isnan(cv) && (!metal::isnan(bv) || bi > ci))
              || (!metal::isnan(bv) && (bv < cv || (bv == cv && bi > ci)));
        }
        inline void qwen4_pick_simd(thread float& bv, thread uint& bi) {
          for (ushort offset = 16; offset > 0; offset /= 2) {
            const float nv = simd_shuffle_down(bv, offset);
            const uint ni = simd_shuffle_down(bi, offset);
            if (qwen4_pick_takes(bv, bi, nv, ni)) {
              bv = nv;
              bi = ni;
            }
          }
        }
        """

    /// Single-request proposal selection only. Keep the two projections
    /// separate and fold the 128 gathered rows directly into the final SIMD
    /// reduction. The target picker and its non-finite checks stay separate.
    public static func pickProposal(
        _ prefix: MLXArray, extra: MLXArray, ids: MLXArray
    ) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu,
            prefix.shape == [1, 32_768], extra.shape == [128], ids.shape == [128],
            [.bfloat16, .float16, .float32].contains(prefix.dtype),
            extra.dtype == prefix.dtype, ids.dtype == .int32
        else { return nil }
        let partial = proposalPartial(
            [prefix], template: [("T", prefix.dtype)],
            grid: (128, 32, 1), threadGroup: (128, 1, 1),
            outputShapes: [[32], [32]], outputDTypes: [.uint32, .float32])
        return proposalFinal(
            [partial[0], partial[1], extra, ids], template: [("T", extra.dtype)],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1]], outputDTypes: [.int32])[0]
    }

    /// Compute the winning id and its approximate probability together.
    /// Only the assistant's width decision consumes the probability.
    public static func proposalWithMass(
        _ scores: MLXArray, extra: MLXArray?, ids: MLXArray?, distinct: Int
    ) -> (token: MLXArray, probability: MLXArray)? {
        guard Device.defaultDevice().deviceType == .gpu, scores.shape == [1, 32_768],
            [.bfloat16, .float16, .float32].contains(scores.dtype),
            (0 ... 128).contains(distinct)
        else { return nil }
        if distinct > 0 {
            guard let extra, let ids, extra.shape == [128], extra.dtype == scores.dtype,
                ids.shape == [128], ids.dtype == .int32 else { return nil }
        }
        let blocks = massPartial(
            [scores], template: [("T", scores.dtype)],
            grid: (128, 32, 1), threadGroup: (128, 1, 1),
            outputShapes: [[32], [32], [32]], outputDTypes: [.uint32, .float32, .float32])
        // With count zero the last pass reads neither spare binding.
        let out = massFinal(
            [blocks[0], blocks[1], blocks[2], extra ?? scores, ids ?? blocks[0],
             MLXArray([Int32(distinct)])],
            template: [("T", scores.dtype)],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1], [1]], outputDTypes: [.int32, .float32])
        return (out[0], out[1])
    }

    private static let massPartial = MLXFast.metalKernel(
        name: "qwen4_mtp_mass_tiles",
        inputNames: ["scores"], outputNames: ["pidx", "pval", "mass"],
        source: """
            const uint part = threadgroup_position_in_grid.y;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            threadgroup float best[4], sums[4];
            threadgroup uint winner[4];
            const uint first = part * 1024u + tid;
            float x[8];
            float bv = -metal::numeric_limits<float>::infinity();
            uint bi = 0xffffffffu;
            for (uint k = 0; k < 8; ++k) {
              const uint i = first + k * 128u;
              x[k] = float(scores[i]);
              if (qwen4_pick_takes(bv, bi, x[k], i)) { bv = x[k]; bi = i; }
            }
            qwen4_pick_simd(bv, bi);
            bv = simd_shuffle(bv, ushort(0));
            float z = 0.0f;
            for (uint k = 0; k < 8; ++k) { z += metal::fast::exp(x[k] - bv); }
            z = simd_sum(z);
            if (lane == 0) { best[sg] = bv; winner[sg] = bi; sums[sg] = z; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
              bv = best[lane & 3u];
              bi = winner[lane & 3u];
              qwen4_pick_simd(bv, bi);
              bv = simd_shuffle(bv, ushort(0));
              float contribution = 0.0f;
              if (lane < 4) { contribution = sums[lane] * metal::fast::exp(best[lane] - bv); }
              const float tile = simd_sum(contribution);
              if (lane == 0) { pidx[part] = bi; pval[part] = bv; mass[part] = tile; }
            }
            """,
        header: header, ensureRowContiguous: true)

    private static let massFinal = MLXFast.metalKernel(
        name: "qwen4_mtp_mass_join",
        inputNames: ["pidx", "pval", "mass", "extra", "ids", "valid"],
        outputNames: ["tokens", "confidence"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint n = uint(valid[0]);
            float bv = pval[lane];
            uint bi = pidx[lane];
            for (uint i = lane; i < n; i += 32u) {
              const float cv = float(extra[i]);
              const uint ci = uint(ids[i]);
              if (qwen4_pick_takes(bv, bi, cv, ci)) { bv = cv; bi = ci; }
            }
            qwen4_pick_simd(bv, bi);
            bv = simd_shuffle(bv, ushort(0));
            float z = mass[lane] * metal::fast::exp(pval[lane] - bv);
            for (uint i = lane; i < n; i += 32u) { z += metal::fast::exp(float(extra[i]) - bv); }
            z = simd_sum(z);
            if (lane == 0) { tokens[0] = int(bi); confidence[0] = 1.0f / z; }
            """,
        header: header, ensureRowContiguous: true)

    private static let proposalPartial = MLXFast.metalKernel(
        name: "qwen4_mtp_prefix_32k",
        inputNames: ["scores"], outputNames: ["pidx", "pval"],
        source: """
            const uint part = threadgroup_position_in_grid.y;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            threadgroup float v[4];
            threadgroup uint ix[4];
            uint bi = part * 1024u + tid;
            float bv = float(scores[bi]);
            for (uint k = 1; k < 8; ++k) {
              const uint i = part * 1024u + tid + 128u * k;
              const float cv = float(scores[i]);
              if (qwen4_pick_takes(bv, bi, cv, i)) { bv = cv; bi = i; }
            }
            qwen4_pick_simd(bv, bi);
            if (!lane) { v[sg] = bv; ix[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!sg) {
              bv = v[lane & 3u];
              bi = ix[lane & 3u];
              qwen4_pick_simd(bv, bi);
              if (!lane) { pidx[part] = bi; pval[part] = bv; }
            }
            """,
        header: header,
        ensureRowContiguous: true)

    private static let proposalFinal = MLXFast.metalKernel(
        name: "qwen4_mtp_join_128",
        inputNames: ["pidx", "pval", "extra", "ids"], outputNames: ["tokens"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            float bv = pval[lane];
            uint bi = pidx[lane];
            for (uint i = lane; i < 128; i += 32) {
              const float cv = float(extra[i]);
              const uint ci = uint(ids[i]);
              if (qwen4_pick_takes(bv, bi, cv, ci)) { bv = cv; bi = ci; }
            }
            qwen4_pick_simd(bv, bi);
            if (!lane) { tokens[0] = int(bi); }
            """,
        header: header,
        ensureRowContiguous: true)

    private static let partialKernel = MLXFast.metalKernel(
        name: "qwen4_greedy_pick_partial",
        inputNames: ["x", "dims"],
        outputNames: ["pidx", "pval", "pbad"],
        source: """
            constexpr uint EMPTY = 0xFFFFFFFFu;
            constexpr uint NSG = uint(TPB) / 32;
            threadgroup float tg_v[NSG];
            threadgroup uint tg_i[NSG];
            threadgroup int tg_bad[NSG];
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint part = threadgroup_position_in_grid.y;
            const uint parts = threadgroups_per_grid.y;
            const uint row = threadgroup_position_in_grid.z;
            const uint stride = uint(dims[0]);
            const uint limit = uint(dims[1]);
            const uint start = part * uint(CHUNK);
            const uint stop = metal::min(limit, start + uint(CHUNK));
            // `auto`: logits of fewer than eight values are bound in the
            // constant address space.
            auto xr = x + size_t(row) * size_t(stride);
            float bv = -metal::numeric_limits<float>::infinity();
            uint bi = EMPTY;
            int bad = 0;
            for (uint i = start + tid; i < stop; i += uint(TPB)) {
              const float v = static_cast<float>(xr[i]);
              bad |= metal::isfinite(v) ? 0 : 1;
              if (qwen4_pick_takes(bv, bi, v, i)) {
                bv = v;
                bi = i;
              }
            }
            qwen4_pick_simd(bv, bi);
            bad = simd_max(bad);
            if (lane == 0) {
              tg_v[sg] = bv;
              tg_i[sg] = bi;
              tg_bad[sg] = bad;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
              bv = lane < NSG ? tg_v[lane] : -metal::numeric_limits<float>::infinity();
              bi = lane < NSG ? tg_i[lane] : EMPTY;
              bad = lane < NSG ? tg_bad[lane] : 0;
              qwen4_pick_simd(bv, bi);
              bad = simd_max(bad);
              if (lane == 0) {
                const size_t out = size_t(row) * parts + part;
                pidx[out] = bi;
                pval[out] = bv;
                pbad[out] = bad;
              }
            }
            """,
        header: header,
        ensureRowContiguous: true)

    private static let finalKernel = MLXFast.metalKernel(
        name: "qwen4_greedy_pick_final",
        inputNames: ["pidx", "pval", "pbad", "dims"],
        outputNames: ["tokens", "flags"],
        source: """
            constexpr uint EMPTY = 0xFFFFFFFFu;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.z;
            const uint parts = uint(dims[0]);
            float bv = -metal::numeric_limits<float>::infinity();
            uint bi = EMPTY;
            int bad = 0;
            for (uint p = lane; p < parts; p += 32) {
              const size_t at = size_t(row) * parts + p;
              bad |= pbad[at];
              if (qwen4_pick_takes(bv, bi, pval[at], pidx[at])) {
                bv = pval[at];
                bi = pidx[at];
              }
            }
            qwen4_pick_simd(bv, bi);
            bad = simd_max(bad);
            if (lane == 0) {
              tokens[row] = int(bi);
              flags[row] = bad;
            }
            """,
        header: header,
        ensureRowContiguous: true)
}
