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
    /// Default values per threadgroup of the first pass (32 per thread).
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
        let key = PickKey(rows: rows, width: vocab, limit: limit, dtype: logits.dtype)
        let plan = prepared(key)
        let partial = plan.reduce([logits, plan.bounds])
        let final = plan.merge([partial[0], partial[1], partial[2], plan.parts])
        return (final[0], final[1])
    }

    /// The width is the source stride. The valid limit can be smaller.
    /// Cache only dispatch configuration and these integer constants.
    private struct PickKey: Hashable {
        let rows: Int
        let width: Int
        let limit: Int
        let dtype: DType
    }

    private struct PickPlan {
        let reduce: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch
        let bounds: MLXArray
        let parts: MLXArray
    }

    private static let planLock = NSLock()
    nonisolated(unsafe) private static var plans: [PickKey: PickPlan] = [:]

    private static func prepared(_ key: PickKey) -> PickPlan {
        if let hit = planLock.withLock({ plans[key] }) { return hit }
        // At 49,152 columns the original partition exposes only six groups.
        // Increase parallelism for a single short row. The comparator and
        // the nonfinite reduction are independent of the partition.
        let useShortChunk = key.rows == 1 && key.limit >= 16_384 && key.limit <= 65_536
        let count = useShortChunk ? (key.limit + 1_024 - 1) / 1_024 : (key.limit + chunk - 1) / chunk
        let reduce = partialKernel.prepare(
            template:
                useShortChunk
                ? [("T", key.dtype), ("TPB", threads), ("CHUNK", 1_024)]
                : [("T", key.dtype), ("TPB", threads), ("CHUNK", chunk)],
            grid: (threads, count, key.rows), threadGroup: (threads, 1, 1),
            outputShapes: [[key.rows, count], [key.rows, count], [key.rows, count]],
            outputDTypes: [.uint32, .float32, .int32])
        let merge = finalKernel.prepare(
            grid: (32, 1, key.rows), threadGroup: (32, 1, 1),
            outputShapes: [[key.rows], [key.rows]], outputDTypes: [.int32, .int32])
        let bounds = MLXArray([Int32(key.width), Int32(key.limit)])
        let parts = MLXArray([Int32(count)])
        eval(bounds, parts)
        let plan = PickPlan(
            reduce: reduce, merge: merge,
            bounds: bounds,
            parts: parts)
        return planLock.withLock {
            if let hit = plans[key] { return hit }
            if plans.count < 128 { plans[key] = plan }
            return plan
        }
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
