// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// `qwen4_qsa_qk_norm_rope` (`Qwen4ExpQSAQKKernel`) with its latency chain
/// shortened. The stock launch is one SIMD group a head row: it loads the row,
/// normalizes it, and only then loads the rope offset and lets lanes 0-7 take
/// four rope pairs each in turn (an `exp2`, a `cos` and a `sin` a pair) while
/// the other 24 lanes wait.
///
/// Here every lane takes one pair (ROT 64: 32 pairs, 32 lanes), the angles are
/// computed from the offset while the row is still loading, the norm weights
/// load with the row, contiguous rows load four values at a time, and values
/// past ROT are written from registers before the barrier. Each value's
/// arithmetic and each sum's order are the stock kernel's: the same bits.
///
/// Compared with the stock launch at load on this checkpoint's q/k norm
/// weights and random rows (one to four positions, one and four rows of a
/// batch); a differing value or a failed launch keeps the stock kernel.
/// Kill: `DARKBLOOM_QWEN4_QSA_QK_LANES=0`.
enum Qwen4ExpQSAQKLanes {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var verified = false
    /// The self-check only: forces the stock (false) or this (true) kernel.
    @TaskLocal static var override: Bool?

    static var active: Bool { override ?? (enabled && verified) }

    static let kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_lanes",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: source,
        ensureRowContiguous: false)

    /// The row body. K1 (`Qwen4ExpQSAQKPrologue`) runs this same text in the
    /// direct paged SDPA's prologue: one source for both launches.
    static let source = """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            constexpr int PAIRS = (HALF + 31) / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint L = uint(xq_shape[1]);
            uint row = threadgroup_position_in_grid.z;
            const uint total_q = uint(xq_shape[0]) * uint(HQ) * uint(L);
            const bool is_q = row < total_q;
            if (!is_q) { row -= total_q; }
            const uint heads = is_q ? uint(HQ) : uint(HK);
            const uint l = row % uint(L);
            const uint h = (row / uint(L)) % heads;
            const uint b = row / (uint(L) * heads);
            const int64_t base = is_q
                ? b * xq_strides[0] + l * xq_strides[1] + h * xq_strides[2]
                : b * xk_strides[0] + l * xk_strides[1] + h * xk_strides[2];
            const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
            // The angles need only the offset: computed while the row loads.
            const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
            const float pos_l = static_cast<float>(int(l) + offset);
            float cs[PAIRS];
            float sn[PAIRS];
            for (int p = 0; p < PAIRS; ++p) {
              const int d = p * 32 + int(lane);
              // rope_single_impl / rope_impl, verbatim.
              float dd = static_cast<float>(d) / static_cast<float>(HALF);
              float inv_freq = metal::precise::exp2(-dd * log_base[0]);
              float L_ = 1.0f * pos_l;
              float theta = L_ * inv_freq;
              cs[p] = metal::fast::cos(theta);
              sn[p] = metal::fast::sin(theta);
            }
            const device T* xr = (is_q ? xq : xk) + base;
            const device T* wr = is_q ? wq : wk;
            const int64_t wstep = is_q ? wq_strides[0] : wk_strides[0];
            threadgroup T normed[ROT];
            float values[BLOCKS * N_READS];
            float wpre[BLOCKS * N_READS];
            if (step == 1 && (reinterpret_cast<ulong>(xr) & 7ul) == 0) {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                const vec<T, 4> v4 =
                    *(const device vec<T, 4>*)(xr + blk * 32 * N_READS + int(lane) * N_READS);
                for (int i = 0; i < N_READS; ++i) values[blk * N_READS + i] = static_cast<float>(v4[i]);
              }
            } else {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  values[blk * N_READS + i] = static_cast<float>(xr[idx * step]);
                }
              }
            }
            if (wstep == 1 && (reinterpret_cast<ulong>(wr) & 7ul) == 0) {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                const vec<T, 4> w4 =
                    *(const device vec<T, 4>*)(wr + blk * 32 * N_READS + int(lane) * N_READS);
                for (int i = 0; i < N_READS; ++i) wpre[blk * N_READS + i] = static_cast<float>(w4[i]);
              }
            } else {
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  wpre[blk * N_READS + i] = static_cast<float>(wr[idx * wstep]);
                }
              }
            }
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const float v = values[blk * N_READS + i];
                  const float squared = v * v;
                  total = squared + total;
                }
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            const uint orow = b * heads * uint(L) + h * uint(L) + l;
            device T* out = (is_q ? yq : yk) + size_t(orow) * D;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float n = values[blk * N_READS + i] * inv;
                  const float scale = 1.0f + wpre[blk * N_READS + i];
                  const T nv = static_cast<T>(n * scale);
                  if (idx < ROT) {
                    normed[idx] = nv;
                  } else {
                    out[idx] = nv;
                  }
                }
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = 0; p < PAIRS; ++p) {
              const int d = p * 32 + int(lane);
              if (d < HALF) {
                const float costheta = cs[p];
                const float sintheta = sn[p];
                float x1 = static_cast<float>(normed[d]);
                float x2 = static_cast<float>(normed[d + HALF]);
                float rx1;
                float rx2;
                if (CONTRACT == 1) {
                  rx1 = metal::fma(x1, costheta, -(x2 * sintheta));
                  rx2 = metal::fma(x1, sintheta, x2 * costheta);
                } else if (CONTRACT == 0) {
                  #pragma clang fp contract(off)
                  rx1 = x1 * costheta - x2 * sintheta;
                  rx2 = x1 * sintheta + x2 * costheta;
                } else {
                  rx1 = x1 * costheta - x2 * sintheta;
                  rx2 = x1 * sintheta + x2 * costheta;
                }
                out[d] = static_cast<T>(rx1);
                out[d + HALF] = static_cast<T>(rx2);
              }
            }
            """

    /// Load-time comparison with the stock launch on one attention layer's
    /// q/k norm weights (`Qwen4ExpTextModel.prepare`).
    static func preCheck(_ layer: Qwen4ExpAttention?) {
        guard enabled, Qwen4ExpQSAQKKernel.isEnabled, let layer, layer.rope is RoPE,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let heads = layer.attentionHeads
        let kvHeads = layer.kvHeads
        let dimensions = layer.headDim
        verified = qwen4PromptLaunchMatches("qwen4-qsa-qk-lanes") {
            var differing = 0
            var seed: UInt64 = 900
            for (batch, length) in [(1, 1), (1, 2), (1, 3), (1, 4), (4, 1), (1, 9)] {
                seed += 4
                // q as the attention reads it: the first half of each head's
                // [query, gate] pair.
                let pair = (MLXRandom.normal(
                    [batch, length, heads, 2 * dimensions], key: MLXRandom.key(seed)) * 3)
                    .asType(layer.qNorm.weight.dtype)
                let q = pair.split(parts: 2, axis: -1)[0]
                let k = (MLXRandom.normal(
                    [batch, length, kvHeads, dimensions], key: MLXRandom.key(seed + 1)) * 3)
                    .asType(q.dtype)
                let offsets = MLXRandom.randInt(Int32(0) ..< 200_000, [batch], key: MLXRandom.key(seed + 2))
                func run(_ lanes: Bool) -> [MLXArray]? {
                    $override.withValue(lanes) {
                        Qwen4ExpQSAQKKernel.apply(
                            q: q, k: k, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                            eps: layer.qNorm.eps, offsets: offsets, rotaryDim: layer.ropeDims,
                            base: layer.ropeBase
                        ).map { [$0.queries, $0.keys] }
                    }
                }
                guard let stock = run(false), let lanes = run(true) else { return -1 }
                for (a, b) in zip(stock, lanes) {
                    guard a.shape == b.shape, a.dtype.size == 2 else { return -1 }
                    differing += notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self)
                }
            }
            return differing
        }
    }
}

/// K1, `QSA_QK_PROLOGUE` (`CBv2QSAQKPrologue`): `Qwen4ExpQSAQKLanes.source`
/// run as the direct paged SDPA's prologue, so a dense B1 QSA window of one
/// to four tokens takes one launch where it took this kernel's and the
/// SDPA's. The q/k launch is still built, lazily, for any path that
/// declines; when the prologue runs nothing reads it and MLX never encodes it.
///
/// At load, on the first attention layer's q/k norm weights, per width:
/// every output word, the whole mutated segment, the fence and the next
/// offsets must equal this kernel + the served SDPA kernel's (frontiers 0,
/// 15, 16, 577, 1019; scales 0.5, 4, 0.01; strided keys; NaN / Inf / -0
/// rows; tables under 8 pages), then `Qwen4ExpKernelChoice` must time it
/// below 0.98 of them. A difference, a failed launch or a slower time keeps
/// the two launches. Kill: `DARKBLOOM_QWEN4_QSA_QK_PROLOGUE=0`.
enum Qwen4ExpQSAQKPrologue {
    /// The raw rows for `PagedLayerCache.qwen4AttendDenseGated`; nil where
    /// K1 is off for this width.
    static func raw(
        q: MLXArray, k: MLXArray, attention a: Qwen4ExpAttention, offsets: MLXArray
    ) -> CBv2QSARawQK? {
        guard q.ndim == 4, CBv2QSAQKPrologue.accepts(width: q.dim(1)),
            Qwen4ExpQSAQKLanes.active, Qwen4ExpQSAQKKernel.contractOverride == nil
        else { return nil }
        return CBv2QSARawQK(
            xq: q, xk: k, wq: a.qNorm.weight, wk: a.kNorm.weight,
            eps: Qwen4ExpRMSNormKernel.cachedScalar(a.qNorm.eps),
            logBase: Qwen4ExpRMSNormKernel.cachedScalar(log2(a.ropeBase)),
            offsets: offsets, rotaryDim: a.ropeDims)
    }

    /// Load (`Qwen4ExpTextModel.prepare`), after the SDPA tail / lanes and
    /// q/k lanes checks: builds, checks and races K1 per width.
    static func prepare(_ layer: Qwen4ExpAttention?) {
        CBv2QSAQKPrologue.enable(widths: [])
        guard CBv2QSAQKPrologue.isEnabled, Qwen4ExpQSAQKKernel.isEnabled,
            Qwen4ExpRMSNormKernel.isEnabled, Qwen4ExpQSAQKLanes.active,
            Qwen4ExpQSAQKKernel.contractOverride == nil,
            let layer, layer.rope is RoPE, layer.attentionHeads == 16, layer.kvHeads == 2,
            layer.headDim == 256, layer.ropeDims == 64,
            layer.qNorm.weight.dtype == .bfloat16, layer.kNorm.weight.dtype == .bfloat16,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        guard let built = CBv2QSAQKPrologue.register(rowSource: Qwen4ExpQSAQKLanes.source) else {
            FileHandle.standardError.write(
                Data("[qwen4-qsa-qk-prologue] kernel text not built: kept the q/k launch\n".utf8))
            return
        }
        let weights = CBv2QSAQKPrologue.Weights(
            wq: layer.qNorm.weight, wk: layer.kNorm.weight,
            eps: Qwen4ExpRMSNormKernel.cachedScalar(layer.qNorm.eps),
            logBase: Qwen4ExpRMSNormKernel.cachedScalar(log2(layer.ropeBase)))
        let incumbent: CBv2QSAQKPrologue.IncumbentQK = { xq, xk, offsets in
            Qwen4ExpQSAQKKernel.apply(
                q: xq, k: xk, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                eps: layer.qNorm.eps, offsets: offsets, rotaryDim: layer.ropeDims,
                base: layer.ropeBase)
        }
        var widths = Set<Int>()
        for width in 1 ... 4 {
            let exact = qwen4PromptLaunchMatches("qwen4-qsa-qk-prologue L=\(width)") {
                try CBv2QSAQKPrologue.differing(
                    width: width, weights: weights, incumbent: incumbent)
            }
            guard exact,
                let race = CBv2QSAQKPrologue.Probe(
                    width: width, frontier: 577, seed: UInt64(41_000 + width), scale: 1,
                    weights: weights, incumbent: incumbent),
                (try? withError { try race.prepareRace() }) != nil
            else { continue }
            let chosen =
                (try? withError {
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "QSA QK prologue L=\(width)", outputs: 3
                    ) { prologue, index in
                        race.raceRun(prologue: prologue, index: index)
                    }
                }) ?? false
            if chosen { widths.insert(width) }
        }
        CBv2QSAQKPrologue.enable(widths: widths)
        let line =
            "[qwen4-qsa-qk-prologue] base \(built.base) (\(built.bytes) B a threadgroup),"
            + " widths \(widths.sorted())\n"
        FileHandle.standardError.write(Data(line.utf8))
    }
}

/// `QSA_SDPA_FAST` (`CBv2QSASDPAFast`, PR #136's fast verify launch): at
/// load, every output word, the fence, the next offsets and the written
/// segment must equal the served verify launch's on 22 windows (2 to 4 rows),
/// then `Qwen4ExpKernelChoice` must time it below 0.98 of that launch per
/// width, three fence-chained windows a sample. Runs before K1's prepare:
/// K1 builds on the fast launch once the bit check passes.
/// Kill: `DARKBLOOM_QWEN4_QSA_SDPA_FAST=0`.
enum Qwen4ExpQSASDPAFast {
    static func prepare(_ layer: Qwen4ExpAttention?) {
        CBv2QSASDPAFast.enable(widths: [], dtype: nil)
        guard CBv2QSASDPAFast.isEnabled, let layer, layer.attentionHeads == 16,
            layer.kvHeads == 2, layer.headDim == 256,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(layer.qNorm.weight.dtype)
        guard dtype == .bfloat16 || dtype == .float16 else { return }
        let exact = qwen4PromptLaunchMatches("qwen4-qsa-sdpa-fast") {
            try CBv2QSASDPAFast.differing(dtype: dtype)
        }
        guard exact else { return }
        var widths = Set<Int>()
        for width in 2 ... 4 {
            guard let race = CBv2QSASDPAFast.Race(width: width, dtype: dtype),
                (try? withError { try race.prepare() }) != nil
            else { continue }
            let chosen =
                (try? withError {
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "QSA SDPA fast L=\(width)", outputs: 3
                    ) { fast, index in
                        race.run(fast: fast, index: index)
                    }
                }) ?? false
            if chosen { widths.insert(width) }
        }
        CBv2QSASDPAFast.enable(widths: widths, dtype: dtype)
        FileHandle.standardError.write(
            Data("[qwen4-qsa-sdpa-fast] \(dtype) bit check ok, widths \(widths.sorted())\n".utf8))
    }
}
