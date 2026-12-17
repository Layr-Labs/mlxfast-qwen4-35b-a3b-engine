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
///
/// `qwen4_qsa_qk_norm_rope_lanes_vector` (D 128/256, ROT 64) keeps the same
/// arithmetic and the same row loads, but removes the threadgroup `normed`
/// buffer and its barrier: the rotated values travel in registers between
/// lanes with `simd_shuffle` (lane d takes pair component d%4 from lanes d/4
/// and d/4+8), and every non-rotated group of four is one aligned
/// `vec<T,4>` store. It is bit-compared against the lanes kernel at load and
/// then timed against it with `Qwen4ExpKernelChoice.preferAlternative`.
/// Kill: `DARKBLOOM_QWEN4_QSA_QK_LANES_VECTOR=0` (or the lanes kill above).
enum Qwen4ExpQSAQKLanes {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    static let vectorEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_LANES_VECTOR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var verified = false
    /// The vector kernel passed its bit comparison against the lanes kernel.
    nonisolated(unsafe) static var vectorVerified = false
    /// The vector kernel won its load-time timing trial against the lanes kernel.
    nonisolated(unsafe) static var vectorSelected = false
    /// The self-check only: forces the stock (false) or this (true) kernel.
    @TaskLocal static var override: Bool?
    /// The self-check and timing only: forces the lanes (false) or vector
    /// (true) form while `override` is true.
    @TaskLocal static var vectorOverride: Bool?

    static var active: Bool { override ?? (enabled && verified) }

    /// The vector form only covers D 128/256 with ROT 64 (one rope pair per
    /// lane: lanes 0..15 hold indices 0..63, four each).
    static func vectorApplies(dimensions: Int, rotaryDim: Int) -> Bool {
        guard active, rotaryDim == 64, dimensions == 128 || dimensions == 256 else { return false }
        return vectorOverride ?? (vectorEnabled && vectorVerified && vectorSelected)
    }

    static let kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_lanes",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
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
            """,
        ensureRowContiguous: false)

    /// The lanes kernel for D 128/256, ROT 64 with register-only rope
    /// exchange and `vec<T,4>` stores of the non-rotated groups. No
    /// threadgroup memory is declared.
    static let vectorKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_lanes_vector",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            static_assert(HALF == 32 && (BLOCKS == 1 || BLOCKS == 2), "vector lanes need ROT 64, D 128/256");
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
            const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
            const float pos_l = static_cast<float>(int(l) + offset);
            float cs[1];
            float sn[1];
            {
              const int d = int(lane);
              // rope_single_impl / rope_impl, verbatim.
              float dd = static_cast<float>(d) / static_cast<float>(HALF);
              float inv_freq = metal::precise::exp2(-dd * log_base[0]);
              float L_ = 1.0f * pos_l;
              float theta = L_ * inv_freq;
              cs[0] = metal::fast::cos(theta);
              sn[0] = metal::fast::sin(theta);
            }
            const device T* xr = (is_q ? xq : xk) + base;
            const device T* wr = is_q ? wq : wk;
            const int64_t wstep = is_q ? wq_strides[0] : wk_strides[0];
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
            T rv[N_READS];
            for (int i = 0; i < N_READS; ++i) { rv[i] = T(0); }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int blk = 0; blk < BLOCKS; ++blk) {
                vec<T, 4> outv;
                int idx0 = blk * 32 * N_READS + int(lane) * N_READS;
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = idx0 + i;
                  const float n = values[blk * N_READS + i] * inv;
                  const float scale = 1.0f + wpre[blk * N_READS + i];
                  const T nv = static_cast<T>(n * scale);
                  outv[i] = nv;
                  if (idx < ROT) { rv[i] = nv; }
                }
                if (blk > 0 || lane >= 16u) {
                  if ((reinterpret_cast<ulong>(out + idx0) & 7ul) == 0) {
                    *(device vec<T, 4>*)(out + idx0) = outv;
                  } else {
                    for (int i = 0; i < N_READS; ++i) out[idx0 + i] = outv[i];
                  }
                }
              }
            }
            // Lane d reads the rounded T values of index d from lanes d/4
            // (indices 0..31) and d/4+8 (indices 32..63), component d%4.
            const uint src1 = lane >> 2;
            const uint src2 = src1 + 8u;
            float x1 = 0.0f;
            float x2 = 0.0f;
            for (int i = 0; i < N_READS; ++i) {
              const float fr = static_cast<float>(rv[i]);
              const float a = simd_shuffle(fr, ushort(src1));
              const float c = simd_shuffle(fr, ushort(src2));
              if ((lane & 3u) == uint(i)) {
                x1 = a;
                x2 = c;
              }
            }
            const int d = int(lane);
            const float costheta = cs[0];
            const float sintheta = sn[0];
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
            """,
        ensureRowContiguous: false)

    /// One random window's q/k and offsets (the shape of a decode/verify row).
    private static func probe(_ layer: Qwen4ExpAttention, batch: Int, length: Int, seed: UInt64)
        -> (q: MLXArray, k: MLXArray, offsets: MLXArray)?
    {
        let heads = layer.attentionHeads
        let kvHeads = layer.kvHeads
        let dimensions = layer.headDim
        let pair = (MLXRandom.normal(
            [batch, length, heads, 2 * dimensions], key: MLXRandom.key(seed)) * 3)
            .asType(layer.qNorm.weight.dtype)
        let q = pair.split(parts: 2, axis: -1)[0]
        let k = (MLXRandom.normal(
            [batch, length, kvHeads, dimensions], key: MLXRandom.key(seed + 1)) * 3)
            .asType(q.dtype)
        let offsets = MLXRandom.randInt(Int32(0) ..< 200_000, [batch], key: MLXRandom.key(seed + 2))
        return (q, k, offsets)
    }

    private static func run(
        _ layer: Qwen4ExpAttention, _ q: MLXArray, _ k: MLXArray, _ offsets: MLXArray,
        lanes: Bool, vector: Bool?
    ) -> [MLXArray]? {
        $override.withValue(lanes) {
            $vectorOverride.withValue(vector) {
                Qwen4ExpQSAQKKernel.apply(
                    q: q, k: k, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                    eps: layer.qNorm.eps, offsets: offsets, rotaryDim: layer.ropeDims,
                    base: layer.ropeBase
                ).map { [$0.queries, $0.keys] }
            }
        }
    }

    /// Load-time comparison with the stock launch on one attention layer's
    /// q/k norm weights (`Qwen4ExpTextModel.prepare`), then the vector form
    /// against the lanes form, then its timed trial.
    static func preCheck(_ layer: Qwen4ExpAttention?) {
        guard enabled, Qwen4ExpQSAQKKernel.isEnabled, let layer, layer.rope is RoPE,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let dimensions = layer.headDim
        verified = qwen4PromptLaunchMatches("qwen4-qsa-qk-lanes") {
            var differing = 0
            var seed: UInt64 = 900
            for (batch, length) in [(1, 1), (1, 2), (1, 3), (1, 4), (4, 1), (1, 9)] {
                seed += 4
                guard let p = probe(layer, batch: batch, length: length, seed: seed) else { return -1 }
                guard let stock = run(layer, p.q, p.k, p.offsets, lanes: false, vector: nil),
                    let lanes = run(layer, p.q, p.k, p.offsets, lanes: true, vector: false)
                else { return -1 }
                for (a, b) in zip(stock, lanes) {
                    guard a.shape == b.shape, a.dtype.size == 2 else { return -1 }
                    differing += notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self)
                }
            }
            return differing
        }
        guard verified, vectorEnabled, layer.ropeDims == 64,
            dimensions == 128 || dimensions == 256
        else { return }
        var vectorDiffering = -1
        let vectorOK = qwen4PromptLaunchMatches("qwen4-qsa-qk-lanes-vector") {
            var differing = 0
            var seed: UInt64 = 1400
            for (batch, length) in [(1, 1), (1, 2), (1, 3), (1, 4), (4, 1), (1, 9)] {
                seed += 4
                guard let p = probe(layer, batch: batch, length: length, seed: seed) else { return -1 }
                guard let legacy = run(layer, p.q, p.k, p.offsets, lanes: true, vector: false),
                    let vector = run(layer, p.q, p.k, p.offsets, lanes: true, vector: true)
                else { return -1 }
                for (a, b) in zip(legacy, vector) {
                    guard a.shape == b.shape, a.dtype.size == 2 else { return -1 }
                    differing += notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self)
                }
            }
            vectorDiffering = differing
            return differing
        }
        guard vectorOK, vectorDiffering == 0 else { return }
        vectorVerified = true
        guard let trial = probe(layer, batch: 1, length: 4, seed: 2200) else { return }
        let chosen = (try? Qwen4ExpKernelChoice.preferAlternative(
            "qsa qk lanes vector", outputs: 2
        ) { alternative, _ in
            run(layer, trial.q, trial.k, trial.offsets, lanes: true, vector: alternative) ?? []
        }) ?? false
        vectorSelected = chosen
        let message = "[qwen4-qsa-qk-lanes] vector trial: \(chosen ? "selected" : "kept lanes")\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}
