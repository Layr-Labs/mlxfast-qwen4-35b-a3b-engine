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
/// `qwen4_qsa_qk_norm_rope_shared` is that lanes kernel with both norm weights
/// staged once per token. One threadgroup holds every head of one token
/// (HQ + HK SIMD groups, 26 on this checkpoint). SIMD group 0 writes both
/// 256-wide bf16 banks; each head then runs the lanes body. Threadgroup is
/// `2 * D * 2 + 32 * ROT * 2` = 5,120 bytes at D = 256 and ROT = 64. Serves
/// only after a uint16 match against the lanes kernel and an unpinned
/// `preferAlternative`. Kill: `DARKBLOOM_QWEN4_QSA_QK_SHARED=0`.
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

    /// `DARKBLOOM_QWEN4_QSA_QK_SHARED=0` keeps the per-row weight reload.
    static let sharedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_SHARED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_QSA_QK_PAIR=0` runs one Q/K Norm + RoPE launch per window.
    static let pairEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_PAIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    /// `width-HQ-HK-ROT` keys whose shared launch matched the lanes kernel
    /// and then won `preferAlternative`. Empty until `preCheck`. A copy-cache
    /// call with a different head count does not reuse a 24-head win.
    nonisolated(unsafe) private static var sharedWon = Set<String>()
    nonisolated(unsafe) private static var pairWon = Set<String>()
    private static let sharedLock = NSLock()

    private struct PairLaunchKey: Hashable {
        let dtype: DType
        let batch: Int
        let length: Int
        let dimensions: Int
        let queryHeads: Int
        let keyHeads: Int
        let rotaryDim: Int
        let contract: Int
    }

    private static let pairLaunchCacheLimit = 64
    private static let pairLaunchLock = NSLock()
    nonisolated(unsafe) private static var pairLaunchCache:
        [PairLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedPairLaunch(
        for key: PairLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        pairLaunchLock.withLock {
            if let cached = pairLaunchCache[key] { return cached }
            let launch = build()
            if pairLaunchCache.count < pairLaunchCacheLimit {
                pairLaunchCache[key] = launch
            }
            return launch
        }
    }

    private static func sharedKey(
        batch: Int, length: Int, queryHeads: Int, keyHeads: Int, rotaryDim: Int
    ) -> String {
        "\(batch * length)-\(queryHeads)-\(keyHeads)-\(rotaryDim)"
    }

    /// True when this call should take the staged-weight kernel. The lanes
    /// kernel remains the fallback, including while `override` forces a probe.
    static func sharedActive(
        batch: Int, length: Int, queryHeads: Int, keyHeads: Int, rotaryDim: Int
    ) -> Bool {
        let heads = queryHeads + keyHeads
        guard override == nil, sharedEnabled, active, heads > 1, heads <= 32,
            rotaryDim <= 64, rotaryDim > 0
        else { return false }
        return sharedLock.withLock {
            sharedWon.contains(
                sharedKey(
                    batch: batch, length: length, queryHeads: queryHeads, keyHeads: keyHeads,
                    rotaryDim: rotaryDim))
        }
    }

    static func pairActive(
        batch: Int, length: Int, queryHeads: Int, keyHeads: Int, rotaryDim: Int
    ) -> Bool {
        let heads = queryHeads + keyHeads
        guard override == nil, pairEnabled, active, heads > 1, heads <= 32,
            rotaryDim <= 64, rotaryDim > 0
        else { return false }
        return sharedLock.withLock {
            pairWon.contains(
                sharedKey(
                    batch: batch, length: length, queryHeads: queryHeads, keyHeads: keyHeads,
                    rotaryDim: rotaryDim))
        }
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

    /// Lanes body with both banks staged once per token. One threadgroup holds
    /// HQ + HK SIMD groups. SIMD group 0 writes `stagedQ[D]` and `stagedK[D]`.
    /// Each SIMD group keeps its own `normed[sg][ROT]` so the rows do not
    /// alias. At D = 256 and ROT = 64 that is 1,024 + 4,096 = 5,120 bytes.
    static let sharedKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_shared",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            constexpr int PAIRS = (HALF + 31) / 32;
            constexpr int HQK = HQ + HK;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint L = uint(xq_shape[1]);
            const uint tok = threadgroup_position_in_grid.z;
            const uint b = tok / uint(L);
            const uint l = tok % uint(L);
            threadgroup T stagedQ[D];
            threadgroup T stagedK[D];
            threadgroup T normed[32][ROT];
            if (sg == 0 && lane == 0) {
              for (int i = 0; i < D; ++i) {
                stagedQ[i] = wq[i * wq_strides[0]];
                stagedK[i] = wk[i * wk_strides[0]];
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < uint(HQK)) {
              const bool is_q = sg < uint(HQ);
              const uint h = is_q ? sg : sg - uint(HQ);
              const int64_t base = is_q
                  ? b * xq_strides[0] + l * xq_strides[1] + h * xq_strides[2]
                  : b * xk_strides[0] + l * xk_strides[1] + h * xk_strides[2];
              const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
              const device T* xr = (is_q ? xq : xk) + base;
              const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
              const float pos_l = static_cast<float>(int(l) + offset);
              float cs[PAIRS];
              float sn[PAIRS];
              for (int p = 0; p < PAIRS; ++p) {
                const int d = p * 32 + int(lane);
                float dd = static_cast<float>(d) / static_cast<float>(HALF);
                float inv_freq = metal::precise::exp2(-dd * log_base[0]);
                float L_ = 1.0f * pos_l;
                float theta = L_ * inv_freq;
                cs[p] = metal::fast::cos(theta);
                sn[p] = metal::fast::sin(theta);
              }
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
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const T wv = is_q ? stagedQ[idx] : stagedK[idx];
                  wpre[blk * N_READS + i] = static_cast<float>(wv);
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
              const uint heads = is_q ? uint(HQ) : uint(HK);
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
                      normed[sg][idx] = nv;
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
                  float x1 = static_cast<float>(normed[sg][d]);
                  float x2 = static_cast<float>(normed[sg][d + HALF]);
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
            }
            """,
        ensureRowContiguous: false)

    /// Both banks through `sharedKernel`. One threadgroup per token, one
    /// SIMD group per head. The host only calls this when HQ + HK is at most
    /// 32 and the width has won the race.
    static func sharedDispatch(
        q: MLXArray, k: MLXArray, qWeight: MLXArray, kWeight: MLXArray,
        eps: MLXArray, offsets: MLXArray, logBase: MLXArray,
        queryHeads: Int, keyHeads: Int, rotaryDim: Int, contract: Int
    ) -> (MLXArray, MLXArray) {
        let batch = q.dim(0)
        let length = q.dim(1)
        let dimensions = q.dim(3)
        let heads = queryHeads + keyHeads
        let outs = sharedKernel(
            [q, k, qWeight, kWeight, eps, offsets, logBase],
            template: [
                ("T", q.dtype), ("D", dimensions), ("HQ", queryHeads), ("HK", keyHeads),
                ("ROT", rotaryDim), ("CONTRACT", contract),
            ],
            grid: (32, heads, batch * length),
            threadGroup: (32, heads, 1),
            outputShapes: [
                [batch, queryHeads, length, dimensions],
                [batch, keyHeads, length, dimensions],
            ],
            outputDTypes: [q.dtype, q.dtype])
        return (outs[0], outs[1])
    }

    /// Both copied windows' Q/K RMSNorm + RoPE in one launch, staging `wq` and `wk`
    /// once per token across 32 lanes of SIMD group 0. Threadgroup memory stays
    /// 5,120 bytes at D = 256 and ROT = 64. Window 1 rotates at `offset + L`.
    static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_pair",
        inputNames: ["xq0", "xk0", "xq1", "xk1", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq0", "yk0", "yq1", "yk1"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            constexpr int PAIRS = (HALF + 31) / 32;
            constexpr int HQK = HQ + HK;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint L = uint(xq0_shape[1]);
            const uint per_win = uint(xq0_shape[0]) * uint(L);
            const uint tok = threadgroup_position_in_grid.z;
            const uint win = tok / per_win;
            const uint wtok = tok % per_win;
            const uint b = wtok / uint(L);
            const uint l = wtok % uint(L);
            threadgroup T stagedQ[D];
            threadgroup T stagedK[D];
            threadgroup T normed[32][ROT];
            if (sg == 0) {
              for (int i = int(lane); i < D; i += 32) {
                stagedQ[i] = wq[i * wq_strides[0]];
                stagedK[i] = wk[i * wk_strides[0]];
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < uint(HQK)) {
              const bool is_q = sg < uint(HQ);
              const uint h = is_q ? sg : sg - uint(HQ);
              const int64_t base = win == 0
                  ? (is_q
                      ? b * xq0_strides[0] + l * xq0_strides[1] + h * xq0_strides[2]
                      : b * xk0_strides[0] + l * xk0_strides[1] + h * xk0_strides[2])
                  : (is_q
                      ? b * xq1_strides[0] + l * xq1_strides[1] + h * xq1_strides[2]
                      : b * xk1_strides[0] + l * xk1_strides[1] + h * xk1_strides[2]);
              const int64_t step = win == 0
                  ? (is_q ? xq0_strides[3] : xk0_strides[3])
                  : (is_q ? xq1_strides[3] : xk1_strides[3]);
              const device T* xr = (win == 0 ? (is_q ? xq0 : xk0) : (is_q ? xq1 : xk1)) + base;
              const int offset0 = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
              const int offset = win == 0 ? offset0 : offset0 + int(L);
              const float pos_l = static_cast<float>(int(l) + offset);
              float cs[PAIRS];
              float sn[PAIRS];
              for (int p = 0; p < PAIRS; ++p) {
                const int d = p * 32 + int(lane);
                float dd = static_cast<float>(d) / static_cast<float>(HALF);
                float inv_freq = metal::precise::exp2(-dd * log_base[0]);
                float L_ = 1.0f * pos_l;
                float theta = L_ * inv_freq;
                cs[p] = metal::fast::cos(theta);
                sn[p] = metal::fast::sin(theta);
              }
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
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const T wv = is_q ? stagedQ[idx] : stagedK[idx];
                  wpre[blk * N_READS + i] = static_cast<float>(wv);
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
              const uint heads = is_q ? uint(HQ) : uint(HK);
              const uint orow = b * heads * uint(L) + h * uint(L) + l;
              device T* out =
                  (win == 0 ? (is_q ? yq0 : yk0) : (is_q ? yq1 : yk1)) + size_t(orow) * D;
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
                      normed[sg][idx] = nv;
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
                  float x1 = static_cast<float>(normed[sg][d]);
                  float x2 = static_cast<float>(normed[sg][d + HALF]);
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
            }
            """,
        ensureRowContiguous: false)

    private static func pairDispatch(
        q0: MLXArray, k0: MLXArray, q1: MLXArray, k1: MLXArray,
        qWeight: MLXArray, kWeight: MLXArray, eps: MLXArray,
        offsets: MLXArray, logBase: MLXArray,
        queryHeads: Int, keyHeads: Int, rotaryDim: Int, contract: Int
    ) -> [MLXArray] {
        let batch = q0.dim(0)
        let length = q0.dim(1)
        let dimensions = q0.dim(3)
        let heads = queryHeads + keyHeads
        let launch = cachedPairLaunch(
            for: PairLaunchKey(
                dtype: q0.dtype, batch: batch, length: length, dimensions: dimensions,
                queryHeads: queryHeads, keyHeads: keyHeads, rotaryDim: rotaryDim,
                contract: contract)
        ) {
            pairKernel.prepare(
                template: [
                    ("T", q0.dtype), ("D", dimensions), ("HQ", queryHeads), ("HK", keyHeads),
                    ("ROT", rotaryDim), ("CONTRACT", contract),
                ],
                grid: (32, heads, 2 * batch * length),
                threadGroup: (32, heads, 1),
                outputShapes: [
                    [batch, queryHeads, length, dimensions],
                    [batch, keyHeads, length, dimensions],
                    [batch, queryHeads, length, dimensions],
                    [batch, keyHeads, length, dimensions],
                ],
                outputDTypes: [q0.dtype, q0.dtype, q0.dtype, q0.dtype])
        }
        return launch([q0, k0, q1, k1, qWeight, kWeight, eps, offsets, logBase])
    }

    static func applyPair(
        q0: MLXArray, k0: MLXArray, q1: MLXArray, k1: MLXArray,
        qWeight: MLXArray, kWeight: MLXArray, eps: Float,
        offsets: MLXArray, rotaryDim: Int, base: Float
    ) -> ((queries: MLXArray, keys: MLXArray), (queries: MLXArray, keys: MLXArray))? {
        guard pairEnabled, Qwen4ExpQSAQKKernel.isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            q0.ndim == 4, k0.ndim == 4, q1.ndim == 4, k1.ndim == 4,
            q0.dtype == .bfloat16 || q0.dtype == .float16,
            k0.dtype == q0.dtype, q1.dtype == q0.dtype, k1.dtype == q0.dtype
        else { return nil }
        let batch = q0.dim(0)
        let length = q0.dim(1)
        let queryHeads = q0.dim(2)
        let dimensions = q0.dim(3)
        let keyHeads = k0.dim(2)
        guard batch == 1, length == 4, [128, 256].contains(dimensions),
            k0.dim(0) == batch, k0.dim(1) == length, k0.dim(3) == dimensions,
            q1.shape == q0.shape, k1.shape == k0.shape,
            qWeight.ndim == 1, qWeight.dim(0) == dimensions,
            kWeight.ndim == 1, kWeight.dim(0) == dimensions,
            offsets.ndim == 1, offsets.dim(0) == 1,
            [.int32, .int64, .uint32].contains(offsets.dtype),
            rotaryDim % 2 == 0, rotaryDim >= 2, rotaryDim <= dimensions,
            (rotaryDim / 2) & (rotaryDim / 2 - 1) == 0,
            pairActive(
                batch: batch, length: length, queryHeads: queryHeads, keyHeads: keyHeads,
                rotaryDim: rotaryDim)
        else { return nil }
        let contract = Qwen4ExpQSAQKKernel.contractOverride ?? 2
        let epsArray = Qwen4ExpRMSNormKernel.cachedScalar(eps)
        let logBaseArray = Qwen4ExpRMSNormKernel.cachedScalar(log2(base))
        let outs = pairDispatch(
            q0: q0, k0: k0, q1: q1, k1: k1,
            qWeight: qWeight, kWeight: kWeight, eps: epsArray,
            offsets: offsets, logBase: logBaseArray,
            queryHeads: queryHeads, keyHeads: keyHeads, rotaryDim: rotaryDim, contract: contract)
        guard outs.count == 4 else { return nil }
        return ((outs[0], outs[1]), (outs[2], outs[3]))
    }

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
        if verified {
            preCheckShared(layer)
            preCheckPair(layer)
        }
    }

    /// Three probes per width against the lanes kernel, then an unpinned race.
    /// A miss leaves that width on the lanes launch. GPU-less returns above.
    private static func preCheckShared(_ layer: Qwen4ExpAttention) {
        guard sharedEnabled, active, layer.attentionHeads + layer.kvHeads <= 32 else { return }
        let heads = layer.attentionHeads
        let kvHeads = layer.kvHeads
        let dimensions = layer.headDim
        let rotary = layer.ropeDims
        guard [128, 256].contains(dimensions), rotary == 64 || rotary == 32,
            rotary % 2 == 0, rotary <= dimensions
        else { return }
        let contract = Qwen4ExpQSAQKKernel.contractOverride ?? 2
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(layer.qNorm.eps)
        let logBase = Qwen4ExpRMSNormKernel.cachedScalar(log2(layer.ropeBase))
        for (batch, length) in [(1, 1), (1, 2), (1, 4)] {
            let width = batch * length
            let won: Bool = (try? withError { fault -> Bool in
                var probes: [(q: MLXArray, k: MLXArray, offsets: MLXArray)] = []
                for trial in 0 ..< 3 {
                    let seed = UInt64(0x5153_5100 + width * 16 + trial)
                    let pair = (MLXRandom.normal(
                        [batch, length, heads, 2 * dimensions], key: MLXRandom.key(seed)) * 3)
                        .asType(layer.qNorm.weight.dtype)
                    let q = pair.split(parts: 2, axis: -1)[0]
                    let k = (MLXRandom.normal(
                        [batch, length, kvHeads, dimensions], key: MLXRandom.key(seed + 1)) * 3)
                        .asType(q.dtype)
                    let offsets = MLXRandom.randInt(
                        Int32(0) ..< 200_000, [batch], key: MLXRandom.key(seed + 2))
                    let stock = $override.withValue(true) {
                        Qwen4ExpQSAQKKernel.apply(
                            q: q, k: k, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                            eps: layer.qNorm.eps, offsets: offsets, rotaryDim: rotary,
                            base: layer.ropeBase)
                    }
                    guard let stock else { return false }
                    let shared = sharedDispatch(
                        q: q, k: k, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                        eps: eps, offsets: offsets, logBase: logBase,
                        queryHeads: heads, keyHeads: kvHeads, rotaryDim: rotary, contract: contract)
                    for (a, b) in [(stock.queries, shared.0), (stock.keys, shared.1)] {
                        guard a.shape == b.shape, a.dtype.size == 2 else { return false }
                        let same = all(a.view(dtype: .uint16) .== b.view(dtype: .uint16))
                        try fault.check()
                        try checkedEval(same)
                        guard same.item(Bool.self) else { return false }
                    }
                    probes.append((q, k, offsets))
                }
                guard probes.count == 3 else { return false }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "qsa qk shared weights rows=\(width)", outputs: 2
                ) { alt, i in
                    let p = probes[i]
                    if alt {
                        let shared = sharedDispatch(
                            q: p.q, k: p.k, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                            eps: eps, offsets: p.offsets, logBase: logBase,
                            queryHeads: heads, keyHeads: kvHeads, rotaryDim: rotary,
                            contract: contract)
                        return [shared.0, shared.1]
                    }
                    let stock = $override.withValue(true) {
                        Qwen4ExpQSAQKKernel.apply(
                            q: p.q, k: p.k, qWeight: layer.qNorm.weight,
                            kWeight: layer.kNorm.weight,
                            eps: layer.qNorm.eps, offsets: p.offsets, rotaryDim: rotary,
                            base: layer.ropeBase)
                    }
                    guard let stock else { return [] }
                    return [stock.queries, stock.keys]
                }
            }) ?? false
            if won {
                sharedLock.withLock {
                    sharedWon.insert(
                        sharedKey(
                            batch: batch, length: length, queryHeads: heads, keyHeads: kvHeads,
                            rotaryDim: rotary))
                }
            }
        }
    }

    private static func preCheckPair(_ layer: Qwen4ExpAttention) {
        guard pairEnabled, active, layer.attentionHeads + layer.kvHeads <= 32 else { return }
        let heads = layer.attentionHeads
        let kvHeads = layer.kvHeads
        let dimensions = layer.headDim
        let rotary = layer.ropeDims
        guard [128, 256].contains(dimensions), rotary == 64 || rotary == 32,
            rotary % 2 == 0, rotary <= dimensions
        else { return }
        let contract = Qwen4ExpQSAQKKernel.contractOverride ?? 2
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(layer.qNorm.eps)
        let logBase = Qwen4ExpRMSNormKernel.cachedScalar(log2(layer.ropeBase))
        let batch = 1
        let length = 4
        let width = batch * length
        let won: Bool = (try? withError { fault -> Bool in
            var probes: [(q0: MLXArray, k0: MLXArray, q1: MLXArray, k1: MLXArray, offsets: MLXArray)] = []
            for trial in 0 ..< 3 {
                let seed = UInt64(0x5153_7200 + trial * 8)
                func sampleQ(_ s: UInt64) -> MLXArray {
                    let pair = (MLXRandom.normal(
                        [batch, length, heads, 2 * dimensions], key: MLXRandom.key(s)) * 3)
                        .asType(layer.qNorm.weight.dtype)
                    return pair.split(parts: 2, axis: -1)[0]
                }
                func sampleK(_ s: UInt64) -> MLXArray {
                    (MLXRandom.normal(
                        [batch, length, kvHeads, dimensions], key: MLXRandom.key(s)) * 3)
                        .asType(layer.qNorm.weight.dtype)
                }
                let q0 = sampleQ(seed)
                let k0 = sampleK(seed + 1)
                let q1 = sampleQ(seed + 2)
                let k1 = sampleK(seed + 3)
                let offsets0 = MLXRandom.randInt(
                    Int32(0) ..< 200_000, [1], key: MLXRandom.key(seed + 4))
                let offsets1 = offsets0 + Int32(length)
                let stock0 = Qwen4ExpQSAQKKernel.apply(
                    q: q0, k: k0, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                    eps: layer.qNorm.eps, offsets: offsets0, rotaryDim: rotary,
                    base: layer.ropeBase)
                let stock1 = Qwen4ExpQSAQKKernel.apply(
                    q: q1, k: k1, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                    eps: layer.qNorm.eps, offsets: offsets1, rotaryDim: rotary,
                    base: layer.ropeBase)
                guard let stock0, let stock1 else { return false }
                let paired = pairDispatch(
                    q0: q0, k0: k0, q1: q1, k1: k1,
                    qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                    eps: eps, offsets: offsets0, logBase: logBase,
                    queryHeads: heads, keyHeads: kvHeads, rotaryDim: rotary, contract: contract)
                guard paired.count == 4 else { return false }
                for (a, b) in [
                    (stock0.queries, paired[0]), (stock0.keys, paired[1]),
                    (stock1.queries, paired[2]), (stock1.keys, paired[3]),
                ] {
                    guard a.shape == b.shape, a.dtype.size == 2 else { return false }
                    let same = all(a.view(dtype: .uint16) .== b.view(dtype: .uint16))
                    try fault.check()
                    try checkedEval(same)
                    guard same.item(Bool.self) else { return false }
                }
                probes.append((q0, k0, q1, k1, offsets0))
            }
            guard probes.count == 3 else { return false }
            return try Qwen4ExpKernelChoice.preferAlternative(
                "qsa qk norm rope pair rows=\(width)", outputs: 4
            ) { alt, i in
                let p = probes[i % probes.count]
                if alt {
                    return pairDispatch(
                        q0: p.q0, k0: p.k0, q1: p.q1, k1: p.k1,
                        qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                        eps: eps, offsets: p.offsets, logBase: logBase,
                        queryHeads: heads, keyHeads: kvHeads, rotaryDim: rotary,
                        contract: contract)
                }
                let s0 = Qwen4ExpQSAQKKernel.apply(
                    q: p.q0, k: p.k0, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                    eps: layer.qNorm.eps, offsets: p.offsets, rotaryDim: rotary,
                    base: layer.ropeBase)
                let s1 = Qwen4ExpQSAQKKernel.apply(
                    q: p.q1, k: p.k1, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                    eps: layer.qNorm.eps, offsets: p.offsets + Int32(length), rotaryDim: rotary,
                    base: layer.ropeBase)
                guard let s0, let s1 else { return [] }
                return [s0.queries, s0.keys, s1.queries, s1.keys]
            }
        }) ?? false
        if won {
            sharedLock.withLock {
                pairWon.insert(
                    sharedKey(
                        batch: batch, length: length, queryHeads: heads, keyHeads: kvHeads,
                        rotaryDim: rotary))
            }
        }
    }
}
