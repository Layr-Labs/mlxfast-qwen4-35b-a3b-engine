// Qwen4ExpWideHCFast.swift
// 0-ULP 8-token/SG wide HyperConnections down+inject projection (`hc_down_tpg8` & `hc_inject_tpg8`)
// for P2 (W=24+104) and P3 (W=128) across 80 HC mixers/pass (~5.0-6.5 ms/pass):
//  - Doubles token amortization on `down_w` (2.0 MiB/mixer x 80 = 160 MiB) from TPG=4 -> TPG=8:
//    -50% `down_w` reads & 8-bit byte unpacks (-2.56 GiB L2/DRAM reads per P3 pass).
//  - Hoists coalesced 64B `scales`/`biases` in 32-group macro-blocks (1 group/lane -> -87.5%
//    scale/bias load instructions on `down`, -93.75% on `inject`, 1 shuffle vs 2).
//  - Uses compact `uint4 xpk[8]` + aligned `uint2` weight loads (~90 GPRs zero-spill),
//    32/32 active lanes (`qwen4_lane_sum<32>`) on both `down` and `inject`, and a 128-byte
//    2-SG threadgroup exchange to compute `act_sums` in exact left-to-right 8-row FP32 order.
//  - Head-to-head 24-mixer (~96 MiB >> SLC) cold-bank race (< 0.985 cutoff) against the winning
//    `prepareWideHC` summed incumbent, with full 12-case 0-ULP uint16 parity verification.
// Kill switch: `DARKBLOOM_QWEN4_WIDE_HC_FAST=0`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideHCFast {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HC_FAST")

    private static let projHeader = qwen4HCActHeader + "\n" + Qwen4ExpLaneSums.header + """
        // 8 tokens x 4 rows per SIMD group (2 SGs/TG = 8 rows), 32-group coalesced scale/bias
        // macro-block hoist (-87.5% scale/bias loads), aligned uint2 weight loads, compact uint4
        // activations (~90 GPRs), and 128B TGP exchange for exact 8-row left-to-right act_sums.
        template <typename T>
        static __attribute__((always_inline)) inline void hc_down_tpg8(
            const device T* x, const device uint* w, const device T* scales, const device T* biases,
            device T* combined, device T* act,
            const device float* norm_sums, device float* act_sums,
            threadgroup float* tg_hi, uint rowBlock, uint t0, uint sg, uint lane) {
          const uint r0 = rowBlock * 8u + sg * 4u;
          const device ushort* s_u = (const device ushort*)scales;
          const device ushort* b_u = (const device ushort*)biases;
          float acc[32] = {};
          #pragma clang loop unroll(disable)
          for (uint kb = 0u; kb < 4u; ++kb) {
            uint sb_pk[4];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
              const uint idx = (r0 + r) * 128u + kb * 32u + lane;
              sb_pk[r] = uint(s_u[idx]) | (uint(b_u[idx]) << 16u);
            }
            #pragma clang loop unroll(disable)
            for (uint ki = 0u; ki < 8u; ++ki) {
              const uint col = kb * 2048u + ki * 256u + lane * 8u;
              const uint wi = col >> 2u;
              const ushort grp = ushort((ki << 2u) + (lane >> 3u));
              uint4 xpk[8];
              float sm[8];
              _Pragma("clang loop unroll(full)")
              for (uint t = 0u; t < 8u; ++t) {
                const uint tok = t0 + t;
                xpk[t] = *(const device uint4*)(x + tok * 8192u + col);
                sm[t] = norm_sums[tok * 1024u + (col >> 3u)];
              }
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 4u; ++r) {
                const uint2 pw = *(const device uint2*)(w + (r0 + r) * 2048u + wi);
                const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                const float4 lo(float(ev.x), float(od.x), float(ev.y), float(od.y));
                const float4 hi(float(ev.z), float(od.z), float(ev.w), float(od.w));
                const uint sb = simd_shuffle(sb_pk[r], grp);
                const ushort2 pr = as_type<ushort2>(sb);
                const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
                _Pragma("clang loop unroll(full)")
                for (uint t = 0u; t < 8u; ++t) {
                  const float4 a0 = float4(as_type<vec<T, 4>>(xpk[t].xy));
                  const float4 a1 = float4(as_type<vec<T, 4>>(xpk[t].zw));
                  float q = 0.0f;
                  _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) q += a0[i] * lo[i];
                  _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) q += a1[i] * hi[i];
                  acc[t * 4u + r] += sc * q + sm[t] * bi;
                }
              }
            }
          }
          const T v = T(qwen4_lane_sum<32>(acc, lane));
          const uint tok = t0 + (lane >> 2u), r_loc = lane & 3u;
          const uint row = r0 + r_loc;
          combined[tok * 260u + row] = v;
          const T value = hca_activate(v);
          act[tok * 256u + row] = value;
          const float fv = float(value);
          if (sg == 1u) { tg_hi[lane] = fv; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0u) {
            const uint base4 = lane & 28u;
            const float v0 = simd_shuffle(fv, ushort(base4 + 0u));
            const float v1 = simd_shuffle(fv, ushort(base4 + 1u));
            const float v2 = simd_shuffle(fv, ushort(base4 + 2u));
            const float v3 = simd_shuffle(fv, ushort(base4 + 3u));
            if (r_loc == 0u) {
              float part = 0.0f;
              part += v0; part += v1; part += v2; part += v3;
              part += tg_hi[base4 + 0u];
              part += tg_hi[base4 + 1u];
              part += tg_hi[base4 + 2u];
              part += tg_hi[base4 + 3u];
              act_sums[tok * 32u + rowBlock] = part;
            }
          }
        }

        // 8 tokens x 4 inject rows per SIMD group (32/32 active lanes, -50% inject_w reads,
        // 32-group coalesced scale/bias hoist = -93.75% scale/bias loads).
        template <typename T>
        static __attribute__((always_inline)) inline void hc_inject_tpg8(
            const device T* x, const device uint* w, const device T* scales, const device T* biases,
            device T* combined, uint t0, uint lane) {
          const device ushort* s_u = (const device ushort*)scales;
          const device ushort* b_u = (const device ushort*)biases;
          float acc[32] = {};
          #pragma clang loop unroll(disable)
          for (uint kb = 0u; kb < 4u; ++kb) {
            uint sb_pk[4];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
              const uint idx = r * 128u + kb * 32u + lane;
              sb_pk[r] = uint(s_u[idx]) | (uint(b_u[idx]) << 16u);
            }
            #pragma clang loop unroll(disable)
            for (uint ki = 0u; ki < 16u; ++ki) {
              const uint col = kb * 2048u + ki * 128u + lane * 4u;
              const uint wi = col >> 2u;
              const ushort grp = ushort((ki << 1u) + (lane >> 4u));
              uint2 xpk[8];
              float sm[8];
              _Pragma("clang loop unroll(full)")
              for (uint t = 0u; t < 8u; ++t) {
                const uint2 pk = *(const device uint2*)(x + (t0 + t) * 8192u + col);
                xpk[t] = pk;
                const float4 a0 = float4(as_type<vec<T, 4>>(pk));
                float s = 0.0f;
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) s += a0[i];
                sm[t] = s;
              }
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 4u; ++r) {
                const float4 c = float4(half4(as_type<uchar4>(w[r * 2048u + wi])));
                const uint sb = simd_shuffle(sb_pk[r], grp);
                const ushort2 pr = as_type<ushort2>(sb);
                const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
                _Pragma("clang loop unroll(full)")
                for (uint t = 0u; t < 8u; ++t) {
                  const float4 a0 = float4(as_type<vec<T, 4>>(xpk[t]));
                  float q = 0.0f;
                  _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) q += a0[i] * c[i];
                  acc[t * 4u + r] += sc * q + sm[t] * bi;
                }
              }
            }
          }
          const T v = T(qwen4_lane_sum<32>(acc, lane));
          const uint tok = t0 + (lane >> 2u), row = lane & 3u;
          combined[tok * 260u + 256u + row] = v;
        }

        """

    private static let projSource = """
        const uint tg = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup float tg_hi[32];
        constexpr uint OCT = uint(W) / 8u;
        if (tg < OCT) {
          if (sg == 0u) {
            hc_inject_tpg8<T>(x, inject_w, inject_s, inject_b, combined, tg * 8u, lane);
          }
        } else {
          const uint d = tg - OCT;
          const uint rowBlock = COLS != 0 ? (d / OCT) : (d % 32u);
          const uint tBlock = COLS != 0 ? (d % OCT) : (d / 32u);
          hc_down_tpg8<T>(
              x, down_w, down_s, down_b, combined, act, norm_sums, act_sums,
              tg_hi, rowBlock, tBlock * 8u, sg, lane);
        }
        """

    static func projLaunch(width w: Int, columns: Bool) -> Launch? {
        guard enabled, w >= 24, w <= 128, w % 8 == 0 else { return nil }
        let oct = w / 8
        let kernel = MLXFast.metalKernel(
            name: "qwen4_hc_wide_proj_tpg8_\(w)" + (columns ? "_col" : "_row"),
            inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b", "norm_sums"],
            outputNames: ["combined", "act", "act_sums"],
            source: projSource, header: projHeader, ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("W", w), ("COLS", columns ? 1 : 0)],
            grid: (32, 2 * 33 * oct, 1), threadGroup: (32, 2, 1),
            outputShapes: [[1, w, 260], [1, w, 256], [w, 32]],
            outputDTypes: [.bfloat16, .bfloat16, .float32])
    }
}
