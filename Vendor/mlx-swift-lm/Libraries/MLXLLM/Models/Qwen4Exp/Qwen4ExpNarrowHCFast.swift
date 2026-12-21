// Copyright © 2026 Eigen Labs / Darkbloom.
// Narrow-window (W=2..4) HC direct projection (0-TGP/0-barrier 1-SG & 1-barrier 2-SG)
// and reads-first hoisted upmix (W=2,3). 0-ULP bit-exact, >=84 MiB cold-bank raced.
// Kill: DARKBLOOM_QWEN4_NARROW_HC_FAST=0|force.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpNarrowHCFast {
    enum Mode: Sendable { case off, auto, force }

    static let mode: Mode = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_NARROW_HC_FAST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "off"].contains(r) { return .off }
        return r == "force" ? .force : .auto
    }()

    private static func coldRace(
        bankCount: Int, trials: Int = 16, cutoff: Double = 0.985,
        run: (Bool, Int) throws -> [MLXArray]?
    ) throws -> (won: Bool, ratio: Double) {
        func measure(_ alt: Bool) throws -> Double? {
            var outs = [MLXArray](); outs.reserveCapacity(bankCount * 2)
            for i in 0 ..< bankCount {
                guard let r = try run(alt, i), !r.isEmpty else { return nil }
                outs.append(contentsOf: r)
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            try checkedEval(outs)
            let dt = DispatchTime.now().uptimeNanoseconds - t0
            return dt == 0 ? nil : Double(dt)
        }
        guard bankCount > 0, try measure(false) != nil, try measure(true) != nil else { return (false, 1.0) }
        var rs = [Double](); rs.reserveCapacity(trials)
        for t in 0 ..< trials {
            let af = t % 2 == 1
            guard let f = try measure(af), let s = try measure(!af) else { return (false, 1.0) }
            rs.append(af ? f / s : s / f)
        }
        let m = rs.sorted()[trials / 2]
        return (m < cutoff, m)
    }

    private static func spread<T>(_ xs: [T], maxCount: Int) -> [T] {
        xs.count > maxCount && maxCount > 1 ? (0 ..< maxCount).map { xs[$0 * (xs.count - 1) / (maxCount - 1)] } : xs
    }

    private static func sameBits(_ a: [MLXArray], _ b: [MLXArray]) throws -> Bool {
        guard a.count == b.count else { return false }
        var chk = [MLXArray](); chk.reserveCapacity(a.count)
        for (x, y) in zip(a, b) {
            guard x.shape == y.shape, x.dtype == y.dtype, x.dtype.size == 2 else { return false }
            chk.append(all(x.view(dtype: .uint16) .== y.view(dtype: .uint16)))
        }
        try checkedEval(chk)
        return chk.allSatisfy { $0.item(Bool.self) }
    }

    private static let projHeader = qwen4HCActHeader + """

using namespace metal;
static_assert(alignof(packed_ushort4) == 2 && alignof(packed_uint2) == 4, "HC narrow align");

template <typename T>
__attribute__((always_inline)) inline float hc_n_inj_val(
    const device T* x, uint t, uint col, float4 qv, float sc, float bs) {
  const device packed_ushort4* a = (const device packed_ushort4*)(x + t * 8192u + col);
  const float4 xv = float4(as_type<vec<T, 4>>(ushort4(a[0])));
  float sum = 0.0f; for (int k = 0; k < 4; ++k) sum += xv[k];
  float dot = 0.0f; for (int k = 0; k < 4; ++k) dot += xv[k] * qv[k];
  return sc * dot + sum * bs;
}
template <typename T>
__attribute__((always_inline)) inline float hc_n_dn_val(
    const device T* x, uint t, uint col, float4 q0, float4 q1, float sc, float bs) {
  const device packed_ushort4* a = (const device packed_ushort4*)(x + t * 8192u + col);
  const float4 x0 = float4(as_type<vec<T, 4>>(ushort4(a[0])));
  const float4 x1 = float4(as_type<vec<T, 4>>(ushort4(a[1])));
  float sum = 0.0f;
  for (int k = 0; k < 4; ++k) sum += x0[k];
  for (int k = 0; k < 4; ++k) sum += x1[k];
  float dot = 0.0f;
  for (int k = 0; k < 4; ++k) dot += x0[k] * q0[k];
  for (int k = 0; k < 4; ++k) dot += x1[k] * q1[k];
  return sc * dot + sum * bs;
}
template <typename T, int W>
__attribute__((always_inline)) inline void hc_n_inj_acc(
    const device T* x, const device uint* w, const device T* scales,
    const device T* biases, uint row, uint st, uint lane, thread float (&acc)[W]) {
  const uint fac = as_type<uint>(ushort2(
      as_type<ushort>(scales[row * 128u + st * 32u + lane]),
      as_type<ushort>(biases[row * 128u + st * 32u + lane])));
  #pragma clang loop unroll(disable)
  for (uint sp = 0u; sp < 16u; sp += 2u) {
    const uint c0 = ((st * 16u + sp) * 32u + lane) * 4u;
    const uint pws[2] = {w[(row * 8192u + c0) >> 2u], w[(row * 8192u + c0 + 128u) >> 2u]};
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < 2u; ++u) {
      const ushort2 sb = as_type<ushort2>(simd_shuffle(fac, ushort((sp + u) * 2u + (lane >> 4u))));
      const float sc = float(as_type<T>(sb.x)), bs = float(as_type<T>(sb.y));
      const half2 ev = as_type<half2>((pws[u] & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      const half2 od = as_type<half2>(((pws[u] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      const float4 qv(float(ev.x), float(od.x), float(ev.y), float(od.y));
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < W; ++t) acc[t] += hc_n_inj_val(x, uint(t), c0 + u * 128u, qv, sc, bs);
    }
  }
}
template <typename T, int W>
__attribute__((always_inline)) inline void hc_n_inj_stg(
    const device T* x, const device uint* w, const device T* scales,
    const device T* biases, uint row, uint st, uint lane, threadgroup float* partial) {
  const uint fac = as_type<uint>(ushort2(
      as_type<ushort>(scales[row * 128u + st * 32u + lane]),
      as_type<ushort>(biases[row * 128u + st * 32u + lane])));
  #pragma clang loop unroll(disable)
  for (uint sp = 0u; sp < 16u; sp += 2u) {
    const uint c0 = ((st * 16u + sp) * 32u + lane) * 4u;
    const uint pws[2] = {w[(row * 8192u + c0) >> 2u], w[(row * 8192u + c0 + 128u) >> 2u]};
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < 2u; ++u) {
      const ushort2 sb = as_type<ushort2>(simd_shuffle(fac, ushort((sp + u) * 2u + (lane >> 4u))));
      const float sc = float(as_type<T>(sb.x)), bs = float(as_type<T>(sb.y));
      const half2 ev = as_type<half2>((pws[u] & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      const half2 od = as_type<half2>(((pws[u] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      const float4 qv(float(ev.x), float(od.x), float(ev.y), float(od.y));
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < W; ++t)
        partial[(uint(t) * 16u + sp + u) * 32u + lane] = hc_n_inj_val(x, uint(t), c0 + u * 128u, qv, sc, bs);
    }
  }
}
template <typename T, int W>
__attribute__((always_inline)) inline void hc_n_dn_acc(
    const device T* x, const device uint* w, const device T* scales,
    const device T* biases, uint row, uint st, uint lane, thread float (&acc)[W]) {
  const uint fac = as_type<uint>(ushort2(
      as_type<ushort>(scales[row * 128u + st * 32u + lane]),
      as_type<ushort>(biases[row * 128u + st * 32u + lane])));
  #pragma clang loop unroll(disable)
  for (uint sp = 0u; sp < 8u; sp += 2u) {
    const uint c0 = ((st * 8u + sp) * 32u + lane) * 8u;
    const uint2 pws[2] = {
        uint2(*(const device packed_uint2*)(w + ((row * 8192u + c0) >> 2u))),
        uint2(*(const device packed_uint2*)(w + ((row * 8192u + c0 + 256u) >> 2u)))};
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < 2u; ++u) {
      const ushort2 sb = as_type<ushort2>(simd_shuffle(fac, ushort((sp + u) * 4u + (lane >> 3u))));
      const float sc = float(as_type<T>(sb.x)), bs = float(as_type<T>(sb.y));
      const half4 ev = as_type<half4>((pws[u] & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pws[u] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const float4 q0(float(ev.x), float(od.x), float(ev.y), float(od.y));
      const float4 q1(float(ev.z), float(od.z), float(ev.w), float(od.w));
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < W; ++t) acc[t] += hc_n_dn_val(x, uint(t), c0 + u * 256u, q0, q1, sc, bs);
    }
  }
}
template <typename T, int W>
__attribute__((always_inline)) inline void hc_n_dn_stg(
    const device T* x, const device uint* w, const device T* scales,
    const device T* biases, uint row, uint st, uint lane, threadgroup float* partial, uint sbase) {
  const uint fac = as_type<uint>(ushort2(
      as_type<ushort>(scales[row * 128u + st * 32u + lane]),
      as_type<ushort>(biases[row * 128u + st * 32u + lane])));
  #pragma clang loop unroll(disable)
  for (uint sp = 0u; sp < 8u; sp += 2u) {
    const uint c0 = ((st * 8u + sp) * 32u + lane) * 8u;
    const uint2 pws[2] = {
        uint2(*(const device packed_uint2*)(w + ((row * 8192u + c0) >> 2u))),
        uint2(*(const device packed_uint2*)(w + ((row * 8192u + c0 + 256u) >> 2u)))};
    _Pragma("clang loop unroll(full)")
    for (uint u = 0u; u < 2u; ++u) {
      const ushort2 sb = as_type<ushort2>(simd_shuffle(fac, ushort((sp + u) * 4u + (lane >> 3u))));
      const float sc = float(as_type<T>(sb.x)), bs = float(as_type<T>(sb.y));
      const half4 ev = as_type<half4>((pws[u] & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pws[u] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const float4 q0(float(ev.x), float(od.x), float(ev.y), float(od.y));
      const float4 q1(float(ev.z), float(od.z), float(ev.w), float(od.w));
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < W; ++t)
        partial[(uint(t) * 16u + sbase + sp + u) * 32u + lane] = hc_n_dn_val(x, uint(t), c0 + u * 256u, q0, q1, sc, bs);
    }
  }
}
"""

    private static let proj1SGR1Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_narrow_proj_1sg_r1",
        inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        outputNames: ["combined", "act"],
        source: """
const uint tg = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
float acc[TOKENS] = {};
if (tg == 0u) {
  for (uint st = 0u; st < 4u; ++st) hc_n_inj_acc<T, TOKENS>(x, inject_w, inject_s, inject_b, sg, st, lane, acc);
  _Pragma("clang loop unroll(full)")
  for (int t = 0; t < TOKENS; ++t) { const float v = simd_sum(acc[t]); if (lane == 0u) combined[uint(t) * 260u + 256u + sg] = T(v); }
} else {
  const uint row = (tg - 1u) * 4u + sg;
  for (uint st = 0u; st < 4u; ++st) hc_n_dn_acc<T, TOKENS>(x, down_w, down_s, down_b, row, st, lane, acc);
  _Pragma("clang loop unroll(full)")
  for (int t = 0; t < TOKENS; ++t) {
    const float v = simd_sum(acc[t]);
    if (lane == 0u) { const T val = T(v); combined[uint(t) * 260u + row] = val; act[uint(t) * 256u + row] = hca_activate(val); }
  }
}
""",
        header: projHeader, ensureRowContiguous: true)

    private static let proj1SGR2Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_narrow_proj_1sg_r2",
        inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        outputNames: ["combined", "act"],
        source: """
const uint tg = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
if (tg == 0u) {
  float acc[TOKENS] = {};
  for (uint st = 0u; st < 4u; ++st) hc_n_inj_acc<T, TOKENS>(x, inject_w, inject_s, inject_b, sg, st, lane, acc);
  _Pragma("clang loop unroll(full)")
  for (int t = 0; t < TOKENS; ++t) { const float v = simd_sum(acc[t]); if (lane == 0u) combined[uint(t) * 260u + 256u + sg] = T(v); }
  return;
}
const uint row0 = ((tg - 1u) * 4u + sg) * 2u;
float acc[TOKENS][2] = {};
#pragma clang loop unroll(disable)
for (uint st = 0u; st < 4u; ++st) {
  uint fac[2];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < 2u; ++r) {
    const uint gi = (row0 + r) * 128u + st * 32u + lane;
    fac[r] = as_type<uint>(ushort2(as_type<ushort>(down_s[gi]), as_type<ushort>(down_b[gi])));
  }
  #pragma clang loop unroll(disable)
  for (uint sp = 0u; sp < 8u; ++sp) {
    const uint col = ((st * 8u + sp) * 32u + lane) * 8u;
    const ushort own = ushort(sp * 4u + (lane >> 3u));
    uint2 pw[2];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 2u; ++r) pw[r] = uint2(*(const device packed_uint2*)(down_w + (((row0 + r) * 8192u + col) >> 2u)));
    half4 qlo[2], qhi[2]; float sc[2], bs[2];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 2u; ++r) {
      const half4 ev = as_type<half4>((pw[r] & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pw[r] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      qlo[r] = half4(ev.x, od.x, ev.y, od.y); qhi[r] = half4(ev.z, od.z, ev.w, od.w);
      const ushort2 sb = as_type<ushort2>(simd_shuffle(fac[r], own));
      sc[r] = float(as_type<T>(sb.x)); bs[r] = float(as_type<T>(sb.y));
    }
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TOKENS; ++t) {
      const device packed_ushort4* a = (const device packed_ushort4*)(x + uint(t) * 8192u + col);
      const float4 x0 = float4(as_type<vec<T, 4>>(ushort4(a[0]))), x1 = float4(as_type<vec<T, 4>>(ushort4(a[1])));
      float sum = 0.0f; for (int k = 0; k < 4; ++k) sum += x0[k]; for (int k = 0; k < 4; ++k) sum += x1[k];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0u; r < 2u; ++r) {
        float dot = 0.0f;
        for (int k = 0; k < 4; ++k) dot += x0[k] * float(qlo[r][k]);
        for (int k = 0; k < 4; ++k) dot += x1[k] * float(qhi[r][k]);
        acc[t][r] += sc[r] * dot + sum * bs[r];
      }
    }
  }
}
_Pragma("clang loop unroll(full)")
for (int t = 0; t < TOKENS; ++t) {
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < 2u; ++r) {
    const float v = simd_sum(acc[t][r]);
    if (lane == 0u) { const T val = T(v); combined[uint(t) * 260u + row0 + r] = val; act[uint(t) * 256u + row0 + r] = hca_activate(val); }
  }
}
""",
        header: projHeader, ensureRowContiguous: true)

    private static let proj2SGR1Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_narrow_proj_2sg_r1",
        inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        outputNames: ["combined", "act"],
        source: """
const uint tg = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float partial[TOKENS * 16 * 32];
float acc[TOKENS] = {};
if (tg < 4u) {
  for (uint p = 0u; p < 2u; ++p) {
    if (sg == 0u) hc_n_inj_acc<T, TOKENS>(x, inject_w, inject_s, inject_b, tg, p * 2u, lane, acc);
    else hc_n_inj_stg<T, TOKENS>(x, inject_w, inject_s, inject_b, tg, p * 2u + 1u, lane, partial);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      _Pragma("clang loop unroll(full)")
      for (uint lb = 0u; lb < 16u; ++lb) _Pragma("clang loop unroll(full)") for (int t = 0; t < TOKENS; ++t)
        acc[t] += partial[(uint(t) * 16u + lb) * 32u + lane];
    }
    if (p == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u) {
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TOKENS; ++t) { const float v = simd_sum(acc[t]); if (lane == 0u) combined[uint(t) * 260u + 256u + tg] = T(v); }
  }
} else {
  const uint row = tg - 4u;
  if (sg == 0u) {
    hc_n_dn_acc<T, TOKENS>(x, down_w, down_s, down_b, row, 0u, lane, acc);
    hc_n_dn_acc<T, TOKENS>(x, down_w, down_s, down_b, row, 1u, lane, acc);
  } else {
    hc_n_dn_stg<T, TOKENS>(x, down_w, down_s, down_b, row, 2u, lane, partial, 0u);
    hc_n_dn_stg<T, TOKENS>(x, down_w, down_s, down_b, row, 3u, lane, partial, 8u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    _Pragma("clang loop unroll(full)")
    for (uint lb = 0u; lb < 16u; ++lb) _Pragma("clang loop unroll(full)") for (int t = 0; t < TOKENS; ++t)
      acc[t] += partial[(uint(t) * 16u + lb) * 32u + lane];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TOKENS; ++t) {
      const float v = simd_sum(acc[t]);
      if (lane == 0u) { const T val = T(v); combined[uint(t) * 260u + row] = val; act[uint(t) * 256u + row] = hca_activate(val); }
    }
  }
}
""",
        header: projHeader, ensureRowContiguous: true)

    private static let upmixFastKernel = MLXFast.metalKernel(
        name: "qwen4_hc_narrow_upmix_rf_hoist",
        inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
        outputNames: ["mixed", "injection"],
        source: """
const uint tg = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
if (tg == 512u) {
  if (sg == 0u && lane < uint(TOKENS) * 4u) {
    const T raw = combined[(lane / 4u) * 260u + 256u + lane % 4u];
    injection[lane] = T(2.0f) * hcu_sigmoid(raw / T(4.0f));
  }
  return;
}
const uint column = tg * 4u + sg, lt = (lane / 4u) % 4u, ls = lane % 4u;
uint fac = 0u;
if (lane < 16u) {
  const uint fgi = (column + (lane >> 2u) * 2048u) * 4u + (lane & 3u);
  fac = as_type<uint>(ushort2(as_type<ushort>(scales[fgi]), as_type<ushort>(biases[fgi])));
}
uint2 pw[4];
_Pragma("clang loop unroll(full)")
for (uint s = 0u; s < 4u; ++s) pw[s] = uint2(*(const device packed_uint2*)(w + (column + s * 2048u) * 64u + lane * 2u));
half4 lo[4], hi[4]; float sc[4], bs[4];
_Pragma("clang loop unroll(full)")
for (uint s = 0u; s < 4u; ++s) {
  const half4 ev = as_type<half4>((pw[s] & 0x00ff00ffu) | 0x64006400u) - half(1024);
  const half4 od = as_type<half4>(((pw[s] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
  lo[s] = half4(ev.x, od.x, ev.y, od.y); hi[s] = half4(ev.z, od.z, ev.w, od.w);
  const ushort2 sb = as_type<ushort2>(simd_shuffle(fac, ushort(s * 4u + (lane >> 3u))));
  sc[s] = float(as_type<T>(sb.x)); bs[s] = float(as_type<T>(sb.y));
}
T stream_v = T(0);
if (lt < uint(TOKENS)) stream_v = normed[lt * 8192u + column + ls * 2048u];
constexpr int NV = TOKENS <= 2 ? 8 : 16;
float v[NV] = {};
_Pragma("clang loop unroll(full)")
for (int t = 0; t < TOKENS; ++t) {
  const device packed_ushort4* a = (const device packed_ushort4*)(act + uint(t) * 256u + lane * 8u);
  const float4 a0 = float4(as_type<vec<T, 4>>(ushort4(a[0]))), a1 = float4(as_type<vec<T, 4>>(ushort4(a[1])));
  float sum = 0.0f; for (int i = 0; i < 4; ++i) sum += a0[i]; for (int i = 0; i < 4; ++i) sum += a1[i];
  _Pragma("clang loop unroll(full)")
  for (int s = 0; s < 4; ++s) {
    float accum = 0.0f;
    for (int i = 0; i < 4; ++i) accum += a0[i] * float(lo[s][i]);
    for (int i = 0; i < 4; ++i) accum += a1[i] * float(hi[s][i]);
    v[t * 4 + s] = sc[s] * accum + sum * bs[s];
  }
}
const T lifted = hcu_sigmoid(T(qwen4_lane_sum<NV>(v, lane))) * stream_v + T(0);
const float l1 = quad_broadcast(float(lifted), ushort(1));
const float l2 = quad_broadcast(float(lifted), ushort(2));
const float l3 = quad_broadcast(float(lifted), ushort(3));
if (ls == 0u && lane < uint(TOKENS) * 4u) {
  T total = lifted; total = T(l1) + total; total = T(l2) + total; total = T(l3) + total;
  mixed[lt * 2048u + column] = total * T(0.25f);
}
""",
        header: upmixHeader + "\n" + Qwen4ExpLaneSums.header, ensureRowContiguous: true)

    static func prepare(_ layers: [Qwen4ExpDecoderLayer], hcWindow: Qwen4ExpHCWindow) {
        guard mode != .off, Device.defaultDevice().deviceType == .gpu,
            !Qwen4ExpHCWindow.isOverridden, layers.count >= 3
        else { return }
        let coldMixers = spread(layers.flatMap { [$0.attnHyperConnection, $0.mlpHyperConnection] }, maxCount: 40)
        guard coldMixers.count >= 3 else { return }
        prepareProject(coldMixers, hcWindow: hcWindow)
        prepareUpmix(coldMixers)
    }

    private static func prepareProject(_ mixers: [Qwen4ExpGatedResidual], hcWindow: Qwen4ExpHCWindow) {
        for width in 2 ... 4 {
            guard Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SMALL_MIXER_\(width)"] == nil,
                let incWin = hcWindow.window(rows: width)
            else { continue }
            let shapes = [[1, width, 260], [1, width, 256]]
            let candidates: [(String, MLXFast.MLXFastKernel.Launch)] = [
                ("1sg_r1", proj1SGR1Kernel.prepare(template: [("T", DType.bfloat16), ("TOKENS", width)],
                    grid: (128, 65, 1), threadGroup: (128, 1, 1), outputShapes: shapes, outputDTypes: [.bfloat16, .bfloat16])),
                ("1sg_r2", proj1SGR2Kernel.prepare(template: [("T", DType.bfloat16), ("TOKENS", width)],
                    grid: (128, 33, 1), threadGroup: (128, 1, 1), outputShapes: shapes, outputDTypes: [.bfloat16, .bfloat16])),
                ("2sg_r1", proj2SGR1Kernel.prepare(template: [("T", DType.bfloat16), ("TOKENS", width)],
                    grid: (64, 260, 1), threadGroup: (64, 1, 1), outputShapes: shapes, outputDTypes: [.bfloat16, .bfloat16])),
            ]
            var banks = [(norm: Qwen4ExpRMSNorm, dw: MLXArray, ds: MLXArray, db: MLXArray,
                          iw: MLXArray, isc: MLXArray, ib: MLXArray)]()
            for m in mixers {
                guard m.hcNorm.weight.dtype == incWin.weightType, let inj = m.blockInjectWeight,
                    let b = Qwen4ExpHCHybrid.compatible(down: m.inputMixWeightDown, injection: inj),
                    b.down.bits == 8, b.injection.bits == 8, b.rows == 256, b.width == 8192,
                    let db = b.down.biases, let ib = b.injection.biases
                else { continue }
                banks.append((m.hcNorm, b.down.weight, b.down.scales, db, b.injection.weight, b.injection.scales, ib))
            }
            guard banks.count >= 3 else { continue }
            let checkIdx = [0, banks.count / 2, banks.count - 1]
            let scales: [Float] = [0.03, 1.0, 2.5]
            let inv = MLXArray([Float(1.0 / 2048.0)]), eps = MLXArray([banks[0].norm.eps])
            var bestName = "incumbent", bestLaunch = incWin.project, wonAny = false, logParts = [String]()
            for (name, cand) in candidates {
                let res: (exact: Bool, won: Bool, ratio: Double) = (try? withError { err in
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    for ci in checkIdx {
                        let bk = banks[ci]
                        for (si, sc) in scales.enumerated() {
                            let x = (MLXRandom.normal([1, width, 8192], key: MLXRandom.key(UInt64(0x6E48_0000 + width * 256 + ci * 8 + si * 2))) * sc).asType(.bfloat16)
                            let ins = [x, bk.dw, bk.ds, bk.db, bk.iw, bk.isc, bk.ib]
                            let ref = incWin.project(ins), got = cand(ins)
                            try err.check()
                            guard ref.count == 2, got.count == 2, try sameBits(ref, got) else { return (false, false, 1.0) }
                        }
                    }
                    if mode == .force { return (true, true, 0.0) }
                    let hyper = (MLXRandom.normal([1, width, 8192], key: MLXRandom.key(UInt64(0x6E48_4000 + width))) * 0.5).asType(.bfloat16)
                    let branch = (MLXRandom.normal([1, width, 2048], key: MLXRandom.key(UInt64(0x6E48_4100 + width))) * 0.5).asType(.bfloat16)
                    let inj = (sigmoid(MLXRandom.normal([1, width, 4], key: MLXRandom.key(UInt64(0x6E48_4200 + width)))) * 2.0).asType(.bfloat16)
                    try checkedEval([hyper, branch, inj, inv, eps]); try err.check()
                    let curBest = bestLaunch
                    let (won, ratio) = try coldRace(bankCount: banks.count, trials: 16, cutoff: 0.985) { alt, i in
                        let bk = banks[i]
                        let nOut = incWin.norm([hyper, branch, inj, bk.norm.weight, eps, inv])
                        guard nOut.count == 2 else { return nil }
                        let pOut = (alt ? cand : curBest)([nOut[1], bk.dw, bk.ds, bk.db, bk.iw, bk.isc, bk.ib])
                        try err.check()
                        return pOut.count == 2 ? pOut : nil
                    }
                    try err.check()
                    return (true, won, ratio)
                }) ?? (false, false, 1.0)
                if res.exact {
                    logParts.append("\(name)=\(String(format: "%.4f", res.ratio))\(res.won ? "*" : "")")
                    if res.won { bestName = name; bestLaunch = cand; wonAny = true; if mode == .force { break } }
                } else { logParts.append("\(name)=MISMATCH") }
            }
            if wonAny { hcWindow.replaceProject(rows: width, weightType: incWin.weightType, with: bestLaunch) }
            FileHandle.standardError.write(Data("[qwen4-narrow-hc-proj] rows=\(width) banks=\(banks.count) \(logParts.joined(separator: " ")) -> \(bestName)\n".utf8))
        }
    }

    private static func prepareUpmix(_ mixers: [Qwen4ExpGatedResidual]) {
        guard Qwen4ExpHCFused.quadUpmixEnabled, Qwen4ExpHyperConnectionCompile.isEnabled(),
            Qwen4ExpHCFused.isEnabled(), Qwen4ExpHCFused.twoLaunch,
            Qwen4ExpHCHybrid.isEnabled(), Qwen4ExpHCHybrid.tokenGrouped
        else { return }
        for width in 2 ... 3 {
            guard let inc = Qwen4ExpHCFused.activeNarrowUpmixLaunch(tokens: width) else { continue }
            var banks = [(w: MLXArray, s: MLXArray, b: MLXArray)]()
            for m in mixers {
                guard let up = m.inputMixWeightUp as? QuantizedLinear,
                    ObjectIdentifier(type(of: up)) == ObjectIdentifier(QuantizedLinear.self),
                    up.bias == nil, up.mode == .affine, up.bits == 8, up.groupSize == 64,
                    let ub = up.biases, up.weight.shape == [8192, 64],
                    up.scales.shape == [8192, 4], ub.shape == [8192, 4],
                    up.scales.dtype == .bfloat16, ub.dtype == .bfloat16
                else { continue }
                banks.append((up.weight, up.scales, ub))
            }
            guard banks.count >= 3 else { continue }
            let checkIdx = [0, banks.count / 2, banks.count - 1], scales: [Float] = [0.03, 1.0, 2.5]
            let res: (exact: Bool, won: Bool, ratio: Double, launch: MLXFast.MLXFastKernel.Launch?) =
                (try? withError { err in
                    let cand = upmixFastKernel.prepare(template: [("T", DType.bfloat16), ("TOKENS", width)],
                        grid: (32, 4 * 513, 1), threadGroup: (32, 4, 1),
                        outputShapes: [[1, width, 2048], [1, width, 4]], outputDTypes: [.bfloat16, .bfloat16])
                    try err.check()
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    for ci in checkIdx {
                        let bk = banks[ci]
                        for (si, sc) in scales.enumerated() {
                            let seed = UInt64(0x6E55_0000 + width * 256 + ci * 8 + si * 3)
                            let comb = (MLXRandom.normal([1, width, 260], key: MLXRandom.key(seed)) * sc).asType(.bfloat16)
                            let normed = (MLXRandom.normal([1, width, 8192], key: MLXRandom.key(seed + 1)) * sc).asType(.bfloat16)
                            let act = (MLXRandom.normal([1, width, 256], key: MLXRandom.key(seed + 2)) * sc).asType(.bfloat16)
                            let ins = [comb, bk.w, bk.s, bk.b, normed, act]
                            let ref = inc(ins), got = cand(ins)
                            try err.check()
                            guard ref.count == 2, got.count == 2, try sameBits(ref, got) else { return (false, false, 1.0, nil) }
                        }
                    }
                    if mode == .force { return (true, true, 0.0, cand) }
                    let comb = (MLXRandom.normal([1, width, 260], key: MLXRandom.key(UInt64(0x6E55_4000 + width))) * 0.5).asType(.bfloat16)
                    let normed = (MLXRandom.normal([1, width, 8192], key: MLXRandom.key(UInt64(0x6E55_4100 + width))) * 0.5).asType(.bfloat16)
                    let act = (MLXRandom.normal([1, width, 256], key: MLXRandom.key(UInt64(0x6E55_4200 + width))) * 0.5).asType(.bfloat16)
                    try checkedEval([comb, normed, act]); try err.check()
                    let (won, ratio) = try coldRace(bankCount: banks.count, trials: 16, cutoff: 0.985) { alt, i in
                        let bk = banks[i]
                        let out = (alt ? cand : inc)([comb, bk.w, bk.s, bk.b, normed, act])
                        try err.check()
                        return out.count == 2 ? out : nil
                    }
                    try err.check()
                    return (true, won, ratio, won ? cand : nil)
                }) ?? (false, false, 1.0, nil)
            if let launch = res.launch { Qwen4ExpHCFused.setNarrowUpmixLaunch(tokens: width, launch) }
            let st = res.exact ? "ratio=\(String(format: "%.4f", res.ratio)) -> \(res.won ? "selected" : "kept")" : "MISMATCH"
            FileHandle.standardError.write(Data("[qwen4-narrow-hc-upmix] rows=\(width) banks=\(banks.count) \(st)\n".utf8))
        }
    }
}
