// Qwen4ExpWideWindow.swift
// Wide copied verify windows (W=32): scope, 1x-read Q8 dense, cold race.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideWindow {
    @TaskLocal static var rows = 0
    @TaskLocal static var hc4: Qwen4ExpHCWindow.Window?
    @TaskLocal static var tile4: Qwen4ExpVerifyTile8.Window?

    static let hcChunks = flagOn("DARKBLOOM_QWEN4_WIDE_HC_CHUNKS")
    static let layerAsync = flagOn("DARKBLOOM_QWEN4_WIDE_LAYER_ASYNC")
    static let raceCutoff: Double = 0.85
    static let raceMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_RACE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return (r == "force" || r == "off") ? r! : "race"
    }()
    static let denseChunkOverride: Int? = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_DENSE_CHUNK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let r, let v = Int(r), [0, 4, 8, 16].contains(v) else { return nil }
        return v
    }()
    static let wideQ8Mode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_FUSE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false"].contains(r ?? "") ? "off" : "race")
    }()
    /// Paired byte unpack candidates (4 and 8 outputs). `DARKBLOOM_QWEN4_WIDE_Q8_PAIR`:
    /// unset races them; `force` takes them after the bit checks; `0` keeps the stock choice.
    static let wideQ8PairMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_PAIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false", "no"].contains(r ?? "") ? "off" : "race")
    }()
    static let wideQ8GDNSumsMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_GDN_SUMS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false", "no"].contains(r ?? "") ? "off" : "race")
    }()

    private static let stateLock = NSLock()
    nonisolated(unsafe) private static var multiTokenShapes = Set<[Int]>()
    nonisolated(unsafe) private static var racedOK = Set<Int>()
    nonisolated(unsafe) private static var wideQ8Sets = [Int: MLXFast.MLXFastKernel.Launch]()
    nonisolated(unsafe) private static var wideQ8Sums = [Int: (prepass: MLXFast.MLXFastKernel.Launch, main: MLXFast.MLXFastKernel.Launch)]()
    nonisolated(unsafe) private static var wideQ8ExtSums = [Int: MLXFast.MLXFastKernel.Launch]()
    struct BoundSums: @unchecked Sendable { let input: MLXArray; let sums: MLXArray }
    @TaskLocal static var boundSums: BoundSums? = nil
    nonisolated(unsafe) private static var loggedWidths = Set<Int>()
    static let multiTokenCandidates = [[2048, 8192]]
    static let logServed = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LOG"] == "1"

    private static func flagOn(_ k: String) -> Bool {
        let r = Qwen4ExpEnvironment.snapshot[k]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(r ?? "")
    }
    private static func q8Key(_ w: Int, _ k: Int, _ n: Int) -> Int { (w << 32) | (k << 16) | n }
    private static func asQ8(_ l: Linear?) -> (QuantizedLinear, MLXArray, Int, Int)? {
        guard let q = l as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bits == 8, q.groupSize == 64, q.bias == nil, let b = q.biases, q.scales.dtype == .bfloat16
        else { return nil }
        return (q, b, q.scales.dim(-1) * 64, q.shape.0)
    }

    static func denseChunk(_ linear: Linear, rows: Int, plain: Bool) -> Int? {
        guard rows >= 16 else { return nil }
        guard rows % 4 == 0 else { return rows > 16 ? 16 : nil }
        let wider: Int? = rows > 16 ? 16 : nil
        guard plain, let (q, _, k, n) = asQ8(linear) else { return wider }
        if let f = denseChunkOverride { return f == 0 ? wider : (f < rows ? f : nil) }
        let c: Int = (k == 2048 && n == 12_352) || (k == 4096 && n == 2048) ? 8
            : (k == 2048 && n == 8192 ? (multiTokenChecked(q) ? 8 : 16) : 16)
        return c < rows ? c : nil
    }

    static func multiTokenChecked(_ linear: Linear) -> Bool {
        guard let (_, _, k, n) = asQ8(linear) else { return false }
        return stateLock.withLock { multiTokenShapes.contains([k, n]) }
    }

    static func prepareDense() {
        var checked = Set<[Int]>()
        defer { stateLock.withLock { multiTokenShapes = checked } }
        guard !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMV.isEnabled() else { return }
        var report = [String]()
        for s in multiTokenCandidates {
            let (k, n) = (s[0], s[1])
            let w = (MLXRandom.normal([n, k], key: MLXRandom.key(UInt64(0x5744_454E + k + n))) * 0.02).asType(.bfloat16)
            let (qw, qs, qb) = MLX.quantized(w, groupSize: 64, bits: 8)
            guard let qb else { continue }
            let lin = QuantizedLinear(weight: qw, bias: nil, scales: qs, biases: qb, groupSize: 64, bits: 8)
            var ok = true
            for (p, sc) in [(1, Float(0.5)), (2, Float(4)), (3, Float(0.01))] where ok {
                let x = (MLXRandom.normal([1, 16, k], key: MLXRandom.key(UInt64(0x5744_0000 + 16 * p + k))) * sc).asType(.bfloat16)
                let want = concatenated((0 ..< 16).map { Qwen4ExpAffineQMM.apply(lin, x[0..., $0 ..< ($0 + 1), 0...]) }, axis: 1)
                let got = chunked(x, rows: 8) { Qwen4ExpAffineQMM.apply(lin, $0, multiToken: true) }
                let d = (got.view(dtype: .uint16) .!= want.view(dtype: .uint16)).sum()
                CBv2DeferredHostFill.resolveBeforeEvaluation(); eval(d)
                ok = got.shape == want.shape && d.item(Int.self) == 0
            }
            if ok { checked.insert(s) }
            report.append("\(k)x\(n) \(ok ? "mt" : "16")")
        }
        FileHandle.standardError.write(Data("[qwen4-wide-dense] \(report.joined(separator: ", "))\n".utf8))
    }

    static func chunked(_ x: MLXArray, rows chunk: Int, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        let n = x.dim(1), tile = chunk <= 4 ? tile4 : nil
        return concatenated(stride(from: 0, to: n, by: chunk).map { s in
            $rows.withValue(0) { Qwen4ExpVerifyTile8.$window.withValue(tile) { body(x[0..., s ..< min(s + chunk, n), 0...]) } }
        }, axis: 1)
    }

    // MARK: Wide Q8 dense (W=32: 1x weight read, 76/77 GPR, 0B spill, 0B TGP)
    private static let wideQ8Kernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: """
static_assert(W==32&&K%256==0&&N%4==0&&alignof(packed_uint2)==4,"s");
constexpr int TPG=W/8;
uint r0=threadgroup_position_in_grid.y*4u,t0=simdgroup_index_in_threadgroup*uint(TPG),lane=thread_index_in_simdgroup,WS=uint(K)/4u,GS=uint(K)/64u;
float acc[TPG][4]={};
#pragma clang loop unroll(disable)
for(uint k=0u;k<uint(K);k+=256u){
 uint col=k+lane*8u,grp=col>>6,wi=col>>2;vec<T,4> u[TPG],v[TPG];float sm[TPG];
 _Pragma("clang loop unroll(full)") for(int t=0;t<TPG;++t){
  uint4 pk=*(const device uint4*)(x+size_t(t0+uint(t))*uint(K)+col);
  u[t]=as_type<vec<T,4>>(pk.xy);v[t]=as_type<vec<T,4>>(pk.zw);float s=0.0f;
  for(int j=0;j<4;++j)s+=float(u[t][j]);for(int j=0;j<4;++j)s+=float(v[t][j]);sm[t]=s;
 }
 _Pragma("clang loop unroll(full)") for(int r=0;r<4;++r){
  uint rr=r0+uint(r),gg=rr*GS+grp;uint2 pw=uint2(*(const device packed_uint2*)(w+rr*WS+wi));
  uchar4 lo=as_type<uchar4>(pw.x),hi=as_type<uchar4>(pw.y);float sc=float(scales[gg]),bi=float(biases[gg]);
  _Pragma("clang loop unroll(full)") for(int t=0;t<TPG;++t){
   float q=0.0f;for(int j=0;j<4;++j)q+=float(u[t][j])*float(lo[j]);for(int j=0;j<4;++j)q+=float(v[t][j])*float(hi[j]);
   acc[t][r]+=sc*q+sm[t]*bi;
  }
 }
}
_Pragma("clang loop unroll(full)") for(int t=0;t<TPG;++t)_Pragma("clang loop unroll(full)") for(int r=0;r<4;++r){
 float val=simd_sum(acc[t][r]);if(lane==0u)y[size_t(t0+uint(t))*uint(N)+r0+uint(r)]=T(val);
}
""", header: "", ensureRowContiguous: true)

    // Same per-output FP32 graph as `qwen4_wide_q8`: 0x64006400u paired half4 byte unpack,
    // WQ8LaneHalve<8/16/32> closing butterfly (4-5 shuffles vs 80-160), optional st+=2048
    // hoisted scales/biases via simd_shuffle, and pre-converted float4 activations (0 allocas).
    private static let wideQ8PairHeader = """
using namespace metal;
template <int M, int STRIDE>
struct WQ8LaneHalve {
  static __attribute__((always_inline)) inline float run(const thread float* v, uint lane) {
    const bool upper = (lane & uint(STRIDE)) != 0u;
    float next[M / 2];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < M / 2; ++i) {
      const float va = v[2 * i], vb = v[2 * i + 1];
      next[i] = select(va, vb, upper) + simd_shuffle_xor(select(vb, va, upper), ushort(STRIDE));
    }
    return WQ8LaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
  }
};
template <int STRIDE>
struct WQ8LaneHalve<1, STRIDE> {
  static __attribute__((always_inline)) inline float run(const thread float* v, uint) {
    float x = v[0];
    _Pragma("clang loop unroll(full)")
    for (int s = STRIDE; s < 32; s *= 2) x = x + simd_shuffle_xor(x, ushort(s));
    return x;
  }
};
template <typename T, int K, int N, int R, int TPG, int HOIST, int F32X, int EXT_SUMS>
static __attribute__((always_inline)) inline void wq8_pair_run(
    const device T* x, const device uint* w, const device T* scales, const device T* biases,
    device T* y, const device float* ext_sums, uint tg_y, uint sg, uint lane) {
  static_assert(K % 256 == 0 && (HOIST == 0 || K % 2048 == 0) && (R == 4 || R == 8) && N % R == 0 && alignof(packed_uint2) == 4, "s");
  constexpr int FLAT = TPG * R;
  constexpr uint RSHIFT = (R == 4) ? 2u : 3u;
  constexpr uint RMASK = uint(R - 1);
  const uint r0 = tg_y * uint(R), t0 = sg * uint(TPG), WS = uint(K) / 4u, GS = uint(K) / 64u;
  float acc[TPG][R] = {};
  if (HOIST != 0) {
    #pragma clang loop unroll(disable)
    for (uint st = 0u; st < uint(K); st += 2048u) {
      uint fac[R];
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < R; ++r) {
        const uint gi = (r0 + uint(r)) * GS + (st >> 6u) + lane;
        fac[r] = as_type<uint>(ushort2(as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
      }
      #pragma clang loop unroll(disable)
      for (uint sp = 0u; sp < 8u; ++sp) {
        const uint col = st + sp * 256u + lane * 8u, wi = col >> 2u;
        const ushort own = ushort(sp * 4u + (lane >> 3u));
        float4 uf[F32X ? TPG : 1], vf[F32X ? TPG : 1];
        vec<T, 4> ub[F32X ? 1 : TPG], vb[F32X ? 1 : TPG];
        float sm[TPG];
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
          const uint4 pk = *(const device uint4*)(x + size_t(t0 + uint(t)) * uint(K) + col);
          const vec<T, 4> u0 = as_type<vec<T, 4>>(pk.xy), v0 = as_type<vec<T, 4>>(pk.zw);
          float s = 0.0f;
          if (F32X != 0) {
            uf[t] = float4(u0); vf[t] = float4(v0);
            if (EXT_SUMS == 0) { for (int j = 0; j < 4; ++j) s += uf[t][j]; for (int j = 0; j < 4; ++j) s += vf[t][j]; }
          } else {
            ub[t] = u0; vb[t] = v0;
            if (EXT_SUMS == 0) { for (int j = 0; j < 4; ++j) s += float(u0[j]); for (int j = 0; j < 4; ++j) s += float(v0[j]); }
          }
          sm[t] = EXT_SUMS ? ext_sums[size_t(t0 + uint(t)) * (uint(K) / 8u) + (col >> 3u)] : s;
        }
        _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
          const uint rr = r0 + uint(r);
          const uint2 pw = uint2(*(const device packed_uint2*)(w + rr * WS + wi));
          const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
          const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
          const half4 lo = half4(ev.x, od.x, ev.y, od.y), hi = half4(ev.z, od.z, ev.w, od.w);
          const ushort2 sb = as_type<ushort2>(simd_shuffle(fac[r], own));
          const float sc = float(as_type<T>(sb.x)), bi = float(as_type<T>(sb.y));
          _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
            float q = 0.0f;
            if (F32X != 0) {
              for (int j = 0; j < 4; ++j) q += uf[t][j] * float(lo[j]);
              for (int j = 0; j < 4; ++j) q += vf[t][j] * float(hi[j]);
            } else {
              for (int j = 0; j < 4; ++j) q += float(ub[t][j]) * float(lo[j]);
              for (int j = 0; j < 4; ++j) q += float(vb[t][j]) * float(hi[j]);
            }
            acc[t][r] += sc * q + sm[t] * bi;
          }
        }
      }
    }
  } else {
    #pragma clang loop unroll(disable)
    for (uint k = 0u; k < uint(K); k += 256u) {
      const uint col = k + lane * 8u, grp = col >> 6u, wi = col >> 2u;
      float4 uf[F32X ? TPG : 1], vf[F32X ? TPG : 1];
      vec<T, 4> ub[F32X ? 1 : TPG], vb[F32X ? 1 : TPG];
      float sm[TPG];
      _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
        const uint4 pk = *(const device uint4*)(x + size_t(t0 + uint(t)) * uint(K) + col);
        const vec<T, 4> u0 = as_type<vec<T, 4>>(pk.xy), v0 = as_type<vec<T, 4>>(pk.zw);
        float s = 0.0f;
        if (F32X != 0) {
          uf[t] = float4(u0); vf[t] = float4(v0);
          if (EXT_SUMS == 0) { for (int j = 0; j < 4; ++j) s += uf[t][j]; for (int j = 0; j < 4; ++j) s += vf[t][j]; }
        } else {
          ub[t] = u0; vb[t] = v0;
          if (EXT_SUMS == 0) { for (int j = 0; j < 4; ++j) s += float(u0[j]); for (int j = 0; j < 4; ++j) s += float(v0[j]); }
        }
        sm[t] = EXT_SUMS ? ext_sums[size_t(t0 + uint(t)) * (uint(K) / 8u) + (col >> 3u)] : s;
      }
      _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
        const uint rr = r0 + uint(r), gg = rr * GS + grp;
        const uint2 pw = uint2(*(const device packed_uint2*)(w + rr * WS + wi));
        const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 lo = half4(ev.x, od.x, ev.y, od.y), hi = half4(ev.z, od.z, ev.w, od.w);
        const float sc = float(scales[gg]), bi = float(biases[gg]);
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
          float q = 0.0f;
          if (F32X != 0) {
            for (int j = 0; j < 4; ++j) q += uf[t][j] * float(lo[j]);
            for (int j = 0; j < 4; ++j) q += vf[t][j] * float(hi[j]);
          } else {
            for (int j = 0; j < 4; ++j) q += float(ub[t][j]) * float(lo[j]);
            for (int j = 0; j < 4; ++j) q += float(vb[t][j]) * float(hi[j]);
          }
          acc[t][r] += sc * q + sm[t] * bi;
        }
      }
    }
  }
  float flat[FLAT];
  _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t)
    _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) flat[t * R + r] = acc[t][r];
  const float val = WQ8LaneHalve<FLAT, 1>::run(flat, lane);
  if (FLAT == 32 || lane < uint(FLAT))
    y[size_t(t0 + (lane >> RSHIFT)) * uint(N) + r0 + (lane & RMASK)] = T(val);
}
"""
    private static let wideQ8PairKernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8_pair_v2", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: """
static_assert(W == 32, "w");
wq8_pair_run<T, K, N, R, TPG, HOIST, F32X, 0>(x, w, scales, biases, y, (const device float*)nullptr, threadgroup_position_in_grid.y, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""", header: wideQ8PairHeader, ensureRowContiguous: true)
    private static let wideQ8PairExtSumsKernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8_pair_ext_sums", inputNames: ["x", "w", "scales", "biases", "sums"], outputNames: ["y"],
        source: """
static_assert(W == 32, "w");
wq8_pair_run<T, K, N, R, TPG, HOIST, F32X, 1>(x, w, scales, biases, y, sums, threadgroup_position_in_grid.y, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""", header: wideQ8PairHeader, ensureRowContiguous: true)

    static let wideQ8MultiMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_MULTI"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false", "no"].contains(r ?? "") ? "off" : "race")
    }()
    private static let wideQ8MultiHeader = wideQ8PairHeader + """
template <typename T, int K, int N, int WS, int R, int TPG, int F32X, int EXT_SUMS>
static __attribute__((always_inline)) inline void wq8_multi_run(
    const device T* x, const device uint* w, const device T* scales, const device T* biases,
    device T* y, const device float* ext_sums, uint tg_y, uint sg, uint lane) {
  static_assert(K % 256 == 0 && (WS == 2 || WS == 3) && (R == 2 || R == 4) && N % R == 0 && alignof(packed_uint2) == 4, "s");
  constexpr int FLAT = TPG * R;
  constexpr uint RSHIFT = (R == 2) ? 1u : 2u;
  constexpr uint RMASK = uint(R - 1);
  const uint r0 = tg_y * uint(R), t0 = sg * uint(TPG), WST = uint(K) / 4u, GS = uint(K) / 64u;
  float acc[WS][TPG][R] = {};
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < uint(K); k += 256u) {
    const uint col = k + lane * 8u, grp = col >> 6u, wi = col >> 2u;
    uint2 pw_r[R];
    float sc_r[R], bi_r[R];
    _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
      const uint rr = r0 + uint(r), gg = rr * GS + grp;
      pw_r[r] = uint2(*(const device packed_uint2*)(w + rr * WST + wi));
      sc_r[r] = float(scales[gg]);
      bi_r[r] = float(biases[gg]);
    }
    _Pragma("clang loop unroll(full)") for (int s = 0; s < WS; ++s) {
      float4 uf[F32X ? TPG : 1], vf[F32X ? TPG : 1];
      vec<T, 4> ub[F32X ? 1 : TPG], vb[F32X ? 1 : TPG];
      float sm[TPG];
      _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
        const uint row = uint(s * 32) + t0 + uint(t);
        const uint4 pk = *(const device uint4*)(x + size_t(row) * uint(K) + col);
        const vec<T, 4> u0 = as_type<vec<T, 4>>(pk.xy), v0 = as_type<vec<T, 4>>(pk.zw);
        float sv = 0.0f;
        if (F32X != 0) {
          uf[t] = float4(u0); vf[t] = float4(v0);
          if (EXT_SUMS == 0) { for (int j = 0; j < 4; ++j) sv += uf[t][j]; for (int j = 0; j < 4; ++j) sv += vf[t][j]; }
        } else {
          ub[t] = u0; vb[t] = v0;
          if (EXT_SUMS == 0) { for (int j = 0; j < 4; ++j) sv += float(u0[j]); for (int j = 0; j < 4; ++j) sv += float(v0[j]); }
        }
        sm[t] = EXT_SUMS ? ext_sums[size_t(row) * (uint(K) / 8u) + (col >> 3u)] : sv;
      }
      _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
        const uint2 pw = pw_r[r];
        const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 lo = half4(ev.x, od.x, ev.y, od.y), hi = half4(ev.z, od.z, ev.w, od.w);
        const float sc = sc_r[r], bi = bi_r[r];
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
          float q = 0.0f;
          if (F32X != 0) {
            for (int j = 0; j < 4; ++j) q += uf[t][j] * float(lo[j]);
            for (int j = 0; j < 4; ++j) q += vf[t][j] * float(hi[j]);
          } else {
            for (int j = 0; j < 4; ++j) q += float(ub[t][j]) * float(lo[j]);
            for (int j = 0; j < 4; ++j) q += float(vb[t][j]) * float(hi[j]);
          }
          acc[s][t][r] += sc * q + sm[t] * bi;
        }
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (int s = 0; s < WS; ++s) {
    float flat[FLAT];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t)
      _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) flat[t * R + r] = acc[s][t][r];
    const float val = WQ8LaneHalve<FLAT, 1>::run(flat, lane);
    if (FLAT == 32 || lane < uint(FLAT))
      y[size_t(uint(s * 32) + t0 + (lane >> RSHIFT)) * uint(N) + r0 + (lane & RMASK)] = T(val);
  }
}
"""
    private static let wideQ8MultiKernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8_multi", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: """
wq8_multi_run<T, K, N, WS, R, TPG, F32X, 0>(x, w, scales, biases, y, (const device float*)nullptr, threadgroup_position_in_grid.y, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""", header: wideQ8MultiHeader, ensureRowContiguous: true)
    private static let wideQ8MultiExtSumsKernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8_multi_ext", inputNames: ["x", "w", "scales", "biases", "sums"], outputNames: ["y"],
        source: """
wq8_multi_run<T, K, N, WS, R, TPG, F32X, 1>(x, w, scales, biases, y, sums, threadgroup_position_in_grid.y, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""", header: wideQ8MultiHeader, ensureRowContiguous: true)

    private static let wideQ8SumsMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_LANE_SUMS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false", "no"].contains(r ?? "") ? "off" : "race")
    }()
    private static let wideQ8SumsPrepass = MLXFast.metalKernel(
        name: "qwen4_wide_q8_lane_sums", inputNames: ["x"], outputNames: ["sums"],
        source: """
uint c=thread_position_in_grid.x,t=thread_position_in_grid.y;
uint4 pk=*(const device uint4*)(x+size_t(t)*uint(K)+c*8u);
vec<T,4> u=as_type<vec<T,4>>(pk.xy),v=as_type<vec<T,4>>(pk.zw);float s=0.0f;
for(int j=0;j<4;++j)s+=float(u[j]);for(int j=0;j<4;++j)s+=float(v[j]);
sums[size_t(t)*(uint(K)/8u)+c]=s;
""", header: "", ensureRowContiguous: true)

    static func referenceLaneSums(_ x: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16, x.dim(2) % 256 == 0 else { return nil }
        let w = x.dim(1), k = x.dim(2)
        let pre = wideQ8SumsPrepass.prepare(
            template: [("T", DType.bfloat16), ("K", k)], grid: (k / 8, w, 1), threadGroup: (64, 1, 1),
            outputShapes: [[w, k / 8]], outputDTypes: [.float32])
        let out = pre([x])
        return out.count == 1 ? out[0] : nil
    }

    static func applyWideQ8(
        _ linear: Linear, _ x: MLXArray, plain: Bool, precomputedSums: MLXArray? = nil
    ) -> MLXArray? {
        let w = x.dim(1)
        if w == 64 || w == 96 {
            guard plain, x.dtype == .bfloat16, let (q, qb, k, n) = asQ8(linear),
                stateLock.withLock({ wideQ8Sets[q8Key(32, k, n)] != nil })
            else { return nil }
            let ext = precomputedSums ?? boundSums.flatMap { $0.input.ctx.ctx == x.ctx.ctx ? $0.sums : nil }
            let k8 = k / 8
            let validExt = ext.flatMap { $0.dtype == .float32 && $0.size == w * k8 ? $0.reshaped([w * k8]) : nil }
            if let validExt, let mExt = stateLock.withLock({ wideQ8ExtSums[q8Key(w, k, n)] }) {
                let out = mExt([x, q.weight, q.scales, qb, validExt])
                return out.count == 1 ? out[0] : nil
            }
            if let mFn = stateLock.withLock({ wideQ8Sets[q8Key(w, k, n)] }) {
                let out = mFn([x, q.weight, q.scales, qb])
                return out.count == 1 ? out[0] : nil
            }
            var outs = [MLXArray]()
            for s in 0 ..< w / 32 {
                let lo = 32 * s, hi = lo + 32
                let sliceExt = validExt.map { $0[(lo * k8) ..< (hi * k8)] }
                guard let part = applyWideQ8(linear, x[0..., lo ..< hi, 0...], plain: plain, precomputedSums: sliceExt)
                else { return nil }
                outs.append(part)
            }
            return concatenated(outs, axis: 1)
        }
        guard plain, w == 32, x.dtype == .bfloat16, let (q, qb, k, n) = asQ8(linear),
            let fn = stateLock.withLock({ wideQ8Sets[q8Key(w, k, n)] }) else { return nil }
        let extSums: MLXArray? = precomputedSums ?? boundSums.flatMap { $0.input.ctx.ctx == x.ctx.ctx ? $0.sums : nil }
        if let extSums, extSums.dtype == .float32, extSums.size == w * (k / 8),
            let ext = stateLock.withLock({ wideQ8ExtSums[q8Key(w, k, n)] })
        {
            let out = ext([x, q.weight, q.scales, qb, extSums])
            return out.count == 1 ? out[0] : nil
        }
        if let ls = stateLock.withLock({ wideQ8Sums[q8Key(w, k, n)] }) {
            let sums = ls.prepass([x])
            guard sums.count == 1 else { return nil }
            let out = ls.main([x, q.weight, q.scales, qb, sums[0]])
            return out.count == 1 ? out[0] : nil
        }
        let out = fn([x, q.weight, q.scales, qb])
        return out.count == 1 ? out[0] : nil
    }

    static func prepareWideQ8(_ layers: [Qwen4ExpDecoderLayer]) {
        stateLock.withLock { wideQ8Sets.removeAll(); wideQ8Sums.removeAll(); wideQ8ExtSums.removeAll() }
        guard wideQ8Mode != "off", !CBv2CopiedWide.widths.isEmpty, raceMode != "off",
            Device.defaultDevice().deviceType == .gpu else { return }
        var byShape = [[Int]: [(QuantizedLinear, MLXArray)]]()
        func add(_ l: Linear?) {
            guard let (q, b, k, n) = asQ8(l), k % 256 == 0, n % 4 == 0, n >= 128 else { return }
            byShape[[k, n], default: []].append((q, b))
        }
        for l in layers {
            if let g = l.linearAttn {
                if g.prepareFusedInputProjection(),
                   let f = Mirror(reflecting: g).children.first(where: { $0.label == "fusedInProj" })?.value as? Linear
                { add(f) } else { add(g.inProjQKV); add(g.inProjZ) }
                add(g.outProj)
            }
            if let a = l.selfAttn { [a.qProj, a.oProj, a.kProj, a.vProj, a.indexer.indexQKProj, a.indexer.denseKeyOnlyLinear()].forEach(add) }
        }
        func base(_ q: QuantizedLinear, _ x: MLXArray) -> MLXArray {
            let w = x.dim(1)
            return $rows.withValue(0) {
                guard let c = denseChunk(q, rows: w, plain: true) else { return Qwen4ExpAffineQMM.apply(q, x) }
                let mt = c == 8 && multiTokenChecked(q)
                return chunked(x, rows: c) { Qwen4ExpAffineQMM.apply(q, $0, multiToken: mt ? true : nil) }
            }
        }
        var kept = [Int: MLXFast.MLXFastKernel.Launch]()
        var keptSums = [Int: (prepass: MLXFast.MLXFastKernel.Launch, main: MLXFast.MLXFastKernel.Launch)]()
        var keptExt = [Int: MLXFast.MLXFastKernel.Launch]()
        for (shape, all) in byShape.sorted(by: { ($0.key[1], $0.key[0]) > ($1.key[1], $1.key[0]) }) {
            let (k, n) = (shape[0], shape[1])
            let banks = all.count > 24 ? (0 ..< 24).map { all[$0 * (all.count - 1) / 23] } : all
            for w in CBv2CopiedWide.widths where w == 32 {
                let fn = wideQ8Kernel.prepare(template: [("T", DType.bfloat16), ("W", w), ("K", k), ("N", n)],
                    grid: (32, 8 * (n / 4), 1), threadGroup: (32, 8, 1), outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
                var ok = true
                for i in 0 ..< min(3, banks.count) where ok {
                    let (q, qb) = banks[i]
                    let x = (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_0000 + w * 97 + k + n + i))) * (i == 1 ? 2.0 : 0.25)).asType(.bfloat16)
                    eval(x)
                    let g = fn([x, q.weight, q.scales, qb]), r = base(q, x)
                    let eq = g.count == 1 ? arrayEqual(g[0].view(dtype: .uint16), r.view(dtype: .uint16)) : MLXArray(false)
                    eval(eq); ok = eq.item(Bool.self)
                }
                var ratio = 0.0
                if ok && wideQ8Mode == "race" {
                    let xs = (0 ..< 2).map { (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_4000 + w * 97 + k + n + $0))) * 0.25).asType(.bfloat16) }
                    eval(xs)
                    func sweep(_ f: Bool) -> Double {
                        var ns: UInt64 = 0
                        for (idx, b) in banks.enumerated() {
                            let x = xs[idx & 1], t0 = DispatchTime.now().uptimeNanoseconds
                            eval(f ? fn([x, b.0.weight, b.0.scales, b.1])[0] : base(b.0, x))
                            ns += DispatchTime.now().uptimeNanoseconds - t0
                        }
                        return Double(ns) / 1e6
                    }
                    _ = sweep(true); _ = sweep(false)
                    var ft = 0.0, bt = 0.0
                    for it in 0 ..< 2 { if it % 2 == 0 { ft += sweep(true); bt += sweep(false) } else { bt += sweep(false); ft += sweep(true) } }
                    ratio = bt > 0 ? ft / bt : 9.9; ok = ratio < 0.985
                }
                if ok { kept[q8Key(w, k, n)] = fn }
                FileHandle.standardError.write(Data(String(format: "[qwen4-wide-q8] W=%d %dx%d: ratio=%.4f -> %@\n", w, k, n, ratio, ok ? "ENABLED" : "off").utf8))
                // Only where stock passed its check and serves: the pair kernels replace stock.
                if wideQ8PairMode != "off", ok {
                    switch pairCandidates(w: w, k: k, n: n, all: all, banks: banks, stock: fn, base: base) {
                    case .kernel(let pick): kept[q8Key(w, k, n)] = pick
                    case .sums(let pick, let prepass, let main):
                        kept[q8Key(w, k, n)] = pick; keptSums[q8Key(w, k, n)] = (prepass, main)
                    case .extSums(let pick, let ext):
                        kept[q8Key(w, k, n)] = pick; keptExt[q8Key(w, k, n)] = ext
                    case .both(let pick, let prepass, let main, let ext):
                        kept[q8Key(w, k, n)] = pick; keptSums[q8Key(w, k, n)] = (prepass, main); keptExt[q8Key(w, k, n)] = ext
                    case .chunks: kept[q8Key(w, k, n)] = nil
                    }
                }
                if wideQ8MultiMode != "off", let ref32 = kept[q8Key(32, k, n)] {
                    let refExt32 = keptExt[q8Key(32, k, n)]
                    for mw in CBv2CopiedWide.widths where mw == 64 || mw == 96 {
                        let (mPick, mExt) = multiCandidates(w: mw, k: k, n: n, all: all, banks: banks, ref32: ref32, refExt32: refExt32)
                        if let mPick { kept[q8Key(mw, k, n)] = mPick }
                        if let mExt { keptExt[q8Key(mw, k, n)] = mExt }
                    }
                }
            }
        }
        stateLock.withLock { wideQ8Sets = kept; wideQ8Sums = keptSums; wideQ8ExtSums = keptExt }
    }

    private static func multiCandidates(
        w: Int, k: Int, n: Int, all: [(QuantizedLinear, MLXArray)], banks: [(QuantizedLinear, MLXArray)],
        ref32: MLXFast.MLXFastKernel.Launch, refExt32: MLXFast.MLXFastKernel.Launch?
    ) -> (MLXFast.MLXFastKernel.Launch?, MLXFast.MLXFastKernel.Launch?) {
        typealias Launch = MLXFast.MLXFastKernel.Launch
        let ws = w / 32
        func say(_ m: String) { FileHandle.standardError.write(Data("[qwen4-wide-q8-multi] W=\(w) \(k)x\(n): \(m)\n".utf8)) }
        func one(_ f: Launch, _ a: [MLXArray]) throws -> MLXArray {
            let r = f(a); guard r.count == 1 else { throw PairFault() }; return r[0]
        }
        func sliceRef(_ x: MLXArray, _ q: QuantizedLinear, _ qb: MLXArray, _ sums: MLXArray?) throws -> MLXArray {
            var parts = [MLXArray]()
            for s in 0 ..< ws {
                let lo = 32 * s, hi = lo + 32
                if let sums, let refExt32 {
                    parts.append(try one(refExt32, [x[0..., lo ..< hi, 0...], q.weight, q.scales, qb, sums[(lo * (k / 8)) ..< (hi * (k / 8))]]))
                } else {
                    parts.append(try one(ref32, [x[0..., lo ..< hi, 0...], q.weight, q.scales, qb]))
                }
            }
            return concatenated(parts, axis: 1)
        }
        var cases = [(q: QuantizedLinear, b: MLXArray, x: MLXArray)]()
        for (i, b) in all.enumerated() {
            let s: Float = i % 2 == 0 ? 0.25 : 2.0
            let x = (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5759_0000 + w * 97 + k + n + i))) * s).asType(.bfloat16)
            cases.append((b.0, b.1, x))
        }
        let refs = try? withError { fault -> [MLXArray] in
            var rs = [MLXArray]()
            for c in cases { let r = try sliceRef(c.x, c.q, c.b, nil); try checkedEval(r); try fault.check(); rs.append(r) }
            return rs
        }
        guard let refs, refs.count == cases.count else { return (nil, nil) }
        let specs: [(name: String, r: Int, tpg: Int, f32x: Int)] = ws == 2
            ? [("m64_r4_t2_f1", 4, 2, 1), ("m64_r4_t4_f0", 4, 4, 0)]
            : [("m96_r4_t2_f1", 4, 2, 1), ("m96_r4_t2_f0", 4, 2, 0), ("m96_r2_t2_f1", 2, 2, 1)]
        var cands = [(name: String, sp: (name: String, r: Int, tpg: Int, f32x: Int), fn: Launch)]()
        for sp in specs where n % sp.r == 0 {
            let sgs = 32 / sp.tpg
            let f = wideQ8MultiKernel.prepare(
                template: [("T", DType.bfloat16), ("K", k), ("N", n), ("WS", ws), ("R", sp.r), ("TPG", sp.tpg), ("F32X", sp.f32x)],
                grid: (32, sgs * (n / sp.r), 1), threadGroup: (32, sgs, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
            let same = (try? withError { fault -> Bool in
                for (i, c) in cases.enumerated() {
                    let eq = arrayEqual(try one(f, [c.x, c.q.weight, c.q.scales, c.b]).view(dtype: .uint16), refs[i].view(dtype: .uint16))
                    try checkedEval(eq); try fault.check()
                    if !eq.item(Bool.self) { return false }
                }
                return true
            }) ?? false
            if same { cands.append((sp.name, sp, f)) } else { say("\(sp.name) bits DIFFER -> off") }
        }
        guard !cands.isEmpty else { return (nil, nil) }
        var chainBanks = banks
        while chainBanks.count < (k == 2048 && n >= 12352 ? 8 : 12) { chainBanks += banks }
        let x0 = (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5759_C000 + w * 97 + k + n))) * 0.25).asType(.bfloat16)
        func bridge(_ y: MLXArray) -> MLXArray {
            n >= k ? y[0..., 0..., 0 ..< k] : tiled(y, repetitions: [1, 1, (k + n - 1) / n])[0..., 0..., 0 ..< k]
        }
        func chain(_ f: Launch?, _ fault: ErrorBox) throws -> Double {
            let t0 = DispatchTime.now().uptimeNanoseconds
            var x = x0
            for b in chainBanks {
                let y = try (f.map { try one($0, [x, b.0.weight, b.0.scales, b.1]) } ?? sliceRef(x, b.0, b.1, nil))
                x = bridge(y)
            }
            try checkedEval(x); try fault.check()
            return Double(DispatchTime.now().uptimeNanoseconds - t0)
        }
        var bestFn: Launch? = nil, bestSp: (name: String, r: Int, tpg: Int, f32x: Int)? = nil, bestName = "sliced\(w)"
        for c in cands {
            var ratio: Double? = 0
            if wideQ8MultiMode != "force" { ratio = try? withError { fault -> Double in
                try checkedEval(x0)
                _ = try chain(c.fn, fault); _ = try chain(bestFn, fault)
                var rs = [Double]()
                for trial in 0 ..< 8 {
                    let cf = trial % 2 == 1
                    let a = try chain(cf ? c.fn : bestFn, fault), b = try chain(cf ? bestFn : c.fn, fault)
                    rs.append(cf ? a / max(b, 1) : b / max(a, 1))
                }
                return rs.sorted()[rs.count / 2]
            } }
            if let ratio {
                let ok = ratio < 0.985
                say(String(format: "%@ bits=%d/%d same, ratio vs %@ %.4f -> %@", c.name, cases.count, cases.count, bestName, ratio, ok ? "selected" : "kept"))
                if ok { bestFn = c.fn; bestSp = c.sp; bestName = c.name }
            }
        }
        var bestExt: Launch? = nil
        if refExt32 != nil, let sp = bestSp, ((k == 2048 && n >= 8192) || (k == 4096 && n == 2048)) {
            let pre = wideQ8SumsPrepass.prepare(
                template: [("T", DType.bfloat16), ("K", k)], grid: (k / 8, w, 1), threadGroup: (64, 1, 1),
                outputShapes: [[w, k / 8]], outputDTypes: [.float32])
            let refSums = try? withError { fault -> [MLXArray] in
                var out = [MLXArray]()
                for c in cases { let s = try one(pre, [c.x]).reshaped([w * (k / 8)]); try checkedEval(s); try fault.check(); out.append(s) }
                return out
            }
            if let refSums, refSums.count == cases.count {
                let sgs = 32 / sp.tpg
                let ef = wideQ8MultiExtSumsKernel.prepare(
                    template: [("T", DType.bfloat16), ("K", k), ("N", n), ("WS", ws), ("R", sp.r), ("TPG", sp.tpg), ("F32X", sp.f32x)],
                    grid: (32, sgs * (n / sp.r), 1), threadGroup: (32, sgs, 1),
                    outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
                let same = (try? withError { fault -> Bool in
                    for (i, c) in cases.enumerated() {
                        let eq = arrayEqual(try one(ef, [c.x, c.q.weight, c.q.scales, c.b, refSums[i]]).view(dtype: .uint16), refs[i].view(dtype: .uint16))
                        try checkedEval(eq); try fault.check()
                        if !eq.item(Bool.self) { return false }
                    }
                    return true
                }) ?? false
                if same { bestExt = ef; say("ext-sums \(sp.name) bits=\(cases.count)/\(cases.count) same -> enabled") }
                else { say("ext-sums \(sp.name) bits DIFFER -> off") }
            }
        }
        return (bestFn, bestExt)
    }

    private enum PairPick {
        case chunks, kernel(MLXFast.MLXFastKernel.Launch)
        case sums(MLXFast.MLXFastKernel.Launch, prepass: MLXFast.MLXFastKernel.Launch, main: MLXFast.MLXFastKernel.Launch)
        case extSums(MLXFast.MLXFastKernel.Launch, ext: MLXFast.MLXFastKernel.Launch)
        case both(MLXFast.MLXFastKernel.Launch, prepass: MLXFast.MLXFastKernel.Launch, main: MLXFast.MLXFastKernel.Launch, ext: MLXFast.MLXFastKernel.Launch)
    }
    private struct PairFault: Error {}

    /// Bit-checks the paired-unpack kernels against stock on every bank of the shape,
    /// then races each in a dependent chain against the current pick (4-row pair first,
    /// then 8-row pair against the better 4-row one). Stock differing from the chunked
    /// path on any new input makes the chunked path serve; a fault in a race restores stock.
    private static func pairCandidates(
        w: Int, k: Int, n: Int, all: [(QuantizedLinear, MLXArray)], banks: [(QuantizedLinear, MLXArray)],
        stock: MLXFast.MLXFastKernel.Launch,
        base: (QuantizedLinear, MLXArray) -> MLXArray
    ) -> PairPick {
        typealias Launch = MLXFast.MLXFastKernel.Launch
        let started = DispatchTime.now().uptimeNanoseconds
        func say(_ m: String) { FileHandle.standardError.write(Data("[qwen4-wide-q8-pair] W=\(w) \(k)x\(n): \(m)\n".utf8)) }
        func one(_ f: Launch, _ a: [MLXArray]) throws -> MLXArray {
            let r = f(a)
            guard r.count == 1 else { throw PairFault() }
            return r[0]
        }
        // Contraction probe: codes 1, scale 1.5, bias -1.5, x = 1 and 2^-23 in one lane per token.
        let probe = QuantizedLinear(
            weight: MLXArray.full([n, k / 4], values: MLXArray(UInt32(0x0101_0101)), dtype: .uint32), bias: nil,
            scales: MLXArray.full([n, k / 64], values: MLXArray(Float(1.5)), dtype: .bfloat16),
            biases: MLXArray.full([n, k / 64], values: MLXArray(Float(-1.5)), dtype: .bfloat16), groupSize: 64, bits: 8)
        var px = [Float](repeating: 0, count: w * k)
        for t in 0 ..< w {
            let c = ((t * 37) % (k / 8)) * 8 + 2 * (t % 4)
            px[t * k + c] = 1; px[t * k + c + 1] = 0x1p-23
        }
        let scalesX: [Float] = [0.25, 2.0, 0.01, 3000, 1e-38]
        var cases = [(q: QuantizedLinear, b: MLXArray, x: MLXArray, vsBase: Bool)]()
        for (i, b) in all.enumerated() {
            for j in 0 ..< 2 {
                let s = j == 0 ? scalesX[0] : scalesX[1 + i % 4]
                let x = (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_8000 + w * 97 + k + n + 2 * i + j))) * s).asType(.bfloat16)
                cases.append((b.0, b.1, x, i < 3 && j == 0))
            }
        }
        cases.append((probe, probe.biases!, MLXArray(px, [1, w, k]).asType(.bfloat16), true))
        func args(_ c: (q: QuantizedLinear, b: MLXArray, x: MLXArray, vsBase: Bool)) -> [MLXArray] {
            [c.x, c.q.weight, c.q.scales, c.b]
        }
        // Stock reference on every case; stock vs chunks on the first three banks and the probe.
        var refs = [MLXArray]()
        let refsOK = (try? withError { fault -> Bool in
            for c in cases {
                let r = try one(stock, args(c))
                var e = [r]
                if c.vsBase { e.append(arrayEqual(r.view(dtype: .uint16), base(c.q, c.x).view(dtype: .uint16))) }
                try checkedEval(e); try fault.check()
                if c.vsBase && !e[1].item(Bool.self) { return false }
                refs.append(r)
            }
            return true
        }) ?? false
        guard refsOK else {
            say("stock not identical to chunks (or failed) on \(refs.count + 1)/\(cases.count) -> chunks serve")
            return .chunks
        }
        var cands = [(String, Launch)]()
        var specs: [(name: String, r: Int, tpg: Int, hoist: Int, f32x: Int)] = [
            ("pair4_h0", 4, 4, 0, 1),
        ]
        if k % 2048 == 0 {
            specs.append(("pair4_h1", 4, 4, 1, 1))
            specs.append(("pair4_t2_h1", 4, 2, 1, 1))
        }
        if n >= 2048 && n % 8 == 0 {
            specs.append(("pair8_h0", 8, 4, 0, 0))
            if k % 2048 == 0 {
                specs.append(("pair8_h1", 8, 4, 1, 0))
                specs.append(("pair8_t2_h1", 8, 2, 1, 1))
            }
        }
        for sp in specs {
            let sgs = w / sp.tpg
            let f = wideQ8PairKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("W", w), ("K", k), ("N", n),
                    ("R", sp.r), ("TPG", sp.tpg), ("HOIST", sp.hoist), ("F32X", sp.f32x),
                ],
                grid: (32, sgs * (n / sp.r), 1), threadGroup: (32, sgs, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
            let same = (try? withError { fault -> Bool in
                for (i, c) in cases.enumerated() {
                    let eq = arrayEqual(try one(f, args(c)).view(dtype: .uint16), refs[i].view(dtype: .uint16))
                    try checkedEval(eq); try fault.check()
                    if !eq.item(Bool.self) { return false }
                }
                return true
            }) ?? false
            if same { cands.append((sp.name, f)) } else { say("\(sp.name) bits DIFFER or failed -> off") }
        }
        // Note: refs kept alive above for lane sums bit-check, cleared after.
        // Dependent chain over the real banks: each output feeds the next input.
        var chainBanks = banks
        while chainBanks.count < 8 { chainBanks += banks }
        let x0 = (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_C000 + w * 97 + k + n))) * 0.25).asType(.bfloat16)
        func bridge(_ y: MLXArray) -> MLXArray {
            n >= k ? y[0..., 0..., 0 ..< k] : tiled(y, repetitions: [1, 1, (k + n - 1) / n])[0..., 0..., 0 ..< k]
        }
        func chain(_ f: Launch, _ fault: ErrorBox) throws -> Double {
            let t0 = DispatchTime.now().uptimeNanoseconds
            var x = x0
            for b in chainBanks { x = bridge(try one(f, [x, b.0.weight, b.0.scales, b.1])) }
            try checkedEval(x); try fault.check()
            return Double(DispatchTime.now().uptimeNanoseconds - t0)
        }
        var serve = stock, serveName = "stock4"
        for (name, f) in cands {
            var ratio: Double? = 0
            if wideQ8PairMode != "force" { ratio = try? withError { fault -> Double in
                try checkedEval(x0)
                _ = try chain(f, fault); _ = try chain(serve, fault)
                var ratios = [Double]()
                for trial in 0 ..< 8 {
                    let candFirst = trial % 2 == 1
                    let a = try chain(candFirst ? f : serve, fault), b = try chain(candFirst ? serve : f, fault)
                    ratios.append(candFirst ? a / max(b, 1) : b / max(a, 1))
                }
                return ratios.sorted()[ratios.count / 2]
            } }
            guard let ratio else {
                say("\(name) race vs \(serveName) failed -> stock4 serves")
                serve = stock; serveName = "stock4"
                break
            }
            let chosen = ratio < 0.98
            say(String(format: "%@ bits=%d/%d same, chain ratio vs %@ %.4f -> %@", name, cases.count, cases.count, serveName,
                ratio, chosen ? "selected" : "kept"))
            if chosen { serve = f; serveName = name }
        }
        var sums: (prepass: Launch, main: Launch)? = nil
        let prepassEligible = w == 32 && ((k == 2048 && n >= 8192) || (k == 4096 && n == 2048))
        let needGdnExt = wideQ8GDNSumsMode != "off" && w == 32
            && ((k == 4096 && n == 2048) || (k == 2048 && n >= 8192)) && !cands.isEmpty
        var extPick: Launch? = nil
        if prepassEligible && (wideQ8SumsMode != "off" || needGdnExt) && !cands.isEmpty {
            let pre = wideQ8SumsPrepass.prepare(
                template: [("T", DType.bfloat16), ("K", k)], grid: (k / 8, w, 1), threadGroup: (64, 1, 1),
                outputShapes: [[w, k / 8]], outputDTypes: [.float32])
            let refSums = try? withError { fault -> [MLXArray] in
                var out = [MLXArray]()
                for c in cases {
                    let s = try one(pre, [c.x])
                    try checkedEval(s); try fault.check()
                    out.append(s)
                }
                return out
            }
            if let refSums, refSums.count == cases.count {
                var extSpecs = specs.filter { $0.name == serveName || $0.name == "pair8_h0" || $0.name == "pair8_h1" || $0.name == "pair4_h0" }
                if extSpecs.isEmpty { extSpecs = [specs[0]] }
                var checkedExts = [(name: String, launch: Launch)]()
                for sp in extSpecs {
                    let sgs = w / sp.tpg
                    let ext = wideQ8PairExtSumsKernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("W", w), ("K", k), ("N", n),
                            ("R", sp.r), ("TPG", sp.tpg), ("HOIST", sp.hoist), ("F32X", sp.f32x),
                        ],
                        grid: (32, sgs * (n / sp.r), 1), threadGroup: (32, sgs, 1),
                        outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
                    let same = (try? withError { fault -> Bool in
                        for (i, c) in cases.enumerated() {
                            let eq = arrayEqual(try one(ext, args(c) + [refSums[i]]).view(dtype: .uint16), refs[i].view(dtype: .uint16))
                            try checkedEval(eq); try fault.check()
                            if !eq.item(Bool.self) { return false }
                        }
                        return true
                    }) ?? false
                    if same { checkedExts.append((sp.name, ext)) } else { say("ext-sums \(sp.name) bits DIFFER -> off") }
                }
                var longBanks = chainBanks
                while longBanks.count < 24 { longBanks += chainBanks }
                // 1. Prepass + wq8_pair_run(EXT_SUMS=1) for 2048x12352, 2048x8192, and QSA 4096x2048.
                if wideQ8SumsMode != "off", !checkedExts.isEmpty {
                    if wideQ8SumsMode == "force", let first = checkedExts.first {
                        say("ext-sums+prepass \(first.name) bits=\(cases.count)/\(cases.count) same, forced -> selected")
                        sums = (pre, first.launch)
                    } else {
                        var bestRatio = 1.0, bestPre: Launch? = nil
                        func timedPre(_ ext: Launch?, _ fault: ErrorBox) throws -> Double {
                            var warm = x0
                            for b in chainBanks { warm = bridge(try one(serve, [warm, b.0.weight, b.0.scales, b.1])) }
                            try checkedEval(warm)
                            var x = x0
                            for b in longBanks {
                                if let ext {
                                    let s = try one(pre, [x])
                                    x = bridge(try one(ext, [x, b.0.weight, b.0.scales, b.1, s]))
                                } else {
                                    x = bridge(try one(serve, [x, b.0.weight, b.0.scales, b.1]))
                                }
                            }
                            let t0 = DispatchTime.now().uptimeNanoseconds
                            try checkedEval(x); try fault.check()
                            return Double(DispatchTime.now().uptimeNanoseconds - t0)
                        }
                        for (name, ext) in checkedExts {
                            let ratio = try? withError { fault -> Double in
                                _ = try timedPre(ext, fault); _ = try timedPre(nil, fault)
                                var rs = [Double]()
                                for trial in 0 ..< 16 {
                                    let ef = trial % 2 == 1
                                    let a = try timedPre(ef ? ext : nil, fault), b = try timedPre(ef ? nil : ext, fault)
                                    rs.append(ef ? a / max(b, 1) : b / max(a, 1))
                                }
                                return rs.sorted()[rs.count / 2]
                            }
                            if let ratio {
                                let cut = bestPre == nil ? 0.985 : bestRatio * 0.99
                                let chosen = ratio < cut
                                say(String(format: "ext-sums+prepass %@ bits=%d/%d same, ratio vs %@ %.4f -> %@",
                                    name, cases.count, cases.count, serveName, ratio, chosen ? "selected" : "kept"))
                                if chosen { bestPre = ext; bestRatio = ratio }
                            }
                        }
                        if let bestPre { sums = (pre, bestPre) }
                    }
                }
                // 2. Zero-prepass GDN outProj reuse (4096x2048) with precomputed bridgeSums outside timing.
                if needGdnExt, !checkedExts.isEmpty {
                    let gdnExts = checkedExts.filter { $0.name == serveName || $0.name == "pair8_h1" || $0.name == "pair4_h0" }
                    let pickFrom = gdnExts.isEmpty ? [checkedExts[0]] : gdnExts
                    if wideQ8GDNSumsMode == "force" {
                        say("gdn ext-sums \(pickFrom[0].name) bits=\(cases.count)/\(cases.count) same, forced -> selected")
                        extPick = pickFrom[0].launch
                    } else {
                        var bridgeSums = [MLXArray]()
                        var x = x0
                        for b in longBanks {
                            let s = try? one(pre, [x])
                            guard let s, let y = try? one(serve, [x, b.0.weight, b.0.scales, b.1]) else { bridgeSums.removeAll(); break }
                            bridgeSums.append(s); x = bridge(y)
                        }
                        if !bridgeSums.isEmpty { try? checkedEval(bridgeSums) }
                        if bridgeSums.count == longBanks.count {
                            func timedExt(_ ext: Launch?, _ fault: ErrorBox) throws -> Double {
                                var warm = x0
                                for b in chainBanks { warm = bridge(try one(serve, [warm, b.0.weight, b.0.scales, b.1])) }
                                try checkedEval(warm)
                                var x = x0
                                for (idx, b) in longBanks.enumerated() {
                                    let y = ext != nil
                                        ? try one(ext!, [x, b.0.weight, b.0.scales, b.1, bridgeSums[idx]])
                                        : try one(serve, [x, b.0.weight, b.0.scales, b.1])
                                    x = bridge(y)
                                }
                                let t0 = DispatchTime.now().uptimeNanoseconds
                                try checkedEval(x); try fault.check()
                                return Double(DispatchTime.now().uptimeNanoseconds - t0)
                            }
                            var bestRatio = 1.0
                            for (name, ext) in pickFrom {
                                let ratio = try? withError { fault -> Double in
                                    _ = try timedExt(ext, fault); _ = try timedExt(nil, fault)
                                    var rs = [Double]()
                                    for trial in 0 ..< 16 {
                                        let ef = trial % 2 == 1
                                        let a = try timedExt(ef ? ext : nil, fault), b = try timedExt(ef ? nil : ext, fault)
                                        rs.append(ef ? a / max(b, 1) : b / max(a, 1))
                                    }
                                    return rs.sorted()[rs.count / 2]
                                }
                                if let ratio {
                                    let cut = extPick == nil ? 0.99 : bestRatio * 0.99
                                    let chosen = ratio < cut
                                    say(String(format: "gdn ext-sums %@ bits=%d/%d same, ratio vs %@ %.4f -> %@",
                                        name, cases.count, cases.count, serveName, ratio, chosen ? "selected" : "kept"))
                                    if chosen { extPick = ext; bestRatio = ratio }
                                }
                            }
                        }
                    }
                }
            }
        }
        refs.removeAll()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6
        say(String(format: "serves %@%@%@ (%d banks, load %.1f ms)", serveName, sums == nil ? "" : "+extPre", extPick == nil ? "" : "+gdnExt", all.count, ms))
        if let extPick, let sums { return .both(serve, prepass: sums.prepass, main: sums.main, ext: extPick) }
        if let extPick { return .extSums(serve, ext: extPick) }
        if let sums { return .sums(serve, prepass: sums.prepass, main: sums.main) }
        return .kernel(serve)
    }

    static func coldRace(
        _ model: Qwen4ExpTextModelInner, planeHead: Qwen4ExpPlaneHead, lmHead: Linear?,
        validLimit: Int, hcWindow: Qwen4ExpHCWindow, verifyTile8: Qwen4ExpVerifyTile8
    ) {
        stateLock.withLock { racedOK.removeAll() }
        guard !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu, raceMode != "off" else { return }
        defer { Memory.clearCache() }
        let useP8 = planeHead.hasPair8
        let eligible = CBv2CopiedWide.widths.filter {
            Qwen4ExpGDNDeferred.active(positions: $0)
                && Qwen4ExpPairExperts.wideIsServed(windows: $0 / 4)
                && PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: $0)
                && Qwen4ExpCompiledMoE.isEnabled && Qwen4ExpFusions.isEnabled
                && (!useP8 || planeHead.supportsWide(width: $0, limit: validLimit))
        }
        if raceMode == "force" {
            stateLock.withLock { racedOK = Set(eligible) }
            FileHandle.standardError.write(Data("[qwen4-wide-race] force enabled: \(eligible.sorted())\n".utf8))
            return
        }
        guard !eligible.isEmpty, model.layers.count >= 12, let lmHead else { return }
        let hc4 = hcWindow.window(rows: 4), t4 = verifyTile8.window(rows: 4), nS = 12
        let sample = (0 ..< nS).map { model.layers[$0 * (model.layers.count - 1) / (nS - 1)] }
        let headScale = Double(nS) / Double(model.layers.count), nAttn = Double(sample.filter { $0.selfAttn != nil }.count)
        let maxW = eligible.max() ?? 32
        var iX = [MLXArray](), iH = [MLXArray](), iI = [MLXArray](), iO = [MLXArray](), gS = [(MLXArray, MLXArray)](), ev = [MLXArray]()
        for i in 0 ..< nS {
            let hc = sample[i].attnHyperConnection.hcCount
            let x = (MLXRandom.normal([1, maxW, 2048], key: MLXRandom.key(UInt64(0x5752_0000 + i))) * 0.25).asType(.bfloat16)
            let h = (MLXRandom.normal([1, maxW, hc * 2048], key: MLXRandom.key(UInt64(0x5752_8000 + i))) * 0.25).asType(.bfloat16)
            let ij = (MLXRandom.normal([1, maxW, hc], key: MLXRandom.key(UInt64(0x5752_9000 + i))) * 0.25).asType(.bfloat16)
            let o = (MLXRandom.normal([1, maxW, 4096], key: MLXRandom.key(UInt64(0x5752_A000 + i))) * 0.25).asType(.bfloat16)
            iX.append(x); iH.append(h); iI.append(ij); iO.append(o); ev += [x, h, ij, o]
            if let g = sample[i].linearAttn {
                let c = (MLXRandom.normal([1, 3, g.convDim], key: MLXRandom.key(UInt64(0x5752_5000 + i))) * 0.1).asType(.bfloat16)
                let s = (MLXRandom.normal([1, g.numVHeads, 128, 128], key: MLXRandom.key(UInt64(0x5752_6000 + i))) * 0.05).asType(.float32)
                gS.append((c, s)); ev += [c, s]
            } else { gS.append((MLXArray(0), MLXArray(0))) }
        }
        let hX = (MLXRandom.normal([1, maxW, 2048], key: MLXRandom.key(0x5752_7000)) * 0.25).asType(.bfloat16)
        ev.append(hX); CBv2DeferredHostFill.resolveBeforeEvaluation(); eval(ev)

        func runLayer(_ i: Int, width: Int) -> [MLXArray] {
            let l = sample[i], x = iX[i][0..., 0 ..< width, 0...], h = iH[i][0..., 0 ..< width, 0...]
            let ij = iI[i][0..., 0 ..< width, 0...], o = iO[i][0..., 0 ..< width, 0...]
            var r = [MLXArray]()
            $tile4.withValue(t4) { $hc4.withValue(hc4) { $rows.withValue(width > 8 ? width : 0) {
                Qwen4ExpHCWindow.$current.withValue(hc4) { Qwen4ExpVerifyTile8.$window.withValue(t4) {
                    if width > 8 {
                        r += [l.attnHyperConnection.injectThenProject(branch: x, hyper: h, injection: ij).1,
                              l.mlpHyperConnection.injectThenProject(branch: x, hyper: h, injection: ij).1]
                        if let g = l.linearAttn {
                            let s = gS[i], p = g.projectInputs(x, B: 1, S: width)
                            r.append(Qwen4ExpAffineQMM.apply(g.outProj, o))
                            if let w = Qwen4ExpGDNDeferred.wideStep(g, qkv: p.qkv, z: p.z, a: p.a, b: p.b, convState: s.0, ssm: s.1) { r.append(w.step.normed) }
                        } else if let a = l.selfAttn { r += [Qwen4ExpAffineQMM.apply(a.qProj, x), Qwen4ExpAffineQMM.apply(a.oProj, o)] }
                        if let out = l.wideExperts.run(l.mlp, x) { r += out }
                    } else {
                        let ws = (0 ..< 2).map { contiguous(x[0..., (4 * $0) ..< (4 * $0 + 4), 0...]) }
                        let (x0, x1) = (ws[0], ws[1]), (h0, h1) = (h[0..., 0 ..< 4, 0...], h[0..., 4 ..< 8, 0...])
                        let (i0, i1) = (ij[0..., 0 ..< 4, 0...], ij[0..., 4 ..< 8, 0...]), (o0, o1) = (o[0..., 0 ..< 4, 0...], o[0..., 4 ..< 8, 0...])
                        let a = Qwen4ExpHCWindow.pairing(hyper: h0, branch: x0, inject: i0) {
                            (l.attnHyperConnection.injectThenProject(branch: x0, hyper: h0, injection: i0),
                             l.attnHyperConnection.injectThenProject(branch: x1, hyper: h1, injection: i1)) }
                        let m = Qwen4ExpHCWindow.pairing(hyper: h0, branch: x0, inject: i0) {
                            (l.mlpHyperConnection.injectThenProject(branch: x0, hyper: h0, injection: i0),
                             l.mlpHyperConnection.injectThenProject(branch: x1, hyper: h1, injection: i1)) }
                        r += [a.0.1, a.1.1, m.0.1, m.1.1]
                        if let g = l.linearAttn {
                            let s = gS[i]
                            if let pi = g.pairedInputs(x0, x1) {
                                if let ps = Qwen4ExpGDNDeferred.pairStep(g, qkv: pi.both.qkv, z: pi.both.z, a: pi.both.a, b: pi.both.b, convState: s.0, ssm: s.1) { r.append(ps.normed) }
                                r.append(pi.both.qkv)
                            } else { r.append(g.projectInputs(x, B: 1, S: 8).qkv) }
                            r += Qwen4ExpVerifyTile8.pairOutput(g.outProj, o0, o1).map { [$0.0, $0.1] } ?? [Qwen4ExpAffineQMM.apply(g.outProj, o)]
                        } else if let a = l.selfAttn {
                            r += a.pairedProjections(x0, x1)?.joined ?? [Qwen4ExpAffineQMM.apply(a.qProj, x)]
                            let po = a.pairedOutput(o0, o1); r += [po.0, po.1]
                        }
                        if let out = l.pairedExperts.run(l.mlp, x0, x1) { r += [out.0, out.1] }
                    }
                } }
            } } }
            return r
        }
        func timeWidth(_ w: Int) -> Double {
            var lNs: UInt64 = 0
            for i in 0 ..< nS {
                let r = runLayer(i, width: w), t0 = DispatchTime.now().uptimeNanoseconds
                if !r.isEmpty { eval(r) }
                lNs += DispatchTime.now().uptimeNanoseconds - t0
            }
            let hx = hX[0..., 0 ..< w, 0...], t0 = DispatchTime.now().uptimeNanoseconds
            if useP8 {
                if w > 8, let p = planeHead.pickWide(lmHead, mixed: hx, limit: validLimit) { eval(p.tokens, p.nonFinite) }
                else if let p = planeHead.pickPair8(lmHead, a: hx[0..., 0 ..< 4, 0...], b: hx[0..., 4 ..< 8, 0...], limit: validLimit) { eval(p.a.tokens, p.b.tokens) }
            } else {
                var hr = [MLXArray]()
                for c in stride(from: 0, to: w, by: 4) {
                    if let p = planeHead.pick(lmHead, x: hx[0..., c ..< (c + 4), 0...], limit: validLimit) { hr += [p.tokens, p.nonFinite] }
                }
                if !hr.isEmpty { eval(hr) }
            }
            return (Double(lNs) + Double(DispatchTime.now().uptimeNanoseconds - t0) * headScale) / 1e6
        }
        var sdpaAdd = [Int: Double]()
        for w in eligible {
            if let (wm, pm) = Qwen4PagedVerifySDPA.benchWidePair8(width: w), nAttn > 0 {
                sdpaAdd[w] = (wm / 12.0) * nAttn
                sdpaAdd[8] = (pm / (12.0 * Double(w / 8))) * nAttn
                FileHandle.standardError.write(Data(String(format: "[qwen4-sdpa-race] W=%d: %.3f vs 4xp8 %.3f ms\n", w, wm, pm).utf8))
            }
        }
        for w in [8] + eligible { _ = timeWidth(w) }
        var tot = [Int: Double]()
        for it in 0 ..< 2 {
            for w in (it % 2 == 0 ? [8] + eligible : eligible + [8]) { tot[w, default: 0] += timeWidth(w) }
        }
        let w8PerTok = ((tot[8] ?? 0) * 0.5 + (sdpaAdd[8] ?? 0)) / 8.0
        var passed = Set<Int>()
        for w in eligible {
            let wPerTok = ((tot[w] ?? 0) * 0.5 + (sdpaAdd[w] ?? 0)) / Double(w)
            let ratio = w8PerTok > 0 ? wPerTok / w8PerTok : 9.9
            let ok = ratio < raceCutoff
            if ok { passed.insert(w) }
            FileHandle.standardError.write(Data(String(format: "[qwen4-wide-race] W=%d: %.3f vs w8 %.3f ms/tok (ratio=%.3f, cut=%.2f) -> %@\n", w, wPerTok, w8PerTok, ratio, raceCutoff, ok ? "ENABLED" : "REJECTED").utf8))
        }
        stateLock.withLock { racedOK = passed }
        planeHead.resetPair8State()
    }

    static var wide96LayersReady: Bool {
        Qwen4ExpGDNDeferred.wide96Ready
            && PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: 64)
            && PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: 96)
    }

    static func serves(width: Int, position: Int, tokenBudget: Int) -> Bool {
        guard Qwen4ExpWideWindows.isWideWidth(width), CBv2CopiedWide.widths.contains(width), position >= 0,
            stateLock.withLock({ racedOK.contains(width) }),
            Qwen4ExpGDNDeferred.active(positions: width),
            Qwen4ExpPairExperts.wideIsServed(windows: width / 4),
            PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: width),
            Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled
        else { return false }
        return position + width <= tokenBudget
    }

    static func width(of tokens: MLXArray) -> Int {
        let w = tokens.ndim == 2 && tokens.dim(0) == 1 ? tokens.dim(1) : 0
        guard Qwen4ExpWideWindows.isWideWidth(w), CBv2CopiedWide.widths.contains(w) else { return 0 }
        if logServed && stateLock.withLock({ loggedWidths.insert(w).inserted }) {
            FileHandle.standardError.write(Data("[qwen4-wide] served W=\(w)\n".utf8))
        }
        return w
    }

    static func experts(_ layer: Qwen4ExpDecoderLayer, _ x: MLXArray) -> MLXArray? {
        guard Qwen4ExpWideWindows.isWideWidth(rows), x.shape == [1, rows, 2048] else { return nil }
        return layer.wideExperts.run(layer.mlp, contiguous(x))?.first
    }
}

extension Qwen4ExpTextModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        Qwen4ExpWideWindow.serves(width: width, position: position, tokenBudget: configuration.indexerBudget)
    }
}
extension Qwen4ExpModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        languageModel.cbv2ServesWideVerify(width: width, position: position)
    }
}
