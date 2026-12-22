// Qwen4ExpWideWindow.swift
// Wide copied verify windows (W=32): scope, 1x-read Q8 dense, cold race.

import Cmlx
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
    /// Single-read 0-spill W=64/W=96 Q8 candidates (`wf_r4_t6`, `r4_t4`, `r8_t4_bf16`).
    /// `DARKBLOOM_QWEN4_WIDE_Q8_SINGLE=0/off` restores the sliced W=64 and W=96 set.
    static let wideQ8SingleMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_SINGLE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false", "no"].contains(r ?? "") ? "off" : "race")
    }()

    private static let stateLock = NSLock()
    nonisolated(unsafe) private static var multiTokenShapes = Set<[Int]>()
    nonisolated(unsafe) private static var racedOK = Set<Int>()
    nonisolated(unsafe) private static var wideQ8Sets = [Int: MLXFast.MLXFastKernel.Launch]()
    nonisolated(unsafe) private static var q8WithSums = [Int: SumPair]()
    /// Fragment plans for `MatrixBank.extraShapes` (`DARKBLOOM_QWEN4_KVI_FRAGMENTS`).
    nonisolated(unsafe) private static var q8Direct = [Int: MatrixBank.Plan]()
    nonisolated(unsafe) private static var loggedWidths = Set<Int>()
    static let multiTokenCandidates = [[2048, 8192]]
    static let logServed = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LOG"] == "1"

    /// BF16 copies of 8-bit weight banks (wide Q8 sums fragments, the joint
    /// attention projection, the HC lift) as extra load-time candidates.
    /// Off unless `DARKBLOOM_QWEN4_WIDE_Q8_EXPANDED=1`: a selected copy doubles
    /// the bytes each round streams for that projection.
    static let expandedQ8: Bool = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_EXPANDED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(r ?? "")
    }()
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
template <int M, int STRIDE, bool DUAL = false>
struct WQ8LaneHalve {
  static __attribute__((always_inline)) inline float run(const thread float* v, uint lane) {
    const bool upper = (lane & uint(STRIDE)) != 0u;
    float next[M / 2];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < M / 2; ++i) {
      const float va = v[2 * i], vb = v[2 * i + 1];
      if (DUAL && STRIDE <= 2) {
        // Exchange each column with its own partner before choosing.
        // This keeps the same lane tree and operand order on both paths.
        const float lo = va + simd_shuffle_xor(va, ushort(STRIDE));
        const float hi = vb + simd_shuffle_xor(vb, ushort(STRIDE));
        next[i] = select(lo, hi, upper);
      } else {
        next[i] = select(va, vb, upper) + simd_shuffle_xor(select(vb, va, upper), ushort(STRIDE));
      }
    }
    return WQ8LaneHalve<M / 2, 2 * STRIDE, DUAL>::run(next, lane);
  }
};
template <int STRIDE, bool DUAL>
struct WQ8LaneHalve<1, STRIDE, DUAL> {
  static __attribute__((always_inline)) inline float run(const thread float* v, uint) {
    float x = v[0];
    _Pragma("clang loop unroll(full)")
    for (int s = STRIDE; s < 32; s *= 2) x = x + simd_shuffle_xor(x, ushort(s));
    return x;
  }
};
template <typename T, int K, int N, int R, int TPG, int HOIST, int F32X>
static __attribute__((always_inline)) inline void wq8_pair_run(
    const device T* x, const device uint* w, const device T* scales, const device T* biases,
    device T* y, uint tg_y, uint sg, uint lane) {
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
          const uint4 pk = *(const device uint4*)(x + uint(t0 + uint(t)) * uint(K) + col);
          const vec<T, 4> u0 = as_type<vec<T, 4>>(pk.xy), v0 = as_type<vec<T, 4>>(pk.zw);
          float s = 0.0f;
          if (F32X != 0) {
            uf[t] = float4(u0); vf[t] = float4(v0);
            for (int j = 0; j < 4; ++j) s += uf[t][j];
            for (int j = 0; j < 4; ++j) s += vf[t][j];
          } else {
            ub[t] = u0; vb[t] = v0;
            for (int j = 0; j < 4; ++j) s += float(u0[j]);
            for (int j = 0; j < 4; ++j) s += float(v0[j]);
          }
          sm[t] = s;
        }
        _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
          const uint rr = r0 + uint(r);
          const uint2 pw = uint2(*(const device packed_uint2*)(w + rr * WS + wi));
          const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
          const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
          const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
          const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
          const ushort2 sb = as_type<ushort2>(simd_shuffle(fac[r], own));
          const float sc = float(as_type<T>(sb.x)), bi = float(as_type<T>(sb.y));
          _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
            float q = 0.0f;
            if (F32X != 0) {
              for (int j = 0; j < 4; ++j) q += uf[t][j] * lof[j];
              for (int j = 0; j < 4; ++j) q += vf[t][j] * hif[j];
            } else {
              for (int j = 0; j < 4; ++j) q += float(ub[t][j]) * lof[j];
              for (int j = 0; j < 4; ++j) q += float(vb[t][j]) * hif[j];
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
        const uint4 pk = *(const device uint4*)(x + uint(t0 + uint(t)) * uint(K) + col);
        const vec<T, 4> u0 = as_type<vec<T, 4>>(pk.xy), v0 = as_type<vec<T, 4>>(pk.zw);
        float s = 0.0f;
        if (F32X != 0) {
          uf[t] = float4(u0); vf[t] = float4(v0);
          for (int j = 0; j < 4; ++j) s += uf[t][j];
          for (int j = 0; j < 4; ++j) s += vf[t][j];
        } else {
          ub[t] = u0; vb[t] = v0;
          for (int j = 0; j < 4; ++j) s += float(u0[j]);
          for (int j = 0; j < 4; ++j) s += float(v0[j]);
        }
        sm[t] = s;
      }
      _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
        const uint rr = r0 + uint(r), gg = rr * GS + grp;
        const uint2 pw = uint2(*(const device packed_uint2*)(w + rr * WS + wi));
        const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
        const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
        const float sc = float(scales[gg]), bi = float(biases[gg]);
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
          float q = 0.0f;
          if (F32X != 0) {
            for (int j = 0; j < 4; ++j) q += uf[t][j] * lof[j];
            for (int j = 0; j < 4; ++j) q += vf[t][j] * hif[j];
          } else {
            for (int j = 0; j < 4; ++j) q += float(ub[t][j]) * lof[j];
            for (int j = 0; j < 4; ++j) q += float(vb[t][j]) * hif[j];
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
    y[uint(t0 + (lane >> RSHIFT)) * uint(N) + r0 + (lane & RMASK)] = T(val);
}
"""
    // Split the token dimension into adjacent groups, keeping every SIMD
    // group's row, columns, K loop and lane order intact. Within a stripe
    // the groups still read the same weight rows. Fewer simultaneous SIMD
    // groups per threadgroup improves occupancy on long verification runs.
    private static let stripedQ8 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_Q8_STRIPES")
    private static let wideQ8PairKernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8_pair_v2", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: """
static_assert(W % 8 == 0 && W <= 128, "w");
static_assert(PARTS > 0 && W % (TPG * PARTS) == 0, "complete token stripes");
constexpr uint perStripe = W / (TPG * PARTS);
const uint group = threadgroup_position_in_grid.y;
const uint tokenGroup = (group % PARTS) * perStripe + simdgroup_index_in_threadgroup;
wq8_pair_run<T, K, N, R, TPG, HOIST, F32X>(x, w, scales, biases, y, group / PARTS, tokenGroup, thread_index_in_simdgroup);
""", header: wideQ8PairHeader, ensureRowContiguous: true)

    // Zero-spill single-read W=64/W=96 dense Q8 kernel supporting TPG=4 (FLAT=16/32)
    // and TPG=6 (FLAT=24 via exact WQ8LaneHalve<16> + WQ8LaneHalve<8>, 90 GPR, 0 B spill).
    private static let wideQ8SingleHeader = wideQ8PairHeader + """
template <typename T, int K, int N, int R, int TPG, int F32X>
static __attribute__((always_inline)) inline void wq8_single_run(
    const device T* x, const device uint* w, const device T* scales, const device T* biases,
    device T* y, uint tg_y, uint sg, uint lane) {
  static_assert(K % 256 == 0 && (R == 4 || R == 8) && N % R == 0 && alignof(packed_uint2) == 4, "s");
  constexpr uint RSHIFT = (R == 4) ? 2u : 3u;
  constexpr uint RMASK = uint(R - 1);
  const uint r0 = tg_y * uint(R), t0 = sg * uint(TPG), WS = uint(K) / 4u, GS = uint(K) / 64u;
  float acc[TPG][R] = {};
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < uint(K); k += 256u) {
    const uint col = k + lane * 8u, grp = col >> 6u, wi = col >> 2u;
    float4 uf[F32X ? TPG : 1], vf[F32X ? TPG : 1];
    vec<T, 4> ub[F32X ? 1 : TPG], vb[F32X ? 1 : TPG];
    float sm[TPG];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
      const uint4 pk = *(const device uint4*)(x + uint(t0 + uint(t)) * uint(K) + col);
      const vec<T, 4> u0 = as_type<vec<T, 4>>(pk.xy), v0 = as_type<vec<T, 4>>(pk.zw);
      float s = 0.0f;
      if (F32X != 0) {
        uf[t] = float4(u0); vf[t] = float4(v0);
        for (int j = 0; j < 4; ++j) s += uf[t][j];
        for (int j = 0; j < 4; ++j) s += vf[t][j];
      } else {
        ub[t] = u0; vb[t] = v0;
        for (int j = 0; j < 4; ++j) s += float(u0[j]);
        for (int j = 0; j < 4; ++j) s += float(v0[j]);
      }
      sm[t] = s;
    }
    _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
      const uint rr = r0 + uint(r), gg = rr * GS + grp;
      const uint2 pw = uint2(*(const device packed_uint2*)(w + rr * WS + wi));
      const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
      const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
      const float sc = float(scales[gg]), bi = float(biases[gg]);
      _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
        float q = 0.0f;
        if (F32X != 0) {
          for (int j = 0; j < 4; ++j) q += uf[t][j] * lof[j];
          for (int j = 0; j < 4; ++j) q += vf[t][j] * hif[j];
        } else {
          for (int j = 0; j < 4; ++j) q += float(ub[t][j]) * lof[j];
          for (int j = 0; j < 4; ++j) q += float(vb[t][j]) * hif[j];
        }
        acc[t][r] += sc * q + sm[t] * bi;
      }
    }
  }
  constexpr int FLAT = TPG * R;
  if constexpr (FLAT == 16 || FLAT == 32) {
    float flat[FLAT];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t)
      _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) flat[t * R + r] = acc[t][r];
    const float val = WQ8LaneHalve<FLAT, 1>::run(flat, lane);
    if (FLAT == 32 || lane < uint(FLAT))
      y[uint(t0 + (lane >> RSHIFT)) * uint(N) + r0 + (lane & RMASK)] = T(val);
  } else if constexpr (FLAT == 24) {
    float f16[16], f8[8];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t)
      _Pragma("clang loop unroll(full)") for (int r = 0; r < 4; ++r) f16[t * 4 + r] = acc[t][r];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t)
      _Pragma("clang loop unroll(full)") for (int r = 0; r < 4; ++r) f8[t * 4 + r] = acc[4 + t][r];
    const float v0 = WQ8LaneHalve<16, 1>::run(f16, lane);
    const float v1 = WQ8LaneHalve<8, 1>::run(f8, lane);
    if (lane < 16u) y[uint(t0 + (lane >> 2u)) * uint(N) + r0 + (lane & 3u)] = T(v0);
    if (lane < 8u)  y[uint(t0 + 4u + (lane >> 2u)) * uint(N) + r0 + (lane & 3u)] = T(v1);
  }
}
"""
    private static let wideQ8SingleKernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8_single", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: """
static_assert((W == 64 || W == 96 || W == 104 || W == 128) && W % TPG == 0, "w");
wq8_single_run<T, K, N, R, TPG, F32X>(x, w, scales, biases, y, threadgroup_position_in_grid.y, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""", header: wideQ8SingleHeader, ensureRowContiguous: true)

    // A group still serves four columns of a 32-row tile. Adjacent groups
    // use the same weight rows in three different tiles of the activation.
    private static let wideQ8Triplet = MLXFast.metalKernel(
        name: "qwen4_wide_q8_triplet", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: """
const uint group = threadgroup_position_in_grid.y;
const uint row = (group % 3u) * 32u;
wq8_pair_run<T, K, N, 4, 4, 0, 1>(x + uint(row) * uint(K), w, scales, biases,
    y + uint(row) * uint(N), group / 3u, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""", header: wideQ8PairHeader, ensureRowContiguous: true)

    // Eight-column sums are invariant across output tiles. Preserve the
    // projection's eight individual FP32 additions, including their order.
    typealias AffineTable = Qwen4ExpWideGroupFront.Coefficients
    // Four consecutive original lanes per SIMD group. A single matrix
    // instruction computes the eight ordered products of a lane, starting
    // from zero. Scaling, bias, the K stride and both reduction trees stay
    // outside the matrix operation. Use the original projection on any miss.
    struct MatrixBank {
        typealias Launch = MLXFast.MLXFastKernel.Launch
        struct Key: Hashable {
            let w: UInt
            let s: UInt
            let b: UInt
        }
        let k: Int, n: Int
        let stream: StreamOrDevice
        let entries: [Key: [MLXArray]]
        let snapshots: [MLXArray]
        var expanded = false

        // Convert each unsigned byte losslessly, before any scaling. The
        // low and high byte of each halfword are different K positions.
        static let expandBytes = MLXFast.metalKernel(
            name: "qwen4_q8_frag_expand", inputNames: ["w"], outputNames: ["z"], source: """
                const uint t = thread_position_in_grid.x;
                const uchar4 p = as_type<uchar4>(w[t]);
                const bfloat2 lo = bfloat2(p.xz), hi = bfloat2(p.yw);
                *(device uint2*)(z + t*2u) = uint2(as_type<uint>(lo), as_type<uint>(hi));
                """, header: "using namespace metal;\n", ensureRowContiguous: true)

        func expandingBytes() throws -> MatrixBank? {
            guard !expanded, stream == .default, !entries.isEmpty,
                (k == 2048 && [12352, 8192, 512, 128].contains(n)) || (k == 4096 && n == 2048)
                    || (k == 256 && n == 8192)
            else { return nil }
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard Memory.activeMemory + (entries.count + 4) * n * k * 2 <= cap / 10 * 8 else { return nil }
            let launch = Self.expandBytes.prepare(
                template: [], grid: (n*k/4, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[n*k/2]], outputDTypes: [.uint32])
            var full = [Key: [MLXArray]]()
            for (id, pair) in entries {
                guard pair.count == 2, pair[0].dtype == .uint32, pair[0].size == n*k/4,
                    let wide = launch([pair[0]]).first else { return nil }
                try checkedEval(wide)
                full[id] = [wide, pair[1]]
            }
            return MatrixBank(k: k, n: n, stream: stream, entries: full, snapshots: snapshots, expanded: true)
        }

        static func key(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Key? {
            var wi: UInt = 0, si: UInt = 0, bi: UInt = 0, ok = false
            guard _mlx_array_constant_cache_identity(&wi, &ok, w.ctx) == 0, ok,
                _mlx_array_constant_cache_identity(&si, &ok, s.ctx) == 0, ok,
                _mlx_array_constant_cache_identity(&bi, &ok, b.ctx) == 0, ok
            else { return nil }
            return Key(w: wi, s: si, b: bi)
        }

        /// `key` declines while MLX traces a compiled function, so a table can
        /// not be packed for a tracer. Reading one is different: `snapshots`
        /// retains every packed source, hence an id found in `entries` is that
        /// same constant, inside a trace too.
        func table(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray, inTrace: Bool) -> [MLXArray]? {
            if let id = Self.key(w, s, b) { return entries[id] }
            guard inTrace else { return nil }
            var wi: UInt = 0, si: UInt = 0, bi: UInt = 0, ok = false
            guard _mlx_array_constant_cache_identity(&wi, &ok, w.ctx) == 0,
                _mlx_array_constant_cache_identity(&si, &ok, s.ctx) == 0,
                _mlx_array_constant_cache_identity(&bi, &ok, b.ctx) == 0
            else { return nil }
            return entries[Key(w: wi, s: si, b: bi)]
        }

        /// Shapes packed only with `DARKBLOOM_QWEN4_KVI_FRAGMENTS`: the KVI
        /// key/value and index-key projections, the PLE value and indexer
        /// projections (also served alone by `applyWideQ8`).
        static let extraShapes: Set<[Int]> = [[2048, 2048], [2048, 640], [2048, 512], [2048, 128]]

        /// A packed activation (`activationPack` outputs) for `w` rows of `k` inputs.
        static func packedFits(_ p: [MLXArray], w: Int, k: Int) -> Bool {
            p.count == 2 && p[0].dtype == .uint32 && p[0].size == w * k / 2
                && p[1].dtype == .float32 && p[1].size == w * k / 8
        }

        // Retain snapshots of all three immutable inputs, not just the
        // coefficients. A table is local to the model and its prepare stream.
        static func pack(
            _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int, group: Int = 64
        ) throws -> MatrixBank? {
            let mixer = (k == 8192 && n == 256) || (k == 256 && n == 8192)
            let extra = Qwen4ExpWideWindow.kviFragments && extraShapes.contains([k, n])
            let shared = (k == 2048 && n == 512) || (k == 512 && n == 2048)
            guard group == 64 || (group == 128 && shared),
                shared || mixer || extra || (k == 2048 && (n == 12352 || n == 8192 || n == 512 || n == 128)) || (k == 4096 && n == 2048),
                // 40 layers of two mixers, and the final one.
                !all.isEmpty, all.count <= (mixer || group == 128 ? 81 : 64), Device.defaultDevice().deviceType == .gpu
            else { return nil }
            let stream = StreamOrDevice.default
            let bytes = n * k + n * (k / 64) * 4
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard Memory.activeMemory + bytes * (all.count + 4) <= cap / 10 * 8 else { return nil }
            let pair = weightPack.prepare(
                template: [("K", k), ("G", group)], grid: (n * k / 32, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[n * k / 4], [n * k / 64]], outputDTypes: [.uint32, .uint32])
            var entries = [Key: [MLXArray]](), snapshots = [MLXArray]()
            for (q, b) in all {
                let w = q.weight, s = q.scales
                guard q.bits == 8, q.groupSize == group, q.mode == .affine, q.bias == nil,
                    w.shape == [n, k / 4], w.dtype == .uint32, s.shape == [n, k / group],
                    s.dtype == .bfloat16, b.shape == s.shape, b.dtype == .bfloat16,
                    let id = key(w, s, b)
                else { return nil }
                if entries[id] != nil { continue }
                for input in [w, s, b] {
                    var snapshot = mlx_array_new()
                    guard mlx_array_set(&snapshot, input.ctx) == 0 else {
                        mlx_array_free(snapshot)
                        return nil
                    }
                    snapshots.append(MLXArray(snapshot))
                }
                let result = pair([w, s, b])
                guard result.count == 2 else { return nil }
                try checkedEval(result)
                entries[id] = result
            }
            return MatrixBank(k: k, n: n, stream: stream, entries: entries, snapshots: snapshots)
        }

        /// One immutable table per projection family across all prepared widths.
        static func sharedBank(_ blocks: [Qwen35SparseMoeBlock], down: Bool) -> MatrixBank? {
            guard flagOn("DARKBLOOM_QWEN4_WIDE_SHARED_FRAGMENTS"), verifiedOrder() else { return nil }
            var all = [(QuantizedLinear, MLXArray)]()
            for block in blocks {
                let expert = block.sharedExpert
                let layers: [Linear] = down ? [expert.downProj] : [expert.gateProj, expert.upProj]
                for layer in layers {
                    guard let q = layer as? QuantizedLinear,
                        ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
                        let bias = q.biases else { return nil }
                    all.append((q, bias))
                }
            }
            return try? withError { fault -> MatrixBank? in
                let result = try pack(all, k: down ? 512 : 2048, n: down ? 2048 : 512, group: 128)
                try fault.check()
                return result
            }
        }

        struct Plan {
            let bank: MatrixBank
            let w: Int
            let prep: Launch
            let fromSums: Launch
            let project: Launch
            var direct: Launch? = nil
            /// `shared`: this x already packed for another projection (`widePacked`).
            func apply(_ a: [MLXArray], sums: MLXArray? = nil, packed shared: [MLXArray]? = nil) -> [MLXArray]? {
                guard a.count == 4, bank.stream == .default,
                    a[0].dtype == .bfloat16, a[0].shape == [1, w, bank.k],
                    let id = MatrixBank.key(a[1], a[2], a[3]), let table = bank.entries[id]
                else {
                    Qwen4ExpLaunchLog.eager("fragments", w) { "\(bank.k)x\(bank.n) missed" }
                    return nil
                }
                Qwen4ExpLaunchLog.eager("fragments", w) { "\(bank.k)x\(bank.n) serving" }
                let packed: [MLXArray]
                if let shared, MatrixBank.packedFits(shared, w: w, k: bank.k) {
                    packed = shared
                } else if let sums, sums.size == bank.k * w / 8, sums.dtype == .float32 {
                    if let direct {
                        let out = direct([a[0], table[0], table[1], sums])
                        if out.count == 1 { return out }
                    }
                    packed = fromSums([a[0], sums])
                } else {
                    packed = prep([a[0]])
                }
                guard packed.count == 2 else { return nil }
                let y = project([packed[0], table[0], table[1], packed[1]])
                return y.count == 1 ? y : nil
            }
        }

        func plan(_ w: Int, p: Int, q: Int, four: Bool = false) -> Plan? {
            guard w > 0, w <= 128, p >= 1, q >= 1, p * q <= 4, w % (8 * p) == 0, n % (8 * q) == 0
            else { return nil }
            let prepare = Self.activationPack.prepare(
                template: [("K", k)], grid: (w * k / 8, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[w * k / 2], [w * k / 8]], outputDTypes: [.uint32, .float32])
            let fromSums = Self.activationUsingSums.prepare(
                template: [("K", k)], grid: (w * k / 8, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[w * k / 2], [w * k / 8]], outputDTypes: [.uint32, .float32])
            let groups = four ? 4 : 8
            guard !expanded || !four else { return nil }
            let kernel = expanded ? Self.expandedDot : (four ? Self.fourDot : Self.dot)
            let project = kernel.prepare(
                template: [("K", k), ("N", n), ("W", w), ("P", p), ("Q", q)],
                grid: (32, groups, (w / (8 * p)) * (n / (8 * q))), threadGroup: (32, groups, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
            return Plan(bank: self, w: w, prep: prepare, fromSums: fromSums, project: project)
        }

        // Test the FP32 dot operation before applying any scaling or BF16
        // narrowing. Include cancellation and exponent gaps, not just
        // normally distributed inputs. A different accumulation order
        // disables this family even if final BF16 rounding hides it.
        static let checkDot = MLXFast.metalKernel(
            name: "qwen4_fragment_order", inputNames: ["seed"], outputNames: ["diff"],
            source: """
                const uint lane = thread_index_in_simdgroup;
                const uint r = ((lane/4)&4)+((lane/2)%4);
                const uint c = ((lane/4)&2)*2+(lane%2)*2;
                const uint g = thread_position_in_grid.x/32u;
                const uint v = g + seed[0];
                using Mat = simdgroup_matrix<float,8,8>;
                Mat A, B, D;
                for (uint t=0; t<2; ++t) {
                    A.thread_elements()[t] = q8_probe_x(v,r,c+t);
                    B.thread_elements()[t] = q8_probe_w(v,r,c+t);
                }
                simdgroup_multiply_accumulate(D,A,B,make_filled_simdgroup_matrix<float,8,8>(0.0f));
                uint bad = 0;
                for (uint t=0; t<2; ++t) {
                    float expected = 0;
                    for (uint h=0; h<8; ++h)
                        expected += q8_probe_x(v,r,h) * q8_probe_w(v,h,c+t);
                    bad |= as_type<uint>(expected) ^ as_type<uint>(D.thread_elements()[t]);
                }
                diff[thread_position_in_grid.x] = bad;
                """, header: """
                #include <metal_simdgroup_matrix>
                using namespace metal;
                inline uint q8_probe_bits(uint u) {
                    u ^= u >> 16;
                    u *= 0x85ebca6bu;
                    u ^= u >> 13;
                    return u;
                }
                inline float q8_probe_x(uint v, uint i, uint h) {
                    if (v < 64) {
                        if (h == v / 8) return 67108864.0f;
                        if (h == v % 8) return -67108864.0f;
                        return h == i ? 1.0f : 0.0f;
                    }
                    const uint b = q8_probe_bits(v*64u+i*8u+h);
                    const uint e = 127u - ((b>>9) % (v%2 == 0 ? 13u : 93u));
                    return as_type<float>((b & 0x807f0000u) | (e << 23));
                }
                inline float q8_probe_w(uint v, uint h, uint j) {
                    if (v < 64) return 1.0f;
                    return float(q8_probe_bits(v*467u+h*8u+j) & 255u);
                }
                """, ensureRowContiguous: true)

        static func verifiedOrder() -> Bool {
            (try? withError { error -> Bool in
                let count = 8192 * 32
                let call = checkDot.prepare(
                    template: [], grid: (count, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[count]], outputDTypes: [.uint32])
                guard let diffs = call([MLXArray([UInt32(0)])]).first else { return false }
                let any = diffs.max()
                try checkedEval(any)
                try error.check()
                return any.item(UInt32.self) == 0
            }) ?? false
        }

        static let layout = """
            using namespace metal;
            inline uint matrix_pair_lane(uint i, uint j) {
                return ((i & 4u) << 2) | ((i & 3u) << 1) | ((j & 2u) << 2) | (j & 1u);
            }
            """
        // Adjacent bytes of a word are two different K lanes of the
        // same weight row. The second halfword is the neighboring row.
        static let weightPack = MLXFast.metalKernel(
            name: "qwen4_q8_frag_weights", inputNames: ["w", "sc", "bi"],
            outputNames: ["packed", "coeff"], source: """
                const uint t = thread_position_in_grid.x;
                const uint row = 2u * (t / (K / 16));
                const uint group = t / 4u % (K / 64);
                const uint h = t % 4u;
                const uint tile = (row / 8u) * (K / 64) + group;
                // Only the HC up projection stores the four streams together.
                const uint start = K == 256 ? (row % 4u) * 2048u + row / 4u : row;
                const uint step = K == 256 ? 2048u : 1u;
                const uint base = start * (K / 4) + (t % (K / 16)) * 4u;
                const uint4 a = *(const device uint4*)(w + base);
                const uint4 b = *(const device uint4*)(w + base + step * (K / 4));
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    const uint shift = 8 * (r % 4u);
                    const uint lo = ((a[r/4] >> shift) & 255u) | (((a[2+r/4] >> shift) & 255u) << 8);
                    const uint hi = ((b[r/4] >> shift) & 255u) | (((b[2+r/4] >> shift) & 255u) << 8);
                    const uint lane = matrix_pair_lane(r, row % 8u / 2u);
                    packed[((tile * 2u + h/2u) * 32u + lane) * 2u + h%2u] = lo | (hi << 16);
                }
                if (h == 0u) {
                    for (uint i = 0u; i < 2u; ++i) {
                        // Duplicate a shared expert's 128-channel factors across
                        // adjacent 64-channel panels, preserving their original bits.
                        const uint m = (start + i * step) * (K / G) + group / (G / 64);
                        coeff[tile * 8u + row%8u + i] = as_type<uint>(bfloat2(sc[m], bi[m]));
                    }
                }
                """, header: layout, ensureRowContiguous: true)

        static let activationSource = """
                const uint u = thread_position_in_grid.x;
                const uint token = u / (K / 8);
                const uint block = u / 8u % (K / 64);
                const uint row = token % 8u;
                const uint tile = ((token/8u * (K / 64) + block)*2u + (u/4u)%2u);
                const uint4 v = *(const device uint4*)(x + u*8u);
                #if defined(Q4_HAVE_SUM8)
                const float s = prior[u];
                #else
                float s = 0;
                #endif
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = matrix_pair_lane(row, i);
                    pairs[(tile * 32u + d)*4u + u%4u] = v[i];
                #if !defined(Q4_HAVE_SUM8)
                    const float2 h = float2(as_type<bfloat2>(v[i]));
                    s += h.x;
                    s += h.y;
                #endif
                }
                sums[(tile * 8u + row)*4u + u%4u] = s;
                """
        static let activationPack = MLXFast.metalKernel(
            name: "qwen4_q8_frag_activations", inputNames: ["x"], outputNames: ["pairs", "sums"],
            source: activationSource, header: layout, ensureRowContiguous: true)
        static let activationUsingSums = MLXFast.metalKernel(
            name: "qwen4_q8_frag_from_sums", inputNames: ["x", "prior"], outputNames: ["pairs", "sums"],
            source: activationSource, header: layout + "\n#define Q4_HAVE_SUM8 1\n", ensureRowContiguous: true)

        static let dotSource = """
                // One SIMD group covers four or eight adjacent scalar lanes.
                #if defined(Q8_FOUR_GROUPS)
                    constexpr int Seg = 2, Groups = 4;
                    static_assert(P*Q<=4, "one writer per tile");
                #else
                    constexpr int Seg = 1, Groups = 8;
                #endif
                static_assert(W%(8*P)==0 && N%(8*Q)==0 && P*Q<=4 && K%256==0, "layout");
                constexpr int Out = P*Q;
                const uint lane = thread_index_in_simdgroup;
                const uint sid = simdgroup_index_in_threadgroup;
                #if defined(HC_DOWN_FRAGMENTS)
                    // Keep the four injection rows on their original four-column path.
                    // The remaining groups consume normalized input without transposing it.
                    #if defined(HC_SPLIT_INJECTION)
                    constexpr bool SPLIT_INJECT = true;
                    #else
                    constexpr bool SPLIT_INJECT = false;
                    #endif
                    constexpr uint injectGroups = SPLIT_INJECT ? W/2 : (W+31)/32;
                    const uint group = threadgroup_position_in_grid.y;
                    if (group < injectGroups) {
                        if (SPLIT_INJECT) {
                            // Each SIMD group finishes one projection for one token.
                            const uint task = group * 8u + sid;
                            hc_lane_project<T,4,256,1,1>(x, inject_w, inject_s, inject_b,
                                combined, act, sums, act_sums, task % 4u, task / 4u, lane);
                            return;
                        }
                        const uint t = (group*8u + sid)*4u;
                        if (t < W) {
                            hc_lane_project<T,4,256,4,4>(x, inject_w, inject_s, inject_b,
                                combined, act, sums, act_sums, 0u, t, lane);
                        }
                        return;
                    }
                    const uint id = group - injectGroups;
                #elif defined(Q8_GATE_UP)
                    static_assert(K==2048 && N==1024 && Q%2==0 && W%Groups==0, "shared layout");
                    const uint idx = threadgroup_position_in_grid.z;
                    if (idx < W/Groups) {
                        const uint token = idx*Groups + sid;
                        float logit[4] = {};
                        qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
                            raw + token * 2048u, w_l, s_l, b_l, 0, lane, logit);
                        const float r = simd_sum(logit[0]);
                        if (lane == 0) yl[token] = T(r);
                        return;
                    }
                    const uint id = idx - W/Groups;
                #else
                    const uint id = threadgroup_position_in_grid.z;
                #endif
                const uint xi = (id%(W/(8*P)))*P;
                const uint panel = (id/(W/(8*P)))*Q;
                #if defined(Q8_ALL_QSA)
                    // Each output panel lies wholly in a single bank. Select
                    // its local address before doing the usual projection.
                    static_assert(N==9344 && K==2048 && 16%Q==0, "QSA layout");
                    const uint wi = panel >= 1152 ? panel-1152 : panel >= 1088 ? panel-1088 : panel >= 1024 ? panel-1024 : panel;
                    const device uint *w = panel >= 1152 ? iw : panel >= 1088 ? vw : panel >= 1024 ? kw : qw;
                    const device uint *params = panel >= 1152 ? ip : panel >= 1088 ? vp : panel >= 1024 ? kp : qp;
                #elif defined(Q8_GATE_UP)
                    const uint wi = panel/2;
                #else
                    const uint wi = panel;
                #endif
                const uint i = ((lane/4)&4)+((lane/2)%4);
                const uint j = ((lane/4)&2)*2+(lane%2)*2;
                using Mat = simdgroup_matrix<float,8,8>;
                float2 acc[Out][4*Seg] = {};
                #pragma clang loop unroll(disable)
                for (uint k=0; k<K/64; k+=4u) {
                    uint4 aa[P][Seg];
                    float4 sm[P][Seg], coeff[Q];
                    #if defined(Q8_EXPANDED)
                        uint4 bb[Q][Seg];
                    #else
                        uint2 bb[Q][Seg];
                    #endif
                    #pragma clang loop unroll(full)
                    for (int u=0; u<P; ++u) {
                        #if defined(HC_DOWN_FRAGMENTS)
                            const uint token = (xi+u)*8u+i;
                            const uint base = token*K+k*64u+sid*32u;
                            _Pragma("clang loop unroll(full)")
                            for (uint r=0; r<4; r++) aa[u][0][r] = *(const device uint*)(x+base+r*8u+j);
                            sm[u][0] = *(const device float4*)(sums+base/8u);
                        #else
                            _Pragma("clang loop unroll(full)")
                            for (int g=0; g<Seg; ++g) {
                            #if defined(Q8_RAW_GDN)
                                const uint base = ((xi+u)*8u+i)*K+k*64u+(sid*Seg+g)*32u;
                                _Pragma("clang loop unroll(full)")
                                for (uint r=0; r<4; r++) aa[u][g][r] = *(const device uint*)(x+base+r*8u+j);
                                sm[u][g] = *(const device float4*)(sums+base/8u);
                            #else
                                const uint a = ((xi+u)*(K/64)+k)*2u+sid*Seg+g;
                                aa[u][g] = *(const device uint4*)(x+(a*32u+lane)*4u);
                                sm[u][g] = *(const device float4*)(sums+(a*8u+i)*4u);
                            #endif
                            }
                        #endif
                    }
                    #pragma clang loop unroll(full)
                    for (int v=0; v<Q; ++v) {
                        #if defined(Q8_GATE_UP)
                            const uint b = ((wi+v/2)*(K/64)+k)*2u+sid*Seg;
                            const device uint *w = (v%2 == 0) ? wg : wu;
                            const device uint *params = (v%2 == 0) ? pg : pu;
                        #else
                            const uint b = ((wi+v)*(K/64)+k)*2u+sid*Seg;
                        #endif
                        _Pragma("clang loop unroll(full)")
                        for (int g=0; g<Seg; ++g)
                            #if defined(Q8_EXPANDED)
                                bb[v][g] = *(const device uint4*)(w+((b+g)*32u+lane)*4u);
                            #else
                                bb[v][g] = *(const device uint2*)(w+((b+g)*32u+lane)*2u);
                            #endif
                        coeff[v] = float4(as_type<bfloat4>(*(const device uint2*)(params+(b/2u)*8u+j)));
                    }
                    #pragma clang loop unroll(full)
                    for (int r=0; r<4*Seg; ++r) {
                        Mat A[P], B[Q];
                        #pragma clang loop unroll(full)
                        for (int u=0; u<P; ++u) {
                            const float2 ax = float2(as_type<bfloat2>(aa[u][r/4][r%4]));
                            A[u].thread_elements()[0] = ax.x;
                            A[u].thread_elements()[1] = ax.y;
                        }
                        #pragma clang loop unroll(full)
                        for (int v=0; v<Q; ++v) {
                            #if defined(Q8_EXPANDED)
                                const float2 wv = float2(as_type<bfloat2>(bb[v][r/4][r%4]));
                            #else
                                const uint bits = (bb[v][r/4][(r%4)/2] >> ((r%2)*8)) & 0x00ff00ffu;
                                const float2 wv = float2(as_type<half2>(bits | 0x64006400u) - half(1024));
                            #endif
                            B[v].thread_elements()[0] = wv.x;
                            B[v].thread_elements()[1] = wv.y;
                        }
                        #pragma clang loop unroll(full)
                        for (int u=0; u<P; ++u) {
                            #pragma clang loop unroll(full)
                            for (int v=0; v<Q; ++v) {
                                Mat D;
                                simdgroup_multiply_accumulate(D,A[u],B[v],make_filled_simdgroup_matrix<float,8,8>(0.0f));
                                const float2 part = float2(D.thread_elements()[0],D.thread_elements()[1]);
                                acc[u*Q+v][r] += coeff[v].xz*part + sm[u][r/4][r%4]*coeff[v].yw;
                            }
                        }
                    }
                }
                // First two stages of the original butterfly in registers, then
                // combine groups in lane order. One unique writer per output pair.
                threadgroup float2 parts[Groups*Out*32];
                #pragma clang loop unroll(full)
                for (int r=0; r<Out; ++r) {
                    const float2 lo = acc[r][0] + acc[r][1];
                    const float2 hi = acc[r][2] + acc[r][3];
                    #if defined(Q8_FOUR_GROUPS)
                        const float2 next = (acc[r][4]+acc[r][5]) + (acc[r][6]+acc[r][7]);
                        parts[(sid*Out+r)*32+lane] = (lo+hi)+next;
                    #else
                        parts[(sid*Out+r)*32+lane] = lo+hi;
                    #endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #if defined(Q8_GATE_UP)
                if (sid < Out/2) {
                    bfloat2 outputs[2];
                    _Pragma("clang loop unroll(full)")
                    for (int u=0; u<2; ++u) {
                        float2 a[Groups];
                        _Pragma("clang loop unroll(full)")
                        for (int g=0; g<Groups; ++g) a[g]=parts[(g*Out+2*sid+u)*32+lane];
                        #if defined(Q8_FOUR_GROUPS)
                            outputs[u] = bfloat2((a[0]+a[1])+(a[2]+a[3]));
                        #else
                            outputs[u] = bfloat2(((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7])));
                        #endif
                    }
                    const uint row = (xi+(2*sid)/Q)*8u+i;
                    const uint col = (wi+(2*sid%Q)/2)*8u+j;
                    const bfloat2 g = outputs[0];
                    const bfloat2 sv = bfloat2(Qwen4SharedSigmoid()(g.x), Qwen4SharedSigmoid()(g.y));
                    const bfloat2 gv = g*sv;
                    *(device bfloat2*)(y+row*512+col) = gv*outputs[1];
                }
                #else
                if (sid<Out) {
                    float2 a[Groups];
                    #pragma clang loop unroll(full)
                    for (int g=0; g<Groups; g++) a[g] = parts[(g*Out+sid)*32+lane];
                    #if defined(Q8_FOUR_GROUPS)
                        const float2 lo = a[0]+a[1], hi = a[2]+a[3];
                    #else
                        const float2 lo = (a[0]+a[1]) + (a[2]+a[3]);
                        const float2 hi = (a[4]+a[5]) + (a[6]+a[7]);
                    #endif
                    const uint row = (xi+sid/Q)*8u+i;
                    const uint col = (wi+sid%Q)*8u+j;
                    #if defined(HC_DOWN_FRAGMENTS)
                        const bfloat2 value = bfloat2(lo+hi);
                        *(device bfloat2*)(combined+row*260u+col) = value;
                        const bfloat2 activated = bfloat2(hca_activate(value.x), hca_activate(value.y));
                        *(device bfloat2*)(act+row*N+col) = activated;
                        // The four lanes for one output row differ in bits zero and three.
                        // Accumulate eight rounded activations in the original column order.
                        float sm = 0;
                        _Pragma("clang loop unroll(full)")
                        for (uint part=0; part<4; part++) {
                            const uint index = (lane&22u) | (part&1u) | ((part&2u)<<2u);
                            const uint bits = simd_shuffle(as_type<uint>(activated), ushort(index));
                            const bfloat2 v = as_type<bfloat2>(bits);
                            sm += float(v.x);
                            sm += float(v.y);
                        }
                        if (j==0u) act_sums[row*32u+col/8u] = sm;
                    #elif defined(Q8_ORDERED_MIX)
                        const bfloat2 vals = bfloat2(lo+hi);
                        const bfloat scale = DedupSharedSigmoid()(gate[row]);
                        const bfloat2 weighted = bfloat2(scale) * vals;
                        bfloat2 mixed = bfloat2(bfloat(0.0f));
                        _Pragma("clang loop unroll(full)")
                        for (uint slot = 0; slot < 8u; ++slot) {
                            const auto ix = (row*8u+slot)*2048u+col;
                            const bfloat2 value = *(const device bfloat2*)(yp+ix);
                            mixed = bfloat2(float2(mixed) + float2(value));
                        }
                        *(device bfloat2*)(y+row*2048u+col) = mixed + weighted;
                    #elif defined(Q8_ALL_QSA)
                        device bfloat *y = panel >= 1152 ? index_keys : panel >= 1088 ? values : panel >= 1024 ? keys : queries;
                        const uint stride = panel >= 1152 ? 128 : panel >= 1024 ? 512 : 8192;
                        *(device bfloat2*)(y+row*stride+col) = bfloat2(lo+hi);
                    #else
                        *(device bfloat2*)(y+row*N+col) = bfloat2(lo+hi);
                    #endif
                }
                #endif
                """

        // The GDN output already comes with the sums for each eight
        // adjacent activations. Read the BF16 pairs in their native layout.
        static func rawGDN(_ w: Int, expanded: Bool, narrow: Bool = false) -> Launch {
            let groups = w == 104 && !expanded ? 4 : 8
            let p = w % 16 == 0 ? 2 : (w == 24 ? 3 : 1)
            let q = p == 3 ? 1 : (expanded && !narrow && w == 104 ? 4 : 2)
            let kernel = MLXFast.metalKernel(
                name: "qwen4_q8_gdn_rows_\(groups)_\(expanded ? 1 : 0)", inputNames: ["x", "w", "params", "sums"],
                outputNames: ["y"], source: dotSource,
                header: "#include <metal_simdgroup_matrix>\nusing namespace metal;\n#define Q8_RAW_GDN 1\n"
                    + (groups == 4 ? "#define Q8_FOUR_GROUPS 1\n" : "")
                    + (expanded ? "#define Q8_EXPANDED 1\n" : ""),
                ensureRowContiguous: true)
            return kernel.prepare(
                template: [("K", 4096), ("N", 2048), ("W", w), ("P", p), ("Q", q)],
                grid: (32, groups, (w / (8 * p)) * (2048 / (8 * q))), threadGroup: (32, groups, 1),
                outputShapes: [[1, w, 2048]], outputDTypes: [.bfloat16])
        }

        static let expandedDot = MLXFast.metalKernel(
            name: "qwen4_q8_frag_expanded", inputNames: ["x", "w", "params", "sums"],
            outputNames: ["y"], source: dotSource,
            header: "#include <metal_simdgroup_matrix>\n#define Q8_EXPANDED 1\nusing namespace metal;\n",
            ensureRowContiguous: true)

        static let fourDot = MLXFast.metalKernel(
            name: "qwen4_q8_frag_four", inputNames: ["x", "w", "params", "sums"],
            outputNames: ["y"], source: dotSource, header: "#include <metal_simdgroup_matrix>\n#define Q8_FOUR_GROUPS 1\nusing namespace metal;\n",
            ensureRowContiguous: true)

        static func allQSAKernel(_ four: Bool, expanded: Bool = false) -> MLXFast.MLXFastKernel {
            let header = "#include <metal_simdgroup_matrix>\n#define Q8_ALL_QSA 1\nusing namespace metal;\n"
                + (expanded ? "#define Q8_EXPANDED 1\n" : "")
            return MLXFast.metalKernel(
                name: expanded ? "qwen4_q8_all_qsa_expanded" : (four ? "qwen4_q8_all_qsa_four" : "qwen4_q8_all_qsa"),
                inputNames: ["x", "sums", "qw", "qp", "kw", "kp", "vw", "vp", "iw", "ip"],
                outputNames: ["queries", "keys", "values", "index_keys"], source: dotSource,
                header: four ? header + "#define Q8_FOUR_GROUPS 1\n" : header, ensureRowContiguous: true)
        }
        static let dot = MLXFast.metalKernel(
            name: "qwen4_q8_frag_dot", inputNames: ["x", "w", "params", "sums"],
            outputNames: ["y"], source: dotSource, header: "#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
            ensureRowContiguous: true)
    }

    struct SumPair {
        let first: MLXFast.MLXFastKernel.Launch
        let second: MLXFast.MLXFastKernel.Launch
        var tiled: (launch: MLXFast.MLXFastKernel.Launch, bank: AffineTable)?

        var matrix: MatrixBank.Plan?
        /// GDN out_proj only: the same dot reading x in its own layout with the GDN
        /// step's eight-column sums (no activation repack). Same table as `matrix`.
        var rawGDN: MLXFast.MLXFastKernel.Launch?
        private func note(_ kernel: String, _ a: [MLXArray]) {
            Qwen4ExpServedLog.note(.q8, kernel, (a[0].dim(2), a[1].dim(0), a[0].dim(1)))
        }

        func project(_ a: [MLXArray], sums: MLXArray, packed: [MLXArray]? = nil) -> [MLXArray] {
            if let raw = rawGDN, let plan = matrix, a.count == 4, plan.bank.stream == .default,
                a[0].dtype == .bfloat16, a[0].shape == [1, plan.w, plan.bank.k],
                sums.dtype == .float32, sums.size == plan.w * plan.bank.k / 8,
                let id = MatrixBank.key(a[1], a[2], a[3]), let table = plan.bank.entries[id],
                table.count == 2, table[0].size == plan.bank.n * plan.bank.k / 4
            {
                let y = raw([a[0], table[0], table[1], sums])
                if y.count == 1 { note("raw gdn", a); return y }
            }
            if let y = matrix?.apply(a, sums: sums, packed: packed) { note("fragments", a); return y }
            if let tiled, let table = tiled.bank.lookup(a[2], a[3]) {
                let y = tiled.launch([a[0], a[1], table, sums])
                if y.count == 1 { note("tiled sums", a); return y }
            }
            note("sums", a)
            return second(a + [sums])
        }

        func callAsFunction(_ a: [MLXArray], packed: [MLXArray]? = nil) -> [MLXArray] {
            if let y = matrix?.apply(a, packed: packed) { note("fragments", a); return y }
            let m = first([a[0]])
            guard m.count == 1 else { return [] }
            return project(a, sums: m[0])
        }
    }

    private static let sum8 = MLXFast.metalKernel(
        name: "qwen4_wide_q8_sum8", inputNames: ["x"], outputNames: ["sums"],
        source: """
            const uint j = thread_position_in_grid.x;
            const uint4 p = *(const device uint4*)(x + 8u * j);
            const float4 a = float4(as_type<vec<T,4>>(p.xy));
            const float4 b = float4(as_type<vec<T,4>>(p.zw));
            float s = 0;
            for (int i = 0; i < 4; ++i) s += a[i];
            for (int i = 0; i < 4; ++i) s += b[i];
            sums[j] = s;
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let sum8ProjectionSource = """
            const uint group = threadgroup_position_in_grid.y;
            // In a stripe every SIMD group consumes the same four
            // tokens, but owns a different eight-row output tile.
            // In a mixed group, each pair consumes the same eight
            // weight rows for two adjacent tiles of four input tokens.
            const uint local = simdgroup_index_in_threadgroup;
            const uint sg = STRIPE == 2 ? (group % uint(PARTS)) * 2u + (local & 1u)
                : STRIPE ? group % uint(PARTS)
                : (group % uint(PARTS)) * uint(SG) + simdgroup_index_in_threadgroup;
            // If the last row tile is partial,
            // slide the entire read left and mask the overlapping stores.
            // This avoids clamping every row in every iteration of K.
            constexpr uint R = uint(ROWS), PAD = R == 4u ? 16u : 32u;
            static_assert(K % 256 == 0 && ROWS * TOKENS <= PAD && ROWS > 0, "tile");
            const uint block = group / uint(PARTS);
            const uint r0 = STRIPE == 2 ? (block * uint(SG / 2) + (local >> 1)) * R
                : STRIPE ? (block * uint(SG) + simdgroup_index_in_threadgroup) * R
                : block * R;
            const uint read0 = min(r0, uint(N) - R);
            const uint t0 = sg * uint(TOKENS), lane = thread_index_in_simdgroup;
            float acc[PAD] = {};
            #pragma clang loop unroll(disable)
            for (uint k = 0; k < uint(K); k += 256u) {
              const uint col = k + lane * 8u;
            #if defined(QWEN4_Q8_GROUP_COEFF)
              static_assert(ROWS == 8 && STRIPE && N % 8 == 0, "affine tile");
              const uint bloc = (read0 * uint(K) + k * 8u) >> 6u;
            #endif
              float4 u[TOKENS], v[TOKENS];
              float sm[TOKENS];
              _Pragma("clang loop unroll(full)")
              for (uint t = 0; t < uint(TOKENS); ++t) {
                const uint off = (t0 + t) * uint(K) + col;
                const uint4 pk = *(const device uint4*)(x + off);
                u[t] = float4(as_type<vec<T,4>>(pk.xy));
                v[t] = float4(as_type<vec<T,4>>(pk.zw));
                sm[t] = sums[off >> 3u];
              }
              _Pragma("clang loop unroll(full)")
              for (uint r = 0; r < R; ++r) {
                const uint off = (read0 + r) * uint(K) + col;
                const uint2 pw = uint2(*(const device packed_uint2*)(w + (off >> 2u)));
                const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                const float4 lo(float(ev.x), float(od.x), float(ev.y), float(od.y));
                const float4 hi(float(ev.z), float(od.z), float(ev.w), float(od.w));
            #if defined(QWEN4_Q8_GROUP_COEFF)
                const uint coeff = params[bloc + 4u * r + (lane >> 3u)];
                const float2 metadata = float2(as_type<vec<T,2>>(coeff));
                const float sc = metadata.x, bi = metadata.y;
            #else
                const float sc = float(scales[off >> 6u]), bi = float(biases[off >> 6u]);
            #endif
                _Pragma("clang loop unroll(full)")
                for (uint t = 0; t < uint(TOKENS); ++t) {
                  float q = 0;
                  for (int j = 0; j < 4; ++j) q += u[t][j] * lo[j];
                  for (int j = 0; j < 4; ++j) q += v[t][j] * hi[j];
                  acc[t * R + r] += sc * q + sm[t] * bi;
                }
              }
            }
            // The unused suffix of the butterfly contains only zeros.
            constexpr bool dual = K == 2048 && N >= 8192 && ROWS == 8 && TOKENS == 4;
            const float val = WQ8LaneHalve<PAD, 1, dual>::run(acc, lane);
            const uint rr = read0 + lane % R;
            if (lane < uint(TOKENS) * R && rr >= r0) y[(t0 + lane / R) * uint(N) + rr] = T(val);
            """
    private static let useSum8 = MLXFast.metalKernel(
        name: "qwen4_wide_q8_use_sum8",
        inputNames: ["x", "w", "scales", "biases", "sums"], outputNames: ["y"],
        source: sum8ProjectionSource, header: wideQ8PairHeader, ensureRowContiguous: true)
    private static let useSum8Tiled = MLXFast.metalKernel(
        name: "qwen4_wide_q8_use_sum8_tiled",
        inputNames: ["x", "w", "params", "sums"], outputNames: ["y"],
        source: sum8ProjectionSource,
        header: wideQ8PairHeader + "\n#define QWEN4_Q8_GROUP_COEFF 1\n", ensureRowContiguous: true)

    static func makeSumPair(
        w: Int, k: Int, n: Int, r: Int, t: Int, sg: Int, striped: Bool = false,
        mixed: Bool = false, tiled: AffineTable? = nil, fallback: SumPair? = nil
    ) -> SumPair? {
        if tiled != nil, !striped || r != 8 || fallback == nil { return nil }
        if mixed && (striped || sg < 2 || sg % 2 != 0) { return nil }
        let span = mixed ? 2 * t : (striped ? t : sg * t)
        let tileRows = mixed ? sg / 2 : (striped ? sg : 1)
        guard w % span == 0, tileRows == 1 || n % (r * tileRows) == 0 else { return nil }
        let tiles = (n + r - 1) / r
        let first = sum8.prepare(
                template: [("T", DType.bfloat16)], grid: (w * k / 8, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[w, k / 8]], outputDTypes: [.float32])
        let projection = (tiled == nil ? useSum8 : useSum8Tiled).prepare(
                template: [("T", DType.bfloat16), ("K", k), ("N", n),
                    ("ROWS", r), ("TOKENS", t), ("PARTS", w / span), ("SG", sg),
                    ("STRIPE", mixed ? 2 : (striped ? 1 : 0))],
                grid: (32, (w / t) * tiles, 1), threadGroup: (32, sg, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
        if let tiled, var prior = fallback {
            prior.tiled = (projection, tiled)
            return prior
        }
        return SumPair(first: first, second: projection)
    }

    static func sumCandidate(
        w: Int, k: Int, n: Int, all: [(QuantizedLinear, MLXArray)], reference: MLXFast.MLXFastKernel.Launch,
        table: AffineTable? = nil, matrix: MatrixBank? = nil, expanded: MatrixBank? = nil
    ) -> SumPair? {
        guard flagOn("DARKBLOOM_QWEN4_WIDE_Q8_SUM8"), n >= 2048, n % 8 == 0, n <= 65536,
            k == 2048 || k == 4096 else { return nil }
        // Keep scalar inference out of the overloaded MLX expression on Swift 6.3.
        let scales: [Float] = [0.125, 1.0, 4.0]
        var xs: [MLXArray] = []
        for i in 0 ..< 3 {
            let seed: Int = 0x5355_0000 + k + n + i
            let key = MLXRandom.key(UInt64(seed))
            let sample: MLXArray = MLXRandom.normal([1, w, k], key: key)
            let scaled: MLXArray = sample * scales[i]
            xs.append(scaled.asType(.bfloat16))
        }
        func args(_ i: Int) -> [MLXArray] {
            let b = all[i % all.count]
            return [xs[i % xs.count], b.0.weight, b.0.scales, b.1]
        }
        // Compare every tile to the original projection for correctness,
        // and time against the best qualified implementation on this device.
        func improves(_ pair: SumPair, over prior: SumPair?, label: String, full: Bool = false) -> Bool {
            return (try? withError { fault -> Bool in
                for i in all.indices {
                    let a = args(i)
                    let r = reference(a), y = pair(a)
                    guard r.count == 1, y.count == 1 else { return false }
                    let same = arrayEqual(r[0].view(dtype: .uint16), y[0].view(dtype: .uint16))
                    try checkedEval(same); try fault.check()
                    if !same.item(Bool.self) { return false }
                    if let plan = pair.matrix {
                        guard let sums = pair.first([a[0]]).first,
                            let viaSums = plan.apply(a, sums: sums)?.first else { return false }
                        let reused = arrayEqual(r[0].view(dtype: .uint16), viaSums.view(dtype: .uint16))
                        try checkedEval(reused); try fault.check()
                        if !reused.item(Bool.self) { return false }
                    }
                }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    label, outputs: 4,
                    timeGraphConstruction: false, trials: full ? 20 : 12, cutoff: full ? 0.993 : (prior == nil ? 0.99 : 0.985)
                ) { alt, i in
                    var ys = [MLXArray]()
                    for j in 0 ..< 4 {
                        let a = args(i * 4 + j)
                        if alt {
                            ys += pair(a)
                        } else if let prior {
                            ys += prior(a)
                        } else {
                            ys += reference(a)
                        }
                    }
                    return ys
                }
            }) ?? false
        }
        let t = w == 96 ? 6 : 4
        let r = t == 6 ? 5 : (w <= 32 && k == 4096 ? 4 : (w == 104 && k == 2048 ? 8 : 7))
        let sg = t == 6 ? 4 : (w == 64 ? 8 : 2)
        let label = "wide Q8 sums\(w) \(k)x\(n)"
        var best: SumPair?
        if let p = makeSumPair(w: w, k: k, n: n, r: r, t: t, sg: sg),
            improves(p, over: nil, label: label)
        {
            best = p
        }
        // Eight rows by four tokens uses every output lane. A shorter
        // activation tile saves registers, at the cost of more weight reads
        // than six tokens. Pick the balance per input and output width.
        if flagOn("DARKBLOOM_QWEN4_WIDE_Q8_FULL_TILE"), r != 8 {
            let groups = w == 24 || w == 104 || (w == 32 && k == 4096) ? 2 : 8
            if let p = makeSumPair(w: w, k: k, n: n, r: 8, t: 4, sg: groups),
                improves(p, over: best, label: label + " 8x4")
            {
                best = p
            }
        }
        // Share the activation and precomputed sums across row tiles.
        // Keep the existing choice unless the alternate traversal wins.
        let rowGroups = (w == 128 && n >= 8192) || (w == 104 && n > 8192) ? 8 : 4
        if flagOn("DARKBLOOM_QWEN4_WIDE_Q8_STRIPE"),
            w == 128 || (k == 2048 && (w == 24 || w == 64 || w == 104)),
            let p = makeSumPair(w: w, k: k, n: n, r: 8, t: 4, sg: rowGroups, striped: true),
            improves(p, over: best, label: label + " row stripe")
        {
            best = p
        }
        // Short and non-power-of-two windows have fewer balanced
        // choices for groups sharing only weights or only activations.
        // Keep a mixed layout only after the normal exact device race.
        if flagOn("DARKBLOOM_QWEN4_WIDE_Q8_MIXED"), k == 2048,
            (w == 104 && n >= 8192) || (w == 24 && n == 8192),
            let p = makeSumPair(
                w: w, k: k, n: n, r: 8, t: 4, sg: w == 24 ? 4 : 8, mixed: true),
            improves(p, over: best, label: label + " mixed stripe")
        {
            best = p
        }
        // Preserve the original reference and the winning fallback. Only
        // the order of the scale and bias reads differs from the striped tile.
        if let table, let prior = best, w == 24 || w == 104 || w == 128,
            let tiled = makeSumPair(
                w: w, k: k, n: n, r: 8, t: 4, sg: rowGroups, striped: true,
                tiled: table, fallback: prior),
            improves(tiled, over: prior, label: label + " affine tile")
        {
            best = tiled
        }
        if let matrix, var candidate = best, matrix.k == k, matrix.n == n {
            let p = w % 16 == 0 ? 2 : (w % 24 == 0 ? 3 : 1)
            let q = p == 3 ? 1 : (w == 104 ? 4 : 2)
            if let plan = matrix.plan(w, p: p, q: q) {
                candidate.matrix = plan
                if improves(candidate, over: best, label: label + " fragments") {
                    best = candidate
                }
            }
            if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRAG_ALT_TILE"), p != 1 || q != 2,
                var alternative = best, let plan = matrix.plan(w, p: 1, q: 2)
            {
                alternative.matrix = plan
                if improves(alternative, over: best, label: label + " fragments p1q2") {
                    best = alternative
                }
            }
            if w == 104, n != 8192, let plan = matrix.plan(w, p: 1, q: 2, four: true) {
                candidate.matrix = plan
                if improves(candidate, over: best, label: label + " four groups") {
                    best = candidate
                }
            }
        }
        // Compare the narrower expanded fragment at the width with 13
        // eight-row blocks. Keep the existing packed and four-group entrants.
        let narrow = w == 104 && flagOn("DARKBLOOM_QWEN4_WIDE_NARROW_EXPANDED")
        if w == 104 || w == 128, let expanded, expanded.expanded, expanded.k == k, expanded.n == n {
            let cols = w == 104 ? (narrow ? [4, 2] : [4]) : [2]
            for q in cols {
                guard var candidate = best,
                    let plan = expanded.plan(w, p: w == 104 ? 1 : 2, q: q)
                else { continue }
                candidate.matrix = plan
                let name = w == 104 && q == 2 ? " narrow expanded bytes" : " expanded bytes"
                if improves(candidate, over: best, label: label + name, full: true) {
                    best = candidate
                }
            }
        }
        if k == 4096, n == 2048, let initial = best?.matrix,
            flagOn("DARKBLOOM_QWEN4_RAW_GDN_ROWS")
        {
            for small in (narrow && initial.bank.expanded ? [false, true] : [false]) {
                guard let prior = best, var trial = prior.matrix else { continue }
                let faster = (try? withError { fault -> Bool in
                    trial.direct = MatrixBank.rawGDN(w, expanded: trial.bank.expanded, narrow: small)
                    let inputs = all.indices.map { args($0) }
                    let sums = inputs.compactMap { prior.first([$0[0]]).first }
                    guard sums.count == inputs.count, !inputs.isEmpty else { return false }
                    for (i, a) in inputs.enumerated() {
                        guard let want = reference(a).first,
                            let got = trial.apply(a, sums: sums[i])?.first else { return false }
                        let same = arrayEqual(want.view(dtype: .uint16), got.view(dtype: .uint16))
                        try checkedEval(same)
                        try fault.check()
                        if !same.item(Bool.self) { return false }
                    }
                    let won = try Qwen4ExpKernelChoice.preferAlternative(
                        label + (small ? " GDN narrow native rows" : " GDN native rows"), outputs: 4,
                        timeGraphConstruction: true, trials: 20, cutoff: 0.993
                    ) { alt, i in
                        (0 ..< 4).flatMap { offset -> [MLXArray] in
                            let j = (4 * i + offset) % inputs.count
                            return alt ? (trial.apply(inputs[j], sums: sums[j]) ?? [])
                                : prior.project(inputs[j], sums: sums[j])
                        }
                    }
                    try fault.check()
                    return won
                }) ?? false
                if faster { best?.matrix = trial }
            }
        }
        return best
    }

    /// The fused GDN input projection of a wide window as [q, k, b, a], [v], [z] (`Qwen4ExpAccelQ8.Plan.apart`), or nil. `late`: z again.
    static func inputParts(
        _ linear: Linear, _ x: MLXArray, checking: Bool
    ) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late?)? {
        guard rows == x.dim(1), x.dim(0) == 1, let (q, qb, k, n) = asQ8(linear) else { return nil }
        return Qwen4ExpAccelQ8.apart(q, qb, x, k: k, n: n, checking: checking)
    }

    /// `packed`: x in the fragment layout, already made for the KVI (`widePacked`).
    static func applyWideQ8(
        _ linear: Linear, _ x: MLXArray, plain: Bool, sums: MLXArray? = nil, packed: [MLXArray]? = nil
    ) -> MLXArray? {
        let w = x.dim(1)
        guard plain, w >= 24, w % 8 == 0, x.dtype == .bfloat16,
            let (q, qb, k, n) = asQ8(linear) else { return nil }
        // Chosen last, against whatever the rest of this function serves.
        if let y = Qwen4ExpSettledQ8.serve(q, qb, x, k: k, n: n) { return y }
        if let y = Qwen4ExpAccelQ8.serve(q, qb, x, k: k, n: n) { return y }
        // A checked fragment plan serves first (`prepareDirectFragments`);
        // any miss falls through to the projection it was checked against.
        if kviFragments, let plan = stateLock.withLock({ q8Direct[q8Key(w, k, n)] }),
            let y = plan.apply([x, q.weight, q.scales, qb], sums: sums, packed: packed)?.first
        {
            return y
        }
        guard let fn = stateLock.withLock({ wideQ8Sets[q8Key(32, k, n)] }) else { return nil }
        if let pair = stateLock.withLock({ q8WithSums[q8Key(w, k, n)] }) {
            let y: [MLXArray]
            if let sums, sums.dtype == .float32, sums.size == w * k / 8 {
                y = pair.project([x, q.weight, q.scales, qb], sums: sums, packed: packed)
            } else {
                y = pair([x, q.weight, q.scales, qb], packed: packed)
            }
            if y.count == 1 { return y[0] }
        }
        if w != 32, let combined = stateLock.withLock({ wideQ8Sets[q8Key(w, k, n)] }) {
            let out = combined([x, q.weight, q.scales, qb])
            if out.count == 1 { return out[0] }
        }
        if w != 32 {
            guard w % 32 == 0 else { return nil }
            var parts = [MLXArray]()
            for start in stride(from: 0, to: w, by: 32) {
                let xs = contiguous(x[0..., start ..< (start + 32), 0...])
                let out = fn([xs, q.weight, q.scales, qb])
                guard out.count == 1 else { return nil }
                parts.append(out[0])
            }
            return concatenated(parts, axis: 1)
        }
        let out = fn([x, q.weight, q.scales, qb])
        return out.count == 1 ? out[0] : nil
    }

    /// `DARKBLOOM_QWEN4_WIDE_QSA_KEY=0` keeps the index key projection in 16-row chunks.
    static let wideQSAKey = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_QSA_KEY")
    static let widePLEValue = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_PLE_VALUE")
    /// The PLE key projection is in the checked set and has its own table. `0`: it
    /// still runs the launches selected for its shape, but misses every table.
    static let widePLEKey = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_PLE_KEY")
    /// 32-row windows race the 8x8 matrix fragments too. `0`: their race runs
    /// before the bank exists, so only the summed projections compete.
    static let wideQ8Fragments32 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_Q8_FRAGMENTS32")

    // Dense attention also needs the raw key used to update its index. Keep
    // three independent destinations and the normal eight-row dot products.
    private static let joinedKeys = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_QSA_KVI")
    private static let joinedKeysSum8 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_QSA_KVI_SUM8")
    private struct KeyEntry {
        let launch: MLXFast.MLXFastKernel.Launch
        let sumLaunch: MLXFast.MLXFastKernel.Launch?
    }
    nonisolated(unsafe) private static var keySet = [Int: KeyEntry]()
    private static let keyKernel = MLXFast.metalKernel(
        name: "qwen4_wide_kvi",
        inputNames: ["x", "kw", "ks", "kb", "vw", "vs", "vb", "iw", "iscl", "ib"],
        outputNames: ["keys", "values", "index_keys"],
        source: """
            const uint ix = threadgroup_position_in_grid.y;
            const uint row = ix / uint(PARTS);
            const uint sg = simdgroup_index_in_threadgroup + (ix % uint(PARTS)) * uint(SG);
            const uint lane = thread_index_in_simdgroup;
            if (row < 64u) {
              wq8_pair_run<T,2048,512,8,4,0,1>(x, kw, ks, kb, keys, row, sg, lane);
            } else if (row < 128u) {
              wq8_pair_run<T,2048,512,8,4,0,1>(x, vw, vs, vb, values, row - 64u, sg, lane);
            } else {
              wq8_pair_run<T,2048,128,8,4,0,1>(x, iw, iscl, ib, index_keys, row - 128u, sg, lane);
            }
            """, header: wideQ8PairHeader, ensureRowContiguous: true)

    private static let keySumsHeader = wideQ8PairHeader + """
template <typename T, int N>
static __attribute__((always_inline)) inline void wq8_kvi_sums_run(
    const device T* x, const device uint* w, const device T* scales, const device T* biases,
    const device float* sums, device T* y, uint tg_y, uint sg, uint lane) {
  constexpr uint K = 2048u, R = 8u, TPG = 4u, WS = 512u, GS = 32u;
  const uint r0 = tg_y * R, t0 = sg * TPG;
  float acc[32] = {};
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < K; k += 256u) {
    const uint col = k + lane * 8u, grp = col >> 6u, wi = col >> 2u;
    float4 uf[4], vf[4];
    float sm[4];
    _Pragma("clang loop unroll(full)") for (uint t = 0u; t < 4u; ++t) {
      const uint off = (t0 + t) * K + col;
      const uint4 pk = *(const device uint4*)(x + off);
      uf[t] = float4(as_type<vec<T, 4>>(pk.xy));
      vf[t] = float4(as_type<vec<T, 4>>(pk.zw));
      sm[t] = sums[off >> 3u];
    }
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) {
      const uint rr = r0 + r, gg = rr * GS + grp;
      const uint2 pw = *(const device uint2*)(w + rr * WS + wi);
      const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const float4 lo(float(ev.x), float(od.x), float(ev.y), float(od.y));
      const float4 hi(float(ev.z), float(od.z), float(ev.w), float(od.w));
      const float sc = float(scales[gg]), bi = float(biases[gg]);
      _Pragma("clang loop unroll(full)") for (uint t = 0u; t < 4u; ++t) {
        float q = 0.0f;
        for (int j = 0; j < 4; ++j) q += uf[t][j] * lo[j];
        for (int j = 0; j < 4; ++j) q += vf[t][j] * hi[j];
        acc[t * 8u + r] += sc * q + sm[t] * bi;
      }
    }
  }
  const float val = WQ8LaneHalve<32, 1>::run(acc, lane);
  y[(t0 + (lane >> 3u)) * uint(N) + r0 + (lane & 7u)] = T(val);
}
"""
    private static let keyKernelSums = MLXFast.metalKernel(
        name: "qwen4_wide_kvi_sums",
        inputNames: ["x", "kw", "ks", "kb", "vw", "vs", "vb", "iw", "iscl", "ib", "sums"],
        outputNames: ["keys", "values", "index_keys"],
        source: """
            const uint ix = threadgroup_position_in_grid.y;
            const uint row = ix / uint(PARTS);
            const uint sg = simdgroup_index_in_threadgroup + (ix % uint(PARTS)) * uint(SG);
            const uint lane = thread_index_in_simdgroup;
            if (row < 64u) {
              wq8_kvi_sums_run<T, 512>(x, kw, ks, kb, sums, keys, row, sg, lane);
            } else if (row < 128u) {
              wq8_kvi_sums_run<T, 512>(x, vw, vs, vb, sums, values, row - 64u, sg, lane);
            } else {
              wq8_kvi_sums_run<T, 128>(x, iw, iscl, ib, sums, index_keys, row - 128u, sg, lane);
            }
            """, header: keySumsHeader, ensureRowContiguous: true)

    // MARK: KVI fragments
    /// `DARKBLOOM_QWEN4_KVI_FRAGMENTS=0` keeps the record KVI and small dense
    /// Q8 choices (no extra tables, checks or races). Default on.
    static let kviFragments = flagOn("DARKBLOOM_QWEN4_KVI_FRAGMENTS")
    /// The keys, values and index keys of one wide row set from the fragment
    /// tables. `shared`: the q projection packs the same x (`widePacked`).
    private struct KeyFragments {
        let kv: MatrixBank
        let index: MatrixBank
        let w: Int
        let pack: MLXFast.MLXFastKernel.Launch
        let launch: MLXFast.MLXFastKernel.Launch
        let shared: Bool
        let name: String

        func callAsFunction(_ a: [MLXArray], packed: [MLXArray]? = nil) -> [MLXArray]? {
            guard a.count == 10, kv.stream == .default, index.stream == .default,
                a[0].dtype == .bfloat16, a[0].shape == [1, w, 2048],
                let ki = MatrixBank.key(a[1], a[2], a[3]), let kt = kv.entries[ki],
                let vi = MatrixBank.key(a[4], a[5], a[6]), let vt = kv.entries[vi],
                let ii = MatrixBank.key(a[7], a[8], a[9]), let it = index.entries[ii],
                kt.count == 2, vt.count == 2, it.count == 2
            else {
                Qwen4ExpLaunchLog.eager("kvi-fragments", w) { "missed" }
                return nil
            }
            Qwen4ExpLaunchLog.eager("kvi-fragments", w) { "\(name) serving" }
            let p: [MLXArray]
            if let packed, MatrixBank.packedFits(packed, w: w, k: 2048) {
                p = packed
            } else {
                p = pack([a[0]])
            }
            guard p.count == 2 else { return nil }
            let y = launch([p[0], p[1], kt[0], kt[1], vt[0], vt[1], it[0], it[1]])
            return y.count == 3 ? y : nil
        }
    }
    nonisolated(unsafe) private static var keyFragments = [Int: KeyFragments]()
    // `MatrixBank.dot` with three destinations: keys and values (512 columns
    // each) and index keys (128). A threadgroup owns one output tile of one
    // of them. The products, the affine step, the K loop and both reduction
    // stages are those of `dot`, line for line.
    private static let keyFragmentKernel = MLXFast.metalKernel(
        name: "qwen4_kvi_frag_dot",
        inputNames: ["x", "sums", "kw", "kc", "vw", "vc", "iw", "ic"],
        outputNames: ["keys", "values", "index_keys"],
        source: """
            static_assert(W%(8*P)==0 && 128%(8*Q)==0 && P*Q<=4 && K%256==0, "layout");
            constexpr int Out = P*Q;
            constexpr uint XT = W/(8*P);
            constexpr uint KT = XT*(512/(8*Q));
            const uint lane = thread_index_in_simdgroup;
            const uint sid = simdgroup_index_in_threadgroup;
            uint id = threadgroup_position_in_grid.z;
            const device uint* w = kw;
            const device uint* params = kc;
            device bfloat16_t* y = keys;
            uint N = 512u;
            if (id >= KT) { id -= KT; w = vw; params = vc; y = values; }
            if (id >= KT) { id -= KT; w = iw; params = ic; y = index_keys; N = 128u; }
            const uint xi = (id%XT)*P;
            const uint wi = (id/XT)*Q;
            const uint i = ((lane/4)&4)+((lane/2)%4);
            const uint j = ((lane/4)&2)*2+(lane%2)*2;
            using Mat = simdgroup_matrix<float,8,8>;
            float2 acc[Out][4] = {};
            #pragma clang loop unroll(disable)
            for (uint k=0; k<K/64; k+=4u) {
                uint4 aa[P];
                float4 sm[P], coeff[Q];
                uint2 bb[Q];
                #pragma clang loop unroll(full)
                for (int u=0; u<P; ++u) {
                    const uint a = ((xi+u)*(K/64)+k)*2u+sid;
                    aa[u] = *(const device uint4*)(x+(a*32u+lane)*4u);
                    sm[u] = *(const device float4*)(sums+(a*8u+i)*4u);
                }
                #pragma clang loop unroll(full)
                for (int v=0; v<Q; ++v) {
                    const uint b = ((wi+v)*(K/64)+k)*2u+sid;
                    bb[v] = *(const device uint2*)(w+(b*32u+lane)*2u);
                    coeff[v] = float4(as_type<bfloat4>(*(const device uint2*)(params+(b/2u)*8u+j)));
                }
                #pragma clang loop unroll(full)
                for (int r=0; r<4; ++r) {
                    Mat A[P], B[Q];
                    #pragma clang loop unroll(full)
                    for (int u=0; u<P; ++u) {
                        const float2 ax = float2(as_type<bfloat2>(aa[u][r]));
                        A[u].thread_elements()[0] = ax.x;
                        A[u].thread_elements()[1] = ax.y;
                    }
                    #pragma clang loop unroll(full)
                    for (int v=0; v<Q; ++v) {
                        const uint bits = (bb[v][r/2] >> ((r%2)*8)) & 0x00ff00ffu;
                        const float2 wv = float2(as_type<half2>(bits | 0x64006400u) - half(1024));
                        B[v].thread_elements()[0] = wv.x;
                        B[v].thread_elements()[1] = wv.y;
                    }
                    #pragma clang loop unroll(full)
                    for (int u=0; u<P; ++u) {
                        #pragma clang loop unroll(full)
                        for (int v=0; v<Q; ++v) {
                            Mat D;
                            simdgroup_multiply_accumulate(D,A[u],B[v],make_filled_simdgroup_matrix<float,8,8>(0.0f));
                            const float2 part = float2(D.thread_elements()[0],D.thread_elements()[1]);
                            acc[u*Q+v][r] += coeff[v].xz*part + sm[u][r]*coeff[v].yw;
                        }
                    }
                }
            }
            threadgroup float2 parts[8*Out*32];
            #pragma clang loop unroll(full)
            for (int r=0; r<Out; ++r) {
                const float2 lo = acc[r][0] + acc[r][1];
                const float2 hi = acc[r][2] + acc[r][3];
                parts[(sid*Out+r)*32+lane] = lo+hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sid<Out) {
                float2 a[8];
                #pragma clang loop unroll(full)
                for (int g=0; g<8; g++) a[g] = parts[(g*Out+sid)*32+lane];
                const float2 lo = (a[0]+a[1]) + (a[2]+a[3]);
                const float2 hi = (a[4]+a[5]) + (a[6]+a[7]);
                const uint row = (xi+sid/Q)*8u+i;
                const uint col = (wi+sid%Q)*8u+j;
                *(device bfloat2*)(y+row*N+col) = bfloat2(lo+hi);
            }
            """, header: "#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensureRowContiguous: true)

    /// The fragment layout of a wide QSA layer's input, made once for both
    /// `qProj` and `keyProjections` when both serve fragments at this width.
    static func widePacked(_ x: MLXArray) -> [MLXArray]? {
        let w = rows
        guard kviFragments, w >= 24, x.dtype == .bfloat16, x.shape == [1, w, 2048],
            let frag = stateLock.withLock({ keyFragments[w] }), frag.shared
        else { return nil }
        let p = frag.pack([x])
        return p.count == 2 ? p : nil
    }

    /// A fragment table for `shape` covering every entry of `all`: the one
    /// the dense pass packed when it has them all, else a new one.
    private static func fragmentBank(
        _ shape: [Int], _ all: [(QuantizedLinear, MLXArray)], _ cache: inout [[Int]: MatrixBank]
    ) -> MatrixBank? {
        guard shape.count == 2, !all.isEmpty else { return nil }
        func covers(_ b: MatrixBank) -> Bool {
            b.k == shape[0] && b.n == shape[1] && all.allSatisfy { e in
                MatrixBank.key(e.0.weight, e.0.scales, e.1).map { b.entries[$0] != nil } ?? false
            }
        }
        if let hit = cache[shape], covers(hit) { return hit }
        let made: MatrixBank? = try? withError { fault -> MatrixBank? in
            let bank = try MatrixBank.pack(all, k: shape[0], n: shape[1])
            try fault.check()
            return bank
        }
        guard let made, covers(made) else { return nil }
        cache[shape] = made
        return made
    }

    /// Checks the fragment KVI bitwise against the projection serving `w`
    /// today (`prior`, else the three separate projections) on every layer,
    /// then races it there. Returns the selected launch, else nil.
    private static func keyFragmentChoice(
        w: Int, attn: [Qwen4ExpAttention], inputs: [[MLXArray]], xs: [MLXArray],
        prior: KeyEntry?, reference: (Int) -> [MLXArray], kv: MatrixBank, index: MatrixBank
    ) -> KeyFragments? {
        let priorName = prior == nil ? "separate projections" : (prior?.sumLaunch != nil ? "kvi sums" : "kvi")
        var notes = [String]()
        func say(_ result: String) {
            let body = (notes + ["-> " + result]).joined(separator: ", ")
            FileHandle.standardError.write(Data(
                "[qwen4-wide-kvi-fragments] W=\(w) 2048x512+512+128 layers=\(attn.count): \(body)\n".utf8))
        }
        guard xs.count == 3, inputs.count == attn.count, !attn.isEmpty else {
            say("no inputs, \(priorName) serves")
            return nil
        }
        let pack = MatrixBank.activationPack.prepare(
            template: [("K", 2048)], grid: (w * 256, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[w * 1024], [w * 256]], outputDTypes: [.uint32, .float32])
        let packed = xs.map { pack([$0]) }
        let priorSums: [MLXArray] = prior?.sumLaunch.map { s in xs.compactMap { s([$0]).first } } ?? []
        var ready = packed.allSatisfy { $0.count == 2 }
            && (prior?.sumLaunch == nil || priorSums.count == xs.count)
        if ready {
            let evaluated: Bool? = try? withError { fault -> Bool in
                try checkedEval(packed.flatMap { $0 } + priorSums)
                try fault.check()
                return true
            }
            ready = evaluated == true
        }
        guard ready else {
            say("pack failed, \(priorName) serves")
            return nil
        }
        func incumbent(_ j: Int) -> [MLXArray] {
            guard let prior else { return reference(j) }
            return prior.sumLaunch != nil
                ? prior.launch(inputs[j] + [priorSums[j % 3]]) : prior.launch(inputs[j])
        }
        // The q projection packs this x already when its sums pair serves
        // fragments here. Then both read one pack, checked for q as well.
        var shared = false
        if let (_, _, qk, qn) = asQ8(attn[0].qProj), qk == 2048,
            let qPlan = stateLock.withLock({ q8WithSums[q8Key(w, qk, qn)]?.matrix })
        {
            shared = (try? withError { fault -> Bool in
                for (j, a) in attn.enumerated() {
                    let x = inputs[j][0]
                    guard let (q, qb, k2, n2) = asQ8(a.qProj), k2 == qk, n2 == qn,
                        let got = qPlan.apply([x, q.weight, q.scales, qb], packed: packed[j % 3])?.first
                    else { return false }
                    let want = $rows.withValue(w) { Qwen4ExpAffineQMM.apply(a.qProj, x) }
                    let same = arrayEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                    try checkedEval(same)
                    try fault.check()
                    if !same.item(Bool.self) { return false }
                }
                return true
            }) ?? false
            notes.append("q pack " + (shared ? "shared" : "not shared"))
        }
        let p0 = w % 16 == 0 ? 2 : (w % 24 == 0 ? 3 : 1)
        let q0 = p0 == 3 ? 1 : (w == 104 ? 4 : 2)
        let narrow = q0 > 1 ? (p0, q0 / 2) : (1, 2)
        var best: KeyFragments?
        for (p, q) in [(p0, q0), narrow] where w % (8 * p) == 0 && p * q <= 4 && 128 % (8 * q) == 0 {
            let name = "p\(p)q\(q)"
            let launch = keyFragmentKernel.prepare(
                template: [("K", 2048), ("W", w), ("P", p), ("Q", q)],
                grid: (32, 8, (w / (8 * p)) * (144 / q)), threadGroup: (32, 8, 1),
                outputShapes: [[1, w, 512], [1, w, 512], [1, w, 128]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
            let cand = KeyFragments(
                kv: kv, index: index, w: w, pack: pack, launch: launch, shared: shared, name: name)
            let exact = (try? withError { fault -> Bool in
                for j in attn.indices {
                    let want = incumbent(j)
                    guard want.count == 3 else { return false }
                    var runs = [cand(inputs[j])]
                    if shared { runs.append(cand(inputs[j], packed: packed[j % 3])) }
                    for got in runs {
                        guard let got, got.count == 3 else { return false }
                        let same = zip(got, want).map {
                            arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16))
                        }
                        try checkedEval(same)
                        try fault.check()
                        guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
                    }
                }
                return true
            }) ?? false
            guard exact else {
                notes.append("\(name) bits DIFFER (failed)")
                continue
            }
            // With a shared pack the q projection pays for it, as it does today.
            let current = best
            let selected = (try? withError { fault -> Bool in
                let pick = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide KVI fragments \(w) \(name)", outputs: 3, timeGraphConstruction: false,
                    trials: 14, cutoff: 0.985
                ) { alt, i in
                    let j = i % inputs.count
                    let pre: [MLXArray]? = shared ? packed[j % 3] : nil
                    if alt { return cand(inputs[j], packed: pre) ?? [] }
                    if let current { return current(inputs[j], packed: pre) ?? [] }
                    return incumbent(j)
                }
                try fault.check()
                return pick
            }) ?? false
            notes.append("\(name) bit-exact " + (selected ? "selected" : "kept"))
            if selected { best = cand }
        }
        say(best.map { "fragments \($0.name)" + (shared ? " (q pack)" : "") } ?? "\(priorName) serves")
        return best
    }

    private static func keyInputs(_ a: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray]? {
        guard let (k, kb, ki, ko) = asQ8(a.kProj), ki == 2048, ko == 512,
            let (v, vb, vi, vo) = asQ8(a.vProj), vi == ki, vo == ko,
            let (i, ib, ii, io) = asQ8(a.indexer.denseKeyOnlyLinear()), ii == ki, io == 128,
            kb.dtype == .bfloat16, vb.dtype == .bfloat16, ib.dtype == .bfloat16,
            k.weight.shape == [512, 512], v.weight.shape == [512, 512],
            i.weight.shape == [128, 512], kb.shape == [512, 32], vb.shape == [512, 32],
            ib.shape == [128, 32]
        else { return nil }
        return [x, k.weight, k.scales, kb, v.weight, v.scales, vb, i.weight, i.scales, ib]
    }

    /// Precompute 8-column sums once for a wide QSA layer so `qProj` and `keyProjections` share it.
    static func wideSums(_ x: MLXArray) -> MLXArray? {
        let w = rows
        guard w >= 24, x.dtype == .bfloat16, x.shape == [1, w, 2048],
            let sumLaunch = stateLock.withLock({ keySet[w]?.sumLaunch })
        else { return nil }
        return sumLaunch([x]).first
    }

    static func keyProjections(
        _ a: Qwen4ExpAttention, _ x: MLXArray, sums: MLXArray? = nil, packed: [MLXArray]? = nil
    ) -> [MLXArray]? {
        let w = rows
        if kviFragments, w >= 24, x.dtype == .bfloat16, x.shape == [1, w, 2048],
            let frag = stateLock.withLock({ keyFragments[w] }), let args = keyInputs(a, x),
            let y = frag(args, packed: packed)
        {
            return y
        }
        guard w >= 24, x.dtype == .bfloat16, x.shape == [1, w, 2048],
            let entry = stateLock.withLock({ keySet[w] }), let args = keyInputs(a, x)
        else { return nil }
        let y: [MLXArray]
        if let sumLaunch = entry.sumLaunch {
            let s: MLXArray?
            if let sums, sums.dtype == .float32, sums.size == w * 256 {
                s = sums
            } else {
                s = sumLaunch([x]).first
            }
            guard let s else { return nil }
            y = entry.launch(args + [s])
        } else {
            y = entry.launch(args)
        }
        return y.count == 3 ? y : nil
    }

    // All four attention projections use identical inputs. Keep the query
    // table and the three smaller tables separate, sharing the activation
    // packing and matrix launch without copying the query weights.
    private struct QSABanks {
        let kv: MatrixBank
        let index: MatrixBank
        static func pack(_ all: [Qwen4ExpAttention]) throws -> QSABanks? {
            var kv = [(QuantizedLinear, MLXArray)](), index = [(QuantizedLinear, MLXArray)]()
            for a in all {
                guard let (k, kb, _, _) = asQ8(a.kProj), let (v, vb, _, _) = asQ8(a.vProj),
                    let (i, ib, _, _) = asQ8(a.indexer.denseKeyOnlyLinear())
                else { return nil }
                kv.append((k, kb))
                kv.append((v, vb))
                index.append((i, ib))
            }
            guard let pair = try MatrixBank.pack(kv, k: 2048, n: 512),
                let single = try MatrixBank.pack(index, k: 2048, n: 128)
            else { return nil }
            return QSABanks(kv: pair, index: single)
        }
    }

    private struct QSAEntry {
        let query: MatrixBank.Plan
        let other: QSABanks
        let launch: MLXFast.MLXFastKernel.Launch
        func apply(_ a: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray]? {
            let stream = StreamOrDevice.default
            guard query.bank.stream == stream, other.kv.stream == stream, other.index.stream == stream,
                x.shape == [1, query.w, 2048], x.dtype == .bfloat16,
                let (q, qb, k, n) = asQ8(a.qProj), k == 2048, n == 8192,
                let input = keyInputs(a, x),
                let qid = MatrixBank.key(q.weight, q.scales, qb), let qp = query.bank.entries[qid],
                let kid = MatrixBank.key(input[1], input[2], input[3]), let kp = other.kv.entries[kid],
                let vid = MatrixBank.key(input[4], input[5], input[6]), let vp = other.kv.entries[vid],
                let iid = MatrixBank.key(input[7], input[8], input[9]), let ip = other.index.entries[iid]
            else { return nil }
            var args = query.prep([x])
            guard args.count == 2 else { return nil }
            args.append(contentsOf: qp)
            args.append(contentsOf: kp)
            args.append(contentsOf: vp)
            args.append(contentsOf: ip)
            let y = launch(args)
            return y.count == 4 ? y : nil
        }
    }
    nonisolated(unsafe) private static var qsaSet = [Int: QSAEntry]()

    /// With `gate`, `query` holds the query's columns alone and `gate` the gate's; without, `query` holds both.
    static func attentionProjections(
        _ a: Qwen4ExpAttention, _ x: MLXArray
    ) -> (query: MLXArray, gate: MLXArray?, lateGate: Qwen4ExpAccelQ8.Late?, keys: [MLXArray])? {
        let w = rows
        let (split, joint, parts) = stateLock.withLock { (splitQSA[w], qsaSet[w], splitParts.contains(w)) }
        if parts, let split, let y = split.applyParts(a, x) {
            Qwen4ExpServedLog.note(.q8, split.name + ", query and gate apart", (2048, 1152, w))
            return (y.arrays[0], y.arrays[1], Qwen4ExpAccelQ8.lateEnabled ? y.late : nil, Array(y.arrays[2...]))
        }
        if let split, let y = split.apply(a, x) {
            Qwen4ExpServedLog.note(.q8, split.name, (2048, 1152, w))
            return (y[0], nil, nil, [y[1], y[2], y[3]])
        }
        guard let joint, let y = joint.apply(a, x) else { return nil }
        Qwen4ExpServedLog.note(.q8, "joint launch", (2048, 9344, w))
        return (y[0], nil, nil, [y[1], y[2], y[3]])
    }

    /// The query on the matrix units and the three keys in a launch of their own, in place
    /// of the joint one. Found by layer: inside a compiled trace the weights have no identity.
    /// Kill: `DARKBLOOM_QWEN4_WIDE_QSA_ACCEL=0` (or `DARKBLOOM_QWEN4_WIDE_Q8_ACCEL=0`).
    private struct SplitQSA {
        struct Site {
            let attention: Qwen4ExpAttention  // held, so that its identity stays its own
            let ids: [MatrixBank.Key]
            let tables: [MLXArray]
        }
        let w: Int
        let name: String
        let sites: [ObjectIdentifier: Site]
        let stream: StreamOrDevice
        /// The key fragments, packing x for themselves; nil: the launch that reads x as it is.
        let fragment: KeyFragments?
        let separate: KeyEntry?

        private func find(_ a: Qwen4ExpAttention, _ x: MLXArray) -> (site: Site, input: [MLXArray])? {
            guard x.shape == [1, w, 2048], x.dtype == .bfloat16, stream == .default,
                let site = sites[ObjectIdentifier(a)], let input = keyInputs(a, x)
            else { return nil }
            for (i, id) in site.ids.enumerated() {
                if let now = MatrixBank.key(input[3 * i + 1], input[3 * i + 2], input[3 * i + 3]), now != id {
                    return nil
                }
            }
            return (site, input)
        }

        /// The launches for the keys, as they run beside the query's.
        func keysBeside(_ a: Qwen4ExpAttention) -> Qwen4ExpAccelQ8.Beside? {
            guard besideProduct, let fragment, let tables = sites[ObjectIdentifier(a)]?.tables else { return nil }
            return Qwen4ExpAccelQ8.Beside(first: { fragment.pack([$0]) }, second: { fragment.launch($0 + tables) })
        }

        /// The query's columns, the gate's, then the keys as in `apply`: rows, pack | query, key fragments | gate, the query's
        /// recompute, and the gate's recompute beside what follows. `late`: the gate again, its recompute behind given launches.
        /// Or both from one settled product, without `late`.
        func applyParts(_ a: Qwen4ExpAttention, _ x: MLXArray) -> (arrays: [MLXArray], late: Qwen4ExpAccelQ8.Late?)? {
            guard find(a, x) != nil, let beside = keysBeside(a), a.headDim == 256, a.attentionHeads == 16,
                let (q, qb, k, n) = asQ8(a.qProj), k == 2048, n == 8192 else { return nil }
            guard let y = Qwen4ExpAccelQ8.queryApart(q, qb, x, k: k, n: n, beside: beside),
                y.parts.count == 2, y.beside.count == 3 else { return nil }
            return (y.parts + y.beside, y.late)
        }

        func apply(_ a: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray]? {
            guard let (site, input) = find(a, x),
                let (q, qb, k, n) = asQ8(a.qProj), k == 2048, n == 8192
            else { return nil }
            var keys = [MLXArray]()
            if let fragment {
                let tables = site.tables
                if besideProduct {
                    let beside = Qwen4ExpAccelQ8.Beside(
                        first: { fragment.pack([$0]) }, second: { fragment.launch($0 + tables) })
                    guard let (query, keys) = Qwen4ExpAccelQ8.serve(q, qb, x, k: k, n: n, beside: beside),
                        keys.count == 3 else { return nil }
                    return [query] + keys
                }
                let packed = fragment.pack([x])
                guard packed.count == 2 else { return nil }
                keys = fragment.launch(packed + tables)
            } else if let separate {
                if let sumLaunch = separate.sumLaunch {
                    guard let s = sumLaunch([x]).first else { return nil }
                    keys = separate.launch(input + [s])
                } else {
                    keys = separate.launch(input)
                }
            }
            guard keys.count == 3, let query = Qwen4ExpAccelQ8.serve(q, qb, x, k: k, n: n) else { return nil }
            return [query] + keys
        }
    }
    nonisolated(unsafe) private static var splitQSA = [Int: SplitQSA]()
    /// The widths of `splitQSA` that serve the query and the gate apart.
    nonisolated(unsafe) private static var splitParts = Set<Int>()
    /// The key fragments' place among the query's launches is fixed: beside its product.
    /// `DARKBLOOM_QWEN4_WIDE_QSA_ORDER=0` leaves it to the graph.
    private static let besideProduct = flagOn("DARKBLOOM_QWEN4_WIDE_QSA_ORDER")

    /// The query and the keys in separate launches: one activation pack for both where the
    /// key fragments share it, else the eight-column sums for both.
    private static func separateQSA(
        _ a: Qwen4ExpAttention, _ x: MLXArray, _ pair: SumPair, _ fragment: KeyFragments?, _ current: KeyEntry?
    ) -> [MLXArray] {
        guard let args = keyInputs(a, x), let (q, b, _, _) = asQ8(a.qProj) else { return [] }
        let queryArgs = [x, q.weight, q.scales, b]
        // Include the selected KVI path in the incumbent. Where
        // it shares the activation pack, form it exactly once.
        if let frag = fragment {
            let packed = frag.shared ? frag.pack([x]) : nil
            if let keys = frag(args, packed: packed) {
                return pair(queryArgs, packed: packed) + keys
            }
        }
        guard let current else { return [] }
        if let sumLaunch = current.sumLaunch {
            guard let s = sumLaunch([x]).first else { return [] }
            return pair.project(queryArgs, sums: s) + current.launch(args + [s])
        }
        return pair(queryArgs) + current.launch(args)
    }

    private static func splitSites(_ all: [Qwen4ExpAttention], kv: MatrixBank, index: MatrixBank) -> [ObjectIdentifier: SplitQSA.Site]? {
        var sites = [ObjectIdentifier: SplitQSA.Site]()
        for a in all {
            guard let input = keyInputs(a, MLXArray(0)),
                let k = MatrixBank.key(input[1], input[2], input[3]), let kt = kv.entries[k],
                let v = MatrixBank.key(input[4], input[5], input[6]), let vt = kv.entries[v],
                let i = MatrixBank.key(input[7], input[8], input[9]), let it = index.entries[i]
            else { return nil }
            sites[ObjectIdentifier(a)] = SplitQSA.Site(attention: a, ids: [k, v, i], tables: kt + vt + it)
        }
        return sites
    }

    /// The query and the keys at 24 rows as the settled query (`Qwen4ExpSettledQ8`) serves them, which is there only now: `prepareSplit` raced
    /// the keys beside the query it replaced, and there they mostly lost. Here the keys too are a settled product, on the query's rows, so the
    /// launch that packs the input a second time and its barrier fall away. Serves once every layer has the bits of the separate launches on
    /// every kind of `Qwen4ExpSettledQ8.probes`, with exact gates and with absorbed ones.
    /// `DARKBLOOM_QWEN4_SETTLED_KVI_24=0`: the separate launches.
    static func prepareSmallSplit(_ all: [Qwen4ExpAttention]) {
        let w = Qwen4ExpSettledQ8.small
        guard flagOn("DARKBLOOM_QWEN4_SETTLED_KVI_24"), flagOn("DARKBLOOM_QWEN4_WIDE_QSA_ACCEL"), besideProduct, !all.isEmpty else { return }
        func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-split-qsa] W=\(w) settled query and keys: \(text)\n".utf8)) }
        let (fragment, split, joint) = stateLock.withLock { (keyFragments[w], splitQSA[w] != nil, qsaSet[w] != nil) }
        guard let fragment, !split, !joint, let sites = splitSites(all, kv: fragment.kv, index: fragment.index) else {
            return say("not tried, " + (joint ? "one launch serves them all" : split ? "the keys beside the older query serve" : "no key fragments"))
        }
        let candidate = SplitQSA(w: w, name: "keys beside the settled query", sites: sites, stream: .default, fragment: fragment, separate: nil)
        Qwen4ExpSettledQ8.prepareKeys(all, only: w) { a, _ in candidate.keysBeside(a) }
        guard all.allSatisfy({ Qwen4ExpSettledQ8.hasKeys($0.qProj, w) }) else { return say("one of them does not serve, separate launches stay") }
        let kinds = Qwen4ExpSettledQ8.probes(w: w, Qwen4ExpSettledQ8.query).map(\.x)
        let differs: String? = try? withError { fault -> String in
            try checkedEval(kinds)
            for (i, a) in all.enumerated() {
                for gateOnly in [false, true] {
                    var equal = [MLXArray]()
                    let made = Qwen4ExpSettledQ8.$gateOnly.withValue(gateOnly) { () -> Bool in
                        for x in kinds {
                            guard let args = keyInputs(a, x), let query = applyWideQ8(a.qProj, x, plain: true), let keys = fragment(args),
                                let y = candidate.apply(a, x), y.count == 4 else { return false }
                            equal += zip([query] + keys, y).map(Qwen4ExpSettledQ8.alike)
                        }
                        return true
                    }
                    guard made else { return "no output" }
                    try checkedEval(equal)
                    try fault.check()
                    if equal.contains(where: { !$0.item(Bool.self) }) { return "layer \(i) differs" }
                }
            }
            return ""
        }
        if differs == "" { stateLock.withLock { splitQSA[w] = candidate } }
        say(differs == "" ? "bit-exact on \(all.count) layers, serve" : "\(differs ?? "a launch failed"), separate launches stay")
    }

    /// Checks every layer at every width against the launches that serve it now, bit for bit,
    /// and keeps a pair that is also faster than those as a whole.
    private static func prepareSplit(
        _ all: [Qwen4ExpAttention], keys: [Int: KeyEntry], joint: [Int: QSAEntry], banks: QSABanks
    ) {
        guard flagOn("DARKBLOOM_QWEN4_WIDE_QSA_ACCEL") else { return }
        let (sums, fragments) = stateLock.withLock { (q8WithSums, keyFragments) }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-split-qsa] \(text)\n".utf8))
        }
        guard let sites = splitSites(all, kv: banks.kv, index: banks.index) else { return say("no key tables, off") }
        var kept = [Int: SplitQSA]()
        for w in Qwen4ExpAccelQ8.widths.sorted() where CBv2CopiedWide.widths.contains(w) {
            guard Qwen4ExpAccelQ8.plans(w, k: 2048, n: 8192) else {
                say("W=\(w) not tried: the matrix units do not serve the query")
                continue
            }
            guard let pair = sums[q8Key(w, 2048, 8192)] else {
                say("W=\(w) not tried: the query has no summed launch to compare with")
                continue
            }
            let entry = keys[w], fragment = fragments[w]
            var candidates = [SplitQSA]()
            if let fragment {
                candidates.append(SplitQSA(
                    w: w, name: "keys beside the matrix units, fragments", sites: sites, stream: .default,
                    fragment: fragment, separate: nil))
            }
            if let entry {
                candidates.append(SplitQSA(
                    w: w, name: "keys beside the matrix units", sites: sites, stream: .default,
                    fragment: nil, separate: entry))
            }
            func before(_ a: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray] {
                if let y = joint[w]?.apply(a, x) { return y }
                return separateQSA(a, x, pair, fragment, entry)
            }
            func present(_ a: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray] {
                if let y = kept[w]?.apply(a, x) { return y }
                return before(a, x)
            }
            for candidate in candidates {
                let won = (try? withError { fault -> Bool in
                    let xs = (0 ..< 3).map { n in
                        (MLXRandom.normal([1, w, 2048], key: MLXRandom.key(UInt64(0x5143 + w + n)))
                            * (n == 1 ? 2 : 0.25)).asType(.bfloat16)
                    }
                    for (j, a) in all.enumerated() {
                        let x = xs[j % 3]
                        let expected = before(a, x)
                        guard expected.count == 4, let y = candidate.apply(a, x) else { return false }
                        let same = zip(y, expected).map {
                            arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16))
                        }
                        try checkedEval(same)
                        try fault.check()
                        guard same.allSatisfy({ $0.item(Bool.self) }) else {
                            say("W=\(w) layer \(j) differs, off: \(candidate.name)")
                            return false
                        }
                    }
                    let form = candidate.fragment == nil ? "keys" : "key fragments"
                    // As `Qwen4ExpAccelQ8.chained`: at 24 rows each sample's calls run one after the other, as in a round.
                    let chain = Qwen4ExpAccelQ8.chained(w)
                    var last: MLXArray?
                    let selected = try Qwen4ExpKernelChoice.preferAlternative(
                        "wide QSA accel \(w) \(form)", outputs: 4, timeGraphConstruction: true,
                        trials: 14, cutoff: 0.985
                    ) { alt, i in
                        if i == 0 { last = nil }
                        let a = all[i % all.count]
                        let x = chain ? (last.map { xs[i % 3] + $0 } ?? xs[i % 3]) : xs[i % 3]
                        let y = alt ? (candidate.apply(a, x) ?? []) : present(a, x)
                        // After the query and the keys both: either may be the launch that finishes last.
                        if chain, let head = y.first, let tail = y.last {
                            last = Qwen4ExpAccelQ8.link(after: head) + Qwen4ExpAccelQ8.link(after: tail)
                        }
                        return y
                    }
                    try fault.check()
                    return selected
                }) ?? false
                if won { kept[w] = candidate }
            }
            let served = kept[w]?.name ?? (joint[w] == nil ? "separate launches stay" : "joint launch stays")
            say("W=\(w) \(served)")
        }
        // The query and the gate apart, on every layer against the launch that serves them together.
        var parts = Set<Int>()
        for w in Qwen4ExpAccelQ8.partWidths where Qwen4ExpAccelQ8.queryPartsEnabled && besideProduct {
            guard let split = kept[w], split.fragment != nil else { continue }
            func alikeOnAll() -> Bool { (try? withError { fault -> Bool in
                let xs = Qwen4ExpAccelQ8.probes(w: w, k: 2048)
                try checkedEval(xs)
                for a in all {
                    for x in xs {
                        guard let whole = split.apply(a, x), let parts = split.applyParts(a, x), whole.count == 4, parts.arrays.count == 5,
                            let late = parts.late?([parts.arrays[0]]) else { return false }
                        var y = parts.arrays
                        y.append(late)
                        let halves = whole[0].reshaped(1, w, a.attentionHeads, -1).split(parts: 2, axis: -1)
                        var want = halves.map { contiguous($0).reshaped(1, w, -1) } + whole[1...]
                        want.append(want[1])
                        let alike = zip(y, want).map {
                            arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16))
                        }
                        try checkedEval(alike)
                        try fault.check()
                        guard alike.allSatisfy({ $0.item(Bool.self) }) else { return false }
                    }
                }
                return true
            }) ?? false }
            let same = alikeOnAll()
            if same { parts.insert(w) }
            say("W=\(w) query and gate apart: \(same ? "bit-exact on \(all.count) layers, used" : "MISMATCH, off")")
            guard same else { continue }
            let xs = Qwen4ExpAccelQ8.probes(w: w, k: 2048)
            var last: MLXArray?
            Qwen4ExpAccelQ8.chooseQueryTile(w, outputs: 4 * 5, check: alikeOnAll) { t in
                if t == 0 { last = nil }
                return (0 ..< 4).flatMap { j -> [MLXArray] in
                    let x = xs[j % 2]
                    guard let y = split.applyParts(all[(4 * t + j) % all.count], last.map { x + $0 } ?? x)?.arrays else { return [] }
                    // After every result: each of them comes from a launch that may finish last.
                    last = y.dropFirst().reduce(Qwen4ExpAccelQ8.link(after: y[0])) { $0 + Qwen4ExpAccelQ8.link(after: $1) }
                    return y
                }
            }
        }
        // Both from one settled product instead, where that is faster with the keys beside it.
        Qwen4ExpSettledQ8.prepareQueries(all.map { a in
            (a.qProj, Dictionary(uniqueKeysWithValues: parts.compactMap { w in kept[w]?.keysBeside(a).map { (w, $0) } }))
        })
        Qwen4ExpSettledQ8.prepareKeys(all) { a, w in kept[w]?.keysBeside(a) }
        stateLock.withLock { splitQSA = kept; splitParts = parts }
    }

    private static func prepareAttention(_ all: [Qwen4ExpAttention], _ keys: [Int: KeyEntry]) {
        guard flagOn("DARKBLOOM_QWEN4_WIDE_QSA_FRAGMENTS") else { return }
        let (sums, fragments) = stateLock.withLock { (q8WithSums, keyFragments) }
        let widths = Set(keys.keys).union(fragments.keys)
            .filter { sums[q8Key($0, 2048, 8192)]?.matrix != nil }.sorted()
        guard !widths.isEmpty, let other = try? withError({ fault -> QSABanks? in
            let result = try QSABanks.pack(all)
            try fault.check()
            return result
        }) else { return }
        var kept = [Int: QSAEntry]()
        // A merged launch has one layout across all four projections.
        // Allocate the optional copy only once across the eligible widths.
        var full: (query: MatrixBank, other: QSABanks)?
        if expandedQ8,
            let first = widths.first(where: { $0 >= 96 }),
            let query = sums[q8Key(first, 2048, 8192)]?.matrix?.bank
        {
            full = try? withError { fault -> (MatrixBank, QSABanks)? in
                guard let q = try query.expandingBytes(),
                    let kv = try other.kv.expandingBytes(),
                    let i = try other.index.expandingBytes() else { return nil }
                try fault.check()
                return (q, QSABanks(kv: kv, index: i))
            }
        }
        for w in widths {
            guard let pair = sums[q8Key(w, 2048, 8192)],
                let query = pair.matrix, query.w == w else { continue }
            let current = keys[w]
            let fragment = fragments[w]
            let four = w == 104
            let p = w % 16 == 0 ? 2 : (w % 24 == 0 ? 3 : 1)
            let q = p == 3 ? 1 : 2
            let groups = four ? 4 : 8
            guard w % (8 * p) == 0 else { continue }
            let launch = MatrixBank.allQSAKernel(four).prepare(
                template: [("K", 2048), ("N", 9344), ("W", w), ("P", p), ("Q", q)],
                grid: (32, groups, (w / (8 * p)) * (9344 / (8 * q))), threadGroup: (32, groups, 1),
                outputShapes: [[1, w, 8192], [1, w, 512], [1, w, 512], [1, w, 128]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
            func incumbent(_ a: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray] {
                separateQSA(a, x, pair, fragment, current)
            }
            let test = QSAEntry(query: query, other: other, launch: launch)
            let won = (try? withError { fault -> Bool in
                let xs = (0 ..< 3).map { n in
                    (MLXRandom.normal([1, w, 2048], key: MLXRandom.key(UInt64(0x5141 + w + n)))
                        * (n == 1 ? 2 : 0.25)).asType(.bfloat16)
                }
                for j in all.indices {
                    let a = all[j], x = xs[j % 3]
                    let expected = incumbent(a, x)
                    guard expected.count == 4, let y = test.apply(a, x) else { return false }
                    let same = zip(y, expected).map { arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16)) }
                    try checkedEval(same)
                    try fault.check()
                    guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
                }
                let selected = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide QSA fragments \(w)", outputs: 4, timeGraphConstruction: true, trials: 14,
                    cutoff: 0.985
                ) { alt, i in
                    let a = all[i % all.count], x = xs[i % 3]
                    return alt ? (test.apply(a, x) ?? []) : incumbent(a, x)
                }
                try fault.check()
                return selected
            }) ?? false
            if won { kept[w] = test }
            guard w >= 96, let full else { continue }
            let narrow = w == 104 && flagOn("DARKBLOOM_QWEN4_WIDE_NARROW_EXPANDED")
            let widthsToTry = w == 104 ? (narrow ? [4, 2] : [4]) : [2]
            for cols in widthsToTry {
                // Expanded weights can win even when the packed joint
                // projection lost. Race the serving entry at each step.
                let prior = kept[w]
                func baseline(_ a: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray] {
                    if let prior { return prior.apply(a, x) ?? [] }
                    return incumbent(a, x)
                }
                guard let plan = full.query.plan(w, p: p, q: cols) else { continue }
                let expanded = MatrixBank.allQSAKernel(false, expanded: true).prepare(
                    template: [("K", 2048), ("N", 9344), ("W", w), ("P", p), ("Q", cols)],
                    grid: (32, 8, (w / (8 * p)) * (9344 / (8 * cols))), threadGroup: (32, 8, 1),
                    outputShapes: [[1, w, 8192], [1, w, 512], [1, w, 512], [1, w, 128]],
                    outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
                let candidate = QSAEntry(query: plan, other: full.other, launch: expanded)
                let faster = (try? withError { fault -> Bool in
                    let xs = (0 ..< 3).map { n in
                        (MLXRandom.normal([1, w, 2048], key: MLXRandom.key(UInt64(0x5141 + w + n)))
                            * (n == 1 ? 2 : 0.25)).asType(.bfloat16)
                    }
                    for i in all.indices {
                        let a = all[i], x = xs[i % 3]
                        let expected = baseline(a, x)
                        guard expected.count == 4, let y = candidate.apply(a, x) else { return false }
                        let same = zip(y, expected).map { arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16)) }
                        try checkedEval(same)
                        try fault.check()
                        guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
                    }
                    let selected = try Qwen4ExpKernelChoice.preferAlternative(
                        cols == 2 && w == 104 ? "wide QSA narrow expanded \(w)" : "wide QSA expanded \(w)", outputs: 4, timeGraphConstruction: true, trials: 20, cutoff: 0.993
                    ) { alt, i in
                        let a = all[i % all.count], x = xs[i % 3]
                        return alt ? (candidate.apply(a, x) ?? []) : baseline(a, x)
                    }
                    try fault.check()
                    return selected
                }) ?? false
                if faster { kept[w] = candidate }
            }
        }
        stateLock.withLock { qsaSet = kept }
        prepareSplit(all, keys: keys, joint: kept, banks: other)
    }

    private static func prepareKeys(
        _ layers: [Qwen4ExpDecoderLayer], fragments: Bool, banks: inout [[Int]: MatrixBank]
    ) {
        guard joinedKeys, wideQSAKey, Qwen4ExpDenseIndexKeyOnly.isEnabled else { return }
        let all = layers.compactMap(\.selfAttn)
        guard !all.isEmpty else { return }
        var kept = [Int: KeyEntry]()
        var keptFragments = [Int: KeyFragments]()
        var kvBank: MatrixBank?, indexBank: MatrixBank?
        if fragments {
            var kv = [(QuantizedLinear, MLXArray)](), index = [(QuantizedLinear, MLXArray)]()
            for a in all {
                guard let (k, kb, _, _) = asQ8(a.kProj), let (v, vb, _, _) = asQ8(a.vProj),
                    let (i, ib, _, _) = asQ8(a.indexer.denseKeyOnlyLinear())
                else { continue }
                kv.append((k, kb))
                kv.append((v, vb))
                index.append((i, ib))
            }
            kvBank = fragmentBank([2048, 512], kv, &banks)
            indexBank = fragmentBank([2048, 128], index, &banks)
        }
        for w in CBv2CopiedWide.widths where w >= 24 && w <= 128 && w % 8 == 0 {
            let xs = (0 ..< 3).map { n in
                (MLXRandom.normal([1, w, 2048], key: MLXRandom.key(UInt64(0x4b56 + w + n)))
                    * (n == 1 ? 2 : 0.25)).asType(.bfloat16)
            }
            let inputs = all.enumerated().compactMap { keyInputs($0.element, xs[$0.offset % 3]) }
            guard inputs.count == all.count else { continue }
            func reference(_ j: Int) -> [MLXArray] {
                let a = all[j], x = inputs[j][0]
                guard let index = a.indexer.denseKeyOnlyLinear() else { return [] }
                return $rows.withValue(w) {
                    [a.kProj, a.vProj, index].map { Qwen4ExpAffineQMM.apply($0, x) }
                }
            }
            for sg in [w / 4, 2] {
                let candidate = keyKernel.prepare(
                    template: [("T", DType.bfloat16), ("SG", sg), ("PARTS", w / (4 * sg))],
                    grid: (32, 144 * (w / 4), 1), threadGroup: (32, sg, 1),
                    outputShapes: [[1, w, 512], [1, w, 512], [1, w, 128]],
                    outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
                let prior = kept[w]
                let win = (try? withError { error -> Bool in
                    for j in all.indices {
                        let got = candidate(inputs[j]), want = reference(j)
                        guard got.count == 3, want.count == 3 else { return false }
                        let same = zip(got, want).map {
                            arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16))
                        }
                        try checkedEval(same)
                        try error.check()
                        guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
                    }
                    let selected = try Qwen4ExpKernelChoice.preferAlternative(
                        "wide KVI \(w) sg\(sg)", outputs: 3, timeGraphConstruction: false, trials: 14,
                        cutoff: 0.985
                    ) { alt, i in
                        let j = i % inputs.count
                        if alt { return candidate(inputs[j]) }
                        return prior.map { $0.launch(inputs[j]) } ?? reference(j)
                    }
                    try error.check()
                    return selected
                }) ?? false
                if win { kept[w] = KeyEntry(launch: candidate, sumLaunch: nil) }
            }
            if joinedKeysSum8, stateLock.withLock({ q8WithSums[q8Key(w, 2048, 8192)] }) != nil {
                let sumLaunch = sum8.prepare(
                    template: [("T", DType.bfloat16)], grid: (w * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[w, 256]], outputDTypes: [.float32])
                let preSums = xs.compactMap { sumLaunch([$0]).first }
                if preSums.count == xs.count {
                    eval(preSums)
                    // Keep each key tile intact. Check intermediate groups so a
                    // wide row never requires an entire 28- or 32-group launch.
                    let groups = [2, 4, 8].filter { $0 < w / 4 && w % (4 * $0) == 0 } + [w / 4]
                    for sg in groups {
                        let candidate = keyKernelSums.prepare(
                            template: [("T", DType.bfloat16), ("SG", sg), ("PARTS", w / (4 * sg))],
                            grid: (32, 144 * (w / 4), 1), threadGroup: (32, sg, 1),
                            outputShapes: [[1, w, 512], [1, w, 512], [1, w, 128]],
                            outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
                        let prior = kept[w]
                        let win = (try? withError { error -> Bool in
                            for j in all.indices {
                                let got = candidate(inputs[j] + [preSums[j % 3]]), want = reference(j)
                                guard got.count == 3, want.count == 3 else { return false }
                                let same = zip(got, want).map {
                                    arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16))
                                }
                                try checkedEval(same)
                                try error.check()
                                guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
                            }
                            let selected = try Qwen4ExpKernelChoice.preferAlternative(
                                "wide KVI sums \(w) sg\(sg)", outputs: 3, timeGraphConstruction: false, trials: 14,
                                cutoff: 0.985
                            ) { alt, i in
                                let j = i % inputs.count
                                if alt { return candidate(inputs[j] + [preSums[j % 3]]) }
                                if let prior {
                                    return prior.sumLaunch != nil
                                        ? prior.launch(inputs[j] + [preSums[j % 3]])
                                        : prior.launch(inputs[j])
                                }
                                return reference(j)
                            }
                            try error.check()
                            return selected
                        }) ?? false
                        if win { kept[w] = KeyEntry(launch: candidate, sumLaunch: sumLaunch) }
                    }
                }
            }
            // After the record choice: the fragment KVI serves first, with
            // the kept entry (and its shared sums) as the fallback.
            if fragments, let kvBank, let indexBank {
                if let frag = keyFragmentChoice(
                    w: w, attn: all, inputs: inputs, xs: xs, prior: kept[w], reference: reference,
                    kv: kvBank, index: indexBank)
                {
                    keptFragments[w] = frag
                }
            } else if fragments {
                FileHandle.standardError.write(Data(
                    "[qwen4-wide-kvi-fragments] W=\(w) 2048x512+512+128 layers=\(all.count): tables kv=\(kvBank != nil) index=\(indexBank != nil) -> failed, record KVI serves\n".utf8))
            }
        }
        stateLock.withLock { keySet = kept; keyFragments = keptFragments }
        prepareAttention(all, kept)
    }

    static func prepareWideQ8(_ layers: [Qwen4ExpDecoderLayer]) {
        stateLock.withLock {
            wideQ8Sets.removeAll(); q8WithSums.removeAll(); keySet.removeAll(); keyFragments.removeAll()
            q8Direct.removeAll(); qsaSet.removeAll(); splitQSA.removeAll(); splitParts.removeAll()
        }
        Qwen4ExpAccelQ8.reset()
        Qwen4ExpSettledQ8.reset()
        guard wideQ8Mode != "off", !CBv2CopiedWide.widths.isEmpty, raceMode != "off",
            Device.defaultDevice().deviceType == .gpu else { return }
        var byShape = [[Int]: [(QuantizedLinear, MLXArray)]]()
        func add(_ l: Linear?) {
            guard let (q, b, k, n) = asQ8(l), k % 256 == 0, n % 4 == 0, n >= 128 else { return }
            byShape[[k, n], default: []].append((q, b))
        }
        for l in layers {
            if widePLEValue { add(l.ple?.valueProj) }
            if let g = l.linearAttn {
                if g.prepareFusedInputProjection(),
                   let f = Mirror(reflecting: g).children.first(where: { $0.label == "fusedInProj" })?.value as? Linear
                { add(f) } else { add(g.inProjQKV); add(g.inProjZ) }
                add(g.outProj)
            }
            if let a = l.selfAttn {
                [a.qProj, a.oProj, a.kProj, a.vProj, a.indexer.indexQKProj].forEach(add)
                // The key rows a dense window projects on their own, 2048 x 128.
                if wideQSAKey, Qwen4ExpDenseIndexKeyOnly.isEnabled { add(a.indexer.denseKeyOnlyLinear()) }
            }
        }
        // The PLE key projection has the query projections' shape and runs on their
        // launches. After them, so their own places in the races do not move.
        if widePLEKey { for l in layers { add(l.ple?.keyProj) } }
        func base(_ q: QuantizedLinear, _ x: MLXArray) -> MLXArray {
            let w = x.dim(1)
            return $rows.withValue(0) {
                guard let c = denseChunk(q, rows: w, plain: true) else { return Qwen4ExpAffineQMM.apply(q, x) }
                let mt = c == 8 && multiTokenChecked(q)
                return chunked(x, rows: c) { Qwen4ExpAffineQMM.apply(q, $0, multiToken: mt ? true : nil) }
            }
        }
        // With the KVI knob off this is the record's condition, probe included.
        let orderVerified = flagOn("DARKBLOOM_QWEN4_WIDE_Q8_FRAGMENTS")
            && (flagOn("DARKBLOOM_QWEN4_WIDE_Q8_SUM8") || kviFragments) && MatrixBank.verifiedOrder()
        let enableFragments = flagOn("DARKBLOOM_QWEN4_WIDE_Q8_SUM8") && orderVerified
        let enableKVIFragments = kviFragments && orderVerified
        // Tables of `MatrixBank.extraShapes` the dense pass packs, for the KVI
        // and the direct plans; the keys whose sums pair already raced one.
        var fragmentBanks = [[Int]: MatrixBank]()
        var sumsRaced = Set<Int>()
        var summed = [Int: SumPair]()
        var kept = [Int: MLXFast.MLXFastKernel.Launch]()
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
                    case .chunks: kept[q8Key(w, k, n)] = nil
                    }
                }
            }
            if wideQ8PairMode != "off", let reference = kept[q8Key(32, k, n)] {
                if !wideQ8Fragments32 {
                    summed[q8Key(32, k, n)] = sumCandidate(w: 32, k: k, n: n, all: all, reference: reference)
                }
                func identicalRows(_ w: Int, _ cand: MLXFast.MLXFastKernel.Launch) -> Bool {
                    (try? withError { fault -> Bool in
                        for (i, bank) in all.enumerated() {
                            let x = (MLXRandom.normal([1, w, k], key: MLXRandom.key(
                                UInt64(0x5751_D000 + w * 131 + k + n + i))) * (i % 2 == 0 ? 0.25 : 2.0)).asType(.bfloat16)
                            let (q, qb) = bank
                            let y = cand([x, q.weight, q.scales, qb])
                            guard y.count == 1 else { return false }
                            var parts = [MLXArray]()
                            var r = 0
                            while r < w {
                                let rem = w - r
                                if rem >= 32 {
                                    let xs = contiguous(x[0..., r ..< (r + 32), 0...])
                                    let part = reference([xs, q.weight, q.scales, qb])
                                    guard part.count == 1 else { return false }
                                    parts.append(part[0])
                                    r += 32
                                } else {
                                    let tail = concatenated(
                                        [x[0..., r ..< w, 0...], MLXArray.zeros([1, 32 - rem, k], dtype: .bfloat16)],
                                        axis: 1)
                                    let part = reference([contiguous(tail), q.weight, q.scales, qb])
                                    guard part.count == 1 else { return false }
                                    parts.append(part[0][0..., 0 ..< rem, 0...])
                                    r = w
                                }
                            }
                            let eq = arrayEqual(y[0].view(dtype: .uint16),
                                concatenated(parts, axis: 1).view(dtype: .uint16))
                            try checkedEval(eq)
                            try fault.check()
                            if !eq.item(Bool.self) { return false }
                        }
                        return true
                    }) ?? false
                }
                func makeWideQ8(_ w: Int, r: Int, f32x: Int, parts: Int = 1) -> MLXFast.MLXFastKernel.Launch {
                    let sg = w / 4
                    return wideQ8PairKernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("W", w), ("K", k), ("N", n),
                            ("R", r), ("TPG", 4), ("HOIST", 0), ("F32X", f32x), ("PARTS", parts),
                        ],
                        grid: (32, sg * (n / r), 1), threadGroup: (32, sg / parts, 1),
                        outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
                }
                if CBv2CopiedWide.widths.contains(64) {
                    var cands: [(String, MLXFast.MLXFastKernel.Launch)] = [
                        ("single4_16sg", makeWideQ8(64, r: 4, f32x: 1)),
                    ]
                    if n >= 2048, n % 8 == 0 {
                        cands.append(("single8_f32x", makeWideQ8(64, r: 8, f32x: 1)))
                        cands.append(("single8_bf16", makeWideQ8(64, r: 8, f32x: 0)))
                        if stripedQ8 {
                            cands.append(("stripe8", makeWideQ8(64, r: 8, f32x: 1, parts: 2)))
                        }
                    }
                    let exact = cands.filter { identicalRows(64, $0.1) }
                    if !exact.isEmpty {
                        let xs = (0 ..< 3).map { i in
                            (MLXRandom.normal([1, 64, k], key: MLXRandom.key(
                                UInt64(0x5751_B000 + k + n + i))) * 0.25).asType(.bfloat16)
                        }
                        var best: (String, MLXFast.MLXFastKernel.Launch)? = nil
                        for (label, cand) in exact {
                            let incumbent = best?.1
                            let wins = (try? withError { _ in
                                try Qwen4ExpKernelChoice.preferAlternative(
                                    "wide Q8 64 \(k)x\(n) \(label)", outputs: 1,
                                    timeGraphConstruction: false, trials: 10, cutoff: 0.985
                                ) { alt, i in
                                    let b = all[(i * 7) % all.count]
                                    if alt { return cand([xs[i], b.0.weight, b.0.scales, b.1]) }
                                    if let incumbent { return incumbent([xs[i], b.0.weight, b.0.scales, b.1]) }
                                    let p0 = reference([contiguous(xs[i][0..., 0 ..< 32, 0...]), b.0.weight, b.0.scales, b.1])
                                    let p1 = reference([contiguous(xs[i][0..., 32 ..< 64, 0...]), b.0.weight, b.0.scales, b.1])
                                    guard p0.count == 1, p1.count == 1 else { return [] }
                                    return [concatenated([p0[0], p1[0]], axis: 1)]
                                }
                            }) ?? false
                            if wins { best = (label, cand) }
                        }
                        if let best { kept[q8Key(64, k, n)] = best.1 }
                        FileHandle.standardError.write(Data("[qwen4-wide64-q8] \(k)x\(n) banks=\(all.count) winner=\(best?.0 ?? "2x32")\n".utf8))
                    }
                }
                if CBv2CopiedWide.widths.contains(96) {
                    let single = wideQ8Triplet.prepare(
                        template: [("T", DType.bfloat16), ("K", k), ("N", n)],
                        grid: (32, 24 * (n / 4), 1), threadGroup: (32, 8, 1),
                        outputShapes: [[1, 96, n]], outputDTypes: [.bfloat16])
                    let checked = identicalRows(96, single)
                    if checked { kept[q8Key(96, k, n)] = single }
                    if checked {
                        var cands: [(String, MLXFast.MLXFastKernel.Launch)] = [
                            ("single4_24sg", makeWideQ8(96, r: 4, f32x: 1)),
                        ]
                        if n >= 2048, n % 8 == 0 {
                            cands.append(("eight outputs", makeWideQ8(96, r: 8, f32x: 1)))
                            cands.append(("single8_bf16", makeWideQ8(96, r: 8, f32x: 0)))
                            if stripedQ8 {
                                cands.append(("stripe8", makeWideQ8(96, r: 8, f32x: 1, parts: k == 4096 ? 2 : 3)))
                            }
                        }
                        let xs = (0 ..< 3).map { i in
                            (MLXRandom.normal([1, 96, k], key: MLXRandom.key(
                                UInt64(0x5751_E000 + k + n + i))) * 0.25).asType(.bfloat16)
                        }
                        var cur = single
                        for (label, cand) in cands where identicalRows(96, cand) {
                            let incumbent = cur
                            let wins = (try? withError { _ in
                                try Qwen4ExpKernelChoice.preferAlternative(
                                    "wide Q8 96 \(k)x\(n) \(label)", outputs: 1,
                                    timeGraphConstruction: false, trials: 10, cutoff: 0.985
                                ) { alt, i in
                                    let b = all[(i * 7) % all.count]
                                    return (alt ? cand : incumbent)([xs[i], b.0.weight, b.0.scales, b.1])
                                }
                            }) ?? false
                            if wins { cur = cand }
                        }
                        kept[q8Key(96, k, n)] = cur
                    }
                    FileHandle.standardError.write(Data("[qwen4-triplet] \(k)x\(n) banks=\(all.count) checked=\(checked)\n".utf8))
                }
                for w in [24, 104, 128] where CBv2CopiedWide.widths.contains(w) {
                    var cands: [(String, MLXFast.MLXFastKernel.Launch)] = [
                        ("single4", makeWideQ8(w, r: 4, f32x: 1)),
                    ]
                    if n >= 2048, n % 8 == 0 {
                        cands.append(("single8_f32x", makeWideQ8(w, r: 8, f32x: 1)))
                        cands.append(("single8_bf16", makeWideQ8(w, r: 8, f32x: 0)))
                        if stripedQ8 {
                            let parts = w == 24 ? 3 : (w == 128 ? 4 : (k == 2048 ? 13 : 2))
                            cands.append(("stripe8", makeWideQ8(w, r: 8, f32x: 1, parts: parts)))
                            if w == 128 {
                                cands.append(("stripe8_p2", makeWideQ8(w, r: 8, f32x: 1, parts: 2)))
                            }
                        }
                    }
                    // A small output bank leaves few threadgroups when
                    // each one owns the entire window. Let one SIMD group
                    // handle eight outputs on four rows, also for the key,
                    // value and index projections. Keep the same check
                    // against 32-row slices and the same device race.
                    if stripedQ8, k == 2048, n >= 128, n < 2048, n % 8 == 0 {
                        cands.append(("narrow8", makeWideQ8(w, r: 8, f32x: 1, parts: w / 4)))
                    }
                    let exact = cands.filter { identicalRows(w, $0.1) }
                    if var best = exact.first {
                        let xs = (0 ..< 3).map { i in
                            (MLXRandom.normal([1, w, k], key: MLXRandom.key(
                                UInt64(0x5751_F000 + k + n + i))) * 0.25).asType(.bfloat16)
                        }
                        for (label, cand) in exact.dropFirst() {
                            let incumbent = best.1
                            let wins = (try? withError { _ in
                                try Qwen4ExpKernelChoice.preferAlternative(
                                    "wide Q8 \(w) \(k)x\(n) \(label)", outputs: 1,
                                    timeGraphConstruction: false, trials: 10, cutoff: 0.985
                                ) { alt, i in
                                    let b = all[(i * 7) % all.count]
                                    return (alt ? cand : incumbent)([xs[i], b.0.weight, b.0.scales, b.1])
                                }
                            }) ?? false
                            if wins { best = (label, cand) }
                        }
                        kept[q8Key(w, k, n)] = best.1
                        FileHandle.standardError.write(Data("[qwen4-wide\(w)-q8] \(k)x\(n) banks=\(all.count) winner=\(best.0)\n".utf8))
                    }
                }
                // The single-read launches below race the pick above at 64 and 96 rows and
                // serve a shape only where they are exact and faster.
                if wideQ8SingleMode != "off" {
                    for rows in [64, 96, 104, 128] where CBv2CopiedWide.widths.contains(rows) {
                        if let pick = prepareWideQ8Single(
                            w: rows, k: k, n: n, all: all, reference: reference,
                            incumbent: kept[q8Key(rows, k, n)])
                        {
                            kept[q8Key(rows, k, n)] = pick
                        }
                    }
                }
                var table: AffineTable?
                if flagOn("DARKBLOOM_QWEN4_WIDE_Q8_SUM8"), flagOn("DARKBLOOM_QWEN4_WIDE_Q8_STRIPE"),
                    flagOn("DARKBLOOM_QWEN4_WIDE_Q8_AFFINE_TILE"),
                    CBv2CopiedWide.widths.contains(where: { $0 == 24 || $0 == 104 || $0 == 128 })
                {
                    table = try? withError { fault -> AffineTable? in
                        let bank = try AffineTable.packQ8(all, k: k, n: n)
                        try fault.check()
                        return bank
                    }
                }
                var matrix: MatrixBank?
                if enableFragments {
                    matrix = try? withError { fault -> MatrixBank? in
                        let bank = try MatrixBank.pack(all, k: k, n: n)
                        try fault.check()
                        return bank
                    }
                }
                var expanded: MatrixBank?
                if let matrix, n != 8192, expandedQ8,
                    CBv2CopiedWide.widths.contains(104) || CBv2CopiedWide.widths.contains(128)
                {
                    expanded = try? withError { fault -> MatrixBank? in
                        let bank = try matrix.expandingBytes()
                        try fault.check()
                        return bank
                    }
                }
                if enableKVIFragments, let matrix, MatrixBank.extraShapes.contains(shape) {
                    fragmentBanks[shape] = matrix
                }
                // The 32-row race waits for the fragment bank, as every other width does.
                if wideQ8Fragments32 {
                    let key = q8Key(32, k, n)
                    summed[key] = sumCandidate(
                        w: 32, k: k, n: n, all: all, reference: reference, matrix: matrix)
                    if matrix != nil, summed[key] != nil { sumsRaced.insert(key) }
                }
                for w in [24, 64, 96, 104, 128] where CBv2CopiedWide.widths.contains(w) {
                    let key = q8Key(w, k, n)
                    guard let incumbent = kept[key] else { continue }
                    summed[key] = sumCandidate(w: w, k: k, n: n, all: all, reference: incumbent, table: table, matrix: matrix, expanded: expanded)
                }
            }
        }
        stateLock.withLock { wideQ8Sets = kept; q8WithSums = summed }
        // `DARKBLOOM_QWEN4_Q8_RAW_GDN`: the GDN out_proj (4096 -> 2048) fragment dot reading
        // the BF16 activations in their own row layout plus the GDN step's eight-column FP32
        // sums, instead of repacking x and its sums first. Ordinary packed Q8 tables, no
        // extra resident bytes. Every bank and width is checked bit for bit against the
        // original projection, then held in a race (20 trials, 0.993) against the selected pair with the same
        // sums. `0` off, `force` after the bit check, `race` plain challenger, unset held.
        let rawGDNMode: String = {
            let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_RAW_GDN"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if r == "force" || r == "race" { return r! }
            return ["0", "off", "false", "no"].contains(r ?? "") ? "off" : "held"
        }()
        if rawGDNMode != "off", let all = byShape[[4096, 2048]], !all.isEmpty, MatrixBank.verifiedOrder() {
            // Optional Q8_FOUR_GROUPS (unused by the tuned tiles): four SIMD groups of two K
            // segments, partials combined in the original tree ((g0+g1)+(g2+g3))+((g4+g5)+(g6+g7)).
            // RAW_SX only reorders which threadgroup computes which output tile.
            let rawSource = """
                static_assert(K == 4096 && N == 2048 && W % (8*P) == 0 && N % (8*Q) == 0 && P*Q <= 4, "raw GDN tile");
                #if defined(Q8_FOUR_GROUPS)
                    constexpr int Seg = 2, Groups = 4;
                #else
                    constexpr int Seg = 1, Groups = 8;
                #endif
                constexpr int Out = P*Q;
                const uint lane = thread_index_in_simdgroup;
                const uint sid = simdgroup_index_in_threadgroup;
                #if defined(RAW_SX)
                    // Two adjacent output tiles take consecutive threadgroups (dispatch order only).
                    static_assert((N/(8*Q)) % 2 == 0, "paired output tiles");
                    const uint tid = threadgroup_position_in_grid.z, tiles = uint(W/(8*P));
                    const uint id = ((tid/2u)/tiles*2u + tid%2u)*tiles + (tid/2u)%tiles;
                #else
                    const uint id = threadgroup_position_in_grid.z;
                #endif
                const uint xi = (id%(W/(8*P)))*P;
                const uint wi = (id/(W/(8*P)))*Q;
                const uint i = ((lane/4)&4)+((lane/2)%4);
                const uint j = ((lane/4)&2)*2+(lane%2)*2;
                using Mat = simdgroup_matrix<float,8,8>;
                float2 acc[Out][4*Seg] = {};
                #pragma clang loop unroll(disable)
                for (uint k=0; k<K/64; k+=4u) {
                    uint4 aa[P][Seg];
                    float4 sm[P][Seg], coeff[Q];
                    uint2 bb[Q][Seg];
                    #pragma clang loop unroll(full)
                    for (int u=0; u<P; ++u) {
                        #pragma clang loop unroll(full)
                        for (int g=0; g<Seg; ++g) {
                            const uint base = ((xi+u)*8u+i)*K+k*64u+(sid*Seg+g)*32u;
                            #pragma clang loop unroll(full)
                            for (uint r=0; r<4; r++) aa[u][g][r] = *(const device uint*)(x+base+r*8u+j);
                            sm[u][g] = *(const device float4*)(sums+base/8u);
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (int v=0; v<Q; ++v) {
                        const uint b = ((wi+v)*(K/64)+k)*2u+sid*Seg;
                        #pragma clang loop unroll(full)
                        for (int g=0; g<Seg; ++g) bb[v][g] = *(const device uint2*)(w+((b+g)*32u+lane)*2u);
                        coeff[v] = float4(as_type<bfloat4>(*(const device uint2*)(params+(b/2u)*8u+j)));
                    }
                    #pragma clang loop unroll(full)
                    for (int r=0; r<4*Seg; ++r) {
                        Mat A[P], B[Q];
                        #pragma clang loop unroll(full)
                        for (int u=0; u<P; ++u) {
                            const float2 ax = float2(as_type<bfloat2>(aa[u][r/4][r%4]));
                            A[u].thread_elements()[0] = ax.x;
                            A[u].thread_elements()[1] = ax.y;
                        }
                        #pragma clang loop unroll(full)
                        for (int v=0; v<Q; ++v) {
                            const uint bits = (bb[v][r/4][(r%4)/2] >> ((r%2)*8)) & 0x00ff00ffu;
                            const float2 wv = float2(as_type<half2>(bits | 0x64006400u) - half(1024));
                            B[v].thread_elements()[0] = wv.x;
                            B[v].thread_elements()[1] = wv.y;
                        }
                        #pragma clang loop unroll(full)
                        for (int u=0; u<P; ++u) {
                            #pragma clang loop unroll(full)
                            for (int v=0; v<Q; ++v) {
                                Mat D;
                                simdgroup_multiply_accumulate(D,A[u],B[v],make_filled_simdgroup_matrix<float,8,8>(0.0f));
                                const float2 part = float2(D.thread_elements()[0],D.thread_elements()[1]);
                                acc[u*Q+v][r] += coeff[v].xz*part + sm[u][r/4][r%4]*coeff[v].yw;
                            }
                        }
                    }
                }
                threadgroup float2 parts[Groups*Out*32];
                #pragma clang loop unroll(full)
                for (int r=0; r<Out; ++r) {
                    const float2 lo = acc[r][0] + acc[r][1];
                    const float2 hi = acc[r][2] + acc[r][3];
                    #if defined(Q8_FOUR_GROUPS)
                        const float2 next = (acc[r][4] + acc[r][5]) + (acc[r][6] + acc[r][7]);
                        parts[(sid*Out+r)*32+lane] = (lo+hi) + next;
                    #else
                        parts[(sid*Out+r)*32+lane] = lo+hi;
                    #endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sid < Out) {
                    float2 a[Groups];
                    #pragma clang loop unroll(full)
                    for (int g=0; g<Groups; g++) a[g] = parts[(g*Out+sid)*32+lane];
                    #if defined(Q8_FOUR_GROUPS)
                        const float2 lo = a[0]+a[1], hi = a[2]+a[3];
                    #else
                        const float2 lo = (a[0]+a[1]) + (a[2]+a[3]);
                        const float2 hi = (a[4]+a[5]) + (a[6]+a[7]);
                    #endif
                    const uint row = (xi+sid/Q)*8u+i;
                    const uint col = (wi+sid%Q)*8u+j;
                    *(device bfloat2*)(y+row*N+col) = bfloat2(lo+hi);
                }
                """
            func rawKernel(_ four: Bool, sx: Bool) -> MLXFast.MLXFastKernel {
                MLXFast.metalKernel(
                    name: (four ? "qwen4_q8_gdn_rows_4" : "qwen4_q8_gdn_rows_8") + (sx ? "_sx" : ""),
                    inputNames: ["x", "w", "params", "sums"], outputNames: ["y"], source: rawSource,
                    header: "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
                        + (four ? "#define Q8_FOUR_GROUPS 1\n" : "") + (sx ? "#define RAW_SX 1\n" : ""),
                    ensureRowContiguous: true)
            }
            let scales: [Float] = [0.125, 1.0, 4.0]
            for w in [24, 104, 128] where CBv2CopiedWide.widths.contains(w) {
                let key = q8Key(w, 4096, 2048)
                guard var pair = stateLock.withLock({ q8WithSums[key] }), let plan = pair.matrix,
                    let reference = stateLock.withLock({ wideQ8Sets[key] }), plan.w == w
                else { continue }
                // Tuned full-chain tiles: W24 1x2 SG8, W104 1x2 SG8 + SX, W128 2x2 SG8 + SX.
                let (p, q, groups, sx) = w == 24 ? (1, 2, 8, false) : (w == 104 ? (1, 2, 8, true) : (2, 2, 8, true))
                let launch = rawKernel(groups == 4, sx: sx).prepare(
                    template: [("K", 4096), ("N", 2048), ("W", w), ("P", p), ("Q", q)],
                    grid: (32, groups, (w / (8 * p)) * (2048 / (8 * q))), threadGroup: (32, groups, 1),
                    outputShapes: [[1, w, 2048]], outputDTypes: [.bfloat16])
                var trial = pair
                trial.rawGDN = launch
                var exact = false
                let won = (try? withError { fault -> Bool in
                    var inputs = [([MLXArray], MLXArray)]()
                    for (i, f) in scales.enumerated() {
                        let x = (MLXRandom.normal(
                            [1, w, 4096], key: MLXRandom.key(UInt64(0x5247_0000 + w * 4 + i))) * f)
                            .asType(.bfloat16)
                        for (qz, b) in all {
                            let a = [x, qz.weight, qz.scales, b]
                            guard let sums = pair.first([x]).first else { return false }
                            inputs.append((a, sums))
                        }
                    }
                    // Every bank at this width, against the original projection.
                    for (a, sums) in inputs {
                        guard let want = reference(a).first, let got = trial.project(a, sums: sums).first
                        else { return false }
                        let same = arrayEqual(want.view(dtype: .uint16), got.view(dtype: .uint16))
                        try checkedEval(same)
                        try fault.check()
                        if !same.item(Bool.self) { return false }
                    }
                    exact = true
                    if rawGDNMode == "force" { return true }
                    // Held unless `race`: the GPU-confirmed 1.4-6.4 us/call saving is 0.7-2.7% of
                    // a host-timed call with graph construction, near the 0.993 cutoff at W24;
                    // the selected pair becomes the challenger and must be faster to stay.
                    // Held unless `race`, and only at W24 / W104: at W128 the native rows measured
                    // no gain, so a plain race decides there.
                    let held = rawGDNMode != "race" && w != 128
                    var failed = false
                    // Own label: "wide Q8 sums<w> 4096x2048 GDN native rows" is the matrix-bank race above,
                    // whose calibrated pin would otherwise decide this race untimed.
                    let pairWins = try Qwen4ExpKernelChoice.preferAlternative(
                        held ? "held: wide Q8 raw\(w) 4096x2048 GDN rows" : "wide Q8 raw\(w) 4096x2048 GDN rows",
                        outputs: 4, timeGraphConstruction: true, trials: 20, cutoff: 0.993
                    ) { alt, i in
                        let out = (0 ..< 4).flatMap { offset -> [MLXArray] in
                            let (a, sums) = inputs[(4 * i + offset) % inputs.count]
                            return ((held ? !alt : alt) ? trial : pair).project(a, sums: sums)
                        }
                        if out.count != 4 { failed = true }
                        return out
                    }
                    try fault.check()
                    // A failed timing sample reads as "not faster": in a held race that would pick
                    // the candidate untimed, so keep the selected pair instead.
                    if failed { return false }
                    return held ? !pairWins : pairWins
                }) ?? false
                if won {
                    pair = trial
                    stateLock.withLock { q8WithSums[key] = pair }
                }
                FileHandle.standardError.write(Data(
                    "[qwen4-matrix-rawgdn] W=\(w) p\(p)q\(q) sg\(groups)\(sx ? " sx" : ""): \(!exact ? "MISMATCH, off" : (won ? "bit-exact, used" : "slower, kept"))\n"
                        .utf8))
            }
        }
        for shape in Qwen4ExpAccelQ8.shapes {
            guard let all = byShape[shape] else { continue }
            Qwen4ExpAccelQ8.prepare(all, k: shape[0], n: shape[1], widths: CBv2CopiedWide.widths) { w in
                let key = q8Key(w, shape[0], shape[1])
                if let pair = summed[key] { return { pair($0) } }
                if let launch = kept[key] { return { launch($0) } }
                // No launch of its own: `applyWideQ8` runs the width as 32-row slices, so those are what serves.
                guard w > 32, w % 32 == 0, let rows32 = kept[q8Key(32, shape[0], shape[1])] else { return nil }
                return { a in
                    var parts = [MLXArray]()
                    for start in stride(from: 0, to: w, by: 32) {
                        let xs = contiguous(a[0][0..., start ..< (start + 32), 0...])
                        let out = rows32([xs, a[1], a[2], a[3]])
                        guard out.count == 1 else { return [] }
                        parts.append(out[0])
                    }
                    return [concatenated(parts, axis: 1)]
                }
            }
        }
        if enableKVIFragments {
            let direct = prepareDirectFragments(byShape, sumsRaced: sumsRaced, banks: &fragmentBanks)
            stateLock.withLock { q8Direct = direct }
        }
        prepareKeys(layers, fragments: enableKVIFragments, banks: &fragmentBanks)
    }

    /// Fragment plans for the dense Q8 shapes of `MatrixBank.extraShapes`
    /// at the widths where no sums pair raced one (all of them below 2048
    /// outputs, W=32 and pairless widths at 2048). Each plan is checked
    /// bitwise against the projection served there today, on every table
    /// (plain and with precomputed sums), then raced against it.
    private static func prepareDirectFragments(
        _ byShape: [[Int]: [(QuantizedLinear, MLXArray)]], sumsRaced: Set<Int>,
        banks: inout [[Int]: MatrixBank]
    ) -> [Int: MatrixBank.Plan] {
        var direct = [Int: MatrixBank.Plan]()
        let widths = CBv2CopiedWide.widths.filter { $0 >= 24 && $0 <= 128 && $0 % 8 == 0 }.sorted()
        for (shape, all) in byShape.sorted(by: { ($0.key[1], $0.key[0]) > ($1.key[1], $1.key[0]) })
        where MatrixBank.extraShapes.contains(shape) && !all.isEmpty {
            let (k, n) = (shape[0], shape[1])
            let bank = fragmentBank(shape, all, &banks)
            for w in widths {
                let key = q8Key(w, k, n)
                let note: String
                if sumsRaced.contains(key) {
                    let on = stateLock.withLock({ q8WithSums[key]?.matrix }) != nil
                    note = "sums pair raced fragments -> " + (on ? "selected" : "kept")
                } else if let bank {
                    let (plan, text) = directChoice(w: w, k: k, n: n, all: all, bank: bank)
                    if let plan { direct[key] = plan }
                    note = text
                } else {
                    note = "table not packed -> failed, incumbent serves"
                }
                FileHandle.standardError.write(Data(
                    "[qwen4-wide-q8-fragments] W=\(w) \(k)x\(n) banks=\(all.count): \(note)\n".utf8))
            }
        }
        return direct
    }

    private static func directChoice(
        w: Int, k: Int, n: Int, all: [(QuantizedLinear, MLXArray)], bank: MatrixBank
    ) -> (plan: MatrixBank.Plan?, note: String) {
        // The projection `applyWideQ8` (or its chunked fallback) serves now.
        func served(_ x: MLXArray, _ b: (QuantizedLinear, MLXArray)) -> MLXArray {
            $rows.withValue(w) { Qwen4ExpAffineQMM.apply(b.0, x) }
        }
        let scales: [Float] = [0.25, 2.0, 0.01, 4.0]
        var xs = [MLXArray](), wants = [MLXArray]()
        for (i, b) in all.enumerated() {
            let seed: Int = 0x5746_0000 + w * 131 + k + n + i
            let sample: MLXArray = MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(seed)))
            let scaled: MLXArray = sample * scales[i % scales.count]
            let x = scaled.asType(.bfloat16)
            xs.append(x)
            wants.append(served(x, b))
        }
        let rx: [MLXArray] = (0 ..< 3).map { i in
            let seed: Int = 0x5746_4000 + w * 131 + k + n + i
            let sample: MLXArray = MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(seed)))
            let scaled: MLXArray = sample * Float(0.25)
            return scaled.asType(.bfloat16)
        }
        let evaluated: Bool? = try? withError { fault -> Bool in
            try checkedEval(xs + wants + rx)
            try fault.check()
            return true
        }
        guard evaluated == true else { return (nil, "incumbent failed -> kept") }
        let sumLaunch = sum8.prepare(
            template: [("T", DType.bfloat16)], grid: (w * k / 8, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[w, k / 8]], outputDTypes: [.float32])
        let p0 = w % 16 == 0 ? 2 : (w % 24 == 0 ? 3 : 1)
        let q0 = p0 == 3 ? 1 : (w == 104 ? 4 : 2)
        let narrow = q0 > 1 ? (p0, q0 / 2) : (1, 2)
        var notes = [String]()
        var best: (name: String, plan: MatrixBank.Plan)?
        for (p, q) in [(p0, q0), narrow] {
            let name = "p\(p)q\(q)"
            guard let plan = bank.plan(w, p: p, q: q) else {
                notes.append("\(name) no layout")
                continue
            }
            let exact = (try? withError { fault -> Bool in
                for (i, b) in all.enumerated() {
                    let a = [xs[i], b.0.weight, b.0.scales, b.1]
                    var runs = [plan.apply(a)?.first]
                    if i < 3 {
                        runs.append(sumLaunch([xs[i]]).first.flatMap { plan.apply(a, sums: $0)?.first })
                    }
                    for y in runs {
                        guard let y else { return false }
                        let same = arrayEqual(y.view(dtype: .uint16), wants[i].view(dtype: .uint16))
                        try checkedEval(same)
                        try fault.check()
                        if !same.item(Bool.self) { return false }
                    }
                }
                return true
            }) ?? false
            guard exact else {
                notes.append("\(name) bits DIFFER (failed)")
                continue
            }
            let current = best?.plan
            let selected = (try? withError { _ in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide Q8 \(w) \(k)x\(n) fragments \(name)", outputs: 1,
                    timeGraphConstruction: false, trials: 10, cutoff: 0.985
                ) { alt, i in
                    let b = all[(i * 7) % all.count]
                    let a = [rx[i], b.0.weight, b.0.scales, b.1]
                    if alt { return plan.apply(a) ?? [] }
                    if let current { return current.apply(a) ?? [] }
                    return [served(rx[i], b)]
                }
            }) ?? false
            notes.append("\(name) bit-exact " + (selected ? "selected" : "kept"))
            if selected { best = (name, plan) }
        }
        let result = best.map { "fragments \($0.name)" } ?? "incumbent serves"
        return (best?.plan, (notes + ["-> " + result]).joined(separator: ", "))
    }

    /// Bit-checks and cold-races 0-spill single-read W=64 and W=96 Q8 candidates against
    /// `incumbent` (or sliced `reference` when `incumbent == nil`). Returns a new winner or nil.
    private static func prepareWideQ8Single(
        w: Int, k: Int, n: Int, all: [(QuantizedLinear, MLXArray)],
        reference: MLXFast.MLXFastKernel.Launch, incumbent: MLXFast.MLXFastKernel.Launch?
    ) -> MLXFast.MLXFastKernel.Launch? {
        typealias Launch = MLXFast.MLXFastKernel.Launch
        func slicedRef(_ x: MLXArray, _ q: QuantizedLinear, _ qb: MLXArray) -> MLXArray? {
            var parts = [MLXArray]()
            var r = 0
            while r < w {
                let rem = w - r
                if rem >= 32 {
                    let xs = contiguous(x[0..., r ..< (r + 32), 0...])
                    let part = reference([xs, q.weight, q.scales, qb])
                    guard part.count == 1 else { return nil }
                    parts.append(part[0])
                    r += 32
                } else {
                    let tail = concatenated(
                        [x[0..., r ..< w, 0...], MLXArray.zeros([1, 32 - rem, k], dtype: .bfloat16)],
                        axis: 1)
                    let part = reference([contiguous(tail), q.weight, q.scales, qb])
                    guard part.count == 1 else { return nil }
                    parts.append(part[0][0..., 0 ..< rem, 0...])
                    r = w
                }
            }
            return concatenated(parts, axis: 1)
        }
        var specs = [(name: String, r: Int, tpg: Int, f32x: Int)]()
        if w == 64 {
            specs.append(("r4_t4_f32", 4, 4, 1))
            specs.append(("r4_t4_bf16", 4, 4, 0))
            if n >= 2048 && n % 8 == 0 {
                specs.append(("r8_t4_bf16", 8, 4, 0))
                specs.append(("r8_t4_f32", 8, 4, 1))
            }
        } else if w == 96 {
            specs.append(("wf_r4_t6_f32", 4, 6, 1))
            if n >= 2048 && n % 8 == 0 {
                specs.append(("r8_t4_bf16", 8, 4, 0))
            } else {
                specs.append(("r4_t4_f32", 4, 4, 1))
            }
        } else if w == 104 || w == 128 {
            specs.append(("wf_r4_t8_f32", 4, 8, 1))
            specs.append(("wf_r4_t8_bf16", 4, 8, 0))
            if n >= 2048 && n % 8 == 0 {
                specs.append(("r8_t4_bf16", 8, 4, 0))
            } else {
                specs.append(("r4_t4_f32", 4, 4, 1))
            }
        }
        func identical(_ cand: Launch) -> Bool {
            (try? withError { fault -> Bool in
                for (i, bank) in all.enumerated() {
                    let x = (MLXRandom.normal([1, w, k], key: MLXRandom.key(
                        UInt64(0x5753_0000 + w * 131 + k + n + i))) * (i % 2 == 0 ? 0.25 : 2.0)).asType(.bfloat16)
                    let (q, qb) = bank
                    let y = cand([x, q.weight, q.scales, qb])
                    guard y.count == 1, let ref = slicedRef(x, q, qb) else { return false }
                    let eq = arrayEqual(y[0].view(dtype: .uint16), ref.view(dtype: .uint16))
                    try checkedEval(eq); try fault.check()
                    if !eq.item(Bool.self) { return false }
                }
                return true
            }) ?? false
        }
        let xs = (0 ..< 3).map { i in
            (MLXRandom.normal([1, w, k], key: MLXRandom.key(
                UInt64(0x5753_4000 + w * 131 + k + n + i))) * 0.25).asType(.bfloat16)
        }
        var best: Launch? = incumbent
        var bestName = incumbent == nil ? "sliced\(w / 32)x32" : "incumbent\(w)"
        var changed = false
        for sp in specs {
            let sgs = w / sp.tpg
            let cand = wideQ8SingleKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("W", w), ("K", k), ("N", n),
                    ("R", sp.r), ("TPG", sp.tpg), ("F32X", sp.f32x),
                ],
                grid: (32, sgs * (n / sp.r), 1), threadGroup: (32, sgs, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
            guard identical(cand) else {
                FileHandle.standardError.write(Data("[qwen4-wide-q8-single] W=\(w) \(k)x\(n) \(sp.name) MISMATCH\n".utf8))
                continue
            }
            if wideQ8SingleMode == "force" {
                best = cand; bestName = sp.name; changed = true; break
            }
            let cur = best
            let wins = (try? withError { _ in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide Q8 \(w) \(k)x\(n) \(sp.name) vs \(bestName)", outputs: 1,
                    timeGraphConstruction: false, trials: 10, cutoff: 0.985
                ) { alt, i in
                    let b = all[(i * 7) % all.count]
                    if alt { return cand([xs[i], b.0.weight, b.0.scales, b.1]) }
                    if let cur { return cur([xs[i], b.0.weight, b.0.scales, b.1]) }
                    return slicedRef(xs[i], b.0, b.1).map { [$0] } ?? []
                }
            }) ?? false
            if wins { best = cand; bestName = sp.name; changed = true }
        }
        FileHandle.standardError.write(Data("[qwen4-wide-q8-single] W=\(w) \(k)x\(n) banks=\(all.count) winner=\(bestName)\n".utf8))
        return changed ? best : nil
    }

    private enum PairPick { case chunks, kernel(MLXFast.MLXFastKernel.Launch) }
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
            if stripedQ8 && w == 32 {
                specs.append(("pair8_stripe", 8, 4, 0, 1))
                if k == 4096 { specs.append(("pair4_stripe", 4, 4, 0, 1)) }
            }
            if k % 2048 == 0 {
                specs.append(("pair8_h1", 8, 4, 1, 0))
                specs.append(("pair8_t2_h1", 8, 2, 1, 1))
            }
        }
        if w == 32, k == 2048, n >= 128, n < 2048, n % 8 == 0 {
            specs.append(("narrow8", 8, 4, 0, 1))
        }
        for sp in specs {
            let sgs = w / sp.tpg
            let parts = sp.name.hasSuffix("_stripe") ? 4 : 1
            let f = wideQ8PairKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("W", w), ("K", k), ("N", n),
                    ("R", sp.r), ("TPG", sp.tpg), ("HOIST", sp.hoist), ("F32X", sp.f32x), ("PARTS", parts),
                ],
                grid: (32, sgs * (n / sp.r), 1), threadGroup: (32, sgs / parts, 1),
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
        refs.removeAll()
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
        let ms = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6
        say(String(format: "serves %@ (%d banks, load %.1f ms)", serveName, all.count, ms))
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
        func timeWidth(_ w: Int, batch: Int = 1) -> Double {
            var lNs: UInt64 = 0
            for lo in stride(from: 0, to: nS, by: batch) {
                var r = [MLXArray]()
                for i in lo ..< min(lo + batch, nS) { r += runLayer(i, width: w) }
                let t0 = DispatchTime.now().uptimeNanoseconds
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
        // The short opening must save most of its eight rows, else the 32-row one is better.
        if let short = CBv2CopiedWide.opening, passed.contains(short), passed.contains(32) {
            // From `f205f1dc` (bellum19). The two broad sweeps tested these widths in the same order.
            // Alternate them directly and amortize the per-layer device waits.
            func trial(_ w: Int) -> Double { timeWidth(w, batch: 4) + (sdpaAdd[w] ?? 0) }
            var ratios = [Double]()
            for i in 0 ..< 6 {
                let a = trial(i.isMultiple(of: 2) ? short : 32)
                let b = trial(i.isMultiple(of: 2) ? 32 : short)
                let (small, large) = i.isMultiple(of: 2) ? (a, b) : (b, a)
                ratios.append(large > 0 ? small / large : 9.9)
            }
            let ratio = ratios.sorted()[ratios.count / 2]
            // A short opening leaves room for the accelerated 104-row continuation.
            // The larger opening can only fit 96 rows at the same boundary. The
            // broad timing sweep omits preparation shared by the 24/104 pair.
            let fastContinuation = short == 24 && CBv2CopiedWide.alignBlock == 128
                && passed.contains(104)
                && Qwen4ExpWideGroupFront.served(rows: 104)?.accel != nil
                && Qwen4ExpWideGroupTail.served(rows: 104)?.accel != nil
                && Qwen4ExpAccelQ8.plans(104, k: 2048, n: 12_352)
            let cutoff = fastContinuation ? 1.0 : 0.90
            if ratio > cutoff { passed.remove(short) }
            FileHandle.standardError.write(Data(String(format: "[qwen4-wide-race] opening %d vs 32 rows: ratio=%.3f -> %@ (cut=%.2f)\n", short, ratio, ratio > cutoff ? "32" : "used", cutoff).utf8))
        }
        // A single wide pass has to beat the existing split on this
        // device. Compare at the same total row count, including SDPA.
        if passed.contains(128) {
            let split = passed.contains(24) && passed.contains(104) ? [24, 104] : [32, 96]
            func cost(_ w: Int) -> Double { (tot[w] ?? 0) * 0.5 + (sdpaAdd[w] ?? 0) }
            let base = split.reduce(0.0) { $0 + cost($1) }
            let ratio = base > 0 ? cost(128) / base : 9.9
            if !split.allSatisfy({ passed.contains($0) }) || !(ratio > 0 && ratio < 0.955) {
                passed.remove(128)
            }
            FileHandle.standardError.write(Data(String(format: "[qwen4-wide-race] 128 vs split %.4f -> %@\n", ratio, passed.contains(128) ? "used" : "split").utf8))
        }
        stateLock.withLock { racedOK = passed }
        planeHead.resetPair8State()
    }

    static func serves(width: Int, position: Int, tokenBudget: Int) -> Bool {
        guard CBv2CopiedWide.widths.contains(width), position >= 0,
            stateLock.withLock({ racedOK.contains(width) }),
            Qwen4ExpGDNDeferred.active(positions: width),
            Qwen4ExpPairExperts.wideIsServed(windows: width / 4),
            PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: width),
            Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled
        else { return false }
        return position + width <= tokenBudget
    }

    static func width(of tokens: MLXArray) -> Int {
        guard tokens.ndim == 2, tokens.dim(0) == 1, CBv2CopiedWide.widths.contains(tokens.dim(1))
        else { return 0 }
        let w = tokens.dim(1)
        if logServed && stateLock.withLock({ loggedWidths.insert(w).inserted }) {
            FileHandle.standardError.write(Data("[qwen4-wide] served W=\(w)\n".utf8))
        }
        return w
    }

    static func experts(_ layer: Qwen4ExpDecoderLayer, _ x: MLXArray, sink: Qwen4ExpSettledQ8.Sink? = nil) -> MLXArray? {
        guard CBv2CopiedWide.widths.contains(rows), x.shape == [1, rows, 2048] else { return nil }
        return layer.wideExperts.run(layer.mlp, contiguous(x), sink: sink)?.first
    }
}

extension Qwen4ExpTextModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        Qwen4ExpWideWindow.serves(width: width, position: position, tokenBudget: configuration.indexerBudget)
    }

    package func cbv2PrewarmWideVerify(width: Int, while busy: () -> Bool) {
        Qwen4ExpWidePrewarm.run(width: width, configuration: configuration, while: busy)
    }
}
extension Qwen4ExpModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        languageModel.cbv2ServesWideVerify(width: width, position: position)
    }

    package func cbv2PrewarmWideVerify(width: Int, while busy: () -> Bool) {
        languageModel.cbv2PrewarmWideVerify(width: width, while: busy)
    }
}

/// The buffers a wide round's first two layers allocate, as bytes per window row (35B-A3B shapes:
/// GDN conv and capture buffers, the layer-0 table rows, expert rows). Exact sizes only.
enum Qwen4ExpWidePrewarm {
    static let layers: [(bytes: Int, extraRows: Int, count: Int)] = [
        (49152, 0, 1), (32768, 0, 1), (24704, 0, 1), (24576, 0, 1), (16384, 0, 3), (8192, 0, 3),
        (4096, 0, 6), (1024, 0, 1),
        (49152, 0, 1), (32768, 0, 1), (24704, 0, 1), (24576, 0, 1), (16384, 9, 1), (16384, 0, 7),
        (8192, 0, 1), (4096, 0, 4), (1024, 0, 3),
    ]
    /// What the first 5 ms of a round of 128 rows allocated all the same, in the order of need: 1.5 ms of the host's time. The sizes follow from
    /// the row count. They come before the others and have room of their own. (At 104 rows, behind an opening, the same cost more than it saved.)
    /// `DARKBLOOM_QWEN4_WIDE_PREWARM_FIRST=0`: without them.
    private static let firstNeeded = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_PREWARM_FIRST")
    static let first: [Int: [(bytes: Int, count: Int)]] = [
        128: [
            (98304, 7), (589_824, 6), (65536, 19), (81920, 6), (4_325_376, 3), (278_528, 3), (212_992, 5), (131_072, 19), (1_081_344, 3),
            (147_456, 7), (2_113_536, 4), (3_162_112, 2), (3_145_728, 3), (1_179_648, 1), (32768, 12), (49152, 1), (262_144, 1),
        ],
    ]
    /// `DARKBLOOM_QWEN4_WIDE_PREWARM_MB` (default 50, covers layer 0+1 at W=104/128; at most 64).
    static let capBytes: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PREWARM_MB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return min(64, max(0, raw.flatMap { Int($0) } ?? 50)) << 20
    }()

    static func run(width: Int, configuration: Qwen4ExpTextConfiguration, while busy: () -> Bool) {
        guard width > 0, configuration.hiddenSize == 2048, configuration.linearConvKernelDim == 4,
            configuration.linearNumKeyHeads * configuration.linearKeyHeadDim == 2048,
            configuration.linearNumValueHeads * configuration.linearValueHeadDim == 4096
        else { return }
        var sizes: [Int] = firstNeeded ? (first[width] ?? []).flatMap { Array(repeating: $0.bytes, count: $0.count) } : []
        let early = sizes.reduce(0, +)
        var total = early
        fill: for entry in layers {
            for _ in 0 ..< entry.count {
                let bytes = (width + entry.extraRows) * entry.bytes
                guard total - early + bytes <= capBytes else { break fill }
                sizes.append(bytes)
                total += bytes
            }
        }
        // Skip when memory is tight.
        guard Memory.activeMemory + total <= Memory.memoryLimit / 10 * 9,
            let largest = sizes.max(), let source = calloc(largest, 1)
        else { return }
        defer { free(source) }
        let bytes = source.assumingMemoryBound(to: UInt8.self)
        var held: [MLXArray] = []
        held.reserveCapacity(sizes.count)
        for size in sizes {
            guard busy() else { break }
            held.append(MLXArray(UnsafeBufferPointer(start: bytes, count: size), [size]))
        }
        // `held` ends here: each buffer returns to the cache.
    }
}
