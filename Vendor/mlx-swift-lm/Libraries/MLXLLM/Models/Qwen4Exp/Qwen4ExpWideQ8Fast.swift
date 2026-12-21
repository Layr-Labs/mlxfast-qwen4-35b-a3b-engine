// Qwen4ExpWideQ8Fast.swift
// Hoisted-scale, aligned-uint2, direct-half4, and 8-token (R=4, T=8) wide Q8 dense
// kernels for P2/P3 wide decode (W=24, 104, 128). Bit-exact (0-ULP) to `useSum8` /
// `Qwen4ExpAffineQMM`, load-time verified on all banks + contraction probe, and cold-raced
// head-to-head against the actual winning `useSum8` incumbent (< 0.985 cutoff).
// Kill switch: `DARKBLOOM_QWEN4_WIDE_Q8_FAST=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideQ8Fast {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_Q8_FAST")

    private static let fastHeader = """
        using namespace metal;
        template <int M, int STRIDE, bool DUAL>
        struct WQ8FastLaneHalve {
          static __attribute__((always_inline)) inline float run(const thread float* v, uint lane) {
            const bool upper = (lane & uint(STRIDE)) != 0u;
            float next[M / 2];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < M / 2; ++i) {
              const float va = v[2 * i], vb = v[2 * i + 1];
              if constexpr (DUAL && STRIDE <= 2) {
                const float lo = va + simd_shuffle_xor(va, ushort(STRIDE));
                const float hi = vb + simd_shuffle_xor(vb, ushort(STRIDE));
                next[i] = select(lo, hi, upper);
              } else {
                next[i] = select(va, vb, upper) + simd_shuffle_xor(select(vb, va, upper), ushort(STRIDE));
              }
            }
            return WQ8FastLaneHalve<M / 2, 2 * STRIDE, DUAL>::run(next, lane);
          }
        };
        template <int STRIDE, bool DUAL>
        struct WQ8FastLaneHalve<1, STRIDE, DUAL> {
          static __attribute__((always_inline)) inline float run(const thread float* v, uint) {
            float x = v[0];
            _Pragma("clang loop unroll(full)")
            for (int s = STRIDE; s < 32; s *= 2) x = x + simd_shuffle_xor(x, ushort(s));
            return x;
          }
        };
        """

    private static let fastKernel = MLXFast.metalKernel(
        name: "qwen4_wide_q8_use_sum8_fast",
        inputNames: ["x", "w", "scales", "biases", "sums"],
        outputNames: ["y"],
        source: """
            constexpr uint R = uint(ROWS), TK = uint(TOKENS);
            static_assert(K % 2048 == 0 && (ROWS == 4 || ROWS == 8) && (TOKENS == 4 || TOKENS == 8) && ROWS * TOKENS == 32, "tile");
            const uint group = threadgroup_position_in_grid.y;
            const uint local = simdgroup_index_in_threadgroup;
            const uint sg = STRIPE == 2 ? (group % uint(PARTS)) * 2u + (local & 1u)
                : (STRIPE == 1 ? group % uint(PARTS)
                : (group % uint(PARTS)) * uint(SG) + local);
            const uint block = group / uint(PARTS);
            const uint r0 = STRIPE == 2 ? (block * uint(SG / 2) + (local >> 1u)) * R
                : (STRIPE == 1 ? (block * uint(SG) + local) * R
                : block * R);
            const uint read0 = min(r0, uint(N) - R);
            const uint t0 = sg * TK, lane = thread_index_in_simdgroup;
            const uint GS = uint(K) >> 6u;
            float acc[32] = {};
            #pragma clang loop unroll(disable)
            for (uint st = 0u; st < uint(K); st += 2048u) {
              uint fac[R];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < R; ++r) {
                const uint gi = (read0 + r) * GS + (st >> 6u) + lane;
                fac[r] = as_type<uint>(ushort2(as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
              }
              #pragma clang loop unroll(disable)
              for (uint sp = 0u; sp < 8u; ++sp) {
                const uint col = st + sp * 256u + lane * 8u;
                const ushort own = ushort(sp * 4u + (lane >> 3u));
                float4 uf[F32X ? TK : 1], vf[F32X ? TK : 1];
                uint4 pk[F32X ? 1 : TK];
                float sm[TK];
                _Pragma("clang loop unroll(full)")
                for (uint t = 0u; t < TK; ++t) {
                  const uint off = (t0 + t) * uint(K) + col;
                  const uint4 raw = *(const device uint4*)(x + off);
                  if constexpr (F32X != 0) {
                    uf[t] = float4(as_type<vec<T, 4>>(raw.xy));
                    vf[t] = float4(as_type<vec<T, 4>>(raw.zw));
                  } else {
                    pk[t] = raw;
                  }
                  sm[t] = sums[off >> 3u];
                }
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < R; ++r) {
                  const uint off = (read0 + r) * uint(K) + col;
                  const uint2 pw = *(const device uint2*)(w + (off >> 2u));
                  const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                  const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                  const ushort2 sb = as_type<ushort2>(simd_shuffle(fac[r], own));
                  const float sc = float(as_type<T>(sb.x)), bi = float(as_type<T>(sb.y));
                  _Pragma("clang loop unroll(full)")
                  for (uint t = 0u; t < TK; ++t) {
                    float4 ut, vt;
                    if constexpr (F32X != 0) {
                      ut = uf[t]; vt = vf[t];
                    } else {
                      ut = float4(as_type<vec<T, 4>>(pk[t].xy));
                      vt = float4(as_type<vec<T, 4>>(pk[t].zw));
                    }
                    float q = 0.0f;
                    q += ut.x * float(ev.x); q += ut.y * float(od.x);
                    q += ut.z * float(ev.y); q += ut.w * float(od.y);
                    q += vt.x * float(ev.z); q += vt.y * float(od.z);
                    q += vt.z * float(ev.w); q += vt.w * float(od.w);
                    acc[t * R + r] += sc * q + sm[t] * bi;
                  }
                }
              }
            }
            const float val = WQ8FastLaneHalve<32, 1, DUAL != 0>::run(acc, lane);
            const uint rr = read0 + lane % R;
            if (rr >= r0) y[(t0 + lane / R) * uint(N) + rr] = T(val);
            """,
        header: fastHeader,
        ensureRowContiguous: true)

    private static func makeLaunch(
        w: Int, k: Int, n: Int, r: Int, t: Int, sg: Int, stripe: Int, f32x: Int, dual: Int
    ) -> Launch? {
        guard k % 2048 == 0, (r == 4 && t == 8) || (r == 8 && t == 4),
            stripe >= 0 && stripe <= 2
        else { return nil }
        if stripe == 2 && (sg < 2 || sg % 2 != 0) { return nil }
        let span = stripe == 2 ? 2 * t : (stripe == 1 ? t : sg * t)
        let tileRows = stripe == 2 ? sg / 2 : (stripe == 1 ? sg : 1)
        guard w % span == 0, tileRows == 1 || n % (r * tileRows) == 0 else { return nil }
        let tiles = (n + r - 1) / r
        guard ((w / t) * tiles) % sg == 0 else { return nil }
        return fastKernel.prepare(
            template: [
                ("T", DType.bfloat16), ("K", k), ("N", n),
                ("ROWS", r), ("TOKENS", t), ("PARTS", w / span),
                ("SG", sg), ("STRIPE", stripe), ("F32X", f32x), ("DUAL", dual),
            ],
            grid: (32, (w / t) * tiles, 1),
            threadGroup: (32, sg, 1),
            outputShapes: [[1, w, n]],
            outputDTypes: [.bfloat16])
    }

    private struct CandidateSpec {
        let name: String
        let r: Int
        let t: Int
        let sg: Int
        let stripe: Int
        let f32x: Int
        let dual: Int
    }

    /// Bit-check and cold-race hoisted/8-token `useSum8` candidates directly against
    /// the actual installed `priorSecond` (or `reference` when `priorSecond == nil`).
    /// Returns a replacement `second` launch only if bit-exact across all banks and
    /// faster by >= 1.5% (< 0.985) in a 16-trial alternating cold-bank race.
    static func refineSumCandidate(
        w: Int, k: Int, n: Int, all: [(QuantizedLinear, MLXArray)],
        reference: Launch, sumLaunch: Launch, priorSecond: Launch?
    ) -> Launch? {
        guard enabled, (w == 24 || w == 104 || w == 128),
            k == 2048 || k == 4096, n >= 2048, n % 8 == 0, n <= 65536, !all.isEmpty
        else { return nil }

        let scales: [Float] = [0.125, 1.0, 4.0]
        var xs = [MLXArray]()
        var preSums = [MLXArray]()
        for i in 0 ..< 3 {
            let seed: Int = 0x5758_0000 + w * 97 + k + n + i
            let key = MLXRandom.key(UInt64(seed))
            let sample: MLXArray = MLXRandom.normal([1, w, k], key: key)
            let sc: Float = scales[i]
            let xArr: MLXArray = (sample * sc).asType(.bfloat16)
            xs.append(xArr)
            guard let sArr = sumLaunch([xArr]).first else { return nil }
            preSums.append(sArr)
        }
        // Contraction & subnormal edge probe.
        var edgeHost = [Float](repeating: 0.0, count: w * k)
        for t in 0 ..< w {
            let c = ((t * 53) % (k / 8)) * 8 + 2 * (t % 4)
            edgeHost[t * k + c] = 1.0
            edgeHost[t * k + c + 1] = 0x1p-23
            edgeHost[t * k + ((c + 8) % k)] = -3000.0
        }
        let edgeX = MLXArray(edgeHost, [1, w, k]).asType(.bfloat16)
        guard let edgeSums = sumLaunch([edgeX]).first else { return nil }
        do {
            try checkedEval(xs + preSums + [edgeX, edgeSums])
        } catch {
            return nil
        }

        let dualR8 = (k == 2048 && n >= 8192) ? 1 : 0
        let sgS0 = w == 128 ? 8 : 2
        let sgS1 = (w == 128 && n >= 8192) || (w == 104 && n > 8192) ? 8 : 4
        let sgS2 = w == 24 ? 4 : 8

        var specs: [CandidateSpec] = [
            CandidateSpec(name: "hoist_r8t4_s0", r: 8, t: 4, sg: sgS0, stripe: 0, f32x: 1, dual: dualR8),
            CandidateSpec(name: "hoist_r8t4_s1", r: 8, t: 4, sg: sgS1, stripe: 1, f32x: 1, dual: dualR8),
            CandidateSpec(name: "hoist_r8t4_s2", r: 8, t: 4, sg: sgS2, stripe: 2, f32x: 1, dual: dualR8),
            CandidateSpec(name: "hoist_r4t8_s1_bf16", r: 4, t: 8, sg: 4, stripe: 1, f32x: 0, dual: 0),
        ]
        if w == 24 || w == 128 {
            specs.append(CandidateSpec(name: "hoist_r4t8_s0_bf16", r: 4, t: 8, sg: w == 128 ? 8 : 3, stripe: 0, f32x: 0, dual: 0))
        }
        if n >= 8192 {
            specs.append(CandidateSpec(name: "hoist_r4t8_s1_sg8_bf16", r: 4, t: 8, sg: 8, stripe: 1, f32x: 0, dual: 0))
        }
        if w % 16 == 0 {
            specs.append(CandidateSpec(name: "hoist_r4t8_s2_bf16", r: 4, t: 8, sg: 8, stripe: 2, f32x: 0, dual: 0))
        }
        specs.append(CandidateSpec(name: "hoist_r4t8_s1_f32", r: 4, t: 8, sg: 4, stripe: 1, f32x: 1, dual: 0))

        var currentBest = priorSecond
        var bestLabel: String? = nil

        for sp in specs {
            guard let cand = makeLaunch(
                w: w, k: k, n: n, r: sp.r, t: sp.t, sg: sp.sg, stripe: sp.stripe, f32x: sp.f32x, dual: sp.dual)
            else { continue }

            let prior = currentBest
            let label = "wide Q8 sums\(w) \(k)x\(n) \(sp.name)"
            let won = (try? withError { fault -> Bool in
                // 0-ULP parity check across every bank of this shape + edge probe.
                for i in all.indices {
                    let b = all[i]
                    let xi = xs[i % 3]
                    let si = preSums[i % 3]
                    let r = reference([xi, b.0.weight, b.0.scales, b.1])
                    let y = cand([xi, b.0.weight, b.0.scales, b.1, si])
                    guard r.count == 1, y.count == 1 else { return false }
                    let same = arrayEqual(r[0].view(dtype: .uint16), y[0].view(dtype: .uint16))
                    try checkedEval(same); try fault.check()
                    if !same.item(Bool.self) { return false }
                }
                do {
                    let b0 = all[0]
                    let r = reference([edgeX, b0.0.weight, b0.0.scales, b0.1])
                    let y = cand([edgeX, b0.0.weight, b0.0.scales, b0.1, edgeSums])
                    guard r.count == 1, y.count == 1 else { return false }
                    let same = arrayEqual(r[0].view(dtype: .uint16), y[0].view(dtype: .uint16))
                    try checkedEval(same); try fault.check()
                    if !same.item(Bool.self) { return false }
                }
                // Cold-bank head-to-head race directly against actual incumbent (`prior`).
                // When both arms use identical `sum8`, time the `second` kernel on `preSums`
                // (exact match to GDN/QSA pre-summed calls and eliminates common `sum8` noise);
                // when racing against unsummed `reference`, include `sumLaunch` in `alt`.
                return try Qwen4ExpKernelChoice.preferAlternative(
                    label, outputs: 4,
                    timeGraphConstruction: false, trials: 16, cutoff: 0.985
                ) { alt, i in
                    var ys = [MLXArray]()
                    ys.reserveCapacity(4)
                    for j in 0 ..< 4 {
                        let idx = i * 4 + j
                        let b = all[idx % all.count]
                        let xi = xs[idx % 3]
                        if let prior {
                            let si = preSums[idx % 3]
                            let out = (alt ? cand : prior)([xi, b.0.weight, b.0.scales, b.1, si])
                            guard out.count == 1 else { return [] }
                            ys.append(out[0])
                        } else if alt {
                            guard let si = sumLaunch([xi]).first else { return [] }
                            let out = cand([xi, b.0.weight, b.0.scales, b.1, si])
                            guard out.count == 1 else { return [] }
                            ys.append(out[0])
                        } else {
                            let out = reference([xi, b.0.weight, b.0.scales, b.1])
                            guard out.count == 1 else { return [] }
                            ys.append(out[0])
                        }
                    }
                    return ys
                }
            }) ?? false

            if won {
                currentBest = cand
                bestLabel = sp.name
            }
        }

        if let bestLabel {
            FileHandle.standardError.write(
                Data("[qwen4-wide-q8-fast] W=\(w) \(k)x\(n): selected \(bestLabel)\n".utf8))
            return currentBest
        }
        return nil
    }
}
