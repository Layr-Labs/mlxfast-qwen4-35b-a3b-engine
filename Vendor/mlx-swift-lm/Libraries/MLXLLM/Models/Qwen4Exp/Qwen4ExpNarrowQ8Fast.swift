// Copyright © 2026 Eigen Labs / Darkbloom.
// Narrow-window (W=2..4) Q8 dense verify (GDN in_proj, out_proj, QSA o_proj):
// fixes q8_sb20i_r4's 2x activation reload (t-outer), adds reads-first pw[R],
// coalesced simd_shuffle factor hoisting for dense/inter/sb20i, and races R=2/R=4
// cold across 12 in_proj (322 MiB) & 16 out_proj (142 MiB) real banks.
// 0-ULP bit-exact. Kill: DARKBLOOM_QWEN4_NARROW_Q8_FAST=0|force.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension Qwen4ExpVerifyTile8 {
    enum NarrowQ8Mode: Sendable { case off, auto, force }

    static let narrowQ8Mode: NarrowQ8Mode = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_NARROW_Q8_FAST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "off"].contains(r) { return .off }
        return r == "force" ? .force : .auto
    }()

    private static let narrowQ8Header = Qwen4ExpLaneSums.header + "\n" + Qwen4ExpSB20Interleaved.decodeHeader + """

template <typename T, int K, int TC, int R, int SBM>
inline void q8_narrow_fast_impl(
    const device T* x, const device uint* w,
    const device T* scales, const device T* biases,
    const device uint* sb, const device uint* mt,
    device T* y, uint ns, uint row, uint lane) {
  static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2 && K % 2048 == 0 && TC <= 4, "q8 narrow align");
  constexpr uint G = uint(K) / 64u, W20 = (uint(K) / 512u) * 5u;
  uint lut = 0u;
  if constexpr (SBM == 2) lut = mt[lane];
  float res[TC][R] = {};
  #pragma clang loop unroll(disable)
  for (uint st = 0u; st < uint(K); st += 2048u) {
    uint fac[R];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < uint(R); ++r) {
      if constexpr (SBM == 0) {
        const uint gi = (row + r) * G + (st >> 6u) + lane;
        fac[r] = as_type<uint>(ushort2(as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
      } else if constexpr (SBM == 1) {
        fac[r] = sb[(row + r) * G + (st >> 6u) + lane];
      } else {
        fac[r] = (lane < 20u) ? sb[(row + r) * W20 + ((st >> 9u) * 5u) + lane] : 0u;
      }
    }
    #pragma clang loop unroll(disable)
    for (uint sp = 0u; sp < 8u; ++sp) {
      const uint col = st + sp * 256u + lane * 8u;
      const ushort own = ushort(sp * 4u + (lane >> 3u));
      uint2 pw[R];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0u; r < uint(R); ++r) {
        pw[r] = uint2(*(const device packed_uint2*)(w + (row + r) * (uint(K) / 4u) + (col >> 2u)));
      }
      half4 lo[R], hi[R];
      float sr[R], br[R];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0u; r < uint(R); ++r) {
        const half4 ev = as_type<half4>((pw[r] & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((pw[r] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        lo[r] = half4(ev.x, od.x, ev.y, od.y);
        hi[r] = half4(ev.z, od.z, ev.w, od.w);
        if constexpr (SBM == 2) {
          const float2 v = sb20i_row(fac[r], uint(own) >> 3u, uint(own) & 7u, lut, mt);
          sr[r] = v.x; br[r] = v.y;
        } else {
          const ushort2 p = as_type<ushort2>(simd_shuffle(fac[r], own));
          sr[r] = float(as_type<T>(p.x)); br[r] = float(as_type<T>(p.y));
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < TC; ++t) {
        const device packed_ushort4* a = (const device packed_ushort4*)(x + uint(t) * uint(K) + col);
        const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
        const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
        float sum = 0.0f;
        for (int j = 0; j < 4; ++j) sum += u[j];
        for (int j = 0; j < 4; ++j) sum += v[j];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < uint(R); ++r) {
          float d = 0.0f;
          for (int j = 0; j < 4; ++j) d += u[j] * float(lo[r][j]);
          for (int j = 0; j < 4; ++j) d += v[j] * float(hi[r][j]);
          res[t][r] += sr[r] * d + sum * br[r];
        }
      }
    }
  }
  constexpr int NV = TC * R;
  constexpr int NP = NV <= 4 ? 4 : (NV <= 8 ? 8 : 16);
  float flat[NP];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < NP; ++i) flat[i] = i < NV ? res[i / R][i % R] : 0.0f;
  const float val0 = qwen4_lane_sum<NP>(flat, lane);
  if (lane < uint(NV)) y[(lane / uint(R)) * ns + row + (lane % uint(R))] = T(val0);
}
"""

    private static let narrowQ8DenseKernel = MLXFast.metalKernel(
        name: "qwen4_q8_narrow_fast_dense",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
const uint row = (threadgroup_position_in_grid.z * 2u + simdgroup_index_in_threadgroup) * uint(R);
q8_narrow_fast_impl<T, K_SIZE, TC, R, 0>(x, w, scales, biases, w, w, y, uint(N_SIZE), row, thread_index_in_simdgroup);
""",
        header: narrowQ8Header, ensureRowContiguous: true)

    private static let narrowQ8SBKernel = MLXFast.metalKernel(
        name: "qwen4_q8_narrow_fast_sb",
        inputNames: ["x", "w", "sb", "mt"],
        outputNames: ["y"],
        source: """
const uint row = (threadgroup_position_in_grid.z * 2u + simdgroup_index_in_threadgroup) * uint(R);
q8_narrow_fast_impl<T, K_SIZE, TC, R, SBM>(x, w, x, x, sb, mt, y, uint(N_SIZE), row, thread_index_in_simdgroup);
""",
        header: narrowQ8Header, ensureRowContiguous: true)

    func prepareNarrowQ8Fast(
        inBanks: [QuantizedLinear], outBanks: [QuantizedLinear],
        curPlan: inout (stream: StreamOrDevice, windows: [Int: Window])
    ) {
        guard Self.narrowQ8Mode != .off, Device.defaultDevice().deviceType == .gpu else { return }
        func sameBits(_ g: MLXArray?, _ w: MLXArray?) -> Bool {
            guard let g, let w, g.shape == w.shape, g.dtype == w.dtype else { return false }
            let ok = all(g.view(dtype: .uint16) .== w.view(dtype: .uint16))
            return (try? checkedEval([ok])) != nil && ok.item(Bool.self)
        }
        for (tag, k, n, allB, rc) in [("in_proj", 2048, 12_352, inBanks, 12), ("out_proj", 4096, 2048, outBanks, 16)]
            where !allB.isEmpty && n.isMultiple(of: 8)
        {
            let race = allB.count > rc && rc > 1
                ? (0 ..< rc).map { allB[$0 * (allB.count - 1) / (rc - 1)] } : allB
            let checkIdx = race.count >= 3 ? [0, race.count / 2, race.count - 1] : Array(0 ..< race.count)
            for rows in 2 ... 4 {
                guard var win = curPlan.windows[rows], let denseInc = win.launches[k] else { continue }
                let activeSB = win.sbLaunches[k]
                let sbm = activeSB?.mode ?? 0
                let xs = [Float(0.01), 0.5, 4.0].enumerated().map {
                    (MLXRandom.normal([1, rows, k], key: MLXRandom.key(UInt64(0x6E51_0000 + k + rows * 16 + $0.0))) * $0.1).asType(.bfloat16)
                }
                guard (try? checkedEval(xs)) != nil else { continue }
                var bestName = "incumbent"
                var bestLaunch: MLXFast.MLXFastKernel.Launch = activeSB?.launch ?? denseInc
                var wonAny = false
                var logParts = [String]()
                for r in [2, 4] {
                    let res: (exact: Bool, won: Bool, ratio: Double, launch: MLXFast.MLXFastKernel.Launch?) =
                        (try? withError { err in
                            let cand: MLXFast.MLXFastKernel.Launch
                            if sbm == 0 {
                                cand = Self.narrowQ8DenseKernel.prepare(
                                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows), ("R", r)],
                                    grid: (32, 2, n / (2 * r)), threadGroup: (32, 2, 1),
                                    outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
                            } else {
                                cand = Self.narrowQ8SBKernel.prepare(
                                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows), ("R", r), ("SBM", sbm)],
                                    grid: (32, 2, n / (2 * r)), threadGroup: (32, 2, 1),
                                    outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
                            }
                            try err.check()
                            CBv2DeferredHostFill.resolveBeforeEvaluation()
                            for x in xs {
                                for ci in checkIdx {
                                    guard let (wt, sc, bi) = Self.packedBank(race[ci], k: k, n: n) else { return (false, false, 1.0, nil) }
                                    let ref = denseInc([x, wt, sc, bi]).first
                                    let got: MLXArray?
                                    if sbm == 0 {
                                        got = cand([x, wt, sc, bi]).first
                                    } else {
                                        guard let b = Self.q8SB(forWeight: wt, scales: sc, biases: bi, mode: sbm) else {
                                            return (false, false, 1.0, nil)
                                        }
                                        got = cand([x, wt, b.0, b.1]).first
                                    }
                                    try err.check()
                                    guard sameBits(got, ref) else { return (false, false, 1.0, nil) }
                                }
                            }
                            if Self.narrowQ8Mode == .force { return (true, true, 0.0, cand) }
                            let curBest = bestLaunch
                            let (won, ratio) = Self.coldRace(count: race.count, trials: 16, cutoff: 0.985) { alt, i in
                                guard let (wt, sc, bi) = Self.packedBank(race[i], k: k, n: n) else { return nil }
                                let x = xs[i % 3]
                                let fn = alt ? cand : curBest
                                if sbm == 0 { return fn([x, wt, sc, bi]) }
                                guard let b = Self.q8SB(forWeight: wt, scales: sc, biases: bi, mode: sbm) else { return nil }
                                return fn([x, wt, b.0, b.1])
                            }
                            try err.check()
                            return (true, won, ratio, won ? cand : nil)
                        }) ?? (false, false, 1.0, nil)
                    if res.exact {
                        logParts.append("r\(r)=\(String(format: "%.4f", res.ratio))\(res.won ? "*" : "")")
                        if res.won, let l = res.launch {
                            bestName = "r\(r)"
                            bestLaunch = l
                            wonAny = true
                            if Self.narrowQ8Mode == .force { break }
                        }
                    } else {
                        logParts.append("r\(r)=MISMATCH")
                    }
                }
                if wonAny {
                    if sbm == 0 {
                        win.launches[k] = bestLaunch
                    } else {
                        win.sbLaunches[k] = (sbm, bestLaunch)
                    }
                    curPlan.windows[rows] = win
                }
                FileHandle.standardError.write(Data(
                    "[qwen4-narrow-q8] \(tag) r\(rows) sbm=\(sbm) banks=\(race.count) \(logParts.joined(separator: " ")) -> \(bestName)\n".utf8))
            }
        }
    }
}
