// Qwen4ExpWideHCNormFast.swift
// Standalone 0-ULP 4-stream sharedBranch single-barrier vectorized wide HC normWithSums
// (`qwen4_hc_wide_norm_fast_sums`, RESIDUAL=true, H=2048) for `048cd211` (`3937c25c`) on
// P2 (W=24+104) and P3 (W=128) across 79/80 HC calls/pass:
//  - Reads `branch` once instead of 4x (-125.8 MiB/pass on P2 & P3).
//  - Cuts threadgroups & barriers -75% (4 -> 1 per token).
//  - Vectorizes `hyper`, `branch`, `inject`, `hidden`, `normed` (8B `uint2`) and `weight`
//    (`vec<WT, 4>`) for 4x fewer load/store instructions.
//  - Strictly orthogonal to `048cd211`'s `WideDown`/`WideUp` fragment projections (zero H1
//    proj overlap; uses `048cd211`'s `struct WideSet.sums` flag cleanly).
//  - Guarded by dtype-keyed `NormKey(tokens, weight)` restricted to `residual && sums`,
//    3-scale [0.05, 1, 4] 0-ULP uint16/uint32 bit-check, and disjoint cold-buffer race
//    (12 buffers = 68-84 MiB >> 48 MiB SLC on W=104/128, 18 on W=24, 14 trials, < 0.985).
// Kill switch: `DARKBLOOM_QWEN4_WIDE_HC_NORM_FAST=0`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideHCNormFast {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HC_NORM_FAST")

    private struct NormKey: Hashable {
        let tokens: Int
        let weight: DType
    }

    private static let normLock = NSLock()
    nonisolated(unsafe) private static var selectedNorms = [NormKey: Launch]()

    static func clearNorms() {
        normLock.withLock { selectedNorms.removeAll() }
    }

    static func normLaunch(tokens: Int, weight: DType, residual: Bool, sums: Bool) -> Launch? {
        guard enabled, residual, sums else { return nil }
        return normLock.withLock { selectedNorms[NormKey(tokens: tokens, weight: weight)] }
    }

    private static let wideNormSumsSource = """
        const uint lid = thread_position_in_threadgroup.x;
        const uint tok = threadgroup_position_in_grid.z;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const vec<T, 4> bv = as_type<vec<T, 4>>(*(const device uint2*)(branch + size_t(tok) * 2048u + lid * 4u));
        const vec<T, 4> gv = as_type<vec<T, 4>>(*(const device uint2*)(inject + size_t(tok) * 4u));
        threadgroup float shared[64];
        float xs[4][4];
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
          const size_t base = (size_t(tok) * 4u + s) * 2048u + lid * 4u;
          const vec<T, 4> hv = as_type<vec<T, 4>>(*(const device uint2*)(hyper + base));
          vec<T, 4> hvec;
          float total = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) {
            const T weighted = bv[i] * gv[s];
            const T h = hv[i] + weighted;
            hvec[i] = h;
            const float y = static_cast<float>(h);
            xs[s][i] = y;
            const float sq = y * y;
            total = sq + total;
          }
          *(device uint2*)(hidden + base) = as_type<uint2>(hvec);
          const float partial = simd_sum(total);
          if (lane == 0u) { shared[s * 16u + simd_gid] = partial; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv0 = inv[0], eps0 = eps[0];
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
          const size_t base = (size_t(tok) * 4u + s) * 2048u + lid * 4u;
          const float value = (lane < 16u) ? shared[s * 16u + lane] : 0.0f;
          const float sum = simd_sum(value);
          const float mean = sum * inv0;
          const float shifted = mean + eps0;
          const float r = metal::precise::rsqrt(shifted);
          const vec<WT, 4> gamma = *(const device vec<WT, 4>*)(weight + s * 2048u + lid * 4u);
          vec<T, 4> rounded;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) {
            const float scaled = xs[s][i] * r;
            const float factor = 1.0f + static_cast<float>(gamma[i]);
            const float out = scaled * factor;
            rounded[i] = T(out);
          }
          *(device uint2*)(normed + base) = as_type<uint2>(rounded);
          const uint2 pair = as_type<uint2>(rounded);
          const uint2 other = simd_shuffle_xor(pair, ushort(1));
          if ((lane & 1u) == 0u) {
            const vec<T, 4> next = as_type<vec<T, 4>>(other);
            float total8 = 0.0f;
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) total8 += float(rounded[i]);
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) total8 += float(next[i]);
            norm_sums[base / 8u] = total8;
          }
        }
        """

    private static let wideNormSumsKernel = MLXFast.metalKernel(
        name: "qwen4_hc_wide_norm_fast_sums",
        inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"],
        outputNames: ["hidden", "normed", "norm_sums"],
        source: wideNormSumsSource,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    static func prepareNorm(
        norm: Qwen4ExpRMSNorm, width w: Int, incumbent: Launch
    ) {
        guard enabled, w >= 24, w <= 128, w % 8 == 0,
            norm.dimensions == 8192, norm.groupSize == 2048,
            norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32
        else { return }
        let wt = norm.weight.dtype
        let key = NormKey(tokens: w, weight: wt)
        let cand = wideNormSumsKernel.prepare(
            template: [("T", DType.bfloat16), ("WT", wt)],
            grid: (512, 1, w), threadGroup: (512, 1, 1),
            outputShapes: [[1, w, 8192], [1, w, 8192], [w, 1024]],
            outputDTypes: [.bfloat16, .bfloat16, .float32])
        let eps = MLXArray([norm.eps])
        let inv = MLXArray([Float(1.0 / 2048.0)])
        let perI = w >= 96 ? 4 : 6
        let totalBanks = 3 * perI
        let won = (try? withError { error -> Bool in
            // 3-scale 0-ULP bit-exact check on all 3 outputs (hidden, normed, norm_sums).
            for (si, sc) in [Float(0.05), Float(1.0), Float(4.0)].enumerated() {
                let baseSeed = UInt64(0x484E_1000 + w * 32 + si * 4)
                let h = (MLXRandom.normal([1, w, 8192], key: MLXRandom.key(baseSeed)) * sc).asType(.bfloat16)
                let b = (MLXRandom.normal([1, w, 2048], key: MLXRandom.key(baseSeed + 1)) * sc).asType(.bfloat16)
                let g = (MLXRandom.normal([1, w, 4], key: MLXRandom.key(baseSeed + 2)) * sc).asType(.bfloat16)
                let args = [h, b, g, norm.weight, eps, inv]
                let ref = incumbent(args)
                let got = cand(args)
                guard ref.count == 3, got.count == 3 else { return false }
                let eq: [MLXArray] = [
                    arrayEqual(ref[0].view(dtype: .uint16), got[0].view(dtype: .uint16)),
                    arrayEqual(ref[1].view(dtype: .uint16), got[1].view(dtype: .uint16)),
                    arrayEqual(ref[2].view(dtype: .uint32), got[2].view(dtype: .uint32)),
                ]
                try checkedEval(eq)
                try error.check()
                guard eq.allSatisfy({ $0.item(Bool.self) }) else { return false }
            }
            // Disjoint cold-buffer race (68-84 MiB >> 48 MiB SLC on W=104/128).
            let coldArgs: [[MLXArray]] = (0 ..< totalBanks).map { idx in
                let baseSeed = UInt64(0x484E_2000 + w * 64 + idx * 4)
                let h = (MLXRandom.normal([1, w, 8192], key: MLXRandom.key(baseSeed)) * 0.5).asType(.bfloat16)
                let b = (MLXRandom.normal([1, w, 2048], key: MLXRandom.key(baseSeed + 1)) * 0.5).asType(.bfloat16)
                let g = (MLXRandom.normal([1, w, 4], key: MLXRandom.key(baseSeed + 2)) * 0.5).asType(.bfloat16)
                return [h, b, g, norm.weight, eps, inv]
            }
            try checkedEval(coldArgs.flatMap { [$0[0], $0[1], $0[2]] })
            let ok = try Qwen4ExpKernelChoice.preferAlternative(
                "wide hc norm fast W=\(w)", outputs: perI * 3,
                timeGraphConstruction: false, trials: 14, cutoff: 0.985
            ) { alt, i in
                var ys = [MLXArray]()
                ys.reserveCapacity(perI * 3)
                let target = alt ? cand : incumbent
                for j in 0 ..< perI {
                    ys += target(coldArgs[i * perI + j])
                }
                return ys
            }
            try error.check()
            return ok
        }) ?? false
        if won { normLock.withLock { selectedNorms[key] = cand } }
        FileHandle.standardError.write(
            Data("[qwen4-wide-hc-norm] W=\(w): bit-exact \(won ? "selected" : "kept incumbent")\n".utf8))
    }
}
