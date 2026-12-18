// Copyright © 2026 Eigen Labs / Darkbloom.
// Metal 4.1 NAX 8-row (`Pair8` `W=8`) 8-bit g64 verify (`bf16_reg`),
// strictly gated by load-time 0-ULP `sameBits` against `Qwen4ExpVerifyTile8`.
// Env: `DARKBLOOM_QWEN4_VERIFY_NAX8=0|1|force`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpVerifyNax8 {
    static let mode: (enabled: Bool, force: Bool) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_NAX8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "0"
        if ["0", "false", "off", "no", ""].contains(raw) { return (false, false) }
        if ["1", "true", "on", "yes"].contains(raw) { return (true, false) }
        return (true, true)
    }()

    private static func packed(_ q: QuantizedLinear, k: Int, n: Int)
        -> (MLXArray, MLXArray, MLXArray)?
    {
        guard q.bits == 8, q.groupSize == 64, q.globalScale == nil,
            let biases = q.biases, biases.dtype == .bfloat16, biases.ndim == 2,
            biases.shape2 == (n, k / 64), q.weight.dtype == .uint32, q.weight.ndim == 2,
            q.weight.shape2 == (n, k / 4), q.scales.dtype == .bfloat16, q.scales.ndim == 2,
            q.scales.shape2 == (n, k / 64)
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    static func qualify(
        _ banks: [QuantizedLinear], k: Int, n: Int,
        joined incumbentJoined: MLXFast.MLXFastKernel.Launch,
        split incumbentSplit: MLXFast.MLXFastKernel.Launch?,
        sums incumbentSums: Qwen4ExpVerifyTile8.PairSums?
    ) -> (joined: MLXFast.MLXFastKernel.Launch, split: MLXFast.MLXFastKernel.Launch?)? {
        guard mode.enabled, !banks.isEmpty else { return nil }
        let hasSplit = incumbentSplit != nil
        let tpl: [(String, any KernelTemplateArg)] = [("T", DType.bfloat16), ("K_C", k), ("N_C", n)]
        let grid = (32, 4, (n + 127) / 128)
        let tg = (32, 4, 1)

        var probes: [(a: MLXArray, b: MLXArray, both: MLXArray)] = []
        let checked: (ok: Bool, note: String, pair: (MLXFast.MLXFastKernel.Launch, MLXFast.MLXFastKernel.Launch?)?) =
            (try? withError { err in
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                let joined = bf16JoinedKernel.prepare(
                    template: tpl, grid: grid, threadGroup: tg,
                    outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
                let split = hasSplit
                    ? bf16SplitKernel.prepare(
                        template: tpl, grid: grid, threadGroup: tg,
                        outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
                    : nil
                try err.check()
                var totalDiff = 0, maxUlp = 0, totalElems = 0
                for (i, factor) in [Float(0.5), 4.0, 0.01].enumerated() {
                    let a = (MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(0x5144_1D00 + i * 2)))
                        * factor).asType(.bfloat16)
                    let b = (MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(0x5144_1D01 + i * 2)))
                        * factor).asType(.bfloat16)
                    let both = concatenated([a, b], axis: 1)
                    try checkedEval([a, b, both])
                    probes.append((a, b, both))
                    for q in banks {
                        guard let (w, sc, bi) = packed(q, k: k, n: n) else {
                            return (false, "bad_bank", nil)
                        }
                        let wantOut = incumbentJoined([both, w, sc, bi])
                        var gotOut = joined([both, w, sc, bi])
                        if let sp = split { gotOut += sp([a, b, w, sc, bi]) }
                        try err.check()
                        guard wantOut.count == 1, gotOut.count == (hasSplit ? 2 : 1) else {
                            return (false, "bad_out", nil)
                        }
                        let wBits = wantOut[0].view(dtype: .uint16).asType(.int32)
                        for g in gotOut {
                            let diff = abs(g.view(dtype: .uint16).asType(.int32) - wBits)
                            let cnt = sum((diff .> 0).asType(.int32))
                            let mx = max(diff)
                            try checkedEval([cnt, mx])
                            try err.check()
                            totalDiff += Int(cnt.item(Int32.self))
                            maxUlp = Swift.max(maxUlp, Int(mx.item(Int32.self)))
                            totalElems += wantOut[0].size
                        }
                    }
                }
                if totalDiff == 0 { return (true, "bf16_reg=0-ULP", (joined, split)) }
                return (false, "bf16_reg=diff(\(totalDiff)/\(totalElems),maxBits=\(maxUlp))", nil)
            }) ?? (false, "bf16_reg=compile_err", nil)

        guard checked.ok, let pair = checked.pair else {
            FileHandle.standardError.write(
                Data("[qwen4-verify-nax8] K=\(k) N=\(n): gated off (\(checked.note))\n".utf8))
            return nil
        }
        if mode.force {
            FileHandle.standardError.write(
                Data("[qwen4-verify-nax8] K=\(k) N=\(n): forced (\(checked.note))\n".utf8))
            return pair
        }
        let won = (try? withError { err -> Bool in
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "verify nax8 K=\(k) N=\(n)", outputs: 1, trials: 14, cutoff: 0.99
            ) { useAlt, i in
                guard let (w, sc, bi) = packed(banks[i % banks.count], k: k, n: n) else { return [] }
                let p = probes[i % probes.count]
                let y: [MLXArray]
                if useAlt {
                    y = pair.1.map { $0([p.a, p.b, w, sc, bi]) } ?? pair.0([p.both, w, sc, bi])
                } else if let incumbentSums {
                    y = (hasSplit ? incumbentSums.split(p.a, p.b, w, sc, bi) : nil)
                        ?? incumbentSums(p.both, w, sc, bi)
                } else {
                    y = incumbentSplit.map { $0([p.a, p.b, w, sc, bi]) }
                        ?? incumbentJoined([p.both, w, sc, bi])
                }
                try err.check()
                return y
            }
            try err.check()
            return faster
        }) ?? false
        FileHandle.standardError.write(
            Data("[qwen4-verify-nax8] K=\(k) N=\(n): \(won ? "selected" : "kept VerifyTile8") (\(checked.note))\n".utf8))
        return won ? pair : nil
    }

    private static let bf16JoinedKernel = MLXFast.metalKernel(
        name: "qwen4_verify_nax8_bf16reg",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: "qwen4_vnax8::run_bf16_reg<T, K_C, N_C, false>(x, x, w, scales, biases, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: naxHeader, ensureRowContiguous: true, mathMode: .safe)

    private static let bf16SplitKernel = MLXFast.metalKernel(
        name: "qwen4_verify_nax8_bf16reg_split",
        inputNames: ["x", "x2", "w", "scales", "biases"], outputNames: ["y"],
        source: "qwen4_vnax8::run_bf16_reg<T, K_C, N_C, true>(x, x2, w, scales, biases, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: naxHeader, ensureRowContiguous: true, mathMode: .safe)

    private static let naxHeader = MiMoV26NAXMetalSources.mlxHeader + "\n" + #"""
using namespace metal;
using namespace mlx::steel;

namespace qwen4_vnax8 {

METAL_FUNC uint4 transpose_packs_u8(uint4 p, uint lane) {
  const bool h = (lane & 8u) != 0u, o = (lane & 1u) != 0u;
  const uint a0 = simd_shuffle_xor(h ? p.x : p.z, ushort(8));
  const uint a1 = simd_shuffle_xor(h ? p.y : p.w, ushort(8));
  const uint2 lo = h ? uint2(a0, a1) : uint2(p.x, p.y);
  const uint2 hi = h ? uint2(p.z, p.w) : uint2(a0, a1);
  const uint b0 = simd_shuffle_xor(o ? lo.x : lo.y, ushort(1));
  const uint b1 = simd_shuffle_xor(o ? hi.x : hi.y, ushort(1));
  return o ? uint4(b0, lo.y, b1, hi.y) : uint4(lo.x, b0, hi.x, b1);
}

template <typename T, int K_C, int N_C, bool SPLIT>
METAL_FUNC void run_bf16_reg(
    const device T* x, const device T* x2, const device uint32_t* w,
    const device T* scales, const device T* biases, device T* y,
    uint3 tgid, uint sgid, uint lane) {
  constexpr int kBK = 64, kGS = 64, K_it = K_C / kBK;
  const int col0 = int(tgid.z) * 128 + int(sgid) * 32;
  if (col0 >= N_C) return;

  const short2 sc = BaseNAXFrag::get_coord();
  const int wr = col0 + int(sc.y) + 2 * int(sc.x);
  const device uint4* wsrc = (const device uint4*)(w + size_t(wr) * size_t(K_C / 4));
  const device T* sc_src = scales + size_t(wr) * size_t(K_C / kGS);
  const device T* bi_src = biases + size_t(wr) * size_t(K_C / kGS);
  const device T* x_row = (SPLIT && sc.y >= 4)
      ? (x2 + size_t(int(sc.y) - 4) * size_t(K_C) + size_t(sc.x))
      : (x + size_t(sc.y) * size_t(K_C) + size_t(sc.x));

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) c0[e] = 0.0f;
  STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) ct_a[4 + c] = static_cast<T>(0);

  uint4 r0 = wsrc[0], r1 = wsrc[1], r2 = wsrc[2], r3 = wsrc[3];
  uint sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));

  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; ++kb) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; ++r) {
      sh_sb[r] = simd_shuffle(sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    }
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; ++s4) {
      const int k = kb * kBK + int(s4) * 16;
      const vec<T, 4> a0 = *(const device vec<T, 4>*)(x_row + k);
      const uint4 raw = (s4 == 0) ? r0 : (s4 == 1) ? r1 : (s4 == 2) ? r2 : r3;
      if (kb + 1 < K_it) {
        const int nxt = (kb + 1) * 4;
        if (s4 == 0) { r0 = wsrc[nxt]; sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1])); }
        else if (s4 == 1) { r1 = wsrc[nxt + 1]; }
        else if (s4 == 2) { r2 = wsrc[nxt + 2]; }
        else { r3 = wsrc[nxt + 3]; }
      }
      const uint4 packs = transpose_packs_u8(raw, lane);
      STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; ++r) {
        const vec<T, 2> sv = as_type<vec<T, 2>>(sh_sb[r]);
        const float srf = float(sv[0]), brf = float(sv[1]);
        const uchar4 q4 = as_type<uchar4>(packs[r]);
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; ++j) {
          ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(srf * float(q4[j]) + brf);
        }
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; ++c) ct_a[c] = a0[c];
      op.run(ct_a, ct_b, c0);
    }
  }

  vec<T, 4> o0, o1;
  STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; ++j) {
    o0[j] = static_cast<T>(c0[j]);
    o1[j] = static_cast<T>(c0[8 + j]);
  }
  *(device vec<T, 4>*)(y + size_t(sc.y) * size_t(N_C) + size_t(col0 + int(sc.x))) = o0;
  *(device vec<T, 4>*)(y + size_t(sc.y) * size_t(N_C) + size_t(col0 + 16 + int(sc.x))) = o1;
}

} // namespace qwen4_vnax8
"""#
}
