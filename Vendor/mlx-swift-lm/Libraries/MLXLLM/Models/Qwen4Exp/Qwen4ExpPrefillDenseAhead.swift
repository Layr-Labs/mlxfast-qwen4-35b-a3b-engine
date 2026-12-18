// Copyright © 2026 Eigen Labs / Darkbloom.
// 0-TGP 2-XOR register-transposed persistent-accumulator 8-bit g64 NAX prefill.
// Env: `DARKBLOOM_QWEN4_PREFILL_DENSE_AHEAD=0|1|force|bm64|bm128`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPrefillDenseAhead {
    typealias Kind = Qwen4ExpPrefillDense.Kind

    enum Variant: String, CaseIterable, Sendable {
        case bm64, bm128
        var kf: Int { self == .bm64 ? 2 : 4 }
        var bm: Int { kf * 32 }
    }

    static let mode: (enabled: Bool, force: String?) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_AHEAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return (false, nil) }
        if raw.isEmpty || ["1", "true", "on", "yes"].contains(raw) { return (true, nil) }
        return (true, raw)
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected: [Kind: Variant] = [:]

    static func reset() {
        lock.withLock { selected.removeAll() }
    }

    static func apply(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray) -> MLXArray? {
        guard mode.enabled, let variant = lock.withLock({ selected[kind] }) else { return nil }
        return run(variant, kind: kind, bank: bank, x: x)
    }

    private static func run(
        _ variant: Variant, kind: Kind, bank: QuantizedLinear, x: MLXArray
    ) -> MLXArray {
        let rows = x.dim(0)
        let bm = variant.bm
        let band = max(1, Qwen4ExpPrefillDense.band)
        return kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K_C", kind.k), ("N_C", kind.n),
                ("KF", variant.kf), ("BAND", band),
            ],
            grid: ((kind.n / 64) * 128, (rows + bm - 1) / bm, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    static func prepare(jobs: [(Kind, Linear)], verifiedKinds: Set<Kind>) {
        reset()
        guard mode.enabled, Device.defaultDevice().deviceType == .gpu else { return }
        let t0 = DispatchTime.now().uptimeNanoseconds
        var chosen: [Kind: Variant] = [:]
        var notes = [String]()

        for kind in Kind.allCases where verifiedKinds.contains(kind) {
            let banks: [(Linear, QuantizedLinear)] = jobs.compactMap { k, lin in
                guard k == kind, let q = Qwen4ExpGDNHalfOut.supports(lin),
                    q.weight.dim(0) == kind.n, q.weight.dim(1) * 4 == kind.k
                else { return nil }
                return (lin, q)
            }
            guard !banks.isEmpty else { continue }
            let probes = banks.count > 1 ? [banks[0], banks[banks.count - 1]] : [banks[0]]

            var exact = [Variant]()
            var badNote = "MISMATCH"
            for v in Variant.allCases {
                switch verifyExact(v, kind: kind, probes: probes) {
                case .exact: exact.append(v)
                case .mismatch: badNote = "MISMATCH"
                case .error: badNote = "ERR"
                }
            }
            guard !exact.isEmpty else {
                notes.append("\(kind.name)=\(badNote)")
                continue
            }

            if let f = mode.force {
                let pick = exact.first { $0.rawValue == f } ?? exact.last!
                chosen[kind] = pick
                notes.append("\(kind.name)=\(pick.rawValue)(forced)")
                continue
            }

            let cold = Array(banks.prefix(10))
            let xCold = MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(9100 + kind.rawValue)))
                .asType(.bfloat16)
            guard (try? checkedEval(xCold)) != nil else { continue }

            var winner: Variant?
            var parts = [String]()
            for v in exact {
                let base = winner
                let res = try? withError { err -> (won: Bool, ratio: Double) in
                    let r = try Qwen4ExpPrefillMoEAhead.coldRace(pairs: 10, cutoff: 0.99) { useAlt in
                        var outs = [MLXArray]()
                        outs.reserveCapacity(cold.count)
                        for (_, q) in cold {
                            if useAlt {
                                outs.append(run(v, kind: kind, bank: q, x: xCold))
                            } else if let base {
                                outs.append(run(base, kind: kind, bank: q, x: xCold))
                            } else {
                                outs.append(Qwen4ExpPrefillDense.runStaged(kind, q, xCold))
                            }
                        }
                        try err.check()
                        return outs
                    }
                    try err.check()
                    return r
                }
                if let res {
                    parts.append(String(format: "%@=%.3f", v.rawValue, res.ratio))
                    if res.won { winner = v }
                }
            }
            if let winner { chosen[kind] = winner }
            notes.append("\(kind.name)=\(winner?.rawValue ?? "staged")[\(parts.joined(separator: ","))]")
        }

        lock.withLock { selected = chosen }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        FileHandle.standardError.write(
            Data(String(format: "[qwen4-prefill-dense-ahead] %@; %.0f ms\n", notes.joined(separator: ", "), ms).utf8))
    }

    private enum CheckResult { case exact, mismatch, error }

    private static func verifyExact(
        _ variant: Variant, kind: Kind, probes: [(Linear, QuantizedLinear)]
    ) -> CheckResult {
        (try? withError { err -> CheckResult in
            let h = 256
            for (lin, q) in probes {
                var want = [MLXArray]()
                var got = [MLXArray]()
                for seed in 0 ..< 2 {
                    let flat = (MLXRandom.normal(
                        [512, kind.k], key: MLXRandom.key(UInt64(8500 + kind.rawValue * 4 + seed)))
                        * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                    let stock = Qwen4ExpAffineQMM.apply(lin, flat.reshaped([1, 512, kind.k]))
                        .reshaped([512, kind.n])
                    want += [stock, stock]
                    got += [
                        run(variant, kind: kind, bank: q, x: flat),
                        concatenated([
                            run(variant, kind: kind, bank: q, x: flat[..<h]),
                            run(variant, kind: kind, bank: q, x: flat[h...]),
                        ], axis: 0),
                    ]
                }
                try err.check()
                guard try Qwen4ExpGDNPrefill.sameBits(got, want) else { return .mismatch }
            }
            return .exact
        }) ?? .error
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_ahead_nax",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            qwen4_dense_ahead::run_dense<T, K_C, N_C, KF, BAND>(
                x, w, scales, biases, y, int(x_shape[0]),
                threadgroup_position_in_grid, threadgroups_per_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let header = #"""
using namespace metal;
using namespace mlx::steel;

namespace qwen4_dense_ahead {

struct UnusedCT {
  float z;
  METAL_FUNC thread float& operator[](short) thread { return z; }
};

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

template <typename T, typename CT>
METAL_FUNC void store_frag(
    thread const CT& cf, device T* y, int NC, int col0, short2 sc, int row_base, int M) {
  STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    const int rr = row_base + int(sc.y) + int(h) * 8;
    if (rr < M) {
      vec<T, 4> o0, o1;
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
        o0[j] = static_cast<T>(cf[h * 4 + j]);
        o1[j] = static_cast<T>(cf[8 + h * 4 + j]);
      }
      *(device vec<T, 4>*)(y + size_t(rr) * size_t(NC) + size_t(col0 + int(sc.x))) = o0;
      *(device vec<T, 4>*)(y + size_t(rr) * size_t(NC) + size_t(col0 + 16 + int(sc.x))) = o1;
    }
  }
}

template <typename T, int K_C, int N_C, int KF, int BAND>
METAL_FUNC void run_dense(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, device T* y, int M,
    uint3 tid, uint3 gsz, uint sgid, uint lane) {
  constexpr int kBK = 64, kGS = 64, kSM = KF * 16, kBM = 2 * kSM, K_it = K_C / kBK;
  const uint gx = gsz.x, gy = gsz.y;
  const uint idx = tid.y * gx + tid.x;
  const uint first = idx / (uint(BAND) * gy) * uint(BAND);
  const uint width = min(uint(BAND), gx - first);
  const uint rem = idx - first * gy;
  const int col_tg = int(first + rem % width);
  const int row_tg = int(rem / width);

  const int sg_n = int(sgid & 1u), sg_m = int(sgid >> 1u);
  const int col0 = col_tg * 64 + sg_n * 32;
  const int row_start = row_tg * kBM + sg_m * kSM;
  if (row_start >= M || col0 >= N_C) return;

  const short2 sc = BaseNAXFrag::get_coord();
  const int wr = col0 + int(sc.y) + 2 * int(sc.x);
  const device uint4* wsrc = (const device uint4*)(w + size_t(wr) * size_t(K_C / 4));
  const device T* sc_src = scales + size_t(wr) * size_t(K_C / kGS);
  const device T* bi_src = biases + size_t(wr) * size_t(K_C / kGS);

  const device T* xp[KF][2];
  STEEL_PRAGMA_UNROLL for (short m = 0; m < KF; m++) {
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      const int sr = min(row_start + int(m) * 16 + int(sc.y) + int(h) * 8, M - 1);
      xp[m][h] = x + size_t(sr) * size_t(K_C) + size_t(sc.x);
    }
  }

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;

  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  metal::conditional_t<(KF > 2), decltype(c0), UnusedCT> c2, c3;
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) {
    c0[e] = 0.0f; c1[e] = 0.0f;
    if constexpr (KF > 2) { c2[e] = 0.0f; c3[e] = 0.0f; }
  }

  uint4 r0 = wsrc[0], r1 = wsrc[1], r2 = wsrc[2], r3 = wsrc[3];
  uint sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));

  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
      sh_sb[r] = simd_shuffle(sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    }
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int k = kb * kBK + int(s4) * 16;
      const vec<T, 4> a00 = *(const device vec<T, 4>*)(xp[0][0] + k);
      const vec<T, 4> a01 = *(const device vec<T, 4>*)(xp[0][1] + k);
      const vec<T, 4> a10 = *(const device vec<T, 4>*)(xp[1][0] + k);
      const vec<T, 4> a11 = *(const device vec<T, 4>*)(xp[1][1] + k);
      const uint4 raw = (s4 == 0) ? r0 : (s4 == 1) ? r1 : (s4 == 2) ? r2 : r3;
      if (kb + 1 < K_it) {
        const int nxt = (kb + 1) * 4;
        if (s4 == 0) { r0 = wsrc[nxt]; sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1])); }
        else if (s4 == 1) { r1 = wsrc[nxt + 1]; }
        else if (s4 == 2) { r2 = wsrc[nxt + 2]; }
        else { r3 = wsrc[nxt + 3]; }
      }
      const uint4 packs = transpose_packs_u8(raw, lane);
      STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
        const vec<T, 2> sv = as_type<vec<T, 2>>(sh_sb[r]);
        const float srf = float(sv[0]), brf = float(sv[1]);
        const uchar4 q4 = as_type<uchar4>(packs[r]);
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
          ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(srf * float(q4[j]) + brf);
        }
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      op.run(ct_a, ct_b, c0);
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
      op.run(ct_a, ct_b, c1);
      if constexpr (KF > 2) {
        const vec<T, 4> a20 = *(const device vec<T, 4>*)(xp[2][0] + k);
        const vec<T, 4> a21 = *(const device vec<T, 4>*)(xp[2][1] + k);
        const vec<T, 4> a30 = *(const device vec<T, 4>*)(xp[3][0] + k);
        const vec<T, 4> a31 = *(const device vec<T, 4>*)(xp[3][1] + k);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a20[c]; ct_a[4 + c] = a21[c]; }
        op.run(ct_a, ct_b, c2);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a30[c]; ct_a[4 + c] = a31[c]; }
        op.run(ct_a, ct_b, c3);
      }
    }
  }
  store_frag(c0, y, N_C, col0, sc, row_start, M);
  store_frag(c1, y, N_C, col0, sc, row_start + 16, M);
  if constexpr (KF > 2) {
    store_frag(c2, y, N_C, col0, sc, row_start + 32, M);
    store_frag(c3, y, N_C, col0, sc, row_start + 48, M);
  }
}

} // namespace qwen4_dense_ahead
"""#
}
