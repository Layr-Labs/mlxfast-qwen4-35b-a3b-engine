// Copyright © 2026 Eigen Labs.
//
// The mixer's down projection for 32, 64, 96, 104 and 128 rows (8192 normed inputs -> 256 outputs + 4 inject outputs)
// on the GPU's matrix units, with hca_activate and act_sums in the same launch. Same bf16/f32 bits as WideDown.
//
// As in Qwen4ExpAccelQ8 / Qwen4ExpAccelUp, the matrix units add in their own order and carry an interval allowance d.
// Any output where bf16(sum - d) != bf16(sum + d) is recomputed in the exact hc_lane_project reduction order (HCLaneHalve<4, 1>),
// guaranteeing 0-ULP bit-identical combined, act, and act_sums. Load-time bit-checked and raced against WideDown.
//
// `DARKBLOOM_QWEN4_HC_DOWN_ACCEL=0` turns it off.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelDown {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_DOWN_ACCEL") && Qwen4ExpAccelQ8.enabled && !Qwen4ExpAccelQ8.three
    static let widths: Set<Int> = [32, 64, 96, 104, 128]
    private static let k = 8192, n = 256, tile = (rows: 16, columns: 32)

    static func say(_ text: String) {
        FileHandle.standardError.write(Data("[qwen4-accel-down] \(k)x\(n) \(text)\n".utf8))
    }

    // MARK: Tables

    struct Tables {
        fileprivate struct Entry { let source: [MLXArray], table: Qwen4ExpAccelQ8.Table }
        fileprivate let entries: [Bank.Key: Entry]
        fileprivate let stream: StreamOrDevice

        fileprivate func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Qwen4ExpAccelQ8.Table? {
            guard stream == .default, let key = Bank.key(w, s, b) else { return nil }
            return entries[key]?.table
        }

        static func make(_ mixers: [Qwen4ExpGatedResidual]) -> Tables? {
            guard enabled, !mixers.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard Memory.activeMemory + (mixers.count + 4) * n * (k + k / 2) <= cap / 10 * 8 else { say("no room"); return nil }
            return try? withError { fault -> Tables? in
                var entries = [Bank.Key: Entry]()
                for m in mixers {
                    guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases, q.bits == 8, q.groupSize == 64, q.mode == .affine,
                        q.weight.shape == [n, k / 4], q.scales.shape == [n, k / 64], b.shape == q.scales.shape,
                        let key = Bank.key(q.weight, q.scales, b)
                    else { say("a mixer has another shape"); return nil }
                    if entries[key] != nil { continue }
                    guard let table = try Qwen4ExpAccelQ8.makeTable(weight: q.weight, scales: q.scales, biases: b, k: k, n: n)
                    else { say("a mixer is outside the checked range"); return nil }
                    try fault.check()
                    entries[key] = Entry(source: [q.weight, q.scales, b], table: table)
                }
                return Tables(entries: entries, stream: .default)
            }
        }
    }

    // MARK: One width

    struct Plan {
        let width: Int
        fileprivate let rows, main, probe: Launch
        fileprivate let tables: Tables

        /// `a`: normed [1, w, 8192], down (w, s, b), inject (w, s, b), norm_sums [w, 1024].
        func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? { run(a, main) }

        private func run(_ a: [MLXArray], _ launch: Launch) -> [MLXArray]? {
            guard a.count == 8, a[0].shape == [1, width, k], a[0].dtype == .bfloat16,
                a[7].shape == [width, 1024], a[7].dtype == .float32,
                let t = tables.lookup(a[1], a[2], a[3])
            else { return nil }
            let r = rows([a[0]])
            guard r.count == 4 else { return nil }
            let y = launch(r + [t.codes, t.pairs, t.caps, a[0], a[4], a[5], a[6], a[7]])
            guard y.count == 3 else { return nil }
            return y
        }

        func probeLayout(_ mixer: Qwen4ExpGatedResidual, input: MLXArray) -> Bool {
            guard let q = mixer.inputMixWeightDown as? QuantizedLinear, let b = q.biases,
                let inj = mixer.blockInjectWeight as? QuantizedLinear, let ib = inj.biases
            else { return false }
            let sums = MLXArray.zeros([width, 1024], dtype: .float32)
            guard let p = run([input, q.weight, q.scales, b, inj.weight, inj.scales, ib, sums], probe) else { return false }
            return (try? withError { fault -> Bool in
                try checkedEval(p)
                try fault.check()
                return p[0].asType(.float32)[0, 0, 0].item(Float.self) == 0
            }) ?? false
        }
    }

    static func makePlan(rows w: Int, tables: Tables) -> Plan? {
        guard enabled, widths.contains(w), w % 4 == 0, w >= tile.rows else { return nil }
        let p = (w + tile.rows - 1) / tile.rows * tile.rows
        let downTGs = (p / tile.rows) * (n / tile.columns)
        let totalTGs = downTGs + (w / 4)
        func main(_ probe: Int) -> Launch {
            mainKernel.prepare(
                template: [("T", DType.bfloat16), ("K", k), ("OUT_N", n), ("W", w), ("P", p), ("MT", tile.rows), ("NT", tile.columns), ("PROBE", probe)],
                grid: (32 * totalTGs, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, 260], [1, w, 256], [w, 32]],
                outputDTypes: [.bfloat16, .bfloat16, .float32])
        }
        return Plan(
            width: w,
            rows: Qwen4ExpAccelQ8.rowsLaunch(w: w, padded: w, k: k),
            main: main(0), probe: main(1), tables: tables)
    }

    // MARK: Kernels

    private static let mainKernel = MLXFast.metalKernel(
        name: "qwen4_accel_down",
        inputNames: ["top", "rest", "grp", "lim", "codes", "pairs", "caps", "normed", "inject_w", "inject_s", "inject_b", "norm_sums"],
        outputNames: ["combined", "act", "act_sums"],
        source: mainSource,
        header: "#define HC_WIDE_SUMS 1\n" + Qwen4ExpHCFused.wideLaneHeader + own,
        ensureRowContiguous: true)

    private static let own = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        """

    private static let mainSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint tg = threadgroup_position_in_grid.x;
        constexpr uint COLS_T = uint(OUT_N / NT);
        constexpr uint DOWN_TGS = uint(P / MT) * COLS_T;
        if (tg >= DOWN_TGS) {
          if (PROBE != 0) return;
          const uint g = tg - DOWN_TGS;
          hc_lane_project<T, 4, 256, 4, 4>(normed, inject_w, inject_s, inject_b, combined, act, norm_sums, act_sums, 0u, g * 4u, lane);
          return;
        }
        const uint from = (tg / COLS_T) * uint(MT), m0 = min(from, uint(W - MT)), n0 = (tg % COLS_T) * uint(NT);
        threadgroup bfloat vals[MT * NT];
        threadgroup ushort open[MT * NT];
        uint count = 0u; bool every = false;
        {
          tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>(top) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
          tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(codes) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
          constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<desc, metal::execution_simdgroup> op;
          auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
          auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
          auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
          // LIM = 512 = 4 x 128 row/column factors for K = 8192.
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Pmat(const_cast<device bfloat*>(lim) + m0 * 512u, dextents<int32_t, 2>(512, MT));
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Zmat(const_cast<device bfloat*>(caps) + n0 * 512u, dextents<int32_t, 2>(512, NT));
          constexpr auto small = matmul2d_descriptor(MT, NT, 128, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<small, metal::execution_simdgroup> bop;
          auto p0 = Pmat.template slice<128, MT>(0, 0); auto z0 = Zmat.template slice<128, NT>(0, 0);
          auto ib = bop.template get_destination_cooperative_tensor<decltype(p0), decltype(z0), float>();
          constexpr uint C = uint(MT * NT / 32);
          float4 tot[C / 4], run[C / 4], err[C / 4]; ushort mi[C / 4], ni[C / 4];
          bool placed = simd_all(uint(ih.get_capacity()) == C && uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C);
          if (placed) _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const auto at = ih.get_multidimensional_index(uint16_t(4 * c));
            tot[c] = 0.0f; run[c] = 0.0f; err[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
            placed = placed && (ni[c] & 3u) == 0u && ni[c] < uint(NT) && mi[c] < uint(MT);
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < 4; ++j) {
              const uint16_t i = 4 * c + j;
              placed = placed && ih.is_valid_element(i) && il.is_valid_element(i) && ib.is_valid_element(i);
              const auto a = ih.get_multidimensional_index(i), b = il.get_multidimensional_index(i), d = ib.get_multidimensional_index(i);
              placed = placed && uint(a[0]) == uint(ni[c]) + j && uint(a[1]) == uint(mi[c]) && uint(b[0]) == uint(a[0]) && uint(b[1]) == uint(a[1])
                && uint(d[0]) == uint(a[0]) && uint(d[1]) == uint(a[1]);
            }
          }
          every = !simd_all(placed);
          if (PROBE != 0) { if (lane == 0u && from == 0u && n0 == 0u) combined[0] = T(every ? 1.0f : 0.0f); return; }
          uint marks = 0u;
          if (!every) {
          _Pragma("clang loop unroll(disable)")
          for (int g = 0; g < K / 64; ++g) {
            auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
            op.run(hs, ys, ih);
            op.run(ls, ys, il);
            _Pragma("clang loop unroll(full)")
            for (uint16_t c = 0; c < C / 4; ++c) {
              const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + ((n & 28u) * 2u);
              const float4 sv = float4(*(const device bfloat4*)(pairs + at)), bv = float4(*(const device bfloat4*)(pairs + at + 4u));
              const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
              const float4 bp = fma(sv, 128.0f, bv);
              const float4 dg = fma(float4(int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3])), gx.y, float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]));
              const float4 t = fma(dg, sv, gx.x * bp);
              tot[c] += t;
              run[c] += fma(abs(t), 5.0f, abs(tot[c]));
            }
          }
          _Pragma("clang loop unroll(full)")
          for (int b = 0; b < 4; ++b) {
            auto ps = Pmat.template slice<128, MT>(b * 128, 0); auto zs = Zmat.template slice<128, NT>(b * 128, 0);
            bop.run(ps, zs, ib);
            _Pragma("clang loop unroll(full)")
            for (uint16_t c = 0; c < C / 4; ++c)
              err[c] += float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]);
          }
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + err[c]);
            const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d);
            const bool4 same = (a == b) && isfinite(d) && isfinite(a) && isfinite(b) && abs(tot[c]) > 0x1p-60f;
            *(threadgroup bfloat4*)(vals + uint(mi[c]) * uint(NT) + ni[c]) = a;
            marks |= m0 + mi[c] < from ? 0u : ((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u)) << (4u * c);
          }
          }
          const uint own = popcount(marks); uint to = simd_prefix_exclusive_sum(own);
          count = every ? uint(MT * NT) : simd_sum(own);
          while (marks != 0u) { const uint i = ctz(marks); marks &= marks - 1u; open[to++] = ushort(uint(mi[i >> 2u]) * uint(NT) + ni[i >> 2u] + (i & 3u)); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (count != 0u) {
          // Recompute unsettled outputs 4 at a time in exact hc_lane_project<bfloat, 8, ...> order!
          _Pragma("clang loop unroll(disable)")
          for (uint k_it = 0; k_it < count; k_it += 4u) {
            float acc[4]; ushort to[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              const uint at = min(k_it + i, count - 1u);
              to[i] = every ? ushort(at) : open[at];
              const uint m = m0 + to[i] / uint(NT), n = n0 + to[i] % uint(NT);
              float s_acc = 0.0f;
              _Pragma("clang loop unroll(disable)")
              for (uint kk = 0u; kk < uint(K); kk += 256u) {
                const uint col = kk + lane * 8u, grp_idx = col >> 6u;
                const uint4 xw = *(const device uint4*)(normed + m * uint(K) + col);
                const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
                const uint2 ww = *(const device uint2*)(codes + n * uint(K) + col) ^ 0x80808080u;
                const float4 ca = float4(as_type<uchar4>(ww.x)), cc = float4(as_type<uchar4>(ww.y));
                float q = 0.0f;
                q += xa.x * ca.x; q += xa.y * ca.y; q += xa.z * ca.z; q += xa.w * ca.w;
                q += xc.x * cc.x; q += xc.y * cc.y; q += xc.z * cc.z; q += xc.w * cc.w;
                const float sm = norm_sums[m * 1024u + (col >> 3u)];
                const uint c0 = ((n >> 5u) * uint(K / 64) + grp_idx) * 64u + ((n & 28u) * 2u) + (n & 3u);
                s_acc += float(pairs[c0]) * q + sm * float(pairs[c0 + 4u]);
              }
              acc[i] = s_acc;
            }
            const bfloat value = bfloat(HCLaneHalve<4, 1>::run(acc, lane));
            if (lane < 4u && k_it + lane < count) vals[to[lane]] = value;
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Write combined [0..<256], act [0..<256] = hca_activate(v), and act_sums [W, 32] in one pass!
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < uint(MT); ++r) {
          const uint m = m0 + r;
          if (m < from) continue;
          const bfloat v = vals[r * uint(NT) + lane];
          const uint col = n0 + lane;
          combined[m * 260u + col] = T(v);
          const T av = hca_activate(T(v));
          act[m * 256u + col] = av;
          float part = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint j = 0u; j < 8u; ++j)
            part += simd_shuffle(float(av), ushort((lane & 24u) + j));
          if ((lane & 7u) == 0u) act_sums[m * 32u + (col >> 3u)] = part;
        }
        """
}
