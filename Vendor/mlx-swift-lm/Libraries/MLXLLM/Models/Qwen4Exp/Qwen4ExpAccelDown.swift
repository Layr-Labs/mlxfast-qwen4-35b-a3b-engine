// Copyright © 2026 Eigen Labs.
//
// The hyper-connection mixer down projection (`[W, 8192] @ [256, 8192]^T`) for
// 32, 104 and 128 rows on Metal 4 matrix units (`matmul2d`), fusing the 4-row
// `blockInjectWeight` projection, `hca_activate`, and ascending 8-column `act_sums`
// into a single epilogue launch. Matches `WideDown` bit-for-bit (0-ULP exact).
//
// Reuses `Qwen4ExpAccelQ8.makeTable` and `Qwen4ExpAccelQ8.makePlan` (16x32 tiles)
// with the exact worst-case FP32 rounding allowance; outputs whose `bf16(sum - d)`
// and `bf16(sum + d)` differ are recomputed in exact reference order inside the
// streamed epilogue kernel (`105` live regs, `0 B` TGP on M5 Max).
//
// Kill switch: `DARKBLOOM_QWEN4_HC_DOWN_ACCEL=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelDown {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_DOWN_ACCEL")
        && Qwen4ExpAccelQ8.enabled && Qwen4ExpAccelQ8.brief && !Qwen4ExpAccelQ8.three
    static let widths: Set<Int> = [24, 32, 104, 128]
    private static let k = 8192, n = 256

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
            guard Memory.activeMemory + (mixers.count + 4) * n * (k + k / 2) <= cap / 10 * 8 else {
                say("no room"); return nil
            }
            return try? withError { fault -> Tables? in
                var entries = [Bank.Key: Entry]()
                for m in mixers {
                    guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases,
                        q.bits == 8, q.groupSize == 64, q.mode == .affine,
                        q.weight.shape == [n, k / 4], q.scales.shape == [n, k / 64], b.shape == q.scales.shape,
                        let key = Bank.key(q.weight, q.scales, b)
                    else { say("a mixer has another shape"); return nil }
                    guard let table = try Qwen4ExpAccelQ8.makeTable(
                        weight: q.weight, scales: q.scales, biases: b, k: k, n: n)
                    else { say("a mixer is outside the checked range"); return nil }
                    try fault.check()
                    entries[key] = Entry(source: [q.weight, q.scales, b], table: table)
                }
                return Tables(entries: entries, stream: .default)
            }
        }
    }

    // MARK: Plan

    struct Plan {
        let rows: Int
        let q8: Qwen4ExpAccelQ8.Plan
        let epilogue: Launch
        let tables: Tables

        /// `a`: `[normed, down_w, down_s, down_b, inject_w, inject_s, inject_b, norm_sums]`
        /// -> `[combined [1, W, 260], act [1, W, 256], act_sums [W, 32]]`
        func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? {
            guard a.count == 8,
                a[0].shape == [1, rows, k], a[0].dtype == .bfloat16,
                a[7].shape == [rows, 1024], a[7].dtype == .float32,
                let t = tables.lookup(a[1], a[2], a[3])
            else { return nil }
            let bands = q8.direct ? 3 : 4
            let r = q8.rows([a[0]])
            guard r.count == bands + 1 else { return nil }
            let p = q8.product(r[0 ..< bands] + [t.codes, t.pairs, q8.single ? t.singleCaps : t.caps])
            guard p.count == 2 else { return nil }
            let out = epilogue([
                a[0], t.codes, t.scales, t.biases, p[1], p[0], r[bands],
                a[4], a[5], a[6], a[7],
            ])
            guard out.count == 3 else { return nil }
            return out
        }

        /// Load-only: verify cooperative tensor placement agreement and bit-for-bit
        /// equality against `reference` (`WideDown` / scalar down) on every mixer.
        func differs(
            _ mixers: [Qwen4ExpGatedResidual],
            inputs: [MLXArray],
            reference: ([MLXArray]) -> [MLXArray]?
        ) -> String? {
            guard !mixers.isEmpty, !inputs.isEmpty else { return "no inputs" }
            guard let firstQ = mixers[0].inputMixWeightDown as? QuantizedLinear,
                let firstB = firstQ.biases,
                let firstTable = tables.lookup(firstQ.weight, firstQ.scales, firstB),
                (try? withError { _ in try q8.placesAgree(inputs[0], firstTable) }) == true
            else { return "product layout mismatch" }
            var faultNote: String? = "error"
            let ok = (try? withError { fault -> Bool in
                let probes = inputs.map { x -> (MLXArray, MLXArray) in
                    let sums = MLX.sum(x.asType(.float32).reshaped(rows, 1024, 8), axis: 2)
                    return (x, sums)
                }
                try checkedEval(probes.flatMap { [$0.0, $0.1] })
                for (i, m) in mixers.enumerated() {
                    guard let dq = m.inputMixWeightDown as? QuantizedLinear, let db = dq.biases,
                        let iq = m.blockInjectWeight as? QuantizedLinear, let ib = iq.biases
                    else { faultNote = "mixer \(i) shape"; return false }
                    let (x, ns) = probes[i % probes.count]
                    let a = [x, dq.weight, dq.scales, db, iq.weight, iq.scales, ib, ns]
                    guard let got = self(a), got.count == 3,
                        let want = reference(a), want.count == 3
                    else { faultNote = "mixer \(i) launch failed"; return false }
                    let eq = [
                        arrayEqual(got[0].view(dtype: .uint16), want[0].view(dtype: .uint16)),
                        arrayEqual(got[1].view(dtype: .uint16), want[1].view(dtype: .uint16)),
                        arrayEqual(got[2].view(dtype: .uint32), want[2].view(dtype: .uint32)),
                    ]
                    try checkedEval(eq)
                    try fault.check()
                    if !eq.allSatisfy({ $0.item(Bool.self) }) {
                        faultNote = "mixer \(i) differs"
                        return false
                    }
                }
                faultNote = nil
                return true
            }) ?? false
            return ok ? nil : (faultNote ?? "error")
        }
    }

    static func makePlan(rows w: Int, tables: Tables, single: Bool = false) -> Plan? {
        guard enabled, widths.contains(w) else { return nil }
        if single && !(Qwen4ExpAccelQ8.checkDirect && Qwen4ExpAccelQ8.checkedSixteen) { return nil }
        guard let q8 = single
            ? Qwen4ExpAccelQ8.makePlan(w: w, k: k, n: n, direct: true, single: true, listSpan: Qwen4ExpAccelQ8.listAllEnabled ? 256 : nil)
            : Qwen4ExpAccelQ8.makePlan(w: w, k: k, n: n, tile: Qwen4ExpAccelQ8.TileSpec(mt: 16, nt: 32, sg: 1))
        else { return nil }
        let groups = w * 8 + (w + 3) / 4
        let epi = epilogueKernel.prepare(
            template: [("T", DType.bfloat16), ("W", w), ("K", k), ("N", n)],
            grid: (32, groups, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, w, 260], [1, w, 256], [w, 32]],
            outputDTypes: [.bfloat16, .bfloat16, .float32])
        return Plan(rows: w, q8: q8, epilogue: epi, tables: tables)
    }

    // MARK: Epilogue Kernel

    private static let epilogueKernel = MLXFast.metalKernel(
        name: "qwen4_accel_down_epilogue",
        inputNames: [
            "x", "w", "sc", "bi", "mask", "y1", "octets",
            "inject_w", "inject_s", "inject_b", "norm_sums",
        ],
        outputNames: ["combined", "act", "act_sums"],
        source: epilogueSource,
        header: "#define HC_WIDE_SUMS 1\n" + Qwen4ExpHCFused.wideLaneHeaderForAccel,
        ensureRowContiguous: true)

    /// Streamed redo + inject + hca_activate + ascending 8-column act_sums.
    /// Streams `x` and `octets` directly (no `xw[32]` register array -> 105 regs, 0 B TGP).
    private static let epilogueSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint group = threadgroup_position_in_grid.y;
        const uint down_groups = uint(W) * 8u;
        if (group >= down_groups) {
          const uint t = (group - down_groups) * 4u;
          if (t < uint(W)) {
            hc_lane_project<T, 4, 256, 4, 4>(x, inject_w, inject_s, inject_b,
                combined, act, norm_sums, act_sums, 0u, t, lane);
          }
          return;
        }
        const uint m = group >> 3u, blk = group & 7u, first = blk * 32u;
        constexpr uint P = uint(K / 256);
        uint bits = simd_or(lane < 8u ? uint(mask[m * uint(N / 4) + (first >> 2u) + lane]) << (lane * 4u) : 0u);
        T val = y1[m * uint(N) + first + lane];
        if (bits != 0u) {
          const device T* xr = x + m * uint(K) + lane * 8u;
          const device float* octet = octets + m * uint(K / 8 + K / 64);
          bool brief_ok = true;
          for (uint g = lane; g < uint(K / 64); g += 32u) brief_ok = brief_ok && (octet[uint(K / 8) + g] >= 0x1p-93f);
          const bool use_brief = simd_all(brief_ok);
          while (bits != 0u) {
            const uint loc = ctz(bits); bits &= bits - 1u;
            const uint n = first + loc;
            const device int8_t* wr = w + n * uint(K) + lane * 8u;
            const uint c0 = n * uint(K / 64) + (lane >> 3u);
            float sum = 0.0f;
            if (use_brief) {
              #pragma clang loop unroll_count(4)
              for (uint i = 0; i < P; ++i) {
                const uint4 xv = *(const device uint4*)(xr + i * 256u);
                const float4 a = float4(as_type<bfloat4>(xv.xy)), b = float4(as_type<bfloat4>(xv.zw));
                const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;
                const uint2 even = ww & 0x00FF00FFu, odd = (ww >> 8u) & 0x00FF00FFu;
                const half2 h0 = as_type<half2>(even.x), h1 = as_type<half2>(odd.x), h2 = as_type<half2>(even.y), h3 = as_type<half2>(odd.y);
                float q = a.x * float(h0.x); q = fma(a.y, float(h1.x), q); q = fma(a.z, float(h0.y), q); q = fma(a.w, float(h1.y), q);
                q = fma(b.x, float(h2.x), q); q = fma(b.y, float(h3.x), q); q = fma(b.z, float(h2.y), q); q = fma(b.w, float(h3.y), q);
                sum += fma(float(sc[c0 + i * 4u]) * 0x1p24f, q, octet[i * 32u + lane] * float(bi[c0 + i * 4u]));
              }
            } else {
              #pragma clang loop unroll_count(4)
              for (uint i = 0; i < P; ++i) {
                const uint4 xv = *(const device uint4*)(xr + i * 256u);
                const float4 a = float4(as_type<bfloat4>(xv.xy)), b = float4(as_type<bfloat4>(xv.zw));
                const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;
                const float4 pa = a * float4(as_type<uchar4>(ww.x)), pb = b * float4(as_type<uchar4>(ww.y));
                float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pb.x; q += pb.y; q += pb.z; q += pb.w;
                sum += fma(float(sc[c0 + i * 4u]), q, octet[i * 32u + lane] * float(bi[c0 + i * 4u]));
              }
            }
            sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
            sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
            const T exact_v = T(sum);
            const ushort b_v = simd_broadcast(as_type<ushort>(exact_v), 0u);
            if (lane == loc) val = as_type<T>(b_v);
          }
        }
        combined[m * 260u + first + lane] = val;
        const T av = hca_activate(val);
        act[m * 256u + first + lane] = av;
        float sm = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint o = 0; o < 8u; ++o) {
          sm += float(as_type<T>(simd_shuffle(as_type<ushort>(av), ushort((lane & ~7u) + o))));
        }
        if ((lane & 7u) == 0u) act_sums[m * 32u + blk * 4u + (lane >> 3u)] = sm;
        """
}
