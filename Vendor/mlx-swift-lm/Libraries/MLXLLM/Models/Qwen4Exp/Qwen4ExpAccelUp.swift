// Copyright © 2026 Eigen Labs.
//
// The mixer's up projection for 32, 104 and 128 rows (256 inputs, four streams of 2048 outputs) on the GPU's matrix units, with the
// sigmoid gates, the normed streams and the four-way mix in the same launch. Same bf16 results as the fragment kernel.
//
// The matrix units add in their own order, so a sum carries an allowance d for that distance, the one of `Qwen4ExpAccelQ8` with its row and
// column factors. Only the gate, the sigmoid of the bf16 sum, goes on, and nothing else reads the sum. So a value needs the
// reference's own order only where the gates of bf16(sum - d) and bf16(sum + d) differ: about 0.4 % of them. This rests on the
// gate never falling as its argument rises. The sigmoid has that property, its approximation need not, so the table of the gate over
// all 65,536 bf16 numbers is made with the reference's own function at load and read through once: any fall, and the present kernel stays.
//
// `DARKBLOOM_QWEN4_HC_UP_ACCEL=0` turns it off.
//
//   rows: act bf16 [1, W, 256] -> top int8 [W, 256], rest bf16 [W, 256], grp f32 [W, 4, 2], lim bf16 [W, 16]
//   main: those, codes, pairs, caps, gate, combined, normed, act -> mixed bf16 [1, W, 2048], injection bf16 [1, W, 4]
//   Output 32 (c / 8) + 8 s + c % 8 of a table is column c of stream s, so that one tile holds whole columns of all four streams.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelUp {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_ACCEL") && Qwen4ExpAccelQ8.enabled && !Qwen4ExpAccelQ8.three
    static let widths: Set<Int> = [32, 104, 128]
    private static let k = 256, n = 8192, tile = (rows: 16, columns: 32)

    /// `DARKBLOOM_QWEN4_UP_SINGLE_DOT=0` (or `DARKBLOOM_QWEN4_SINGLE_DOT=0`): the mixers' up projection keeps the two products
    /// (top byte and remainder) and never tries the single BF16 x signed-byte product.
    static let singleEnabled: Bool = {
        for key in ["DARKBLOOM_QWEN4_UP_SINGLE_DOT", "DARKBLOOM_QWEN4_SINGLE_DOT"] {
            let raw = (Qwen4ExpEnvironment.snapshot[key] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if ["0", "false", "off", "no"].contains(raw) { return false }
        }
        return true
    }()

    static func say(_ text: String) {
        FileHandle.standardError.write(Data("[qwen4-accel-up] \(k)x\(n) \(text)\n".utf8))
    }

    // MARK: Tables

    struct Tables {
        fileprivate struct Entry { let source: [MLXArray], table: Qwen4ExpAccelQ8.Table }  // the source is held, so that its key stays its own
        fileprivate let entries: [Bank.Key: Entry]
        fileprivate let gate: MLXArray  // bf16 [65536], by the argument's bits
        fileprivate let trial: [MLXArray]  // a bank (weight, scales, biases) whose sums lie near bf16 ties, for the load check only
        fileprivate let stream: StreamOrDevice

        fileprivate func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Qwen4ExpAccelQ8.Table? {
            guard stream == .default, let key = Bank.key(w, s, b) else { return nil }
            return entries[key]?.table
        }

        /// One table for each mixer. nil, and the present kernels serve, when a mixer is outside the checked range or the gate falls somewhere.
        static func make(_ mixers: [Qwen4ExpGatedResidual]) -> Tables? {
            guard enabled, !mixers.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard Memory.activeMemory + (mixers.count + 4) * n * (k + k / 2) <= cap / 10 * 8 else { say("no room"); return nil }
            return try? withError { fault -> Tables? in
                guard let gate = try risingGate() else { say("the gate is not monotone"); return nil }
                var entries = [Bank.Key: Entry]()
                // [stream, block of 8 columns, column, ...] -> [block, stream, column, ...]
                func ordered(_ a: MLXArray) -> MLXArray {
                    contiguous(a.reshaped([4, 256, 8, a.dim(1)]).transposed(1, 0, 2, 3).reshaped([n, a.dim(1)]))
                }
                for m in mixers {
                    guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases, q.bits == 8, q.groupSize == 64, q.mode == .affine,
                        q.weight.shape == [n, k / 4], q.scales.shape == [n, k / 64], b.shape == q.scales.shape,
                        let key = Bank.key(q.weight, q.scales, b)
                    else { say("a mixer has another shape"); return nil }
                    guard let table = try Qwen4ExpAccelQ8.makeTable(weight: ordered(q.weight), scales: ordered(q.scales), biases: ordered(b), k: k, n: n)
                    else { say("a mixer is outside the checked range"); return nil }
                    try fault.check()
                    entries[key] = Entry(source: [q.weight, q.scales, b], table: table)
                }
                // Two columns of codes, a scale of eight bits and the bias -1: whether the scale's product or the bias's is fused into the last
                // addition then decides some bf16 roundings, which the mixers' own sums meet once in 2^16 (output 0: Codex's example).
                let at = MLXArray(0 ..< UInt32(n))
                let codes: MLXArray = (at * 37 + 222) % 256 + ((at * 91 + 159) % 256) * 256
                let words = contiguous(concatenated([codes.asType(.uint32).reshaped([n, 1]), MLXArray.zeros([n, k / 4 - 1], dtype: .uint32)], axis: 1))
                let factor: MLXArray = (Float(161) + floorDivide(at, 2048).asType(.float32) * Float(6)) / Float(8192)
                let trial = [
                    words, contiguous(broadcast(factor.asType(.bfloat16).reshaped([n, 1]), to: [n, k / 64])),
                    contiguous(MLXArray.full([n, k / 64], values: MLXArray(Float(-1)), dtype: .bfloat16)),
                ]
                try checkedEval(trial)
                guard let key = Bank.key(trial[0], trial[1], trial[2]),
                    let table = try Qwen4ExpAccelQ8.makeTable(weight: ordered(trial[0]), scales: ordered(trial[1]), biases: ordered(trial[2]), k: k, n: n)
                else { say("no trial bank"); return nil }
                entries[key] = Entry(source: trial, table: table)
                return Tables(entries: entries, gate: gate, trial: trial, stream: .default)
            }
        }

        /// The reference's sigmoid of every bf16 number, or nil if it ever falls from one finite number to the next larger one.
        private static func risingGate() throws -> MLXArray? {
            let launch = gateKernel.prepare(
                template: [("T", DType.bfloat16)], grid: (65536, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[65536]], outputDTypes: [.bfloat16])
            guard let gate = launch([MLXArray([UInt32(0)])]).first else { return nil }
            try checkedEval(gate)
            let bits = gate.view(dtype: .uint16).asArray(UInt16.self)
            guard bits.count == 65536 else { return nil }
            // From the lowest finite number to -0, then from 0 to the largest. The gates lie in 0 ... 1, where bf16 bits rise with the value.
            var last: UInt16 = 0
            for i in Array(stride(from: 0xFF7F, through: 0x8000, by: -1)) + Array(0 ... 0x7F7F) {
                guard bits[i] >= last, bits[i] <= 0x3F80 else { return nil }
                last = bits[i]
            }
            return gate
        }
    }

    // MARK: One width

    struct Plan {
        let width: Int
        fileprivate let rows, main, probe, all: Launch
        fileprivate let tables: Tables
        /// One BF16 x signed-byte product per 64-column group, no top byte and remainder (K = 256).
        let single: Bool

        /// `a`: combined, the up bank's weight, scales and biases, the normed streams, act; as the present up kernels take them.
        func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? { run(a, main) }

        /// The two outputs (`mixed`, `injection`) for a race, or empty.
        func outputs(_ a: [MLXArray]) -> [MLXArray] { run(a, main) ?? [] }

        private func run(_ a: [MLXArray], _ launch: Launch) -> [MLXArray]? {
            guard a.count >= 6, a[0].shape == [1, width, 260], a[0].dtype == .bfloat16, a[4].shape == [1, width, 8192], a[4].dtype == .bfloat16,
                a[5].shape == [1, width, k], a[5].dtype == .bfloat16, let t = tables.lookup(a[1], a[2], a[3])
            else { return nil }
            let r = rows([a[5]])
            guard r.count == (single ? 3 : 4) else { return nil }
            let columns = single ? [t.codes, t.pairs, t.singleCaps] : [t.codes, t.pairs, t.caps]
            let y = launch(r + columns + [tables.gate, a[0], a[4], a[5]])
            guard y.count == 2 else { return nil }
            Qwen4ExpServedLog.note(.hcUp, single ? "matrix units, one product" : "matrix units", (k, n, width))
            return y
        }

        /// Load only: every mixer against a present up kernel that forms its own sums, bit for bit: on `inputs` (normed streams), and with
        /// `act` of a few large columns, of sizes spread over 2^24, and with an offset and empty groups. For every ninth mixer and for a bank
        /// of near ties also with all values added in the reference's order, which else serves 0.4 % of them. nil, or what went wrong.
        func differs(_ mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray], reference: Launch) -> String? {
            guard !inputs.isEmpty else { return "no inputs" }
            let acts = Qwen4ExpAccelQ8.probes(w: width, k: k)
            var fault = "no result"
            let same = (try? withError { error -> Bool in
                func compared(_ a: [MLXArray], _ form: Launch) -> [MLXArray]? {
                    let now = reference(a)
                    guard now.count == 2, let next = run(a, form) else { return nil }
                    return [0, 1].map { arrayEqual(now[$0].view(dtype: .uint16), next[$0].view(dtype: .uint16)) }
                }
                // Row m: 1 and 2^-((m + 9) % 12) in the bank's two columns, and stream m % 4 alone goes on.
                let row = MLXArray(0 ..< Int32(width)).reshaped([1, width, 1])
                let small: MLXArray = pow(Float(0.5), ((row + 9) % 12).asType(.float32))
                let two = contiguous(concatenated([MLXArray.ones([1, width, 1]), small, MLXArray.zeros([1, width, k - 2])], axis: 2).asType(.bfloat16))
                let lone: MLXArray = contiguous((floorDivide(MLXArray(0 ..< Int32(n)).reshaped([1, 1, n]), 2048) .== row % 4).asType(.bfloat16))
                for form in [main, all] {
                    guard let equal = compared([contiguous(lone[0..., 0..., 0 ..< 260])] + tables.trial + [lone, two], form) else { return false }
                    try checkedEval(equal)
                    try error.check()
                    guard equal.allSatisfy({ $0.item(Bool.self) }) else { fault = "the bank of near ties differs"; return false }
                }
                for (i, m) in mixers.enumerated() {
                    guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases else { return false }
                    let x = inputs[i % inputs.count], combined = contiguous(x[0..., 0..., 0 ..< 260])
                    var equal = [MLXArray]()
                    for act in [contiguous(x[0..., 0..., 0 ..< 256])] + acts {
                        let a = [combined, q.weight, q.scales, b, x, act]
                        if i == 0, equal.isEmpty {
                            guard let p = run(a, probe) else { return false }
                            try checkedEval(p)
                            guard p[1][0, 0, 0].asType(.float32).item(Float.self) == 0 else { fault = "the products do not place their results alike"; return false }
                        }
                        for form in i % 9 == 0 ? [main, all] : [main] {
                            guard let pair = compared(a, form) else { return false }
                            equal += pair
                        }
                    }
                    try checkedEval(equal)
                    try error.check()
                    if let at = equal.firstIndex(where: { !$0.item(Bool.self) }) { fault = "mixer \(i) input \(at / (i % 9 == 0 ? 4 : 2)) differs"; return false }
                }
                return true
            }) ?? false
            return same ? nil : fault
        }
    }

    static func makePlan(rows w: Int, tables: Tables, single: Bool = false) -> Plan? {
        guard enabled, widths.contains(w) else { return nil }
        guard w >= tile.rows else { return nil }
        if single { guard singleEnabled, Qwen4ExpAccelQ8.upSingleLayout else { return nil } }
        func main(probe: Int = 0, all: Int = 0) -> Launch {
            (single ? singleKernel : mainKernel).prepare(
                template: [("K", k), ("W", w), ("MT", tile.rows), ("NT", tile.columns), ("PROBE", probe), ("ALL", all)],
                grid: (32 * ((w + tile.rows - 1) / tile.rows), n / tile.columns, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
        }
        let rowsLaunch = single
            ? Qwen4ExpAccelQ8.rowsUpSingleLaunch(w: w, padded: w, k: k)
            : Qwen4ExpAccelQ8.rowsLaunch(w: w, padded: w, k: k)
        return Plan(
            width: w, rows: rowsLaunch, main: main(), probe: main(probe: 1), all: main(all: 1), tables: tables, single: single)
    }

    // MARK: Kernels

    private static let gateKernel = MLXFast.metalKernel(
        name: "qwen4_accel_up_gate", inputNames: ["unused"], outputNames: ["gate"],
        source: "const uint i = thread_position_in_grid.x; gate[i] = hcu_sigmoid<T>(as_type<T>(ushort(i)));",
        header: upmixHeader, ensureRowContiguous: true)

    private static let mainKernel = MLXFast.metalKernel(
        name: "qwen4_accel_up",
        inputNames: ["top", "rest", "grp", "lim", "codes", "pairs", "caps", "gate", "combined", "normed", "act"],
        outputNames: ["mixed", "injection"], source: mainSource,
        header: "using namespace metal;\n" + Qwen4ExpLaneSums.header + own, ensureRowContiguous: true)

    private static let singleKernel = MLXFast.metalKernel(
        name: "qwen4_accel_up_single",
        inputNames: ["rest", "grp", "lim", "codes", "pairs", "caps", "gate", "combined", "normed", "act"],
        outputNames: ["mixed", "injection"], source: singleSource,
        header: "using namespace metal;\n" + Qwen4ExpLaneSums.header + own, ensureRowContiguous: true)

    private static let own = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        inline bfloat4 up_gates(bfloat4 x, const device bfloat* gate) { const ushort4 u = as_type<ushort4>(x); return bfloat4(gate[u.x], gate[u.y], gate[u.z], gate[u.w]); }
        """

    /// The same launch with one BF16 x signed-byte product per 64-column group (0d35f03a's single product, K = 256):
    /// x is the bf16 rows buffer, the row bound is in grp.y and lim, and the column bound table is singleCaps.
    private static let singleSource = """
        const uint lane = thread_index_in_simdgroup;
        // 104 rows are no whole number of tiles: the last one starts eight rows early and leaves the rows before `from` to its neighbour.
        const uint from = threadgroup_position_in_grid.x * uint(MT), m0 = min(from, uint(W - MT)), n0 = threadgroup_position_in_grid.y * uint(NT);
        threadgroup bfloat gates[MT * NT];
        threadgroup ushort open[MT * NT];
        uint count = 0u; bool every = false;
        {
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
          tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(codes) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
          constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<desc, metal::execution_simdgroup> op;
          auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
          auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
          // The allowance: 16 row factors times 16 column factors, all non-negative, bf16 and rounded up; the closing factor below carries 2^-6.
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * 16u, dextents<int32_t, 2>(16, MT));
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(caps) + n0 * 16u, dextents<int32_t, 2>(16, NT));
          constexpr auto small = matmul2d_descriptor(MT, NT, 16, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<small, metal::execution_simdgroup> bop;
          auto ps = P.template slice<16, MT>(0, 0); auto zs = Z.template slice<16, NT>(0, 0);
          auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
          // Where each result sits is the library's choice: MT * NT / 32 a thread, four neighbouring outputs of one row together, alike in the three products.
          constexpr uint C = uint(MT * NT / 32);
          float4 tot[C / 4], run[C / 4]; ushort mi[C / 4], ni[C / 4];
          bool placed = simd_all(uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C);
          if (placed) _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const auto at = il.get_multidimensional_index(uint16_t(4 * c));
            tot[c] = 0.0f; run[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
            placed = placed && (ni[c] & 3u) == 0u && ni[c] < uint(NT) && mi[c] < uint(MT);
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < 4; ++j) {
              const uint16_t i = 4 * c + j;
              placed = placed && il.is_valid_element(i) && ib.is_valid_element(i);
              const auto b = il.get_multidimensional_index(i), d = ib.get_multidimensional_index(i);
              placed = placed && uint(b[0]) == uint(ni[c]) + j && uint(b[1]) == uint(mi[c])
                && uint(d[0]) == uint(b[0]) && uint(d[1]) == uint(b[1]);
            }
          }
          // Results in other places: nothing below reads or stores them, and every value goes through the reference's order.
          every = ALL != 0 || !simd_all(placed);
          if (PROBE != 0) { if (lane == 0u && from == 0u && n0 == 0u) injection[0] = bfloat(every ? 1.0f : 0.0f); return; }
          uint marks = 0u;
          if (!every) {
          _Pragma("clang loop unroll(disable)")
          for (int g = 0; g < K / 64; ++g) {
            auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
            op.run(ls, ys, il);
            _Pragma("clang loop unroll(full)")
            for (uint16_t c = 0; c < C / 4; ++c) {
              const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
              const float4 sv = float4(*(const device bfloat4*)(pairs + at)), bv = float4(*(const device bfloat4*)(pairs + at + 32u));
              const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
              // sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
              const float4 bp = fma(sv, 128.0f, bv);
              const float4 dg = float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]);
              const float4 t = fma(dg, sv, gx.x * bp);
              tot[c] += t;
              run[c] += gx.y * abs(sv);
              run[c] += fma(abs(t), 5.0f, abs(tot[c]));
            }
          }
          bop.run(ps, zs, ib);
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]));
            // Only the gate of the bf16 value goes on. It never falls as its argument rises (checked for every bf16 number at load), so where
            // both ends of the allowance have the same gate, the reference's value has that gate too.
            const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d), ga = up_gates(a, gate);
            const bool4 one = a == b;
            const bool4 same = (all(one) ? one : ga == up_gates(b, gate)) && isfinite(d) && isfinite(a) && isfinite(b) && abs(tot[c]) > 0x1p-60f;
            *(threadgroup bfloat4*)(gates + uint(mi[c]) * uint(NT) + ni[c]) = ga;
            marks |= m0 + mi[c] < from ? 0u : ((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u)) << (4u * c);
          }
          }
          const uint own = popcount(marks); uint to = simd_prefix_exclusive_sum(own);
          count = every ? uint(MT * NT) : simd_sum(own);
          while (marks != 0u) { const uint i = ctz(marks); marks &= marks - 1u; open[to++] = ushort(uint(mi[i >> 2u]) * uint(NT) + ni[i >> 2u] + (i & 3u)); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The open values again, four at a time, as the reference adds them: octets, scale and bias, then 32 lanes in pairs.
        _Pragma("clang loop unroll(disable)")
        for (uint k = 0; k < count; k += 4u) {
          float acc[4]; ushort to[4];
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 4u; ++i) {
            const uint at = min(k + i, count - 1u);
            to[i] = every ? ushort(at) : open[at];
            const uint m = m0 + to[i] / uint(NT), n = n0 + to[i] % uint(NT);
            const uint4 xw = *(const device uint4*)(act + m * uint(K) + lane * 8u);
            const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
            const uint2 ww = *(const device uint2*)(codes + n * uint(K) + lane * 8u) ^ 0x80808080u;
            const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
            float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
            float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w;
            const uint c0 = ((n >> 5u) * uint(K / 64) + (lane >> 3u)) * 64u + (n & 31u);
            acc[i] = 0.0f + fma(float(pairs[c0]), q, s * float(pairs[c0 + 32u]));
          }
          const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
          if (lane < 4u && k + lane < count) gates[to[lane]] = gate[as_type<ushort>(value)];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The mix: output 32 (c / 8) + 8 s + c % 8 of the bank is column c of stream s. The gates times the normed streams, the explicit zero and the
        // three additions as the reference has them. Four columns of one row a lane.
        static_assert(MT * NT / 16 <= 32, "a lane for every piece");
        const uint r = lane % uint(MT), m = m0 + r, part = lane / uint(MT);
        if (lane < uint(MT * NT / 16) && m >= from) {
          const uint col = (n0 >> 2u) + part * 4u, base = r * uint(NT) + (part >> 1u) * 32u + (part & 1u) * 4u;
          bfloat4 g[4];
          _Pragma("clang loop unroll(full)")
          for (uint s = 0; s < 4u; ++s)
            g[s] = *(const threadgroup bfloat4*)(gates + base + s * 8u) * *(const device bfloat4*)(normed + m * 8192u + s * 2048u + col) + bfloat(0);
          *(device bfloat4*)(mixed + m * 2048u + col) = (g[3] + (g[2] + (g[1] + g[0]))) * bfloat(0.25f);
        }
        if (n0 == 0u) for (uint a = lane; a < uint(MT * 4); a += 32u) {
          const uint t = m0 + a / 4u;
          if (t >= from) injection[t * 4u + a % 4u] = bfloat(2.0f) * gate[as_type<ushort>(combined[t * 260u + 256u + a % 4u] / bfloat(4.0f))];
        }
        """

    private static let mainSource = """
        const uint lane = thread_index_in_simdgroup;
        // 104 rows are no whole number of tiles: the last one starts eight rows early and leaves the rows before `from` to its neighbour.
        const uint from = threadgroup_position_in_grid.x * uint(MT), m0 = min(from, uint(W - MT)), n0 = threadgroup_position_in_grid.y * uint(NT);
        threadgroup bfloat gates[MT * NT];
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
          // The allowance: 16 row factors times 16 column factors, all non-negative, bf16 and rounded up; the closing factor below carries 2^-6.
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * 16u, dextents<int32_t, 2>(16, MT));
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(caps) + n0 * 16u, dextents<int32_t, 2>(16, NT));
          constexpr auto small = matmul2d_descriptor(MT, NT, 16, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<small, metal::execution_simdgroup> bop;
          auto ps = P.template slice<16, MT>(0, 0); auto zs = Z.template slice<16, NT>(0, 0);
          auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
          // Where each result sits is the library's choice: MT * NT / 32 a thread, four neighbouring outputs of one row together, alike in the three products.
          constexpr uint C = uint(MT * NT / 32);
          float4 tot[C / 4], run[C / 4]; ushort mi[C / 4], ni[C / 4];
          bool placed = simd_all(uint(ih.get_capacity()) == C && uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C);
          if (placed) _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const auto at = ih.get_multidimensional_index(uint16_t(4 * c));
            tot[c] = 0.0f; run[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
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
          // Results in other places: nothing below reads or stores them, and every value goes through the reference's order.
          every = ALL != 0 || !simd_all(placed);
          if (PROBE != 0) { if (lane == 0u && from == 0u && n0 == 0u) injection[0] = bfloat(every ? 1.0f : 0.0f); return; }
          uint marks = 0u;
          if (!every) {
          _Pragma("clang loop unroll(disable)")
          for (int g = 0; g < K / 64; ++g) {
            auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
            op.run(hs, ys, ih);
            op.run(ls, ys, il);
            _Pragma("clang loop unroll(full)")
            for (uint16_t c = 0; c < C / 4; ++c) {
              const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
              const float4 sv = float4(*(const device bfloat4*)(pairs + at)), bv = float4(*(const device bfloat4*)(pairs + at + 32u));
              const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
              // sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
              const float4 bp = fma(sv, 128.0f, bv);
              const float4 dg = fma(float4(int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3])), gx.y, float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]));
              const float4 t = fma(dg, sv, gx.x * bp);
              tot[c] += t;
              run[c] += fma(abs(t), 5.0f, abs(tot[c]));
            }
          }
          bop.run(ps, zs, ib);
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]));
            // Only the gate of the bf16 value goes on. It never falls as its argument rises (checked for every bf16 number at load), so where
            // both ends of the allowance have the same gate, the reference's value has that gate too.
            const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d), ga = up_gates(a, gate);
            const bool4 one = a == b;
            const bool4 same = (all(one) ? one : ga == up_gates(b, gate)) && isfinite(d) && isfinite(a) && isfinite(b) && abs(tot[c]) > 0x1p-60f;
            *(threadgroup bfloat4*)(gates + uint(mi[c]) * uint(NT) + ni[c]) = ga;
            marks |= m0 + mi[c] < from ? 0u : ((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u)) << (4u * c);
          }
          }
          const uint own = popcount(marks); uint to = simd_prefix_exclusive_sum(own);
          count = every ? uint(MT * NT) : simd_sum(own);
          while (marks != 0u) { const uint i = ctz(marks); marks &= marks - 1u; open[to++] = ushort(uint(mi[i >> 2u]) * uint(NT) + ni[i >> 2u] + (i & 3u)); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The open values again, four at a time, as the reference adds them: octets, scale and bias, then 32 lanes in pairs.
        _Pragma("clang loop unroll(disable)")
        for (uint k = 0; k < count; k += 4u) {
          float acc[4]; ushort to[4];
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 4u; ++i) {
            const uint at = min(k + i, count - 1u);
            to[i] = every ? ushort(at) : open[at];
            const uint m = m0 + to[i] / uint(NT), n = n0 + to[i] % uint(NT);
            const uint4 xw = *(const device uint4*)(act + m * uint(K) + lane * 8u);
            const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
            const uint2 ww = *(const device uint2*)(codes + n * uint(K) + lane * 8u) ^ 0x80808080u;
            const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
            float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
            float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w;
            const uint c0 = ((n >> 5u) * uint(K / 64) + (lane >> 3u)) * 64u + (n & 31u);
            acc[i] = 0.0f + fma(float(pairs[c0]), q, s * float(pairs[c0 + 32u]));
          }
          const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
          if (lane < 4u && k + lane < count) gates[to[lane]] = gate[as_type<ushort>(value)];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The mix: output 32 (c / 8) + 8 s + c % 8 of the bank is column c of stream s. The gates times the normed streams, the explicit zero and the
        // three additions as the reference has them. Four columns of one row a lane.
        static_assert(MT * NT / 16 <= 32, "a lane for every piece");
        const uint r = lane % uint(MT), m = m0 + r, part = lane / uint(MT);
        if (lane < uint(MT * NT / 16) && m >= from) {
          const uint col = (n0 >> 2u) + part * 4u, base = r * uint(NT) + (part >> 1u) * 32u + (part & 1u) * 4u;
          bfloat4 g[4];
          _Pragma("clang loop unroll(full)")
          for (uint s = 0; s < 4u; ++s)
            g[s] = *(const threadgroup bfloat4*)(gates + base + s * 8u) * *(const device bfloat4*)(normed + m * 8192u + s * 2048u + col) + bfloat(0);
          *(device bfloat4*)(mixed + m * 2048u + col) = (g[3] + (g[2] + (g[1] + g[0]))) * bfloat(0.25f);
        }
        if (n0 == 0u) for (uint a = lane; a < uint(MT * 4); a += 32u) {
          const uint t = m0 + a / 4u;
          if (t >= from) injection[t * 4u + a % 4u] = bfloat(2.0f) * gate[as_type<ushort>(combined[t * 260u + 256u + a % 4u] / bfloat(4.0f))];
        }
        """
}
