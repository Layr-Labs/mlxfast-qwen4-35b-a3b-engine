// Copyright © 2026 Eigen Labs.
//
// The sum over a token's eight routed experts and the shared one in a wide window, with what the matrix units leave open decided in the sum.
//
// The matrix units add in their own order, so a product knows its value only within a bound. Where both ends of the bound round to the same bf16
// value, that is the engine's value. The other outputs ("open") are not formed again by the product: it hands on an interval of bf16 values
// that holds the engine's value, and this sum goes through its chain twice, with the lower and with the upper ends. Where both give the same bf16
// value, that is the engine's value too. The few outputs left are formed here, in the engine's order.
//
// Why both ends suffice. R is the rounding to bf16; it never reverses an order.
//   1. The bound: the engine's float result e of a product lies in [t - d, t + d], so R(t - d) <= R(e) <= R(t + d). The word handed on holds both of
//      these ends or a wider interval (`between4`). It exists only where both are finite, not zero and of one sign.
//   2. The score s of a slot is a softmax value, s >= 0. The product of two bf16 values is exact in float, so x -> R(x s) keeps the order:
//      R(lower s) <= R(R(e) s) <= R(upper s). The shared expert's factor 1 / (1 + exp(-g)) is not negative either.
//   3. The chain m -> R(m + v) over the slots in top-k order keeps the order in m and in v. After each slot
//      lower chain <= the engine's running value <= upper chain. The last step, R(m + R(factor x shared)), does too.
//   4. So equal ends are the engine's value. A zero has two signs that compare equal, but no word stands for a zero: a product's zero is handed
//      on as "nothing known", and such an output is always formed.
// An output with different ends, or with a word that says nothing (zeros, values beyond the words' exponents, ends of two signs, infinities, NaN),
// is formed: its open slots in the packets' order (512 columns in fours, 32 lanes), its open shared value in the order of the engine's 8-bit
// product, then the chain over the exact values. This is the default when the branch itself is needed.
//
// With a sole residual reader, the shared interval may instead close after injection. As in 5679e77a item 56, this extra test
// requires exact routed terms. Multiplication by a fixed injection weight is monotone in either direction. Each of four
// separately rounded products and additions must give matching finite, nonzero residual bits at the two ends.
//
// `DARKBLOOM_QWEN4_SLOT_SUM_SETTLED=0`: the products form their open outputs themselves. Load log: `[qwen4-wide-grouped-tail] ... slot sum`.
//
//   rows:   xs bf16 [1, W, 512] -> blocks, group sums, row factors
//   tail:   as `Qwen4ExpAccelTail`'s, -> yp [8 W, 2048], words
//   shared: rows' outputs, the layer's tables -> ys [W, 2048], words
//   sum:    yp, gate, ys, scores, ids, w_r, sb_r, xr, xs, cs, co -> y bf16 [W, 2048]
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSlotSum {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SLOT_SUM_SETTLED")
    static let absorbEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DOWN_ABSORB")
    static let widths: Set<Int> = [104, 128]

    /// The shared expert's down projection.
    static let shape = Qwen4ExpSettledQ8.Shape(
        name: "shared down", k: 512, n: 2048, label: "_shared_down", sets: 4, join: 1, tiles: [:],
        column: "(o)", passes: [], together: 1, lists: [], enabled: enabled)

    /// Three arrays a layer (1.2 MiB), found by the identities of the projection's weight, scales and biases. `bank` holds those arrays.
    struct Tables {
        let bank: Bank
        fileprivate let entries: [Bank.Key: [MLXArray]]

        func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> [MLXArray]? {
            guard bank.stream == .default, let key = Bank.key(w, s, b) else { return nil }
            return entries[key]
        }

        /// `all`: every layer's `w, s, b`. nil: another shape, a scale or bias outside the range the bound was proved for, or no room.
        static func make(_ all: [[MLXArray]], _ bank: Bank) throws -> Tables? {
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)), k = shape.k, n = shape.n
            guard !all.isEmpty, all.count <= 64, Memory.activeMemory + (all.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return nil }
            let launch = Qwen4ExpSettledQ8.makeTables(shape)
            var entries = [Bank.Key: [MLXArray]]()
            for a in all {
                guard a.count == 3, let key = Bank.key(a[0], a[1], a[2]), bank.entries[key] != nil,
                    a[0].shape == [n, k / 4], a[0].dtype == .uint32
                else { return nil }
                for v in a[1...] { guard v.shape == [n, k / 128], v.dtype == .bfloat16 else { return nil } }
                // Scales and biases by 128 columns: each twice, for the groups of 64 the tables and the engine's steps go by.
                let s: MLXArray = repeated(a[1], count: 2, axis: 1), b: MLXArray = repeated(a[2], count: 2, axis: 1)
                let inside = [s, b].map { v -> MLXArray in
                    let size: MLXArray = abs(v.asType(.float32))
                    return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
                }
                let tables = launch([a[0], s, b])
                guard tables.count == 3 else { return nil }
                try checkedEval(tables + inside)
                guard inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                entries[key] = tables
            }
            return Tables(bank: bank, entries: entries)
        }
    }

    struct Plan {
        let rows, count: Int
        let tables: Tables
        /// The layer's tables, for a compiled trace.
        var bound: [MLXArray]?
        let prep: Launch
        fileprivate let tail: Launch, shared: Launch, sum: Launch
        var absorbedSum: Launch? = nil
        var downChecked = false  // Only serve after the bound traces pass as well.

        /// `a`: the tail's inputs, form 1 (`Qwen4ExpWideGroupTail.run`). The barriers are those of the present launches: the rows of `xs` beside the
        /// front's last launch, the rows of `xr`, both products beside each other, the sum.
        func callAsFunction(
            _ a: [MLXArray], _ accel: Qwen4ExpAccelTail.Plan, _ routed: Qwen4ExpAccelFront.Routed, sink: Qwen4ExpSettledQ8.Sink? = nil
        ) -> MLXArray? {
            outputs(a, accel, routed, sink: sink)?.sum
        }

        // Load checks also inspect the exact buffer passed to the sum.
        private func outputs(
            _ a: [MLXArray], _ accel: Qwen4ExpAccelTail.Plan, _ routed: Qwen4ExpAccelFront.Routed, sink: Qwen4ExpSettledQ8.Sink? = nil
        ) -> (words: MLXArray, sum: MLXArray)? {
            guard accel.count == count, a.count == 10, a[0].dtype == .bfloat16, a[0].size == rows * 512, a[4].dtype == .bfloat16, a[4].shape == [rows * 8, 512],
                a[5].dtype == .uint32, a[5].size == rows * 8, a[8].dtype == .bfloat16, a[8].size == rows * 8, a[9].dtype == .bfloat16,
                a[9].size == rows, let t = bound ?? tables.lookup(a[1], a[2], a[3]), t.count == 3
            else { return nil }
            let r = routed.sharedRows.isEmpty ? prep([depends(input: a[0].reshaped([1, rows, 512]), dependencies: [a[4]])]) : routed.sharedRows
            guard r.count == 5 else { return nil }
            let xr = depends(input: a[4], dependencies: [r[0]])
            guard let main = accel.inputs(xr, a[6], a[7], scores: a[8], routed), let yp = tail(main).first else { return nil }
            let late = depends(inputs: [r[0], r[1], r[2]], dependencies: [yp])
            guard let ys = shared(late + t).first else { return nil }
            Qwen4ExpServedLog.note(.tail, "matrix units and packets, open outputs in the slot sum", (512, 2048, rows))
            let inputs = [yp, a[9], ys, a[8], a[5], a[6], a[7], a[4], a[0], t[0], t[1]]
            if let sink {
                guard sink.fits(rows), let absorbedSum, let y = absorbedSum(inputs + [sink.hyper, sink.injection]).first else { return nil }
                return (yp, y)
            }
            guard let y = sum(inputs).first else { return nil }
            return (yp, y)
        }

        /// Check the actual encoded shared words against the incumbent projection. Zero promises nothing.
        func checkShared(_ a: [MLXArray], _ matrix: Qwen4ExpWideGroupTail.MatrixFinish, probes: [MLXArray]) throws -> Bool {
            guard let t = tables.lookup(a[0], a[1], a[2]), t.count == 3,
                let old = matrix.lookup(a[0], a[1], a[2]), old.count == 2 else { return false }
            var checks = [MLXArray]()
            for (j, x) in probes.enumerated() {
                let p = matrix.prep([x]), r = prep([x])
                guard p.count == 2, r.count == 5,
                    let exact = matrix.down([p[0], old[0], old[1], p[1]]).first,
                    let encoded = shared(Array(r.prefix(3)) + t).first,
                    let counts = checkSharedWords(
                        [encoded, exact], grid: (512, rows, 1), threadGroup: (128, 1, 1),
                        outputShapes: [[rows, 512]], outputDTypes: [.uint8]).first
                else { return false }
                checks.append((counts .<= UInt8(4)).all())
                if j == 0 {
                    let open = counts.asType(.int32).sum()
                    checks.append((open .> 0) .&& (open .< rows * 1024))
                }
            }
            try checkedEval(checks)
            return checks.allSatisfy { $0.item(Bool.self) }
        }

        /// Load only. Compare every scored slot before reduction as well as the final bits. A different
        /// allowance can change an interval into a plain word. Check both encodings against the grid
        /// with unit scores (before scoring) and the original scores, on exactly the same route.
        func matchesGrid(
            _ a: [MLXArray], _ r: Qwen4ExpAccelFront.Routed, accel: Qwen4ExpAccelTail.Plan,
            grid: Qwen4ExpAccelTail.Plan, reference: Plan
        ) throws -> Bool {
            guard r.prepared.isEmpty, grid.count == 0,
                let want = reference.outputs(a, grid, r), let got = outputs(a, accel, r),
                let scored = grid(a[4], a[6], a[7], scores: a[8], r),
                let trial = accel(a[4], a[6], a[7], scores: a[8], r),
                let raw = grid(a[4], a[6], a[7], scores: MLXArray.ones(like: a[8]), r)
            else { return false }
            let valid = checkWords(
                [want.words, got.words, scored, raw, r.place], grid: (512, rows * 8, 1), threadGroup: (128, 1, 1),
                outputShapes: [[rows * 8, 512]], outputDTypes: [.uint8])
            guard valid.count == 1, try Qwen4ExpExpertFront.matches([scored, want.sum], [trial, got.sum]) else { return false }
            let ok = valid[0].all()
            try checkedEval(ok)
            return ok.item(Bool.self)
        }
    }

    /// `places`: how many open values, routed and shared, the four SIMD groups of a threadgroup of the sum can share.
    static func makePlan(rows w: Int, tables: Tables, accel: Qwen4ExpAccelTail.Plan, places: (Int, Int) = (128, 64), sharedTiles: Int = 1) -> Plan? {
        guard enabled, widths.contains(w), let tail = Qwen4ExpAccelTail.wordsLaunch(accel), let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false)
        else { return nil }
        let (k, n) = (shape.k, shape.n), bound = [("SETS", shape.sets), ("JOIN", shape.join)], blocks = (w + 15) / 16, all = 16 * blocks
        return Plan(
            rows: w, count: accel.count, tables: tables,
            prep: MLXFast.metalKernel(
                name: "qwen4_settled_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: Qwen4ExpSettledQ8.rowsSource,
                header: "using namespace metal;\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", 16)] + bound, grid: (k / 8, all, 1), threadGroup: (256, 1, 1),
                outputShapes: [[all * k], [all * k / 64], [all * shape.factors], [w, k / 8], [all, k / 256]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            tail: tail,
            shared: MLXFast.metalKernel(
                name: sharedTiles == 1 ? "qwen4_slot_sum_shared" : "qwen4_slot_sum_shared_t\(sharedTiles)", inputNames: ["xp", "gx", "lim", "cs", "co", "caps"], outputNames: ["y"], source: sharedSource,
                header: Qwen4ExpSettledQ8.matrixHeader + words + "#define REGISTERS 1\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("N", n), ("W", w), ("TILES", sharedTiles), ("BLOCKS", blocks), ("SIDE", 1)] + bound,
                grid: (32 * sharedTiles * ((blocks + sharedTiles - 1) / sharedTiles), n / 32, 1), threadGroup: (32 * sharedTiles, 1, 1), outputShapes: [[w, n]], outputDTypes: [.bfloat16]),
            sum: makeSum(rows: w, count: accel.count, base: base, places: places, absorb: false))
    }

    static func absorbingSum(_ plan: Plan) -> Launch? {
        guard let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false) else { return nil }
        return makeSum(rows: plan.rows, count: plan.count, base: base, places: (128, 64), absorb: true)
    }

    private static func makeSum(rows w: Int, count: Int, base: String, places: (Int, Int), absorb: Bool) -> Launch {
        let inputs = ["yp", "gate", "shared", "scores", "ids", "w_r", "sb_r", "xr", "x", "cs", "co"]
        let header = base + "\n" + words + form(count)
        return MLXFast.metalKernel(
            name: "qwen4_slot_sum_settled" + (count == 2 ? "_fused" : "") + (absorb ? "_absorb" : ""),
            inputNames: inputs + (absorb ? ["hyper", "inject"] : []), outputNames: ["y"], source: sumSource(absorb),
            header: header + (absorb ? Qwen4ExpSettledQ8.absorbedSource : ""), ensureRowContiguous: true
        ).prepare(
            template: [("PLACES", places.0), ("SHARED_PLACES", places.1)], grid: (512, w, 1), threadGroup: (128, 1, 1),
            outputShapes: [[w, shape.n]], outputDTypes: [.bfloat16])
    }

    // MARK: Kernels

    /// What a product hands on for an output, in the place of a bf16 value.
    static let words = """

        // Bits 14..13 = 01 or 10, that is |v| in [2^-63, 2^65): the engine's bf16 value itself. 0x0000: nothing known.
        // Every other word is an interval of bf16 values of one sign that holds the engine's value. Its end nearest to zero, m, has a five-bit exponent,
        // |m| in [2^-20, 2^12). Bits 13..12 = 1, 2, 3: the other end is that many bf16 values further from zero. 0: m has four bits of fraction, and the
        // other end is 8 (n + 1) values further, n the low three bits. Bit 14 repeats bit 13.
        #define WORD_BASE ushort(107 << 7)
        inline bool4 plain4(ushort4 w) { return ((w ^ (w >> ushort(1))) & ushort(0x2000)) != ushort4(0); }
        inline ushort plain1(ushort w) { return ((w ^ (w >> 1)) & 0x2000) != 0 ? w : ushort(0); }
        // The interval of the bf16 values a and b, in either order. Ends of two signs, zeros, infinities and NaN are outside its exponents or too far apart.
        inline ushort4 between4(ushort4 a, ushort4 b) {
          const ushort4 m = min(a, b), k = max(max(a, b) - m, ushort4(1)), e = m - WORD_BASE, n = ((e & ushort(7)) + k + ushort(7)) >> ushort(3);
          const ushort4 near = e | (k << ushort(12)) | ((k & ushort(2)) << ushort(13)), far = (e & ushort(0xfff8)) | (n - ushort(1));
          return select(select(ushort4(0), far, n <= ushort4(8)), near, k <= ushort4(3)) & select(ushort4(0), ushort4(0xffff), (e & ushort(0x7000)) == ushort4(0));
        }
        inline ushort4 word4(bool4 settled, ushort4 v, ushort4 a, ushort4 b) { return all(settled) ? v : select(between4(a, b), v, settled); }
        // Lower and upper end of a word that is no value.
        inline void ends4(ushort4 w, thread ushort4& lower, thread ushort4& upper) {
          const ushort4 c = (w >> ushort(12)) & ushort(3), sign = w & ushort(0x8000), e = w & ushort(0xfff);
          const bool4 far = c == ushort4(0), minus = sign != ushort4(0);
          const ushort4 m = (sign | WORD_BASE) + select(e, e & ushort(0xff8), far), M = m + select(c, ushort(8) * ((e & ushort(7)) + ushort(1)), far);
          lower = select(m, M, minus); upper = select(M, m, minus);
        }

        """

    // A plain word must be the exact scored bits. A nonzero interval must contain the
    // unscored result, sign included. Zero forces replay. Packets must agree even on zeros.
    private static let checkHeader = "using namespace metal;\n" + words + """
            inline bool covers(ushort4 w, ushort4 y, ushort4 x) {
              ushort4 l, h;
              ends4(w, l, h);
              const bool4 within = (min(l, h) <= x) && (x <= max(l, h));
              return all((w == ushort4(0)) || (plain4(w) && w == y) || (!plain4(w) && within));
            }

            """

    private static let checkSharedWords = MLXFast.metalKernel(
        name: "qwen4_slot_sum_check_shared", inputNames: ["encoded", "exact"], outputNames: ["counts"],
        source: """
            const uint at = thread_position_in_grid.y * 512u + thread_position_in_grid.x;
            const ushort4 w = ((const device ushort4*)encoded)[at], y = ((const device ushort4*)exact)[at];
            const uint4 open = select(uint4(1u), uint4(0u), plain4(w));
            counts[at] = covers(w, y, y) ? uchar(open.x + open.y + open.z + open.w) : uchar(255);
            """, header: checkHeader, ensureRowContiguous: true)

    private static let checkWords = MLXFast.metalKernel(
        name: "qwen4_slot_sum_check_words", inputNames: ["old", "trial", "scored", "raw", "place"], outputNames: ["ok"],
        source: """
            const uint slot = thread_position_in_grid.y, at = slot * 512u + thread_position_in_grid.x;
            const ushort4 a = ((const device ushort4*)old)[at], b = ((const device ushort4*)trial)[at];
            const ushort4 y = ((const device ushort4*)scored)[at], x = ((const device ushort4*)raw)[at];
            ok[at] = ((place[slot] >> 31u) != 0u || all(a == b)) && covers(a, y, x) && covers(b, y, x);
            """, header: checkHeader, ensureRowContiguous: true)

    /// A tile of 16 rows x 32 outputs a SIMD group; the bound is that of `Qwen4ExpSettledQ8`.
    private static let sharedSource = """
        const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
        const uint mt = threadgroup_position_in_grid.x * uint(TILES) + own, nt = threadgroup_position_in_grid.y;
        if (mt >= uint(BLOCKS)) return;

        """ + Qwen4ExpSettledQ8.productSteps + """

        EACH {
          alike = alike && ni[c] == ni[c & 2u] && mi[c] == mi[c & 1u];
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < 4; ++j) {
            const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
            alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
          }
          const float4 v = BOTH(c);
          const float4 D = (size[c] + FOUR(e) + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
          const ushort4 a = as_type<ushort4>(bfloat4(v - D)), b = as_type<ushort4>(bfloat4(v + D));
          const bool4 same = a == b && plain4(a) && D > 0x1p-100f && D < INFINITY;
          const uint row = mt * 16u + mi[c];
          if (row < uint(W)) *(device ushort4*)(y + row * uint(N) + nt * 32u + ni[c]) = word4(same, a, a, b);
        }
        if (!simd_all(alike))
          for (uint o = lane; o < 512u; o += 32u)
            if (mt * 16u + o / 32u < uint(W)) y[(mt * 16u + o / 32u) * uint(N) + nt * 32u + o % 32u] = bfloat(0.0f);
        """

    /// One value in the engine's order, all 32 lanes on it; lane 0 has the result.
    private static func form(_ count: Int) -> String {
        let step = count == 2
            ? "fma(float(as_type<bfloat>(pr.x)), q, xsum * float(as_type<bfloat>(pr.y)))"
            : "float(as_type<bfloat>(pr.x)) * q + xsum * float(as_type<bfloat>(pr.y))"
        return """
        // Slot `slot`, output `n` (expert x 2048 + output): fours, the fours of a lane, scale and bias, the lanes; then the score.
        inline bfloat form_routed(const device bfloat* xr, const device uint* w_r, const device uint* sb_r, float score, uint slot, uint n, uint lane) {
          const device bfloat4* src = (const device bfloat4*)(xr + slot * 512u + lane * 16u);
          const uint2 pw = uint2(*(const device packed_uint2*)(w_r + n * 64u + lane * 2u));
          const ushort2 pr = as_type<ushort2>(sb_r[n * 8u + (lane >> 2)]);
          float xsum = 0.0f, q = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint h = 0u; h < 2u; ++h) {
            const uchar4 even = as_type<uchar4>(pw[h] & 0x0f0f0f0fu), odd = as_type<uchar4>((pw[h] >> 4) & 0x0f0f0f0fu);      // columns 0 2 4 6, 1 3 5 7
            const bfloat4 b0 = src[2u * h], b1 = src[2u * h + 1u];
            const bfloat s0 = ((b0[0] + b0[1]) + b0[2]) + b0[3], s1 = ((b1[0] + b1[1]) + b1[2]) + b1[3];
            xsum += float(s0); xsum += float(s1);
            q += (float(b0[0]) * float(even[0]) + float(b0[1]) * float(odd[0]) + float(b0[2]) * float(even[1]) + float(b0[3]) * float(odd[1]));
            q += (float(b1[0]) * float(even[2]) + float(b1[1]) * float(odd[2]) + float(b1[2]) * float(even[3]) + float(b1[3]) * float(odd[3]));
          }
          float acc[1];
          acc[0] = \(step);
          const bfloat value = bfloat(qwen4_lane_sum<1>(acc, lane));
          return bfloat(float(value) * score);
        }
        // Row `row`, output `o`: an octet of columns a lane and step, two steps, then the lanes. `cs`, `co`: codes less 128, scales and biases, by
        // blocks of 32 outputs x 64 columns.
        inline bfloat form_shared(const device bfloat* x, const device int8_t* cs, const device bfloat* co, uint row, uint o, uint lane) {
          const uint nt = o / 32u, n = o % 32u;
          float acc[1] = {0.0f};
          _Pragma("clang loop unroll(full)")
          for (uint step = 0; step < 2u; ++step) {
            const uint wb = nt * 8u + step * 4u + (lane >> 3u), in = (lane & 7u) * 8u;
            const uint4 raw = *(const device uint4*)(x + row * 512u + step * 256u + lane * 8u);
            const float4 xa = float4(as_type<bfloat4>(raw.xy)), xc = float4(as_type<bfloat4>(raw.zw));
            const uint2 code = *(const device uint2*)(cs + wb * 2048u + (in >> 5u) * 1024u + n * 32u + (in & 31u)) ^ 0x80808080u;
            const float4 ca = float4(as_type<uchar4>(code.x)), cb = float4(as_type<uchar4>(code.y));
            float q = xa.x * ca.x; q = fma(xa.y, ca.y, q); q = fma(xa.z, ca.z, q); q = fma(xa.w, ca.w, q);
            q = fma(xc.x, cb.x, q); q = fma(xc.y, cb.y, q); q = fma(xc.z, cb.z, q); q = fma(xc.w, cb.w, q);
            float s = xa.x + xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w;
            acc[0] += fma(float(co[wb * 64u + n]), q, s * float(co[wb * 64u + 32u + n]));
          }
          return bfloat(qwen4_lane_sum<1>(acc, lane));
        }

        """

    }

    /// Four outputs of a token a lane, 512 of them a threadgroup.
    private static func sumSource(_ absorb: Bool) -> String {
        let decision = absorb ? """
        bool4 differ = as_type<ushort4>(lo) != as_type<ushort4>(hi) || unknown;
        if (any(differ && !sok && !unknown)) {
          // Fold the eight slot nibbles into one. Only the shared term may be open.
          uint slots = mask | (mask >> 16u);
          slots |= slots >> 8u;
          slots |= slots >> 4u;
          const bool4 exact = (uint4(slots) & uint4(1u, 2u, 4u, 8u)) == uint4(0u);
          const bool4 nonzero = (as_type<ushort4>(lo) & ushort(0x7fff)) != ushort4(0) &&
                                (as_type<ushort4>(hi) & ushort(0x7fff)) != ushort4(0);
          const bool4 test = differ && !unknown && !sok && exact && nonzero;
          if (any(test)) differ = differ && !(test && absorbed(lo, hi, hyper + row * 8192u + col, inject + row * 4u));
        }
        """ : "const bool4 differ = as_type<ushort4>(lo) != as_type<ushort4>(hi) || unknown;"
        return """
        threadgroup atomic_uint count;      // open values to form: routed, and shared << 16
        if (simdgroup_index_in_threadgroup == 0u && thread_index_in_simdgroup == 0u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
        const uint row = thread_position_in_grid.y, col = thread_position_in_grid.x * 4u, base = col - lane * 4u;
        // `DedupSharedSigmoid` as in the present sum: 1 / (1 + exp(-g)), never negative.
        const bfloat scale = DedupSharedSigmoid()(gate[row]);
        const device ushort4* in = (const device ushort4*)(yp + row * 16384u + col);
        // The chain in top-k order, rounded at every step, from the lower and from the upper ends.
        bfloat4 lo = bfloat4(bfloat(0.0f)), hi = lo;
        bool4 unknown = false;
        uint mask = 0u;      // four bits a slot: its open outputs
        _Pragma("clang loop unroll(full)")
        for (uint slot = 0; slot < 8u; ++slot) {
          const ushort4 w = in[slot * 512u];
          const bool4 ok = plain4(w);
          bfloat4 l = as_type<bfloat4>(w), h = l;
          if (!all(ok)) {
            ushort4 a, b;
            ends4(w, a, b);
            const float score = float(scores[row * 8u + slot]);
            l = select(bfloat4(float4(as_type<bfloat4>(a)) * score), l, ok);
            h = select(bfloat4(float4(as_type<bfloat4>(b)) * score), h, ok);
            unknown = unknown || w == ushort4(0);
            const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), ok);
            mask |= (bit.x | bit.y | bit.z | bit.w) << (4u * slot);
          }
          lo = bfloat4(float4(lo) + float4(l));
          hi = bfloat4(float4(hi) + float4(h));
        }
        const ushort4 sw = *(const device ushort4*)(shared + row * 2048u + col);
        const bool4 sok = plain4(sw);
        ushort4 sa, sb;
        ends4(sw, sa, sb);
        sa = select(sa, sw, sok);
        sb = select(sb, sw, sok);
        unknown = unknown || sw == ushort4(0);
        // The shared term is rounded before the last sum: a statement of its own, or the two would be fused.
        const bfloat4 lw = bfloat4(scale) * as_type<bfloat4>(sa), hw = bfloat4(scale) * as_type<bfloat4>(sb);
        lo = lo + lw;
        hi = hi + hw;
        \(decision)
        const uint4 bits = select(uint4(0u), uint4(1u, 2u, 4u, 8u), differ), sbits = select(bits, uint4(0u), sok);
        uint keep = bits.x | bits.y | bits.z | bits.w;      // outputs to form
        const uint smask = sbits.x | sbits.y | sbits.z | sbits.w;      // of these, the ones with an open shared value
        mask &= keep * 0x11111111u;
        device bfloat* to = y + row * 2048u + col;
        // An output to form is stored below, perhaps by another thread.
        if (keep == 0u) *(device bfloat4*)to = lo;
        else for (uint j = 0; j < 4u; ++j) if ((keep >> j & 1u) == 0u) to[j] = lo[j];

        // Four SIMD groups share the open values of their outputs, each on one at a time.
        threadgroup ushort list[PLACES], slist[SHARED_PLACES];
        threadgroup bfloat got[PLACES], sgot[SHARED_PLACES];
        const uint mine = popcount(mask) | popcount(smask) << 16u, both = simd_sum(mine);
        uint first = 0u;
        if (lane == 0u && both != 0u) first = atomic_fetch_add_explicit(&count, both, memory_order_relaxed);
        first = simd_broadcast_first(first) + simd_prefix_exclusive_sum(mine);
        const uint from = first & 65535u, sfrom = first >> 16u;
        uint at = from;
        for (uint m = mask; m != 0u; m &= m - 1u, ++at) { const uint i = ctz(m); if (at < uint(PLACES)) list[at] = ushort((i >> 2u) << 11u | (col + (i & 3u))); }
        at = sfrom;
        for (uint m = smask; m != 0u; m &= m - 1u, ++at) if (at < uint(SHARED_PLACES)) slist[at] = ushort(col + ctz(m));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sums = atomic_load_explicit(&count, memory_order_relaxed), total = sums & 65535u, stotal = sums >> 16u;
        if (sums == 0u) return;
        if (total <= uint(PLACES) && stotal <= uint(SHARED_PLACES)) {
          _Pragma("clang loop unroll(disable)")
          for (uint k = own; k < total; k += 4u) {
            const uint id = list[k], slot = row * 8u + (id >> 11u);
            const bfloat v = form_routed(xr, w_r, sb_r, float(scores[slot]), slot, ids[slot] * 2048u + (id & 2047u), lane);
            if (lane == 0u) got[k] = v;
          }
          _Pragma("clang loop unroll(disable)")
          for (uint k = own; k < stotal; k += 4u) {
            const bfloat v = form_shared(x, cs, co, row, slist[k], lane);
            if (lane == 0u) sgot[k] = v;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (keep != 0u) {
            bfloat4 mixed = bfloat4(bfloat(0.0f));
            uint at = from, m = mask;
            for (uint slot = 0; slot < 8u; ++slot, m >>= 4u) {
              bfloat4 v = as_type<bfloat4>(in[slot * 512u]);
              for (uint j = 0; j < 4u; ++j) if ((m >> j & 1u) != 0u) v[j] = got[at++];
              mixed = bfloat4(float4(mixed) + float4(v));
            }
            bfloat4 v = as_type<bfloat4>(sw);
            at = sfrom;
            for (uint j = 0; j < 4u; ++j) if ((smask >> j & 1u) != 0u) v[j] = sgot[at++];
            const bfloat4 weighted = bfloat4(scale) * v, sum = mixed + weighted;
            for (uint j = 0; j < 4u; ++j) if ((keep >> j & 1u) != 0u) to[j] = sum[j];
          }
          return;
        }
        // More than the lists hold: every SIMD group forms its own outputs, one after another.
        _Pragma("clang loop unroll(disable)")
        while (true) {
          // The first lane that has one. 32 - lane, which of its four outputs, shared value open, the slots with an open value (eight bits).
          uint key = 0u;
          if (keep != 0u) {
            const uint j = ctz(keep);
            uint open = mask >> j & 0x11111111u;
            open = (open | open >> 3u) & 0x03030303u; open = (open | open >> 6u) & 0x000f000fu; open = (open | open >> 12u) & 0xffu;
            key = (32u - lane) << 11u | j << 9u | (smask >> j & 1u) << 8u | open;
          }
          key = simd_max(key);
          if (key == 0u) break;
          const uint of = 32u - (key >> 11u), o = base + of * 4u + (key >> 9u & 3u);
          if (lane == of) keep &= keep - 1u;
          bfloat mixed = bfloat(0.0f);
          _Pragma("clang loop unroll(disable)")
          for (uint slot = 0; slot < 8u; ++slot) {
            const uint sl = row * 8u + slot;
            bfloat v = yp[sl * 2048u + o];
            if ((key >> slot & 1u) != 0u) v = form_routed(xr, w_r, sb_r, float(scores[sl]), sl, ids[sl] * 2048u + o, lane);
            mixed = bfloat(float(mixed) + float(v));
          }
          bfloat v = shared[row * 2048u + o];
          if ((key & 256u) != 0u) v = form_shared(x, cs, co, row, o, lane);
          const bfloat weighted = scale * v;
          if (lane == 0u) y[row * 2048u + o] = mixed + weighted;
        }
        """
    }
}
