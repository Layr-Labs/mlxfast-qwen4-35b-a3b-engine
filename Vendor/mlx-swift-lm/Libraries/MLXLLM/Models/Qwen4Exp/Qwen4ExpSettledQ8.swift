// Copyright © 2026 Eigen Labs.
//
// The output projections (4096 -> 2048, 8-bit) of the GDN and the attention, the GDN input projection (2048 -> 12352, 8-bit) and the attention
// query (2048 -> 8192, 8-bit) in a wide window on the GPU's matrix units, with the engine's bits.
//
// The matrix units add in another order than the engine, so their FP32 result can differ from the engine's. The product also forms a bound D
// on that difference. An output is settled if v - D and v + D round to the same bf16. The others are formed again in the engine's order: on real
// inputs 7 to 16 % of a GDN output's (median 10 %), 10 to 23 % of an attention output's (median 14 %) and 3 to 4 % of a GDN input's and a query's.
//
// The input is one product and two such passes: q, k, the gates and v first, z after them beside the recurrence, which does not read it.
// At 24 rows it is one launch behind the rows' own: each threadgroup forms its open outputs again itself, while their codes are near.
// The query and its gate are one product and one pass, with the launches for the attention's keys beside the rows and the product.
//
// From `0d35f03a` (akki-rock05): the bound as row factors times column factors on the matrix units, and the argument that a product added in
// any order loses at most one spacing for each value off that grid. From main: z's pass beside the recurrence.
//
// Measured, not proved: that the units round to nearest, which half a spacing a loss needs. `Qwen4ExpAccelQ8.nearest32` measures it at load;
// without it nothing here serves.
//
// A layer's branch goes into `hyper + branch * injection` and nowhere else. Where both ends of an open output's interval give the same
// residual in all four streams, that output is not formed again (`Sink`): 38 to 76 % of the open ones on real inputs, 65 % at the median.
//
// At 24 rows an output is served in the input's one launch, and only so: with every open output formed again it was slower than the present kernel.
//
// `DARKBLOOM_QWEN4_OUT_ABSORB=0` keeps every branch exact, `DARKBLOOM_QWEN4_OUT_ABSORB_24=0` those of 24 rows.
// `DARKBLOOM_QWEN4_SETTLED_GDN_OUT=0` turns the outputs off, `DARKBLOOM_QWEN4_SETTLED_ATTENTION_OUT=0` only the attention's, and
// `DARKBLOOM_QWEN4_SETTLED_GDN_IN=0` the input, `DARKBLOOM_QWEN4_SETTLED_GDN_IN_24=0` only its 24 rows, `DARKBLOOM_QWEN4_SETTLED_QUERY=0`
// the query, `DARKBLOOM_QWEN4_SETTLED_QUERY_24=0` only its 24 rows. Load log: `[qwen4-settled-q8]`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledQ8 {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank
    typealias Beside = Qwen4ExpAccelQ8.Beside

    static let widths = [104, 128]
    /// In one launch: the input, the query, and an output whose residual absorbs most of what is open. Without that the present kernels are
    /// faster for an output: it has twice the columns, few tiles and 10 % open.
    static let small = 24
    private static let smallEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_IN_24")
    /// The query at 24 rows in that one launch too, in the checkpoint's order (from `fe3935ed`, akki-rock05).
    private static let smallQueryEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY_24")
    /// It also serves where the keys run beside the query at 24 rows (from `d7ebf452`, obra). `DARKBLOOM_QWEN4_SETTLED_QUERY_24_BESIDE=0`: not there.
    private static let smallQueryBeside = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY_24_BESIDE")

    /// One projection.
    struct Shape {
        let name: String, k: Int, n: Int
        /// Ends the names of the kernels that read `column`.
        var label = ""
        /// Kinds of factors in the bound: 3, or 4 with |b| and |b + 128 s| apart.
        let sets: Int
        /// Neighbouring groups of 64 columns that share their factors. More make the product shorter and leave more outputs open.
        let join: Int
        /// Tiles of 16 rows a threadgroup of the product, by width: two, or all seven at 104 rows, where that is faster for the input.
        let tiles: [Int: Int]
        /// Metal: the checkpoint's row of output o.
        let column: String
        /// The outputs formed again together, in words of 32, and the rows a threadgroup of that pass takes.
        let passes: [Range<Int>], together: Int
        /// By pass: how many outputs share a list of the open ones (`againListSource`); 0: `againSource`, better with few of them.
        let lists: [Int]
        let enabled: Bool
        /// Not empty: the list's pass fills these arrays, by outputs, instead of one.
        var parts = [(name: String, count: Int)]()

        var groups: Int { k / 64 }  // groups of 64 columns
        /// Factors of a row or an output: `sets` for every `join` groups, a multiple of 16.
        var factors: Int { sets * groups / join }
        /// Codes less 128 in blocks, scales and biases by block, the column factors: 8.9 MiB for the output, 26.4 for the input, 17.5 for the query.
        var tableBytes: Int { n * k + coefficients * 2 + n * factors * 2 }
        /// From `ed008708` (spariev): the lists read scale and bias as one word a group, four groups at a time: a second copy behind the first,
        /// in the checkpoint's order.
        var pairs: Bool { Qwen4ExpSettledQ8.pairs && lists.contains { $0 > 0 } }
        var coefficients: Int { n * groups * (pairs ? 4 : 2) }
    }
    /// From `efd2b9fa` (Meganpark980320): the open values of a tile at 24 rows are cut into four equal runs, output after output, and the first
    /// SIMD group keeps its node in registers. Same values, same order of additions. `DARKBLOOM_QWEN4_SETTLED_EVEN_24=0`: one after the other in turn.
    private static let even = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_EVEN_24")
    /// `DARKBLOOM_QWEN4_SETTLED_PAIRS=0`: the lists read scales and biases from the checkpoint's two arrays, one value at a time.
    private static let pairs = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_PAIRS")
    private static let shared = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LISTS")
    /// From `fe3935ed` (akki-rock05): the SIMD groups of a list take its entries in turn instead of by a shared counter, and fewer outputs share
    /// a list. `DARKBLOOM_QWEN4_SETTLED_LIST_TURNS=0`: the counter.
    private static let turns = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_TURNS")
    /// The bound measures the sum after a group's first step, charges the octet sums and the bias terms only for steps that can round, and, with
    /// SETS 3, weighs |b| against |b + 128 s|. `DARKBLOOM_QWEN4_SETTLED_ROUNDING_STEPS=0`: the bound before. From `8c9c7bba` (iwantaname21): the
    /// measured first step, the strict limit of 2^24 units, and `Qwen4ExpAccelQ8.nearest32`.
    static let steps = "\n#define STEPS \(Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ROUNDING_STEPS") ? 1 : 0)\n"
    /// The input's z pass takes a list of its open outputs too, as long as the first pass's. `DARKBLOOM_QWEN4_SETTLED_Z_LIST=0`:
    /// `againSource` for it.
    private static let zList = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_Z_LIST")
    /// The input's z as a product of its own. Only z's pass reads it, so it runs beside the first pass, whose outputs the convolution and the
    /// recurrence wait for, and no longer in front of it. `DARKBLOOM_QWEN4_SETTLED_Z_PRODUCT=0`: one product; `2`: z's product goes first;
    /// `3`: it runs beside the recurrence instead, and z's pass behind the two.
    private static let zProduct = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_Z_PRODUCT"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "1"
    /// From `d7ebf452` (obra): other groups of tiles for the product, rows x columns of 16x32 tiles, one SIMD group each. They race at load against
    /// a shape's own `tiles`. `DARKBLOOM_QWEN4_SETTLED_EXTRA_TILES=0`: no.
    private static let extraTiles: [(rows: Int, side: Int)] = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_EXTRA_TILES") ? [(4, 1), (2, 2), (8, 1), (4, 2), (7, 1)] : []
    /// From `15b2940f` (akki-rock05): the product keeps finished nodes in registers instead of threadgroup memory. Races on the tiles that won
    /// (there: the outputs at 104 rows, the query at 128). `DARKBLOOM_QWEN4_SETTLED_REGISTERS=0`: no.
    /// From `133958f7` (akki-rock05): one SIMD group makes a list from the words of open bits while all copy the row, or, for the outputs at 104 rows,
    /// each SIMD group reads all the words. With the turns only. `DARKBLOOM_QWEN4_SETTLED_LIST_SCAN=0`: the groups count, then fill.
    private static let scan = turns && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_SCAN")
    /// Also from `15b2940f` and `133958f7`: the registers with the tiles they were made for, one of the outputs at 104 rows and four of the query at
    /// 128, against what won before. `DARKBLOOM_QWEN4_SETTLED_REGISTER_TILES=0`: no.
    private static let registerTiles = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_REGISTER_TILES")
    private static let registers = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_REGISTERS")
    /// Lists of 1024 for the input's first pass and the query, 2 to 3 % of whose outputs are open: a turn of 16 is fuller and the row is copied
    /// less often. `DARKBLOOM_QWEN4_SETTLED_LONG_LISTS=0`: 512 and 256.
    private static let longLists = scan && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LONG_LISTS")
    static let output = Shape(
        name: "out", k: 4096, n: 2048, sets: 3, join: 2, tiles: [104: 2, 128: 2], column: "(o)", passes: [0 ..< 64], together: 8,
        lists: [shared ? (turns ? 256 : 512) : 0], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_OUT"))
    /// `DARKBLOOM_QWEN4_SETTLED_QSA_OUT=0` leaves the attention output to the present kernel, as the older name does.
    private static let attention =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QSA_OUT") && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ATTENTION_OUT")
    /// Outputs in the order q and k (4096), gates (64), v (4096), z (4096); the checkpoint has the gates last.
    static let input = Shape(
        name: "GDN in", k: 2048, n: 12_352, label: "_in", sets: 4, join: 4, tiles: [104: 7, 128: 2], column: "((o) < 4096u ? (o) : ((o) < 4160u ? (o) + 8192u : (o) - 64u))",
        passes: [0 ..< 258, 258 ..< 386], together: 1, lists: [shared ? (turns && !longLists ? 512 : 1024) : 0, shared && zList ? (turns ? 512 : 1024) : 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_IN"))
    /// Outputs in the order query (4096), gate (4096); in the checkpoint each head's 512 are 256 of the one, then 256 of the other.
    static let query = Shape(
        name: "query", k: 2048, n: 8192, label: "_query", sets: 4, join: 4, tiles: [104: 7, 128: 2],
        column: "(((o) & 4095u) * 2u - ((o) & 255u) + ((o) >> 12u) * 256u)", passes: [0 ..< 256], together: 1, lists: [shared ? (turns && !longLists ? 256 : 1024) : 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY"))

    /// From `3519697f` (joshuaswarren): the attention's keys, values and index keys as a settled product on the query's rows, in place of the
    /// launches beside the query. Here the two products run side by side, then the two passes behind them: one after the other took 26 to 29 us
    /// more, and the four as one product (`ac1174da`, iwantaname21) 2 us more (recorded inputs). `DARKBLOOM_QWEN4_SETTLED_KVI=0`: no.
    static let keys = Shape(
        name: "keys", k: 2048, n: 1152, label: "_keys", sets: 4, join: 4, tiles: [104: 2, 128: 2], column: "(o)", passes: [0 ..< 36], together: 1,
        lists: [shared ? 1024 : 0], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_KVI"), parts: [("keys", 512), ("values", 512), ("index_keys", 128)])

    /// The two projections of the per-layer embedding, on the same rows and once a round, as one product and one pass: the key's 8192 outputs,
    /// then the value's 2048. `DARKBLOOM_QWEN4_SETTLED_EMBEDDING=0`: each on its present launches.
    static let embedding = Shape(
        name: "embedding", k: 2048, n: 10_240, label: "_embedding", sets: 4, join: 4, tiles: [104: 7, 128: 2], column: "(o)", passes: [0 ..< 320], together: 1,
        lists: [shared ? 1024 : 0], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_EMBEDDING"), parts: [("raw_keys", 8192), ("raw_values", 2048)])

    // MARK: What the residual absorbs

    private static let absorbEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB")
    /// At 24 rows every open output is formed again: over 24 prompts with a round of 24 and one of 104 rows that takes 0.38 ms less a prompt.
    /// `DARKBLOOM_QWEN4_OUT_ABSORB_24=1`: what the residual absorbs is left out there too.
    private static let smallAbsorbEnabled = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_OUT_ABSORB_24"] == "1"
    /// How many outputs share a list when most of the open ones are absorbed. They race.
    private static let absorbSpans = [512, 256]

    /// From `305d5c6b` (dadon): an open output of the attention's gate is not formed again where both ends of its interval have the same sigmoid,
    /// which is all that is read of it. `DARKBLOOM_QWEN4_QUERY_GATE_ABSORB=0`: every gate exact; `DARKBLOOM_QWEN4_QUERY_GATE_ABSORB_24=0`: at 24 rows.
    private static let gateAbsorbEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_QUERY_GATE_ABSORB")
    /// How many outputs of the query share a list then: with fewer open ones it is longer. They race.
    private static let gateSpans = [512, 1024]
    private static let smallGateAbsorbEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_QUERY_GATE_ABSORB_24")

    /// The bits of the sigmoid by the bits of its bf16 argument. nil: it falls somewhere, or MLX's and the paged attention's
    /// (`PagedDirectSigmoid`) differ for a finite value.
    private static func risingSigmoid() throws -> MLXArray? {
        let every = MLXArray(Array(UInt16(0) ... UInt16.max)).view(dtype: .bfloat16)
        let paged = MLXFast.metalKernel(
            name: "qwen4_settled_paged_sigmoid", inputNames: ["x"], outputNames: ["y"],
            source: "const uint i = thread_position_in_grid.x; SettledSigmoid f; y[i] = f(x[i]);",
            header: """
                using namespace metal;
                struct SettledSigmoid {
                  template <typename U>
                  U operator()(U x) thread {
                    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                    return (x < 0) ? y : 1 - y;
                  }
                };

                """, ensureRowContiguous: true
        ).prepare(template: [], grid: (65_536, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[65_536]], outputDTypes: [.bfloat16])([every])
        guard paged.count == 1 else { return nil }
        let both = [contiguous(sigmoid(every).view(dtype: .uint16)), paged[0].view(dtype: .uint16)]
        try checkedEval(both)
        let (a, b) = (both[0].asArray(UInt16.self), both[1].asArray(UInt16.self))
        var last: UInt16 = 0
        for i in Array(stride(from: 0xFF7F, through: 0x8000, by: -1)) + Array(0 ... 0x7F7F) {
            guard a[i] == b[i], a[i] >= last, a[i] <= 0x3F80 else { return nil }
            last = a[i]
        }
        return both[0]
    }

    /// Where a branch goes next, and nowhere else: `hyper + branch * injection`, a residual of four streams.
    struct Sink: @unchecked Sendable {
        let hyper: MLXArray, injection: MLXArray
        func fits(_ w: Int) -> Bool {
            hyper.shape == [1, w, 4 * output.n] && injection.shape == [1, w, 4] && hyper.dtype == .bfloat16 && injection.dtype == .bfloat16
        }
    }
    /// Set by a decoder layer while it builds the branch that goes there.
    @TaskLocal static var sink: Sink?

    /// Whether a branch of `w` rows is served with the sink its layer sets.
    static func absorbs(_ w: Int) -> Bool { lock.withLock { states[output.name]?.absorbing[w] != nil } }

    // MARK: Launches of one width

    /// Rows, product with its bound, open outputs again. `again` empty: the product's launch does that too.
    struct Plan {
        let shape: Shape, w: Int
        let tiles: String
        /// For a `Sink` alone: the residual is exact, the branch is not.
        let absorbing: Bool
        /// `risingSigmoid`, for a query whose gate is exact only behind the sigmoid.
        fileprivate let gates: MLXArray?
        fileprivate let rows: Launch, product: Launch, again: [Launch]
        /// The outputs of the second pass, where `product` leaves them out.
        fileprivate var later: Launch? = nil
        /// For a query: the plan for `keys` beside it, instead of the launches beside its product.
        fileprivate var keys: [Plan] = []
        var inParts: Bool { again.count == 2 }

        /// What the passes read: v and the open outputs, rows out of range, octet sums. `beside`: as in `Qwen4ExpAccelQ8.Plan.together`.
        /// `made`: what `rows` makes of `x`, from the launch that made `x`.
        private func start(
            _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside? = nil, sink: Sink? = nil, made: [MLXArray] = []
        ) -> (read: [MLXArray], beside: [MLXArray])? {
            guard absorbing == (sink != nil), sink?.fits(w) ?? true, x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3 else { return nil }
            var r = made.isEmpty ? rows([x]) : made  // blocks, group sums, row factors, octet sums, rows out of range
            guard r.count == 5 else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            var p = product([r[0], r[1], r[2]] + tables + (sink.map { [$0.hyper, $0.injection] } ?? gates.map { [$0] } ?? [])), second = [MLXArray]()
            guard p.count == 2 else { return nil }
            if let beside {
                second = first.isEmpty ? [] : beside.second(depends(inputs: first, dependencies: p))
                guard !second.isEmpty else { return nil }
                p = depends(inputs: p, dependencies: second)
            }
            return ([p[0], p[1], r[4], r[3]], second)
        }
        private func pass(_ i: Int, _ p: [MLXArray], _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]) -> MLXArray? {
            let y = passes(i, p, x, bank, tables)
            return y.count == 1 ? y[0] : nil
        }
        private func passes(_ i: Int, _ p: [MLXArray], _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]) -> [MLXArray] {
            let paired = shape.pairs && shape.lists[i] > 0
            let read: [MLXArray] = paired ? [x, tables[1], bank[0]] : [x, bank[1], bank[2], bank[0]]
            return again[i](p + read)
        }

        /// The whole projection in one array. `bank`: weight, scales, biases. `tables`: as `makeTables` returns them.
        func callAsFunction(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ sink: Sink? = nil, made: [MLXArray] = []) -> MLXArray? {
            if again.isEmpty { return whole(x, tables, sink: sink)?.y }
            guard again.count == 1, let p = start(x, bank, tables, sink: sink, made: made)?.read else { return nil }
            return pass(0, p, x, bank, tables)
        }

        /// A bank of several projections in its `parts`, or empty.
        func parted(_ x: MLXArray, _ own: Keys) -> [MLXArray] {
            guard again.count == 1, let p = start(x, own.bank, own.tables)?.read else { return [] }
            let y = passes(0, p, x, own.bank, own.tables)
            return y.count == shape.parts.count ? y : []
        }

        /// The one launch of 24 rows behind its rows pass, with others beside the two.
        func whole(_ x: MLXArray, _ tables: [MLXArray], _ beside: Beside? = nil, sink: Sink? = nil) -> (y: MLXArray, beside: [MLXArray])? {
            guard absorbing == (sink != nil), sink?.fits(w) ?? true, again.isEmpty, x.dtype == .bfloat16, x.shape == [1, w, shape.k], tables.count == 3 else { return nil }
            var r = rows([x])
            guard r.count == 5 else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            guard let y = product([r[0], r[1], r[2]] + tables + [r[3], r[4]] + (sink.map { [$0.hyper, $0.injection] } ?? gates.map { [$0] } ?? [])).first else { return nil }
            guard let beside else { return (y, []) }
            guard !first.isEmpty else { return nil }
            let second = beside.second(depends(inputs: first, dependencies: [y]))
            return second.isEmpty ? nil : (y, second)
        }

        /// The attention query, its gate, then what `beside` makes.
        func query(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside, keys own: Keys?) -> [MLXArray]? {
            if let next = keys.first {
                guard let own, again.count == 1, x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3 else { return nil }
                let r = rows([x])
                guard r.count == 5 else { return nil }
                let mine = product([r[0], r[1], r[2]] + tables + (gates.map { [$0] } ?? [])), others = next.product([r[0], r[1], r[2]] + own.tables)
                guard mine.count == 2, others.count == 2 else { return nil }
                // Neither pass is encoded before both products are, and nothing that reads one of them before both passes are.
                let p = depends(inputs: mine + others, dependencies: [r[0]])
                let y = passes(0, [p[0], p[1], r[4], r[3]], x, bank, tables), k = next.passes(0, [p[2], p[3], r[4], r[3]], x, own.bank, own.tables)
                guard y.count == 1, k.count == next.shape.parts.count else { return nil }
                let all = depends(inputs: y + k, dependencies: [p[0]])
                return [all[0][0..., 0..., 0 ..< shape.n / 2], all[0][0..., 0..., (shape.n / 2)...]] + all[1...]
            }
            guard again.count == 1, let p = start(x, bank, tables, beside), let y = pass(0, p.read, x, bank, tables) else { return nil }
            return [y[0..., 0..., 0 ..< shape.n / 2], y[0..., 0..., (shape.n / 2)...]] + p.beside
        }

        /// The input projection as [q, k, gates], [v], [z]. `late`: z again, its pass right behind the launches that made the given arrays.
        func apart(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late)? {
            guard again.count == 2 else { return nil }
            if let later { return apart(x, bank, tables, later) }
            guard let p = start(x, bank, tables)?.read, let front = pass(0, p, x, bank, tables),
                let z = pass(1, depends(inputs: p, dependencies: [front]), x, bank, tables) else { return nil }
            return (
                [front[0..., 0..., 0 ..< 4160], front[0..., 0..., 4160...], z],
                { launches in
                    // `depends` runs on the stream of its first input's maker, and the product may have been submitted by now.
                    guard !launches.isEmpty else { return nil }
                    return pass(1, Array(depends(inputs: launches + p, dependencies: [front])[launches.count...]), x, bank, tables)
                }
            )
        }

        /// The same with two products. `later` names an output of the first one, so that the barrier in front of both the pass and `later` comes
        /// before either.
        private func apart(
            _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ later: Launch
        ) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late)? {
            guard x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3 else { return nil }
            let r = rows([x])
            guard r.count == 5, case let p = product([r[0], r[1], r[2]] + tables), p.count == 2 else { return nil }
            let read = [r[4], r[3]], leads = Qwen4ExpSettledQ8.zProduct == "2"
            let first: MLXArray, front: MLXArray, q: [MLXArray]
            if leads {
                q = later([r[0], r[1], r[2]] + tables + [p[1]])
                guard q.count == 2, let y = pass(0, depends(inputs: p, dependencies: q) + read, x, bank, tables) else { return nil }
                (first, front) = (y, y)
            } else {
                guard let y = pass(0, p + read, x, bank, tables) else { return nil }
                q = later(depends(inputs: [r[0], r[1], r[2]], dependencies: [y]) + tables + [p[1]])
                guard q.count == 2 else { return nil }
                (first, front) = (y, Qwen4ExpSettledQ8.zProduct == "3" ? y : depends(input: y, dependencies: q))
            }
            guard let z = pass(1, depends(inputs: q, dependencies: [front]) + read, x, bank, tables) else { return nil }
            return (
                [front[0..., 0..., 0 ..< 4160], front[0..., 0..., 4160...], z],
                { launches in
                    guard !launches.isEmpty else { return nil }
                    guard Qwen4ExpSettledQ8.zProduct == "3" else {
                        return pass(1, Array(depends(inputs: launches + q + read, dependencies: [front])[launches.count...]), x, bank, tables)
                    }
                    let given = Array(depends(inputs: launches + [r[0], r[1], r[2]], dependencies: [first])[launches.count...])
                    let beside = later(given + tables + [p[1]])
                    return beside.count == 2 ? pass(1, beside + read, x, bank, tables) : nil
                }
            )
        }
    }

    /// `absorb`: the outputs that share a list, for a plan that serves a `Sink`. At 24 rows there are no lists. `gates`: as in `Plan`, with lists of
    /// `span` outputs.
    static func makePlan(
        _ shape: Shape, w: Int, zApart: Bool = zProduct != "0", group: (rows: Int, side: Int)? = nil, registers: Bool = false, absorb: Int? = nil,
        gates: MLXArray? = nil, span: Int? = nil
    ) -> Plan {
        let (k, n, groups) = (shape.k, shape.n, shape.groups), bound = [("SETS", shape.sets), ("JOIN", shape.join)], tiles = group?.rows ?? shape.tiles[w] ?? 2, side = group?.side ?? 1
        let one = w == small, block = one ? w : 16, blocks = (w + block - 1) / block, rows = blocks * block
        let plain = "using namespace metal;\n", columns = "#define COLUMN(o) \(shape.column)\n"
        let template = [("K", k), ("N", n), ("W", w)]
        // The words of 32 outputs of the first product, and of the second one where there are two.
        let split = zApart && !one && shape.passes.count == 2, all = 0 ..< n / 32, spans = split ? shape.passes : [all]
        // What the products read besides, for a sink or a gate, and their form.
        let form: String = absorb != nil ? "_absorb" : (gates != nil ? "_gate" : "")
        let reads: [String] = absorb != nil ? ["hyper", "inject"] : (gates != nil ? ["gates"] : [])
        let defines: String = (absorb != nil ? absorbedSource : (gates != nil ? gateSource : "")) + "#define ABSORB \(absorb != nil ? 1 : 0)\n#define GATE \(form == "_gate" ? 1 : 0)\n"
        func product(_ words: Range<Int>, after: Bool) -> Launch {
            MLXFast.metalKernel(
                name: "qwen4_settled_product" + (registers ? "_registers" : "") + (after ? "_later" : "") + form,
                inputNames: ["xp", "gx", "lim", "cs", "co", "caps"] + (after ? ["after"] : []) + reads,
                outputNames: ["y", "opened"], source: productSource,
                header: matrixHeader + defines + "#define REGISTERS \(registers ? 1 : 0)\n",
                ensureRowContiguous: true
            ).prepare(
                template: template + bound + [
                    ("TILES", tiles), ("SIDE", side), ("BLOCKS", blocks), ("NT0", words.lowerBound), ("NY", 32 * words.count)],
                grid: (side == 1 ? 32 * blocks : 32 * tiles * side * ((blocks + tiles - 1) / tiles), words.count / side, 1), threadGroup: (32 * tiles * side, 1, 1),
                outputShapes: [[1, w, 32 * words.count], [w, words.count]], outputDTypes: [.bfloat16, .uint32])
        }
        return Plan(
            shape: shape, w: w, tiles: "\(16 * tiles)x\(32 * side)" + (registers ? " in registers" : ""), absorbing: absorb != nil, gates: absorb == nil ? gates : nil,
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: rowsSource,
                header: plain, ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", block)] + bound, grid: (k / 8, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows * k], [rows * groups], [rows * shape.factors], [w, k / 8], [rows, k / 256]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: one ? MLXFast.metalKernel(
                name: "qwen4_settled_whole" + form,
                inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "sp", "wild"] + reads, outputNames: ["y"],
                source: wholeSource, header: matrixHeader + defines + columns + "#define EVEN \(even ? 1 : 0)\n", ensureRowContiguous: true
            ).prepare(
                template: template + bound, grid: (128, n / 16, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16]) : product(spans[0], after: false),
            again: (one ? [] : Array(zip(shape.passes, (absorb ?? span).map { [$0] } ?? shape.lists))).map { words, span in
                let made = split ? words : all, listed = span > 0      // the words its product made
                let part = template + [("FIRST", words.lowerBound), ("WORDS", words.count), ("NT0", made.lowerBound), ("NY", 32 * made.count)]
                let paired: Bool = listed && shape.pairs
                let coefficients: [String] = paired ? ["co"] : ["sc", "bi"]
                // Where an output of the pass goes.
                var put: String = "", from = 0
                for part in shape.parts {
                    put += (from == 0 ? "" : "else ") + "if ((o) < \(from + part.count)u) \(part.name)[m * \(part.count)u + (o) - \(from)u] = (v); "
                    from += part.count
                }
                if shape.parts.isEmpty { put = "y[m * Wide + (o)] = (v);" }
                let lines: String = "#define PUT(o, v) { \(put) }\n#define TURNS \(turns ? 1 : 0)\n#define SCAN \(scan ? 1 : 0)\n#define LOCAL_LIST \(k == 4096 && w == 104 ? 1 : 0)\n#define PAIRS \(paired ? 1 : 0)\n"
                return MLXFast.metalKernel(
                    name: "qwen4_settled_again" + (listed ? (scan ? "_scan" : "_list") : "") + (paired ? "_pairs" : "") + shape.label,
                    inputNames: ["y1", "open", "wild", "sp", "x"] + coefficients + ["codes"], outputNames: shape.parts.isEmpty ? ["y"] : shape.parts.map(\.name),
                    source: listed ? againListSource : againSource, header: plain + columns + lines, ensureRowContiguous: true
                ).prepare(
                    template: listed ? part + [("SPAN", span)] : part,
                    grid: listed ? (128 * w * ((words.count * 32 + span - 1) / span), 1, 1) : (16 * words.count, w, 1),
                    threadGroup: listed ? (128, 1, 1) : (32, shape.together, 1),
                    outputShapes: shape.parts.isEmpty ? [[1, w, words.count * 32]] : shape.parts.map { [1, w, $0.count] },
                    outputDTypes: Array(repeating: .bfloat16, count: max(shape.parts.count, 1)))
            }, later: split ? product(spans[1], after: true) : nil)
    }

    /// A layer's bank and tables for `keys`.
    struct Keys: @unchecked Sendable {
        let bank: [MLXArray], tables: [MLXArray]
    }

    // MARK: Tables, once a layer

    static func makeTables(_ shape: Shape) -> Launch {
        let (k, n, groups) = (shape.k, shape.n, shape.groups)
        let header: String = "using namespace metal;\n#define COLUMN(o) \(shape.column)\n" + "#define PAIRS \(shape.pairs ? 1 : 0)\n"
        return MLXFast.metalKernel(
            name: "qwen4_settled_tables" + shape.label + (shape.pairs ? "_pairs" : ""), inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"],
            source: tableSource, header: header, ensureRowContiguous: true
        ).prepare(
            template: [("K", k), ("N", n), ("SETS", shape.sets), ("JOIN", shape.join)], grid: (groups, n, 1), threadGroup: (groups, 4, 1),
            outputShapes: [[n * k], [shape.coefficients], [n * shape.factors]], outputDTypes: [.int8, .bfloat16, .bfloat16])
    }

    // MARK: Serving

    private struct Layer {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let key: Bank.Key
        let bank: [MLXArray], tables: [MLXArray]
        let summed: Bool  // its caller has the octet sums and hands them to the present kernel: only the recurrence does
        /// By width, for a query: the launches beside it.
        let beside: [Int: Beside]
        var keys: Keys? = nil
    }
    private struct State {
        var layers = [ObjectIdentifier: Layer]()
        var plans = [Int: Plan]()  // by width; absent: the present kernel serves
        var absorbing = [Int: Plan]()  // by width, for a branch with a sink; absent: every branch exact
        var stream: StreamOrDevice?
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var states = [String: State]()  // by shape

    /// The projections of one per-layer embedding, their bank and what serves by width.
    private struct Embedding {
        let key: QuantizedLinear, value: QuantizedLinear  // held, so that their identities stay their own
        let ids: [Bank.Key]
        let own: Keys, plans: [Int: Plan]
        let stream: StreamOrDevice
    }
    nonisolated(unsafe) private static var embeddings = [Embedding]()

    static func reset() { lock.withLock { states.removeAll(); embeddings.removeAll() } }

    private static func find(_ shape: Shape, _ q: QuantizedLinear, _ biases: MLXArray, _ w: Int, absorbing: Bool = false) -> (Layer, Plan)? {
        guard let (layer, plan) = lock.withLock({ () -> (Layer, Plan)? in
            guard let state = states[shape.name], let plan = (absorbing ? state.absorbing : state.plans)[w], let layer = state.layers[ObjectIdentifier(q)],
                state.stream == .default else { return nil }
            return (layer, plan)
        }) else { return nil }
        // As in `Qwen4ExpAccelQ8.find`: inside a compiled trace the parameters have no identity and the layer alone is trusted.
        if let id = Bank.key(q.weight, q.scales, biases), id != layer.key { return nil }
        return (layer, plan)
    }

    /// An output projection, or the input or the query at 24 rows. nil: the caller's present kernel serves. `made`: as in `Plan.start`, for an
    /// output projection.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int, made: [MLXArray] = []) -> MLXArray? {
        guard let shape = [output, input, query].first(where: { $0.k == k && $0.n == n }),
            shape.name != query.name || x.dim(1) == small else { return nil }
        if shape.name == output.name, let sink, let (layer, plan) = find(shape, q, biases, x.dim(1), absorbing: true),
            let y = plan(x, [q.weight, q.scales, biases], layer.tables, sink, made: made)
        {
            Qwen4ExpServedLog.note(.q8, "settled, absorbed", (k, n, x.dim(1)))
            return y
        }
        guard let (layer, plan) = find(shape, q, biases, x.dim(1)), !plan.inParts,
            let y = plan(x, [q.weight, q.scales, biases], layer.tables, made: shape.name == output.name ? made : []) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled", (k, n, x.dim(1)))
        return y
    }

    /// Both projections of a per-layer embedding, or nil: each on its own.
    static func embedded(_ key: Linear, _ value: Linear, _ x: MLXArray) -> (MLXArray, MLXArray)? {
        guard x.ndim == 3, let site = lock.withLock({ embeddings.first { $0.key === key && $0.value === value } }), site.stream == .default,
            let plan = site.plans[x.dim(1)] else { return nil }
        for (q, id) in zip([site.key, site.value], site.ids) {
            guard let b = q.biases else { return nil }
            if let now = Bank.key(q.weight, q.scales, b), now != id { return nil }
        }
        let y = plan.parted(x, site.own)
        guard y.count == 2 else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, both of the embedding", (embedding.k, embedding.n, x.dim(1)))
        return (y[0], y[1])
    }

    /// The query at 24 rows with the launches for the keys beside it, or nil: `Qwen4ExpAccelQ8.serve` goes on.
    static func smallQuery(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, beside: Beside) -> (MLXArray, [MLXArray])? {
        guard smallQueryBeside, x.dim(1) == small, let (layer, plan) = find(query, q, biases, small, absorbing: true) ?? find(query, q, biases, small),
            let y = plan.whole(x, layer.tables, beside) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, keys beside" + (plan.gates == nil ? "" : ", gate absorbed"), (query.k, query.n, small))
        return y
    }

    /// The GDN input projection in the parts of `Qwen4ExpAccelQ8.apart`, or nil: that one serves.
    static func apart(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int
    ) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late)? {
        guard k == input.k, n == input.n, let (layer, plan) = find(input, q, biases, x.dim(1)),
            let y = plan.apart(x, [q.weight, q.scales, biases], layer.tables) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, z apart", (k, n, x.dim(1)))
        return y
    }

    /// The attention query and its gate, with the launches beside them, or nil: `Qwen4ExpAccelQ8.queryApart` serves its own.
    static func queryApart(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, beside: Beside
    ) -> (parts: [MLXArray], beside: [MLXArray])? {
        guard let (layer, plan) = find(query, q, biases, x.dim(1), absorbing: true) ?? find(query, q, biases, x.dim(1)),
            let y = plan.query(x, [q.weight, q.scales, biases], layer.tables, beside, keys: layer.keys) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, query and " + (plan.gates == nil ? "gate" : "absorbed gate") + (plan.keys.isEmpty ? "" : ", with the keys"), (query.k, query.n, x.dim(1)))
        return (Array(y[..<2]), Array(y[2...]))
    }

    /// For `Qwen4ExpFirstUse`: every launch that serves, once on every layer, so that a request is not the first to read a layer's tables
    /// since the load checks. One layer at a time, so that the next one takes its buffers. Returns the last layer's results.
    static func firstUse() -> [MLXArray] {
        lock.withLock { embeddings }.flatMap { site in
            site.plans.values.flatMap { plan in
                plan.parted(MLXRandom.normal([1, plan.w, plan.shape.k], key: MLXRandom.key(UInt64(0x5351_4800 + plan.w))).asType(.bfloat16), site.own)
            }
        } + lock.withLock { states }.values.flatMap { now in
            (Array(now.plans.values) + Array(now.absorbing.values)).flatMap { plan -> [MLXArray] in
                let x = MLXRandom.normal([1, plan.w, plan.shape.k], key: MLXRandom.key(UInt64(0x5351_4000 + plan.w))).asType(.bfloat16)
                var last = [MLXArray]()
                for layer in now.layers.values {
                    last = outputs(plan, x, layer)
                    eval(last)
                }
                return last
            }
        }
    }

    /// What an output projection of `w` rows reads of its input, where it serves in a product and a pass: the launch, and the parts of a launch
    /// that also makes that input. `load`: the line of `rowsSource` that reads it.
    static func outputRows(_ w: Int) -> (launch: Launch, template: [(String, any KernelTemplateArg)], grid: (Int, Int, Int), shapes: [[Int]], types: [DType])? {
        guard w != small, let plan = lock.withLock({ states[output.name]?.plans[w] }), !plan.again.isEmpty else { return nil }
        let k = output.k, rows = (w + 15) / 16 * 16
        return (
            plan.rows, [("K", k), ("W", w), ("R", 16), ("SETS", output.sets), ("JOIN", output.join)], (k / 8, rows, 1),
            [[rows * k], [rows * output.groups], [rows * output.factors], [w, k / 8], [rows, k / 256]], [.bfloat16, .float32, .bfloat16, .float32, .uint8])
    }
    static let load = "const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u);"

    /// The projection as it serves, in one array or in its parts, and what runs beside it; empty: a launch failed.
    private static func outputs(_ plan: Plan, _ x: MLXArray, _ layer: Layer) -> [MLXArray] {
        if plan.absorbing {
            func zeros(_ size: Int) -> MLXArray { MLXArray.zeros([1, plan.w, size], dtype: .bfloat16) }
            return plan(x, layer.bank, layer.tables, Sink(hyper: zeros(4 * output.n), injection: zeros(4))).map { [$0] } ?? []
        }
        if let beside = layer.beside[plan.w] { return plan.query(x, layer.bank, layer.tables, beside, keys: layer.keys) ?? [] }
        return plan.inParts ? plan.apart(x, layer.bank, layer.tables)?.parts ?? [] : plan(x, layer.bank, layer.tables).map { [$0] } ?? []
    }

    // MARK: Checks and choice, at load

    /// The output projections, after `prepareWideQ8` and `prepareParts`, which chooses between the other output kernels: every layer
    /// against what `applyWideQ8` serves now, then the time, with the passes behind the product. All layers or none.
    static func prepare(_ all: [Qwen4ExpDecoderLayer]) {
        let linears = all.compactMap { layer -> (Linear, summed: Bool)? in
            if let recurrence = layer.linearAttn { return (recurrence.outProj, true) }
            return attention ? layer.selfAttn.map { ($0.oProj, false) } : nil
        }
        prepare(output, linears.map(\.0), summed: linears.map(\.summed))
        if smallQueryEnabled { prepare(query, all.compactMap { $0.selfAttn?.qProj }, only: small) }
        for ple in all.compactMap(\.ple) { prepareEmbedding(ple.keyProj, ple.valueProj) }
    }

    /// The projections of one per-layer embedding together, against what serves each: the bits on every kind of `probes`, then the time.
    private static func prepareEmbedding(_ key: Linear, _ value: Linear) {
        let shape = embedding, widths = widths.filter { CBv2CopiedWide.widths.contains($0) }
        guard shape.enabled, shared, !widths.isEmpty, Device.defaultDevice().deviceType == .gpu, Qwen4ExpAccelQ8.nearest32,
            let key = key as? QuantizedLinear, let value = value as? QuantizedLinear else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-settled-q8] \(shape.k)x\(shape.n) \(text)\n".utf8))
        }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard let own = prepareBanks(shape, [[key, value]], cap)?.first else { return say("no tables for the embedding") }
        let ids = [key, value].compactMap { q in q.biases.flatMap { Bank.key(q.weight, q.scales, $0) } }
        guard ids.count == 2 else { return say("no tables for the embedding") }
        func present(_ x: MLXArray) -> [MLXArray] { [key, value].compactMap { Qwen4ExpWideWindow.applyWideQ8($0, x, plain: true) } }
        var plans = [Int: Plan]()
        for w in widths {
            let plan = makePlan(shape, w: w)
            let result = try? withError { fault -> (same: Bool, faster: Bool) in
                let kinds = probes(w: w, shape).map(\.x)
                try checkedEval(kinds)
                var equal = [MLXArray]()
                for x in kinds {
                    let now = present(x), next = plan.parted(x, own)
                    guard now.count == 2, next.count == 2 else { return (false, false) }
                    equal += zip(now, next).map(alike)
                }
                try checkedEval(equal)
                try fault.check()
                guard equal.allSatisfy({ $0.item(Bool.self) }) else { return (false, false) }
                let zero = MLXArray(Float(0)).asType(.bfloat16), xs = Array(kinds.prefix(1))
                let faster = try Qwen4ExpKernelChoice.preferAlternative("settled \(shape.name) \(w)", outputs: 8, trials: 12, cutoff: 0.97) { settled, _ in
                    var out = [MLXArray]()
                    for _ in 0 ..< 4 {
                        let x: MLXArray = out.last.map { xs[0] + $0[0, 0, 0] * zero } ?? xs[0]
                        let y = settled ? plan.parted(x, own) : present(x)
                        guard y.count == 2 else { return [] }
                        out += [y[0], depends(input: y[1], dependencies: [y[0]])]
                    }
                    return out
                }
                try fault.check()
                return (true, faster)
            }
            if result?.faster == true {
                var best = plan
                if registerTiles, w == 104 || w == 128 {
                    for cand in (w == 128 ? [(4, 1), (8, 1)] : [(4, 1), (7, 1)]) {
                        let next = makePlan(shape, w: w, group: cand, registers: true)
                        let wins = (try? withError { fault -> Bool in
                            let kinds = probes(w: w, shape).map(\.x)
                            try checkedEval(kinds)
                            var eq = [MLXArray]()
                            for x in kinds {
                                let a = present(x), b = next.parted(x, own)
                                guard a.count == 2, b.count == 2 else { return false }
                                eq += zip(a, b).map(alike)
                            }
                            try checkedEval(eq)
                            try fault.check()
                            guard eq.allSatisfy({ $0.item(Bool.self) }) else { return false }
                            let zero = MLXArray(Float(0)).asType(.bfloat16), x0 = kinds[0]
                            let faster = try Qwen4ExpKernelChoice.preferAlternative("settled embedding \(w) reg\(cand.0)x\(cand.1)", outputs: 8, trials: 12, cutoff: 0.985) { alt, _ in
                                var out = [MLXArray]()
                                let use = alt ? next : best
                                for _ in 0 ..< 4 {
                                    let x: MLXArray = out.last.map { x0 + $0[0, 0, 0] * zero } ?? x0
                                    let y = use.parted(x, own)
                                    guard y.count == 2 else { return [] }
                                    out += [y[0], depends(input: y[1], dependencies: [y[0]])]
                                }
                                return out
                            }
                            try fault.check()
                            return faster
                        }) ?? false
                        if wins { best = next }
                    }
                }
                plans[w] = best
            }
            say("W=\(w): " + (result.map { $0.same ? "bit-exact" : "differs" } ?? "a launch failed") + (result?.faster == true ? ", serves in \((plans[w] ?? plan).tiles)" : ", present kernels stay"))
        }
        guard !plans.isEmpty else { return }
        lock.withLock { embeddings.append(Embedding(key: key, value: value, ids: ids, own: own, plans: plans, stream: .default)) }
    }

    /// The same for the fused input projections against the parts of `Qwen4ExpAccelQ8.apart`. `prepareParts` calls it before it compares
    /// the parts that serve through the whole step.
    static func prepareInputs(_ linears: [Linear]) { prepare(input, linears) }

    /// The same for the attention queries, each with the launches beside it by width, against `Qwen4ExpAccelQ8.queryApart`.
    /// `keys`: the projections those launches serve, for `keys`.
    static func prepareQueries(_ all: [(linear: Linear, beside: [Int: Beside], keys: [Linear])]) {
        prepare(query, all.map(\.linear), besides: all.map(\.beside), others: all.map(\.keys))
    }

    /// The input projection at one width back to `Qwen4ExpAccelQ8.apart`. True if that changed anything.
    static func dropInput(_ w: Int) -> Bool {
        lock.withLock {
            guard states[input.name]?.plans.removeValue(forKey: w) != nil else { return false }
            if states[input.name]?.plans.isEmpty == true { states[input.name] = nil }
            return true
        }
    }

    /// `only`: that width beside those that serve already, on their tables where there are any.
    private static func prepare(_ shape: Shape, _ linears: [Linear], summed: [Bool]? = nil, besides: [[Int: Beside]] = [], others: [[Linear]] = [], only: Int? = nil) {
        let before = lock.withLock { () -> State? in
            if only == nil { states[shape.name] = nil }
            return states[shape.name]
        }
        let widths = (only.map { [$0] } ?? (shape.n == input.n && smallEnabled ? [small] : []) + widths).filter { w in
            CBv2CopiedWide.widths.contains(w) && besides.allSatisfy { $0[w] != nil }
        }
        guard shape.enabled, !widths.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-settled-q8] \(shape.k)x\(shape.n) \(text)\n".utf8))
        }
        guard Qwen4ExpAccelQ8.nearest32 else { return say("the matrix units do not round to nearest") }
        let banks = linears.compactMap { linear in (linear as? QuantizedLinear).flatMap { q in checked(shape, q).map { (q, $0) } } }
        guard !banks.isEmpty, banks.count == linears.count else { return say("a layer has another shape or range") }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        let held = before.map { state in banks.compactMap { state.layers[ObjectIdentifier($0.0)] } } ?? []
        guard before == nil || held.count == banks.count else { return say("other layers serve") }
        guard before != nil || Memory.activeMemory + (banks.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return say("no room") }

        let made: [Layer]? = before != nil ? held : (try? withError { fault -> [Layer] in
            let launch = makeTables(shape)
            var layers = [Layer]()
            for (i, (q, bank)) in banks.enumerated() {
                let tables = launch(bank)
                guard tables.count == 3, let key = Bank.key(bank[0], bank[1], bank[2]) else { return [] }
                try checkedEval(tables)
                layers.append(Layer(
                    linear: q, key: key, bank: bank, tables: tables, summed: summed?[i] ?? false, beside: besides.isEmpty ? [:] : besides[i]))
            }
            try fault.check()
            return layers
        })
        guard var layers = made, layers.count == banks.count else { return say("no tables") }
        var keyed = false
        if keys.enabled, shared, others.count == layers.count, let made = prepareBanks(keys, others, cap) {
            for (i, one) in made.enumerated() { layers[i].keys = one }
            keyed = true
        }
        if keys.enabled, !others.isEmpty, !keyed { say("no tables for the keys") }

        var plans = [Int: Plan](), absorbing = [Int: Plan](), gates: MLXArray?
        if shape.name == query.name, only == small ? smallGateAbsorbEnabled && gateAbsorbEnabled : gateAbsorbEnabled {
            gates = try? withError { fault in
                let table = try risingSigmoid()
                try fault.check()
                return table
            }
            if gates == nil { say("the sigmoid falls or differs: every gate exact") }
        }
        for w in widths {
            func attempt<T>(_ body: () throws -> T) -> T? {
                try? withError { fault -> T in
                    let value = try body()
                    try fault.check()
                    return value
                }
            }
            var plan = makePlan(shape, w: w), tiles: (rows: Int, side: Int)?, kept = false      // `kept`: finished nodes in registers
            // What differs, "" if nothing; nil: a launch failed.
            let differs = attempt { try difference(plan, layers) ?? "" }
            // Other groups of tiles: two layers' check, the race, then the check on all of them.
            func serves(_ other: Plan) -> Bool {
                guard attempt({ try difference(other, Array(layers.prefix(2))) ?? "" }) == "", attempt({ try race(other, layers, against: plan) }) == true else { return false }
                let wrong = attempt { try difference(other, layers) ?? "" }
                if wrong == "" { plan = other } else { say("W=\(w), \(other.tiles): " + (wrong ?? "a launch failed")) }
                return wrong == ""
            }
            if differs == "", w != small {
                let blocks = (w + 15) / 16
                for group in extraTiles where group.rows <= blocks && shape.n / 32 % group.side == 0 && (group.rows, group.side) != (shape.tiles[w] ?? 2, 1) {
                    if serves(makePlan(shape, w: w, group: group)) { tiles = group }
                }
                // Then the winner's tiles with the nodes in registers.
                if registers, serves(makePlan(shape, w: w, group: tiles, registers: true)) { kept = true }
                if registerTiles {
                    let regCands: [(Int, Int)] = w == 128 ? [(4, 1), (8, 1), (4, 2)] : (w == 104 ? [(1, 1), (4, 1), (7, 1)] : [])
                    for cand in regCands where shape.n / 32 % cand.1 == 0 {
                        let other = makePlan(shape, w: w, group: cand, registers: true)
                        if other.tiles != plan.tiles, serves(other) { (tiles, kept) = (cand, true) }
                    }
                }
            }
            let faster = differs == "" ? attempt { try race(plan, layers) } : nil
            if faster == true { plans[w] = plan }
            say("W=\(w): " + (differs == "" ? "bit-exact on \(layers.count) layers" : differs ?? "a launch failed")
                + (faster == true ? ", serves" + (w == small ? "" : " in \(plan.tiles)") : ", present kernel stays"))
            if faster == true, let gates {
                // The same product, and less of the gate formed again: two layers' check, the race, then the check on all of them.
                var lists = 0
                for span in w == small ? [0] : gateSpans {
                    let next = makePlan(shape, w: w, group: tiles, registers: kept, gates: gates, span: w == small ? nil : span)
                    var wrong = attempt { try gateDiffers(next, plan, Array(layers.prefix(2))) ?? "" }
                    guard wrong == "" else { say("W=\(w), gate absorbed: " + (wrong ?? "a launch failed")); break }
                    let label = " gate absorbed" + (w == small ? "" : " in \(span)")
                    guard attempt({ try race(next, layers, against: absorbing[w] ?? plan, label: label) }) == true else { continue }
                    wrong = attempt { try gateDiffers(next, plan, layers) ?? "" }
                    if wrong == "" { (absorbing[w], lists) = (next, span) } else { say("W=\(w), gate absorbed: " + (wrong ?? "a launch failed")) }
                }
                say("W=\(w): " + (absorbing[w].map { _ in "sigmoid of the gate bit-exact on \(layers.count) layers, serves" + (lists == 0 ? "" : " in lists of \(lists)") } ?? "every gate exact"))
            }
            if faster == true, keyed {
                // Whichever query serves, with a product for the keys instead of the launches beside it.
                let now = absorbing[w] ?? plan
                var next = now
                next.keys = [makePlan(keys, w: w)]
                func wrong(_ some: [Layer]) -> String? { attempt { try (now.gates == nil ? difference(next, some) : gateDiffers(next, plan, some)) ?? "" } }
                var text = wrong(Array(layers.prefix(2)))
                let wins = text == "" ? attempt { try race(next, layers, against: now, label: " with the keys") } : nil
                if wins == true { text = wrong(layers) }
                if wins == true, text == "" { if now.gates == nil { plans[w] = next } else { absorbing[w] = next } }
                say("W=\(w), a product for the keys: " + (text == "" ? (wins == true ? "bit-exact on \(layers.count) layers, serves" : "bit-exact, the launches beside the query stay") : text ?? "a launch failed"))
            }
            guard faster == true, shape.name == output.name, absorbEnabled, shape.lists[0] > 0 else { continue }
            // The same product, and less of it formed again: two layers' check, the race, then the check on all of them.
            var lists = 0
            for span in absorbSpans {
                let next = makePlan(shape, w: w, group: tiles, registers: kept, absorb: span)
                var wrong = attempt { try residualDiffers(next, plan, Array(layers.prefix(2))) ?? "" }
                guard wrong == "" else { say("W=\(w), absorbing in \(span): " + (wrong ?? "a launch failed")); break }
                guard attempt({ try absorbRace(next, plan, layers, against: absorbing[w]) }) == true else { continue }
                wrong = attempt { try residualDiffers(next, plan, layers) ?? "" }
                if wrong == "" { (absorbing[w], lists) = (next, span) } else { say("W=\(w), absorbing in \(span): " + (wrong ?? "a launch failed")) }
            }
            say("W=\(w): " + (absorbing[w].map { _ in "residuals bit-exact on \(layers.count) layers, serves in lists of \(lists)" } ?? "every branch exact"))
        }
        if shape.name == output.name, absorbEnabled, smallAbsorbEnabled, CBv2CopiedWide.widths.contains(small) {
            // Here the present kernel is the exact one, in the check and in the race.
            let next = makePlan(shape, w: small, absorb: shape.n)
            let chosen = try? withError { fault -> (wrong: String?, faster: Bool) in
                let wrong = try residualDiffers(next, nil, layers)
                try fault.check()
                let faster = try wrong == nil && absorbRace(next, nil, layers, against: nil)
                try fault.check()
                return (wrong, faster)
            }
            if chosen?.faster == true { absorbing[small] = next }
            say("W=\(small): " + (chosen.map { $0.wrong ?? "residuals bit-exact on \(layers.count) layers" } ?? "a launch failed")
                + (chosen?.faster == true ? ", serves" : ", present kernel stays"))
        }
        guard !plans.isEmpty || !absorbing.isEmpty else { return }
        if before != nil {
            lock.withLock {
                for (w, plan) in plans { states[shape.name]?.plans[w] = plan }
                for (w, plan) in absorbing { states[shape.name]?.absorbing[w] = plan }
            }
            return
        }
        lock.withLock {
            states[shape.name] = State(
                layers: Dictionary(uniqueKeysWithValues: layers.map { (ObjectIdentifier($0.linear), $0) }), plans: plans, absorbing: absorbing,
                stream: .default)
        }
        say("tables \((layers.count * shape.tableBytes) >> 20) MiB")
    }

    /// The banks of several projections as one, in the order of `shape.parts`, and their tables, by layer; nil: another shape or range, or no room.
    private static func prepareBanks(_ shape: Shape, _ all: [[Linear]], _ cap: Int) -> [Keys]? {
        guard Memory.activeMemory + 2 * all.count * shape.tableBytes <= cap / 10 * 8 else { return nil }
        let launch = makeTables(shape)
        return try? withError { fault -> [Keys]? in
            var made = [Keys]()
            for linears in all {
                let banks = zip(linears, shape.parts).compactMap { linear, part in (linear as? QuantizedLinear).flatMap { checked(shape, $0, columns: part.count) } }
                guard linears.count == shape.parts.count, banks.count == linears.count else { return nil }
                let bank = (0 ..< 3).map { i in contiguous(concatenated(banks.map { $0[i] }, axis: 0)) }, tables = launch(bank)
                guard tables.count == 3 else { return nil }
                try checkedEval(bank + tables)
                made.append(Keys(bank: bank, tables: tables))
            }
            try fault.check()
            return made
        }
    }

    /// What serves now, in the arrays of `outputs`. `sums`: the octet sums, for the layers whose caller has them.
    private static func present(_ plan: Plan, _ layer: Layer, _ x: MLXArray, _ sums: MLXArray) -> [MLXArray] {
        let shape = plan.shape
        if let beside = layer.beside[plan.w] {
            let y = Qwen4ExpAccelQ8.queryApart(layer.linear, layer.bank[2], x, k: shape.k, n: shape.n, beside: beside)
            return y.map { $0.parts + $0.beside } ?? []
        }
        guard plan.inParts else {
            return Qwen4ExpWideWindow.applyWideQ8(layer.linear, x, plain: true, sums: layer.summed ? sums : nil).map { [$0] } ?? []
        }
        return Qwen4ExpAccelQ8.apart(layer.linear, layer.bank[2], x, k: shape.k, n: shape.n, checking: true)?.parts ?? []
    }

    /// What differs, on every layer and every kind of `probes`; nil: nothing.
    private static func difference(_ plan: Plan, _ layers: [Layer]) throws -> String? {
        let shape = plan.shape, kinds = probes(w: plan.w, shape), sums = kinds.map { octetSums($0.x) }
        try checkedEval(kinds.map(\.x) + sums)
        for (i, layer) in layers.enumerated() {
            var equal = [MLXArray](), names = [String]()
            for (kind, octets) in zip(kinds, sums) {
                let now = present(plan, layer, kind.x, octets), next = outputs(plan, kind.x, layer)
                guard !now.isEmpty, now.count == next.count else { return "no output" }
                equal += zip(now, next).map(alike)
                names += now.map { _ in kind.name }
            }
            try checkedEval(equal)
            if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "projection \(i) differs on \(names[j])" }
        }
        return nil
    }

    /// What differs between a query whose gate is exact only behind the sigmoid and `exact`, with the gate applied as the attention does, on
    /// every layer and every kind of `probes`; nil: nothing. The gates themselves have to differ somewhere, or nothing was tested.
    private static func gateDiffers(_ plan: Plan, _ exact: Plan, _ layers: [Layer]) throws -> String? {
        let kinds = probes(w: plan.w, plan.shape), w = plan.w
        let one = MLXArray.ones([1, w, 16, 256], dtype: .bfloat16)
        try checkedEval(kinds.map(\.x) + [one])
        // [query, gate] in heads of 256, then what ran beside them.
        func parts(_ y: [MLXArray]) -> [MLXArray] {
            guard y.count == 1 else { return y.prefix(2).map { $0.reshaped([1, w, 16, 256]) } + y.dropFirst(2) }
            let heads = y[0].reshaped([1, w, 16, 512])
            return [heads[0..., 0..., 0..., 0 ..< 256], heads[0..., 0..., 0..., 256...]]
        }
        var skipped = false
        for (i, layer) in layers.enumerated() {
            var equal = [MLXArray](), names = [String](), moved = [MLXArray]()
            for kind in kinds {
                let want = parts(outputs(exact, kind.x, layer)), got = parts(outputs(plan, kind.x, layer))
                guard want.count >= 2, want.count == got.count else { return "no output" }
                equal += [alike(want[0], got[0]), alike(Qwen35DecodeFusions.sigmoidGate(one, want[1]), Qwen35DecodeFusions.sigmoidGate(one, got[1]))]
                equal += zip(want, got).dropFirst(2).map { alike($0, $1) }
                names += want.map { _ in kind.name }
                moved.append((want[1].view(dtype: .uint16) .!= got[1].view(dtype: .uint16)).any())
            }
            try checkedEval(equal + moved)
            if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "query \(i) differs on \(names[j])" }
            skipped = skipped || moved.contains { $0.item(Bool.self) }
        }
        return skipped ? nil : "nothing absorbed"
    }

    /// Whether `plan` is faster than what serves now. Each projection reads the output of the one before, as in a
    /// round, where it is alone between barriers. Plain normal values leave 8 % of an output's values open, real inputs somewhat more (above).
    private static func race(_ plan: Plan, _ layers: [Layer], against other: Plan? = nil, label: String? = nil) throws -> Bool {
        let shape = plan.shape, apart = plan.inParts || layers[0].beside[plan.w] != nil
        let xs = (0 ..< 2).map { i -> MLXArray in
            let v: MLXArray = MLXRandom.normal([1, plan.w, shape.k], key: MLXRandom.key(UInt64(0x5351_0000 + plan.w * 4 + i))) * Float(0.25)
            return contiguous(v.asType(.bfloat16))
        }
        let sums = xs.map(octetSums), zero = MLXArray(Float(0)).asType(.bfloat16)
        try checkedEval(xs + sums + [zero])
        return try Qwen4ExpKernelChoice.preferAlternative(
            "settled \(shape.name) \(plan.w)" + (label ?? other.map { " \(plan.tiles) vs \($0.tiles)" } ?? ""), outputs: 5 * (apart ? 2 : 1), trials: 12,
            cutoff: other == nil ? 0.97 : 0.985
        ) { settled, t in
            var out = [MLXArray](), last: MLXArray?
            for j in 0 ..< 5 {
                let layer = layers[(5 * t + j) % layers.count], x = last.map { xs[j % 2] + $0[0, 0, 0] * zero } ?? xs[j % 2]
                let y = settled ? outputs(plan, x, layer) : other.map { outputs($0, x, layer) } ?? present(plan, layer, x, sums[j % 2])
                guard let end = y.last else { return [] }
                last = y.count == 1 ? end : depends(input: end, dependencies: Array(y.dropLast()))
                // [q, k, gates] and v are one array here and two in the present form: one of each part's kind, so that both arms count alike.
                out += y.count == 1 ? [end] : [y[0], last!]
            }
            return out
        }
    }

    /// A residual for `branch`: `size` times as large, row by row. `one`: a single stream of a row takes the branch, as in the model, where
    /// the other three get next to nothing. Else all four do.
    private static func sink(for branch: MLXArray, size: MLXArray, one: Bool, _ seed: Int) -> Sink {
        func normal(_ width: Int, _ i: Int) -> MLXArray {
            MLXRandom.normal([1, branch.dim(1), width], key: MLXRandom.key(UInt64(0x5351_A000 + seed * 2 + i)))
        }
        let finite = which(isFinite(branch), branch, MLXArray(Float(0)).asType(.bfloat16)).asType(.float32)
        let level: MLXArray = minimum(sqrt(finite.square().mean(axis: -1, keepDims: true)), Float(0x1p40)) * size
        let hyper: MLXArray = normal(4 * output.n, 0) * level
        let own = normal(4, 1)
        let gates: MLXArray = one ? which(own .== own.max(axis: -1, keepDims: true), Float(1), Float(0.02)) : sigmoid(own) * Float(2)
        return Sink(hyper: contiguous(hyper.asType(.bfloat16)), injection: contiguous(gates.asType(.bfloat16)))
    }

    /// The branch as `exact` makes it; nil: as the present kernel at the width of `plan` does.
    private static func branch(_ exact: Plan?, _ plan: Plan, _ layer: Layer, _ x: MLXArray, _ sums: MLXArray) -> MLXArray? {
        exact.map { $0(x, layer.bank, layer.tables) } ?? present(plan, layer, x, sums).first
    }

    /// What differs in the residual that the serving injection makes from `plan`'s branch and from `exact`'s, on every layer and every kind
    /// of `probes`; nil: nothing. The branches have to differ somewhere, or nothing was tested.
    private static func residualDiffers(_ plan: Plan, _ exact: Plan?, _ layers: [Layer]) throws -> String? {
        let kinds = probes(w: plan.w, plan.shape), sums = kinds.map { octetSums($0.x) }
        try checkedEval(kinds.map(\.x) + sums)
        var skipped = false
        for (i, layer) in layers.enumerated() {
            var equal = [MLXArray](), moved = [MLXArray]()
            for (j, kind) in kinds.enumerated() {
                guard let y = branch(exact, plan, layer, kind.x, sums[j]) else { return "no output" }
                // From far below the branch to far above it.
                let spread: MLXArray = exp(MLXRandom.normal([1, plan.w, 1], key: MLXRandom.key(UInt64(0x5351_B000 + i * 8 + j))) * Float(2))
                let sink = sink(for: y, size: spread, one: j % 2 == 1, i * 8 + j)
                guard let a = plan(kind.x, layer.bank, layer.tables, sink),
                    let want = Qwen4ExpHCFused.wideInjected(hyper: sink.hyper, branch: y, injection: sink.injection),
                    let got = Qwen4ExpHCFused.wideInjected(hyper: sink.hyper, branch: a, injection: sink.injection) else { return "no residual" }
                equal.append(alike(want, got))
                moved.append((a.view(dtype: .uint16) .!= y.view(dtype: .uint16)).any())
            }
            try checkedEval(equal + moved)
            if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "the residual of projection \(i) differs on \(kinds[j].name)" }
            skipped = skipped || moved.contains { $0.item(Bool.self) }
        }
        return skipped ? nil : "nothing absorbed"
    }

    /// As `race`, for a branch with a sink: against `other`, or `exact` where there is none. 9 % of these outputs are open and 63 % of those
    /// absorbed; 12 % and 61 % on real inputs.
    private static func absorbRace(_ plan: Plan, _ exact: Plan?, _ layers: [Layer], against other: Plan?) throws -> Bool {
        let shape = plan.shape, zero = MLXArray(Float(0)).asType(.bfloat16)
        let xs = (0 ..< 2).map { i -> MLXArray in
            let v: MLXArray = MLXRandom.normal([1, plan.w, shape.k], key: MLXRandom.key(UInt64(0x5351_0000 + plan.w * 4 + i))) * Float(0.25)
            return contiguous(v.asType(.bfloat16))
        }
        let sums = xs.map(octetSums)
        try checkedEval(xs + sums + [zero])
        var sinks = [Sink]()
        for (i, layer) in layers.enumerated() {
            guard let y = branch(exact, plan, layer, xs[i % 2], sums[i % 2]) else { return false }
            sinks.append(sink(for: y, size: MLXArray(Float(1)), one: true, 0x400 + i))
            try checkedEval([sinks[i].hyper, sinks[i].injection])
        }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "settled \(shape.name) \(plan.w) absorbing" + (other == nil ? "" : ", next list"), outputs: 5, trials: 12, cutoff: other == nil ? 0.97 : 0.985
        ) { less, t in
            var out = [MLXArray]()
            for j in 0 ..< 5 {
                let i = (5 * t + j) % layers.count, layer = layers[i], x = out.last.map { xs[i % 2] + $0[0, 0, 0] * zero } ?? xs[i % 2]
                let y = less ? plan(x, layer.bank, layer.tables, sinks[i])
                    : other.map { $0(x, layer.bank, layer.tables, sinks[i]) } ?? branch(exact, plan, layer, x, sums[i % 2])
                guard let y else { return [] }
                out.append(y)
            }
            return out
        }
    }

    /// Weight, scales and biases, if the shape is right and every scale and bias is 0 or in the range the bound was proved for.
    /// `columns`: the outputs of a bank that is only a part of the shape's.
    private static func checked(_ shape: Shape, _ q: QuantizedLinear, columns: Int? = nil) -> [MLXArray]? {
        let n = columns ?? shape.n
        guard ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self), q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
            q.weight.shape == [n, shape.k / 4], q.weight.dtype == .uint32, q.scales.shape == [n, shape.groups], q.scales.dtype == .bfloat16,
            let b = q.biases, b.shape == q.scales.shape, b.dtype == .bfloat16 else { return nil }
        let inside = [q.scales, b].map { v -> MLXArray in
            let size: MLXArray = abs(v.asType(.float32))
            return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
        }
        guard (try? checkedEval(inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
        return [q.weight, q.scales, b]
    }

    /// Equal bits; any NaN equals any other.
    static func alike(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16 else { return MLXArray(false) }
        return ((a.view(dtype: .uint16) .== b.view(dtype: .uint16)) .|| (isNaN(a) .&& isNaN(b))).all()
    }

    /// Sums of eight neighbours [W, K / 8] in the engine's order.
    private static func octetSums(_ x: MLXArray) -> MLXArray {
        let v = x.asType(.float32).reshaped([x.dim(1), x.dim(2) / 8, 8])
        var s: MLXArray = v[0..., 0..., 0]
        for j in 1 ..< 8 { s = s + v[0..., 0..., j] }
        return contiguous(s)
    }

    /// Plain values, sizes spread over 2^24, sums that cancel, zeros of both signs with empty groups, one value for a whole row, and
    /// values from the ends of the range, infinities and NaN in some rows.
    static func probes(w: Int, _ shape: Shape) -> [(name: String, x: MLXArray)] {
        let k = shape.k, groups = shape.groups
        func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5351_8000 + w * 16 + i))) }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5351_C000 + w * 16 + i))) }
        let spread: MLXArray = exp(pick(0, [1, w, k]) * Float(16.6) - Float(11))
        let half: MLXArray = normal(2).reshaped([1, w, k / 2, 2])[0..., 0..., 0..., 0 ..< 1]
        let nudge: MLXArray = which(pick(1, [1, w, k / 2, 1]) .< Float(0.1), Float(-1.0078125), Float(-1))
        let cancel: MLXArray = concatenated([half, half * nudge], axis: 3).reshaped([1, w, k])
        let empty: MLXArray = repeated(which(pick(2, [1, w, groups]) .< Float(0.3), Float(0), Float(1)), count: 64, axis: 2)
        let zeros: MLXArray = which(pick(3, [1, w, k]) .< Float(0.5), Float(0), normal(3)) * empty * which(pick(4, [1, w, k]) .< Float(0.5), Float(-1), Float(1))
        let level: MLXArray = broadcast(normal(5)[0..., 0..., 0 ..< 1], to: [1, w, k])
        // Subnormals, small values, 2^60, a large and the largest value; then infinities and NaN, each in one row of eight.
        var ends = (normal(4) * Float(0.25)).asType(.bfloat16)
        let chosen: MLXArray = pick(6, [1, w, k]) + which(pick(7, [1, w, 1]) .< Float(0.5), Float(1), Float(0))
        for (i, bits) in ([0x0001, 0x0080, 0x8D00, 0x5D80, 0xFB00, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0] as [UInt16]).enumerated() {
            let row: MLXArray = (MLXArray(0 ..< Int32(w)).reshaped([1, w, 1]) % 8) .== Int32(i % 8)
            let here: MLXArray = (chosen .>= Float(i) * Float(1e-3)) .&& (chosen .< Float(i + 1) * Float(1e-3))
            ends = which(i < 5 ? here : here .&& row, MLXArray([bits]).view(dtype: .bfloat16), ends)
        }
        return [
            ("plain values", normal(0) * Float(0.25)), ("spread sizes", normal(1) * spread), ("cancelling sums", cancel), ("zeros", zeros),
            ("level rows", level), ("the ends of the range", ends),
        ].map { ($0.0, contiguous($0.1.asType(.bfloat16))) }
    }

    // MARK: Metal

    // The bound counts every rounding of both orders in units of 2^-24. For a row x and an output with weights w = s c + b it is a sum over
    // the groups g of 64 columns, split by node p = g % 4 of the engine's tree (its lanes 8 p ... 8 p + 7):
    //   |x| |w|                          norms, for the terms of both orders,
    //   |s| (255 octet sums + products)  what the octet sums and the matrix units can lose,
    //   max(|b|, |b + 128 s|) |sum x|    for the bias terms.
    // With SETS 4 the last line is two, |b| and |b + 128 s| apart; with SETS 3 and STEPS it is max(|b| / 8, |b + 128 s|), whose row factor has
    // 8 times what belongs to |b|. JOIN neighbouring groups share their factors. No term is negative, and for
    // two groups
    //   r c + r' c'  <=  sqrt(r r + r' r') sqrt(c c + c' c')      the norms,
    //   r c + r' c'  <=  (r + r') max(c, c')                      the other lines.
    // `lim` holds the row factors, `caps` the column factors, both rounded up after that: K / 64 / JOIN of each kind, one kind after the other,
    // for a row and for an output. The nodes' parts are only ever added, so the kernels take any split of the product of the two. The sizes of
    // the running sums are added there.

    private static let tableSource = steps + """
        const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u;
        constexpr uint G = uint(K / 64), Kind = G / uint(JOIN);
        const uint block = (n >> 5u) * G + g, from = COLUMN(n);
        const device uchar* c = (const device uchar*)w + from * uint(K) + g * 64u;
        const bfloat s16 = sc[from * G + g], b16 = bi[from * G + g];
        const float s = float(s16), b = float(b16);
        float square = 0.0f;
        for (uint i = 0; i < 64u; ++i) {
          cs[block * 2048u + (i >> 5u) * 1024u + j * 32u + (i & 31u)] = char(int(c[i]) - 128);
          const float v = fma(s, float(c[i]), b);
          square = fma(v, v, square);
        }
        co[block * 64u + j] = s16;
        co[block * 64u + 32u + j] = b16;
        #if PAIRS
        // The second copy: scale and bias side by side, outputs in the checkpoint's order. In every 16 groups the four steps and the four
        // groups of a step change places, so that a lane of a list reads its four pairs as one uint4.
        const uint to16 = (uint(N) + from) * G + (g & ~15u) + (g & 3u) * 4u + ((g >> 2u) & 3u);
        ((device bfloat2*)co)[to16] = bfloat2(s16, b16);
        #endif
        // up to the next bf16, after a margin for the FP32 steps above
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
        float scale = fabs(s), plain = fabs(b), shifted = fabs(fma(s, 128.0f, b));
        for (ushort i = 1; i < JOIN; i *= 2) {
          square += simd_shuffle_xor(square, i);
          scale = max(scale, simd_shuffle_xor(scale, i));
          plain = max(plain, simd_shuffle_xor(plain, i));
          shifted = max(shifted, simd_shuffle_xor(shifted, i));
        }
        if (g % uint(JOIN) != 0u) return;
        device bfloat* to = caps + n * uint(SETS) * Kind + g / uint(JOIN);
        to[0] = UP16(sqrt(square));
        to[Kind] = UP16(scale);
        to[2u * Kind] = UP16(SETS == 3 ? max(STEPS ? plain * 0x1p-3f : plain, shifted) : plain);
        if (SETS == 4) to[3u * Kind] = UP16(shifted);
        """

    /// One thread takes eight neighbouring values of x, a SIMD group four groups of 64.
    static let rowsSource = steps + """
        const uint lane = thread_index_in_simdgroup;
        const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u, g = j >> 3u, o = j & 7u;
        constexpr uint G = uint(K / 64), Kind = G / uint(JOIN);
        const uint block = m / uint(R), t = m % uint(R);
        const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u);
        *(device uint4*)(xp + (block * G + g) * uint(64 * R) + (o / 4u) * uint(32 * R) + t * 32u + (o % 4u) * 8u) = raw;
        // the engine's octet sum
        const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
        const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w, s5 = s4 + b.x, s6 = s5 + b.y, s7 = s6 + b.z, s = s7 + b.w;
        if (m < uint(W)) sp[m * uint(K / 8) + j] = s;
        // sizes as bits: x0 x2 x4 x6 | x1 x3 x5 x7
        const uint4 u = raw & 0x7fffu, w = (raw >> 16u) & 0x7fffu;
        const uint4 top = max(u, w), low = min(select(u, uint4(0x7fffu), u == 0u), select(w, uint4(0x7fffu), w == 0u));
        const uint most = max(max(top.x, top.y), max(top.z, top.w)), least = min(min(low.x, low.y), min(low.z, low.w)) >> 7u;
        // exponent of the lowest set bit of each value
        const uint4 cu = select((u >> 7u) + ctz(u | 128u), uint4(200u), u == 0u), cw = select((w >> 7u) + ctz(w | 128u), uint4(200u), w == 0u);
        const bool inside = most == 0u || (most < (187u << 7u) && least > 33u);      // zeros, or all in 2^-93 ... 2^60
        // running sums of the positive and of the negative values, and the lowest set bit so far
        const float4 pa = max(a, 0.0f), na = max(-a, 0.0f), pb = max(b, 0.0f), nb = max(-b, 0.0f);
        const float p2 = pa.x + pa.y, n2 = na.x + na.y, p3 = p2 + pa.z, n3 = n2 + na.z, p4 = p3 + pa.w, n4 = n3 + na.w, p5 = p4 + pb.x, n5 = n4 + nb.x;
        const float p6 = p5 + pb.y, n6 = n5 + nb.y, p7 = p6 + pb.z, n7 = n6 + nb.z, p8 = p7 + pb.w, n8 = n7 + nb.w;
        const uint u2 = min(cu.x, cw.x), u3 = min(u2, cu.y), u4 = min(u3, cw.y), u5 = min(u4, cu.z), u6 = min(u5, cw.z), u7 = min(u6, cu.w), u8 = min(u7, cw.w);
        // A step of the octet sum of x c (pre), or of x alone (walk), rounds only where its columns do not fit 24 bits.
        // 255 * 65793 = 2^24 - 1. A sum of x that reads 2^24 units may be a rounded one, so it counts as not fitting.
        #define UNIT(c) as_type<float>(((c) - 7u) << 23u)
        #define LOSES(side, unit) ((side) > 65793.0f * UNIT(unit) ? (side) : 0.0f)
        // A sum of x that reads 2^24 units may be a rounded one, so it counts as not fitting.
        #define LOSET(side, unit) ((side) >= 16777216.0f * UNIT(unit) ? (side) : 0.0f)
        float pre = LOSES(max(p2, n2), u2) + LOSES(max(p3, n3), u3) + LOSES(max(p4, n4), u4) + LOSES(max(p5, n5), u5)
          + LOSES(max(p6, n6), u6) + LOSES(max(p7, n7), u7) + LOSES(max(p8, n8), u8);
        float walk = LOSET(max(p2, n2), u2) + LOSET(max(p3, n3), u3) + LOSET(max(p4, n4), u4) + LOSET(max(p5, n5), u5)
          + LOSET(max(p6, n6), u6) + LOSET(max(p7, n7), u7) + LOSET(max(p8, n8), u8);
        #define SUM8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
        #if STEPS
        // Or by spacings: a step that rounds at spacing v uses up a value that is no multiple of v and loses v / 2 at most. 2^es: half the largest
        // spacing of sums up to 255 times the side, in units of 2^-24; all smaller ones count once more.
        const uint es = as_type<uint>(max(p8, n8) * (255.0f * (1.0f + 0x1p-10f))) >> 23u;
        const uint4 fu = select(uint4(0u), uint4(1u), cu + 16u < es) + select(uint4(0u), uint4(1u), cu + 17u < es);
        const uint4 fw = select(uint4(0u), uint4(1u), cw + 16u < es) + select(uint4(0u), uint4(1u), cw + 17u < es);
        const uint lost = fu.x + fu.y + fu.z + fu.w + fw.x + fw.y + fw.z + fw.w;
        pre = min(255.0f * pre, lost == 0u ? 0.0f : float(lost) * as_type<float>(es << 23u));
        #endif
        float mass = p8 + n8, along = fabs(s), total = s, square = dot(a, a) + dot(b, b);
        #if STEPS
        // The engine's product of the octet sum and b: exact if the sum has 16 significant bits, for b has 8.
        float times = (as_type<uint>(s) & 255u) == 0u ? 0.0f : along;
        #else
        float times = along;
        #endif
        uint fine = u8;
        // An octet's product is in every lane sum from its step on, but for the first (added to 0), in its own rounding and in two levels
        // of the tree. The levels above are counted in the product.
        // Squares of values below 2^-63 vanish in FP32: eight of them have a norm below sqrt(8) 2^-63, which the 2^-60 is above.
        const float count = float(uint(K / 256) - max(i, 1u)) + 3.0f, one = (inside ? sqrt(square) + 0x1p-60f : INFINITY) * count;
        float ao = one * one;
        // the same sums over the first half of the group, read on lane 0 of 8
        float half_mass = mass, half_square = square, half_sum = s;
        half_mass += simd_shuffle_xor(half_mass, 1);
        half_mass += simd_shuffle_xor(half_mass, 2);
        half_square += simd_shuffle_xor(half_square, 1);
        half_square += simd_shuffle_xor(half_square, 2);
        half_sum += simd_shuffle_xor(half_sum, 1);
        half_sum += simd_shuffle_xor(half_sum, 2);
        SUM8(mass) SUM8(along) SUM8(total) SUM8(square) SUM8(ao) SUM8(pre) SUM8(walk) SUM8(times) LOW8(fine)
        // The matrix units, in any order: a rounding at spacing v uses up a value that is no multiple of v and loses v / 2 at most.
        // 2^eh: half the largest spacing that sums up to 128 half_mass can have, in units of 2^-24; all smaller ones count once more.
        const uint eh = (as_type<uint>(half_mass * (128.0f + 0x1p-3f)) >> 23u);
        const uint4 hu = select(uint4(0u), uint4(1u), cu + 16u < eh) + select(uint4(0u), uint4(1u), cu + 17u < eh);
        const uint4 hw = select(uint4(0u), uint4(1u), cw + 16u < eh) + select(uint4(0u), uint4(1u), cw + 17u < eh);
        const float off = float(hu.x + hu.y + hu.z + hu.w + hw.x + hw.y + hw.z + hw.w);
        float cost = off == 0.0f ? 0.0f : off * as_type<float>(eh << 23u);
        SUM8(cost)
        const bool whole = mass < 16777216.0f * UNIT(fine);
        #if STEPS
        const float bias = 2.0f * fabs(total) + (whole ? 0.0f : 3.0f * along + walk), engine = times + walk;
        float4 r = float4(ao, pre + cost, SETS == 3 ? 8.0f * engine + bias : engine, bias);
        #else
        const float bias = 2.0f * fabs(total) + fabs(half_sum) + 0x1p-18f * half_mass + (whole ? 0.0f : 3.0f * along + walk);
        const float norm = sqrt(ao) + (sqrt(half_square) + 0x1p-60f);
        float4 r = float4(norm * norm, 255.0f * pre + cost, times + walk + (SETS == 3 ? bias : 0.0f), bias);
        #endif
        // the factors of JOIN groups, lane 0 of 8 with the same lane of the next group
        for (ushort i = 8; i < 8 * JOIN; i *= 2) r += simd_shuffle_xor(r, i);
        if (o == 0u) {
          if (m < uint(W) && g % uint(JOIN) == 0u) {
            #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
            device bfloat* to = lim + m * uint(SETS) * Kind + g / uint(JOIN);
            to[0] = UP16(sqrt(r.x));
            to[Kind] = UP16(r.y);
            to[2u * Kind] = UP16(r.z);
            if (SETS == 4) to[3u * Kind] = UP16(r.w);
          }
          gx[(block * G + g) * uint(R) + t] = total;
        }
        const bool odd = simd_any(!inside);
        if (lane == 0u) wild[m * uint(K / 256) + i] = odd ? 1 : 0;
        """

    /// Which of four outputs with the bounds `lo` and `hi` leave the residual alone: both ends give the same bits in all four streams. Every step
    /// of the injection is monotone, so the exact value gives those bits too. `h`, `g`: the row's residual at these outputs, its gates.
    private static let absorbedSource = """
        inline bool4 absorbed(bfloat4 lo, bfloat4 hi, const device bfloat* h, const device bfloat* g) {
          bool4 same = isfinite(lo) && isfinite(hi);
          _Pragma("clang loop unroll(full)")
          for (uint s = 0; s < 4u; ++s) {
            const bfloat4 r = *(const device bfloat4*)(h + s * 2048u), pa = lo * g[s], pb = hi * g[s];
            const ushort4 a = as_type<ushort4>(bfloat4(r + pa)), b = as_type<ushort4>(bfloat4(r + pb)), size = a & ushort(0x7fff);
            same = same && a == b && size != ushort4(0) && size < ushort4(0x7f80);
          }
          return same;
        }

        """

    /// `gates`: the sigmoid's bits by the bits of its bf16 argument.
    private static let gateSource = """
        inline bool4 alike_gates(bfloat4 lo, bfloat4 hi, const device ushort* gates) {
          const ushort4 a = as_type<ushort4>(lo), b = as_type<ushort4>(hi);
          const ushort4 ga(gates[a.x], gates[a.y], gates[a.z], gates[a.w]), gb(gates[b.x], gates[b.y], gates[b.z], gates[b.w]);
          return isfinite(lo) && isfinite(hi) && ga == gb;
        }

        """

    static let matrixHeader = steps + """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        """

    /// A SIMD group forms a tile of 16 rows x 32 outputs. The TILES tiles of a threadgroup lie below each other, so they read the same codes at
    /// about the same time.
    /// Group g of 64 columns goes into its node's sum in three fused steps: s d1, s d2, (b + 128 s) sum x, with d1 and d2 the matrix
    /// units' dots of 32 columns. The sum is measured after the first step and twice after the last: the second one's result is that less the
    /// third's term, which the row factors have.
    /// The last factor of D covers the FP32 roundings of the bound itself and the terms of second order, together below 2^-15 of it.
    private static let productSource = """
        const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
        const uint mt = threadgroup_position_in_grid.x * uint(TILES) + own % uint(TILES), nt = uint(NT0) + threadgroup_position_in_grid.y * uint(SIDE) + own / uint(TILES);
        if (SIDE > 1 && mt >= uint(BLOCKS)) return;
        """ + productSteps + """
        uint bits = 0u;      // a byte for each vector's eight outputs
        EACH {
          alike = alike && ni[c] == ni[c & 2u] && mi[c] == mi[c & 1u];
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < 4; ++j) {
            const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
            alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
          }
          const float4 v = BOTH(c);
          const uint row = mt * 16u + mi[c], n0 = nt * 32u + ni[c];
          const float4 D = (size[c] + FOUR(e) + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
          const bool4 bounded = D > 0x1p-100f && D < INFINITY;
          const bfloat4 lo = bfloat4(v - D), hi = bfloat4(v + D);
          bool4 same = as_type<ushort4>(lo) == as_type<ushort4>(hi) && bounded;
          #if ABSORB
          // The lower end stays where the residual absorbs the rest.
          const uint in = min(row, uint(W) - 1u);
          if (!all(same)) same = same || (bounded && absorbed(lo, hi, hyper + in * uint(4 * N) + n0, inject + in * 4u));
          if (row < uint(W)) *(device bfloat4*)(y + row * uint(NY) + n0 - uint(NT0) * 32u) = lo;
          #elif GATE
          // The same for the gate, outputs 4096 to 8191: only its sigmoid is read, which never falls, so where both ends have the same one the
          // engine's value has it too.
          const bool gated = (n0 >> 12u) == 1u;
          if (gated && !all(same)) same = same || (bounded && alike_gates(lo, hi, gates));
          if (row < uint(W)) *(device bfloat4*)(y + row * uint(NY) + n0 - uint(NT0) * 32u) = select(bfloat4(v), lo, bool4(gated));
          #else
          if (row < uint(W)) *(device bfloat4*)(y + row * uint(NY) + n0 - uint(NT0) * 32u) = bfloat4(v);
          #endif
          const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
          bits |= (bit.x | bit.y | bit.z | bit.w) << (8u * c + (ni[c] & 4u));
        }
        bits |= simd_shuffle_xor(bits, ushort(1));
        if (!simd_all(alike)) {
          if (lane < 16u && mt * 16u + lane < uint(W)) opened[(mt * 16u + lane) * uint(NY / 32) + nt - uint(NT0)] = ~0u;
        } else if ((ni[0] & 4u) == 0u) {
          EACH {
            const uint row = mt * 16u + mi[c];
            if (row < uint(W)) ((device uchar*)opened)[(row * uint(NY / 32) + nt - uint(NT0)) * 4u + (ni[c] >> 3u)] = uchar(bits >> (8u * c));
          }
        }
        """

    /// Its sums and the parts of D, for a tile `mt`, `nt`; the kernel that ends with them declares what its own end needs.
    static let productSteps = """
        constexpr uint C = 4u, G = uint(K / 64);      // a lane holds C vectors of four outputs
        constexpr int Factors = SETS * K / 64 / JOIN;
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        #define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
        #define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
        ushort ni[C], mi[C];
        // Sizes of the running sums, added up: the largest of a vector's four each time, one number a vector. With STEPS a running sum's size after
        // a group's first step and 2 x that after its last (the second step's result is that less the third's term, which the row factors have),
        // else 3 x the size after the last (then the norms have the first two steps); the node's sum; 2 x each level of the tree.
        float size[C];
        // Where finished nodes wait for vector c: the even one of pair p / 2, and the pairs' sum.
        #if REGISTERS
        float4 even[C], both[C];
        #define EVEN(c) even[c]
        #define BOTH(c) both[c]
        #else
        threadgroup float4 hold_[2 * C * 32 * TILES * SIDE];
        threadgroup float4* hold = hold_ + own * (2u * C * 32u) + lane;
        #define EVEN(c) hold[(p / 2u * C + (c)) * 32u]
        #define BOTH(c) hold[(c) * 32u]
        #endif
        EACH {
          const auto at = d.get_multidimensional_index(uint16_t(4 * c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          size[c] = 0.0f;
        }
        _Pragma("clang loop unroll(disable)")
        for (uint p = 0; p < 4u; ++p) {
          float4 tot[C];
          EACH tot[c] = 0.0f;
          _Pragma("clang loop unroll(disable)")
          for (uint i = 0; i < G / 4u; ++i) {
            const uint g = 4u * i + p, xb = mt * G + g, wb = nt * G + g;
            #define RUN(h) { \\
              AT as(const_cast<device bfloat*>(xp) + xb * 1024u + (h) * 512u, extents<int32_t, 32, 16>()); \\
              YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u, extents<int32_t, 32, 32>()); \\
              op.run(as, ys, d); }
            RUN(0u)
            // Vector c of a lane: outputs c / 2, row c % 2 (checked below).
            float4 s[2], bp[2];
            float gm[2];
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h) {
              const device bfloat* cf = co + wb * 64u + ni[2u * h];
              s[h] = float4(*(const device bfloat4*)cf);
              bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
              gm[h] = gx[xb * 16u + mi[h]];
            }
            EACH {
              tot[c] = fma(FOUR(d), s[c >> 1u], tot[c]);
              if (STEPS) size[c] += LARGEST(tot[c]);
            }
            RUN(1u)
            EACH {
              tot[c] = fma(gm[c & 1u], bp[c >> 1u], fma(FOUR(d), s[c >> 1u], tot[c]));
              size[c] = fma(LARGEST(tot[c]), STEPS ? 2.0f : 3.0f, size[c]);
            }
          }
          EACH size[c] += LARGEST(tot[c]);
          // Levels 4 and 5 of the tree: nodes 0 + 1, nodes 2 + 3, then both.
          if ((p & 1u) == 0u) {
            EACH EVEN(c) = tot[c];
          } else {
            EACH {
              const float4 l = EVEN(c) + tot[c];
              size[c] += 2.0f * LARGEST(l);      // this level of the tree, in both orders
              if (p == 1u) BOTH(c) = l; else BOTH(c) += l;
            }
          }
        }
        // row factors x column factors
        using LT = tensor<device bfloat, extents<int32_t, Factors, 16>, tensor_inline>;
        using ZT = tensor<device bfloat, extents<int32_t, Factors, 32>, tensor_inline>;
        LT l0(const_cast<device bfloat*>(lim) + mt * uint(16 * Factors), extents<int32_t, Factors, 16>());
        ZT z0(const_cast<device bfloat*>(caps) + nt * uint(32 * Factors), extents<int32_t, Factors, 32>());
        constexpr auto small = matmul2d_descriptor(16, 32, Factors, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroup> bop;
        auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
        bop.run(l0, z0, e);
        // Both products must place their results alike, and as assumed above and below: four outputs of a row together, the next or the last four
        // of the same eight in the neighbouring lane. If not, everything is open.
        const uint4 place = uint4(mi[0], mi[1], mi[2], mi[3]) * 32u + uint4(ni[0], ni[1], ni[2], ni[3]);
        bool alike = all((place & 3u) == 0u) && all((place & 4u) == (place.x & 4u)) && all(simd_shuffle_xor(place, ushort(1)) == (place ^ 4u));
        """

    /// An octet of the engine: eight fused steps from the first column on, then the scale, and the bias times the octet sum.
    static let octetSteps = """

        #define CHAIN(c0, c1, c2, c3, c4, c5, c6, c7) \\
          float r = e.x * c0; r = fma(e.y, c1, r); r = fma(e.z, c2, r); r = fma(e.w, c3, r); \\
          r = fma(f.x, c4, r); r = fma(f.y, c5, r); r = fma(f.z, c6, r); r = fma(f.w, c7, r);
        // A code byte as the low bits of a half is c 2^-24, exact, and the scale takes the 2^24 back.
        #define SMALL \\
          const uint2 ev = wv & 0x00FF00FFu, od = (wv >> 8u) & 0x00FF00FFu; \\
          const half2 h0 = as_type<half2>(ev.x), h1 = as_type<half2>(od.x), h2 = as_type<half2>(ev.y), h3 = as_type<half2>(od.y); \\
          CHAIN(float(h0.x), float(h1.x), float(h0.y), float(h1.y), float(h2.x), float(h3.x), float(h2.y), float(h3.y)) \\
          sum += fma(s1[a] * 0x1p24f, r, sm[i] * b1[a]);
        #define PLAIN \\
          const float4 c = float4(as_type<uchar4>(wv.x)), d = float4(as_type<uchar4>(wv.y)); \\
          CHAIN(c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w) \\
          sum += fma(s1[a], r, sm[i] * b1[a]);

        """

    /// The same for all W rows x 16 outputs in a threadgroup, a SIMD group for each node of the tree, and then its open outputs again, shared
    /// by the four. Outputs are written in the checkpoint's order. For few rows: a pass of its own would read half the weights a second time.
    private static let wholeSource = """
        const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, nt = threadgroup_position_in_grid.y;
        constexpr uint C = uint(W) / 8u, G = uint(K / 64), P = uint(K / 256), Words = uint(W) / 2u;
        const uint block = nt >> 1u, j0 = (nt & 1u) * 16u, first = COLUMN(nt * 16u);
        constexpr int Factors = SETS * K / 64 / JOIN;
        static_assert(Factors % 16 == 0, "factors");
        constexpr auto desc = matmul2d_descriptor(W, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, W>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        #define ALL _Pragma("clang loop unroll(full)")
        #define EACH ALL for (uint c = 0; c < C; ++c)
        #define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
        ushort ni[C], mi[C];
        float4 run[C], tot[C];      // sizes of the running sums, and the node's value
        float most[C];      // sizes of its running sums, as in `productSource`: the largest of a vector's four each time
        EACH {
          const auto at = d.get_multidimensional_index(uint16_t(4 * c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          tot[c] = 0.0f;
          most[c] = 0.0f;
        }
        _Pragma("clang loop unroll(disable)")
        for (uint i = 0; i < G / 4u; ++i) {
          const uint g = 4u * i + p, wb = block * G + g;
          #define RUN(h) { \\
            AT as(const_cast<device bfloat*>(xp) + g * uint(64 * W) + (h) * uint(32 * W), extents<int32_t, 32, W>()); \\
            YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u + j0 * 32u, extents<int32_t, 32, 16>()); \\
            op.run(as, ys, d); }
          RUN(0u)
          float4 s[C], bp[C];
          float gm[C];
          EACH {
            const device bfloat* cf = co + wb * 64u + j0 + ni[c];
            s[c] = float4(*(const device bfloat4*)cf);
            bp[c] = fma(s[c], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
            gm[c] = gx[g * uint(W) + mi[c]];
          }
          EACH {
            tot[c] = fma(FOUR(d), s[c], tot[c]);
            if (STEPS) most[c] += LARGEST(tot[c]);
          }
          RUN(1u)
          EACH {
            tot[c] = fma(gm[c], bp[c], fma(FOUR(d), s[c], tot[c]));
            most[c] = fma(LARGEST(tot[c]), STEPS ? 2.0f : 3.0f, most[c]);
          }
        }
        {
          // row factors x column factors, 16 of them a SIMD group: the sizes of all four are added below
          using LT = tensor<device bfloat, extents<int32_t, 16, W>, tensor_inline>;
          using ZT = tensor<device bfloat, extents<int32_t, 16, 16>, tensor_inline>;
          constexpr auto small = matmul2d_descriptor(W, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<small, execution_simdgroup> bop;
          auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
          EACH {
            // Both products must place their results alike and four outputs of a row together; if not, everything is open.
            bool alike = true;
            ALL for (uint16_t j = 0; j < 4; ++j) {
              const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
              alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
            }
            run[c] = most[c] + (alike ? 0.0f : INFINITY) + fabs(tot[c]);
          }
          ALL for (uint q = 0; q < uint(Factors + 63) / 64u; ++q) {
            const uint from = (4u * q + p) * 16u;
            if (from < uint(Factors)) {
              LT l0(const_cast<device bfloat*>(lim) + from, extents<int32_t, 16, W>(), array<int32_t, 2>{1, Factors});
              ZT z0(const_cast<device bfloat*>(caps) + nt * uint(16 * Factors) + from, extents<int32_t, 16, 16>(), array<int32_t, 2>{1, Factors});
              bop.run(l0, z0, e);
              EACH run[c] += FOUR(e);
            }
          }
        }
        // The first SIMD group adds the nodes as the engine does and marks the open outputs: bit 16 m + n of the tile.
        #if EVEN
        // It keeps its own node in registers. A size is stored as the next bf16 above it, so that the bound only grows.
        threadgroup float4 value[3 * C * 32];
        threadgroup bfloat4 size[3 * C * 32];
        if (p != 0u) EACH {
          value[((p - 1u) * C + c) * 32u + lane] = tot[c];
          size[((p - 1u) * C + c) * 32u + lane] = as_type<bfloat4>(ushort4((as_type<uint4>(run[c]) + 0xffffu) >> 16u));
        }
        #define NODE(of, q) float4(of[((q - 1u) * C + c) * 32u + lane])
        #else
        threadgroup float4 value[4 * C * 32], size[4 * C * 32];
        EACH {
          value[(p * C + c) * 32u + lane] = tot[c];
          size[(p * C + c) * 32u + lane] = run[c];
        }
        #define NODE(of, q) of[((q) * C + c) * 32u + lane]
        #endif
        threadgroup uint marked[Words];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p == 0u) {
          uint bits[Words];
          ALL for (uint j = 0; j < Words; ++j) bits[j] = 0u;
          EACH {
            const float4 l = tot[c] + NODE(value, 1u), h = NODE(value, 2u) + NODE(value, 3u), v = l + h;
            const float4 all = run[c] + NODE(size, 1u) + NODE(size, 2u) + NODE(size, 3u) + 2.0f * (fabs(l) + fabs(h));
            const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
            #if ABSORB
            const bfloat4 lo = bfloat4(v - D), hi = bfloat4(v + D);
            const bool4 bounded = D > 0x1p-100f && D < INFINITY;
            bool4 same = as_type<ushort4>(lo) == as_type<ushort4>(hi) && bounded;
            if (!metal::all(same)) same = same || (bounded && absorbed(lo, hi, hyper + uint(mi[c]) * uint(4 * N) + first + ni[c], inject + uint(mi[c]) * 4u));
            *(device bfloat4*)(y + uint(mi[c]) * uint(N) + first + ni[c]) = lo;
            #elif GATE
            const bfloat4 lo = bfloat4(v - D), hi = bfloat4(v + D);
            const bool4 bounded = D > 0x1p-100f && D < INFINITY;
            bool4 same = as_type<ushort4>(lo) == as_type<ushort4>(hi) && bounded;
            const bool gated = nt >= uint(N / 32);
            if (gated && !metal::all(same)) same = same || (bounded && alike_gates(lo, hi, gates));
            *(device bfloat4*)(y + uint(mi[c]) * uint(N) + first + ni[c]) = select(bfloat4(v), lo, bool4(gated));
            #else
            *(device bfloat4*)(y + uint(mi[c]) * uint(N) + first + ni[c]) = bfloat4(v);
            const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
            #endif
            const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
            const uint at = uint(mi[c]) * 16u + ni[c], four = (bit.x | bit.y | bit.z | bit.w) << (at & 31u);
            ALL for (uint j = 0; j < Words; ++j) bits[j] |= j == (at >> 5u) ? four : 0u;
          }
          ALL for (uint j = 0; j < Words; ++j) {
            const uint all = simd_or(bits[j]);
            if (lane == j) marked[j] = all;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        uint open[Words], turn = 0u;
        ALL for (uint j = 0; j < Words; ++j) open[j] = simd_broadcast_first(marked[j]);
        const uint half_block = ((lane >> 2u) & 1u) * 32u, column = (lane & 3u) * 8u;
        #if EVEN
        // Lane n < 16 holds the open rows of output n. The open values, output after output, are cut into four equal runs, one a SIMD group,
        // so that a group reads an output's codes for its rows in succession.
        static_assert(W <= 32, "rows in a word");
        uint few = 0u;
        ALL for (uint j = 0; j < Words; ++j) {
          const uint o = lane < 16u ? open[j] >> lane : 0u;
          few |= ((o & 1u) | ((o >> 15u) & 2u)) << (2u * j);
        }
        const uint count = simd_sum(popcount(few)), from = p * count / 4u, upto = (p + 1u) * count / 4u;
        uint n = 0u, rows = simd_shuffle(few, ushort(0));
        _Pragma("clang loop unroll(disable)")
        while (turn < upto) {
          while (rows == 0u && n < 15u) rows = simd_shuffle(few, ushort(++n));
          if (rows == 0u) return;
          const uint m = ctz(rows);
          rows &= rows - 1u;
          if (turn++ < from) continue;
        #else
        uint word = 0u;
        _Pragma("clang loop unroll(disable)")
        while (true) {
          while (open[word] == 0u && word + 1u < Words) ++word;
          if (open[word] == 0u) return;
          const uint at = word * 32u + ctz(open[word]), m = at >> 4u, n = at & 15u;
          open[word] &= open[word] - 1u;
          if ((turn++ & 3u) != p) continue;
        #endif
          // a value outside 2^-93 ... 2^60: codes are then read as they are
          const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
          float sum = 0.0f;
          // Eight steps of a lane at a time.
          ALL for (uint from = 0; from < P; from += 8u) {
          uint2 ww[8];
          uint4 xw[8];
          float s1[8], b1[8], sm[8];
          ALL for (uint i = 0; i < 8u; ++i) {
            const uint step = from + i, g = 4u * step + (lane >> 3u), wb = block * G + g;
            ww[i] = *(const device uint2*)(cs + (wb * 64u + half_block + j0 + n) * 32u + column) ^ 0x80808080u;
            xw[i] = *(const device uint4*)(xp + (g * uint(2 * W) + (half_block >> 5u) * uint(W) + m) * 32u + column);
            s1[i] = float(co[wb * 64u + j0 + n]);
            b1[i] = float(co[wb * 64u + 32u + j0 + n]);
            sm[i] = sp[m * uint(K / 8) + step * 32u + lane];
          }
          #define FORM(STEP) ALL for (uint i = 0; i < 8u; ++i) { \\
            const uint a = i; \\
            const uint2 wv = ww[i]; \\
            const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
            STEP }
        """ + octetSteps + """
          if (!odd) FORM(SMALL) else FORM(PLAIN)
          }
          ALL for (ushort j = 1; j < 32; j *= 2) sum += simd_shuffle_xor(sum, j);
          if (lane == 0u) y[m * uint(N) + first + n] = bfloat(sum);
        }
        """

    /// A SIMD group takes one row and 64 outputs: settled ones are copied, open ones formed in the engine's order. Scales and biases come
    /// from the checkpoint's own arrays, where an output's values lie together. The pass covers WORDS x 32 outputs from FIRST x 32 on.
    private static let againSource = """
        const uint lane = thread_index_in_simdgroup, m = thread_position_in_grid.y, slice = thread_position_in_grid.x >> 5u;
        constexpr uint Mine = 2u, P = uint(K / 256), Wide = uint(WORDS) * 32u, From = uint(FIRST) * 32u;
        uint mark[Mine], any_open = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < Mine; ++i) {
          const uint word = slice * Mine + i, at = word * 32u + lane;
          mark[i] = open[m * uint(NY / 32) + uint(FIRST - NT0) + word];
          any_open |= mark[i];
          if (((mark[i] >> lane) & 1u) == 0u) y[m * Wide + at] = y1[m * uint(NY) + From - uint(NT0) * 32u + at];
        }
        if (any_open == 0u) return;
        // a value outside 2^-93 ... 2^60: codes are then read as they are
        const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
        uint4 xw[P];
        float sm[P];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < P; ++i) {
          xw[i] = *(const device uint4*)(x + m * uint(K) + i * 256u + 8u * lane);
          sm[i] = sp[m * uint(K / 8) + i * 32u + lane];
        }
        // One output: 32 lanes, K / 256 fused octets each, then the lanes in pairs. Eight steps of codes and coefficients are read ahead.
        #define FORM(STEP) { \\
          float sum = 0.0f; \\
          const uint from = COLUMN(From + n), at = from * uint(K / 64) + (lane >> 3u); \\
          _Pragma("clang loop unroll(full)") \\
          for (uint i0 = 0; i0 < P; i0 += 8u) { \\
            uint2 ww[8]; \\
            float s1[8], b1[8]; \\
            _Pragma("clang loop unroll(full)") \\
            for (uint a = 0; a < 8u; ++a) { \\
              const uint i = i0 + a; \\
              ww[a] = *(const device uint2*)((const device uchar*)codes + from * uint(K) + i * 256u + 8u * lane); \\
              s1[a] = float(sc[at + 4u * i]); \\
              b1[a] = float(bi[at + 4u * i]); \\
            } \\
            _Pragma("clang loop unroll(full)") \\
            for (uint a = 0; a < 8u; ++a) { \\
              const uint i = i0 + a; \\
              const uint2 wv = ww[a]; \\
              const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
              STEP \\
            } \\
          } \\
          sum += simd_shuffle_xor(sum, ushort(1)); \\
          sum += simd_shuffle_xor(sum, ushort(2)); \\
          sum += simd_shuffle_xor(sum, ushort(4)); \\
          sum += simd_shuffle_xor(sum, ushort(8)); \\
          sum += simd_shuffle_xor(sum, ushort(16)); \\
          if (lane == 0u) y[m * Wide + n] = bfloat(sum); }
        """ + octetSteps + """
        uint word = 0u, bits = mark[0];
        _Pragma("clang loop unroll(disable)")
        while (true) {
          while (bits == 0u && word + 1u < Mine) bits = mark[++word];
          if (bits == 0u) return;
          const uint n = (slice * Mine + word) * 32u + ctz(bits);
          bits &= bits - 1u;
          if (!odd) FORM(SMALL) else FORM(PLAIN)
        }
        """

    /// The same with a list, as in `Qwen4ExpAccelQ8.listSource`: four SIMD groups share a row, SPAN of its outputs and the list of those that
    /// are open, and take four at a time from it. x and the octet sums lie in threadgroup memory. `againSource` reads 10 KB of them for every
    /// 64 outputs of a row, which was 28 of its 69 us (4096x2048, 128 rows).
    private static let againListSource = """
        #define ALL _Pragma("clang loop unroll(full)")
        const uint lane = thread_index_in_simdgroup, me = thread_position_in_threadgroup.x, sid = me >> 5u;
        const uint m = threadgroup_position_in_grid.x % uint(W), first = threadgroup_position_in_grid.x / uint(W) * uint(SPAN);
        constexpr uint P = uint(K / 256), Wide = uint(WORDS) * 32u, From = uint(FIRST) * 32u, Own = uint(SPAN) / 128u;      // outputs a lane looks after
        static_assert(Own >= 1u && Own <= 16u && SPAN % 128 == 0 && K % 1024 == 0, "layout");
        threadgroup uint4 xt[K / 8];
        threadgroup float st[K / 8];
        threadgroup ushort list[SPAN];
        threadgroup uint counts[4];
        #if !TURNS
        threadgroup atomic_uint next;
        #endif
        ALL for (uint i = me; i < uint(K / 8); i += 128u) {
          xt[i] = ((const device uint4*)(x + m * uint(K)))[i];
          st[i] = sp[m * uint(K / 8) + i];
        }
        #if SCAN
        // The words of `open` are read by lane: a lane's share of the list follows from the prefix sums, without counts between SIMD groups.
        static_assert(SPAN <= 1024, "a lane for every word");
        #if LOCAL_LIST
        const uint word = first / 32u + lane;
        const uint raw = lane < uint(SPAN / 32) && word < uint(WORDS) ? open[m * uint(NY / 32) + uint(FIRST - NT0) + word] : 0u;
        const uint set = popcount(raw), offset = simd_prefix_exclusive_sum(set), total = simd_sum(set);
        const uint c0 = first + me * Own, bit = c0 & 31u;
        const ushort from_word = ushort((me * Own) >> 5u);
        const uint data = simd_shuffle(raw, from_word);
        uint mine = (data >> bit) & ((1u << Own) - 1u);
        const uint start = simd_shuffle(offset, from_word) + popcount(data & ((1u << bit) - 1u));
        if (c0 < Wide) {
          ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) PUT(c0 + j, y1[m * uint(NY) + From - uint(NT0) * 32u + c0 + j])
        }
        for (uint at = start; mine != 0u; mine &= mine - 1u) list[at++] = ushort(c0 + ctz(mine));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #else
        threadgroup uint found;
        if (sid == 0u) {
          const uint word = first / 32u + lane;
          const uint raw = lane < uint(SPAN / 32) && word < uint(WORDS) ? open[m * uint(NY / 32) + uint(FIRST - NT0) + word] : 0u;
          const uint set = popcount(raw), offset = simd_prefix_exclusive_sum(set), all = simd_sum(set);
          if (lane == 0u) found = all;
          uint z = raw;
          for (uint at = offset; z != 0u; z &= z - 1u) list[at++] = ushort(32u * word + ctz(z));
        }
        const uint c0 = first + me * Own;
        if (c0 < Wide) {
          ALL for (uint j = 0; j < Own; ++j) PUT(c0 + j, y1[m * uint(NY) + From - uint(NT0) * 32u + c0 + j])
        }
        // The open outputs are stored twice, by two SIMD groups: the barrier covers the output too.
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const uint total = found;
        #endif
        #else
        const uint c0 = first + me * Own;
        uint mine = 0u;
        if (c0 < Wide) {
          mine = (open[m * uint(NY / 32) + uint(FIRST - NT0) + (c0 >> 5u)] >> (c0 & 31u)) & ((1u << Own) - 1u);
          ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) PUT(c0 + j, y1[m * uint(NY) + From - uint(NT0) * 32u + c0 + j])
        }
        const uint count = popcount(mine), before = simd_prefix_exclusive_sum(count), all = simd_sum(count);
        if (lane == 0u) counts[sid] = all;
        #if !TURNS
        if (me == 0u) atomic_store_explicit(&next, 0u, memory_order_relaxed);
        #endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base = 0u, total = 0u;
        ALL for (uint s = 0; s < 4u; ++s) {
          base += s < sid ? counts[s] : 0u;
          total += counts[s];
        }
        for (uint at = base + before; mine != 0u; mine &= mine - 1u) list[at++] = ushort(c0 + ctz(mine));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #endif
        if (total == 0u) return;
        // a value outside 2^-93 ... 2^60: codes are then read as they are
        const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
        // Four outputs: 32 lanes, K / 256 fused octets each. Four steps of codes and coefficients are read ahead.
        #if PAIRS
        #define FETCH \\
          uint4 sb[4]; \\
          ALL for (uint b = 0; b < 4u; ++b) sb[b] = ((const device uint4*)co)[(uint(N) + from[b]) * uint(K / 256) + i0 + (lane >> 3u)];
        #define READ
        #define USE \\
          const bfloat2 both = as_type<bfloat2>(sb[b][i]); \\
          const float4 s1 = float4(float(both.x)), b1 = float4(float(both.y));
        #else
        #define FETCH float scale[4][4], bias[4][4];
        #define READ \\
          const uint at = from[b] * uint(K / 64) + 4u * (i0 + i) + (lane >> 3u); \\
          scale[b][i] = float(sc[at]); \\
          bias[b][i] = float(bi[at]);
        #define USE \\
          const thread float* s1 = scale[b]; \\
          const thread float* b1 = bias[b];
        #endif
        #define FORM(STEP) \\
          _Pragma("clang loop unroll(disable)") \\
          for (uint i0 = 0; i0 < P; i0 += 4u) { \\
            uint4 xw[4]; \\
            uint2 ww[4][4]; \\
            float sm[4]; \\
            FETCH \\
            ALL for (uint i = 0; i < 4u; ++i) { \\
              xw[i] = xt[(i0 + i) * 32u + lane]; \\
              sm[i] = st[(i0 + i) * 32u + lane]; \\
              ALL for (uint b = 0; b < 4u; ++b) { \\
                ww[b][i] = *(const device uint2*)((const device uchar*)codes + from[b] * uint(K) + (i0 + i) * 256u + 8u * lane); \\
                READ \\
              } \\
            } \\
            ALL for (uint i = 0; i < 4u; ++i) { \\
              const uint a = i; \\
              const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
              ALL for (uint b = 0; b < 4u; ++b) { \\
                const uint2 wv = ww[b][i]; \\
                USE \\
                float sum = four[b]; \\
                STEP \\
                four[b] = sum; \\
              } \\
            } \\
          }
        """ + octetSteps + """
        _Pragma("clang loop unroll(disable)")
        #if TURNS
        for (uint b0 = 4u * sid; b0 < total; b0 += 16u) {
        #else
        while (true) {
          uint b0 = 0u;
          if (lane == 0u) b0 = atomic_fetch_add_explicit(&next, 4u, memory_order_relaxed);
          b0 = simd_broadcast_first(b0);
          if (b0 >= total) return;
        #endif
          uint to[4], from[4];
          float four[4];
          ALL for (uint b = 0; b < 4u; ++b) {
            to[b] = uint(list[b0 + b < total ? b0 + b : b0]);
            from[b] = COLUMN(From + to[b]);
            four[b] = 0.0f;
          }
          if (!odd) { FORM(SMALL) } else { FORM(PLAIN) }
          // The lanes in pairs. At the first two levels a lane keeps two of the sums, then one, and gives the others to the lane it is paired with.
          ALL for (uint b = 1; b < 4u; b *= 2u) {
            ALL for (uint r = 0; r < 2u / b; ++r) {
              const bool high = (lane & b) != 0u;
              const float keep = high ? four[2u * r + 1u] : four[2u * r], give = high ? four[2u * r] : four[2u * r + 1u];
              four[r] = keep + simd_shuffle_xor(give, ushort(b));
            }
          }
          float v = four[0];
          ALL for (uint b = 4; b < 32u; b *= 2u) v += simd_shuffle_xor(v, ushort(b));
          if (lane < 4u && b0 + lane < total) PUT(to[lane], bfloat(v))
        }
        """
}
