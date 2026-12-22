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
// `DARKBLOOM_QWEN4_OUT_ABSORB=0` keeps every branch exact, `DARKBLOOM_QWEN4_OUT_ABSORB_24=1` does it at 24 rows too.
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
    /// The input only, in one launch. An output has twice the columns, few tiles and 10 % open: there the present kernels are faster.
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

        var groups: Int { k / 64 }  // groups of 64 columns
        /// Factors of a row or an output: four for every `join` groups, a multiple of 16.
        var factors: Int { 4 * groups / join }
        /// Codes less 128 in blocks, scales and biases by block, the column factors: 9.0 MiB for the output, 26.4 for the input, 17.5 for the query.
        var tableBytes: Int { n * k + n * groups * 2 * 2 + n * factors * 2 }
    }
    private static let shared = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LISTS")
    /// From `fe3935ed` (akki-rock05): the SIMD groups of a list take its entries in turn instead of by a shared counter, and fewer outputs share
    /// a list. `DARKBLOOM_QWEN4_SETTLED_LIST_TURNS=0`: the counter.
    private static let turns = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_TURNS")
    /// From `133958f7` (akki-rock05): one SIMD group writes a list. `DARKBLOOM_QWEN4_SETTLED_ONE_LISTS=0`: each its own part.
    private static let oneLists = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ONE_LISTS")
    /// From `d7ebf452` (obra): other groups of tiles for the product, rows x columns of 16x32 tiles, one SIMD group each. They race at load against
    /// a shape's own `tiles`. `DARKBLOOM_QWEN4_SETTLED_EXTRA_TILES=0`: no.
    private static let extraTiles: [(rows: Int, side: Int)] = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_EXTRA_TILES") ? [(4, 1), (2, 2)] : []
    /// From `15b2940f` (akki-rock05): the product keeps finished nodes in registers instead of threadgroup memory. Races on the tiles that won
    /// (there: the outputs at 104 rows, the query at 128). `DARKBLOOM_QWEN4_SETTLED_REGISTERS=0`: no.
    private static let registers = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_REGISTERS")
    static let output = Shape(
        name: "out", k: 4096, n: 2048, join: 2, tiles: [104: 2, 128: 2], column: "(o)", passes: [0 ..< 64], together: 8,
        lists: [shared ? (turns ? 256 : 512) : 0], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_OUT"))
    /// `DARKBLOOM_QWEN4_SETTLED_QSA_OUT=0` leaves the attention output to the present kernel, as the older name does.
    private static let attention =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QSA_OUT") && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ATTENTION_OUT")
    /// Outputs in the order q and k (4096), gates (64), v (4096), z (4096); the checkpoint has the gates last.
    static let input = Shape(
        name: "GDN in", k: 2048, n: 12_352, label: "_in", join: 4, tiles: [104: 7, 128: 2], column: "((o) < 4096u ? (o) : ((o) < 4160u ? (o) + 8192u : (o) - 64u))",
        passes: [0 ..< 258, 258 ..< 386], together: 1, lists: [shared ? (turns ? 512 : 1024) : 0, 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_IN"))
    /// Outputs in the order query (4096), gate (4096); in the checkpoint each head's 512 are 256 of the one, then 256 of the other.
    static let query = Shape(
        name: "query", k: 2048, n: 8192, label: "_query", join: 4, tiles: [104: 7, 128: 2],
        column: "(((o) & 4095u) * 2u - ((o) & 255u) + ((o) >> 12u) * 256u)", passes: [0 ..< 256], together: 1, lists: [shared ? (turns ? 256 : 1024) : 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY"))
    /// QSA k_proj (512) + v_proj (512) + indexer_proj (128) = 1152 outputs, sharing `rows([x])` with `query`.
    static let kvi = Shape(
        name: "QSA kvi", k: 2048, n: 1152, label: "_kvi", join: 4, tiles: [104: 7, 128: 2],
        column: "(o)", passes: [0 ..< 36], together: 1, lists: [shared ? (turns ? 128 : 256) : 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_KVI"))
    /// MoE shared expert gate (512) + up (512) = 1024 outputs (Q8 g128 expanded to g64 exact).
    static let sharedFront = Shape(
        name: "shared front", k: 2048, n: 1024, label: "_sf", join: 4, tiles: [104: 7, 128: 2],
        column: "(o)", passes: [0 ..< 32], together: 1, lists: [shared ? (turns ? 256 : 512) : 0],
        enabled: Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SHARED_FRONT"] == "1")  // `Qwen4ExpSettledGateUp` does this
    /// MoE shared expert down (K=512 -> N=2048, Q8 g128 expanded to g64 exact).
    static let sharedDown = Shape(
        name: "shared down", k: 512, n: 2048, label: "_sd", join: 2, tiles: [104: 7, 128: 2],
        column: "(o)", passes: [0 ..< 64], together: 1, lists: [shared ? (turns ? 256 : 512) : 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED_DOWN"))

    // MARK: What the residual absorbs

    private static let absorbEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB")
    /// Off: it won its race at 24 rows in every load, and still a 24 + 104 row decode took 69.3 and 69.5 ms without it, 69.7 to 70.3 with it.
    private static let smallAbsorbEnabled = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_OUT_ABSORB_24"] == "1"
    /// How many outputs share a list when most of the open ones are absorbed. They race.
    private static let absorbSpans = [512, 256]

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
        fileprivate let rows: Launch, product: Launch, again: [Launch]
        var inParts: Bool { again.count == 2 }

        /// What the passes read: v and the open outputs, rows out of range, octet sums. `beside`: as in `Qwen4ExpAccelQ8.Plan.together`.
        private func start(
            _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside? = nil, sink: Sink? = nil
        ) -> (read: [MLXArray], beside: [MLXArray])? {
            guard absorbing == (sink != nil), sink?.fits(w) ?? true, x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3 else { return nil }
            var r = rows([x])  // blocks, group sums, row factors, octet sums, rows out of range
            guard r.count == 5 else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            var p = product([r[0], r[1], r[2]] + tables + (sink.map { [$0.hyper, $0.injection] } ?? [])), second = [MLXArray]()
            guard p.count == 2 else { return nil }
            if let beside {
                second = first.isEmpty ? [] : beside.second(depends(inputs: first, dependencies: p))
                guard !second.isEmpty else { return nil }
                p = depends(inputs: p, dependencies: second)
            }
            return ([p[0], p[1], r[4], r[3]], second)
        }
        private func pass(_ i: Int, _ p: [MLXArray], _ x: MLXArray, _ bank: [MLXArray]) -> MLXArray? {
            let y = again[i](p + [x, bank[1], bank[2], bank[0]])
            return y.count == 1 ? y[0] : nil
        }

        /// Run the projection reusing precomputed `r = rows([x])` (`[xp, gx, lim, sp, wild]`).
        func applyWithRows(
            _ r: [MLXArray], _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]
        ) -> MLXArray? {
            guard !absorbing, r.count == 5, tables.count == 3 else { return nil }
            if again.isEmpty {
                return product([r[0], r[1], r[2]] + tables + [r[3], r[4]]).first
            }
            guard again.count == 1, bank.count == 3 else { return nil }
            let p = product([r[0], r[1], r[2]] + tables)
            guard p.count == 2 else { return nil }
            return pass(0, [p[0], p[1], r[4], r[3]], x, bank)
        }

        /// The whole projection in one array. `bank`: weight, scales, biases. `tables`: as `makeTables` returns them.
        func callAsFunction(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ sink: Sink? = nil) -> MLXArray? {
            if again.isEmpty { return whole(x, tables, sink: sink)?.y }
            guard again.count == 1, let p = start(x, bank, tables, sink: sink)?.read else { return nil }
            return pass(0, p, x, bank)
        }

        /// The one launch of 24 rows behind its rows pass, with others beside the two.
        func whole(_ x: MLXArray, _ tables: [MLXArray], _ beside: Beside? = nil, sink: Sink? = nil) -> (y: MLXArray, beside: [MLXArray])? {
            guard absorbing == (sink != nil), sink?.fits(w) ?? true, again.isEmpty, x.dtype == .bfloat16, x.shape == [1, w, shape.k], tables.count == 3 else { return nil }
            var r = rows([x])
            guard r.count == 5 else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            guard let y = product([r[0], r[1], r[2]] + tables + [r[3], r[4]] + (sink.map { [$0.hyper, $0.injection] } ?? [])).first else { return nil }
            guard let beside else { return (y, []) }
            guard !first.isEmpty else { return nil }
            let second = beside.second(depends(inputs: first, dependencies: [y]))
            return second.isEmpty ? nil : (y, second)
        }

        /// The attention query, its gate, then what `beside` makes.
        func query(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside) -> [MLXArray]? {
            guard again.count == 1, let p = start(x, bank, tables, beside), let y = pass(0, p.read, x, bank) else { return nil }
            return [y[0..., 0..., 0 ..< shape.n / 2], y[0..., 0..., (shape.n / 2)...]] + p.beside
        }

        /// The input projection as [q, k, gates], [v], [z]. `late`: z again, its pass right behind the launches that made the given arrays.
        func apart(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late)? {
            guard again.count == 2, let p = start(x, bank, tables)?.read, let front = pass(0, p, x, bank),
                let z = pass(1, depends(inputs: p, dependencies: [front]), x, bank) else { return nil }
            return (
                [front[0..., 0..., 0 ..< 4160], front[0..., 0..., 4160...], z],
                { launches in
                    // `depends` runs on the stream of its first input's maker, and the product may have been submitted by now.
                    guard !launches.isEmpty else { return nil }
                    return pass(1, Array(depends(inputs: launches + p, dependencies: [front])[launches.count...]), x, bank)
                }
            )
        }
    }

    /// `absorb`: the outputs that share a list, for a plan that serves a `Sink`. At 24 rows there are no lists.
    static func makePlan(_ shape: Shape, w: Int, group: (rows: Int, side: Int)? = nil, registers: Bool = false, absorb: Int? = nil) -> Plan {
        let (k, n, groups) = (shape.k, shape.n, shape.groups), bound = [("JOIN", shape.join)], tiles = group?.rows ?? shape.tiles[w] ?? 2, side = group?.side ?? 1
        let one = w == small, block = one ? w : 16, blocks = (w + block - 1) / block, rows = blocks * block
        let plain = "using namespace metal;\n", columns = "#define COLUMN(o) \(shape.column)\n"
        let template = [("K", k), ("N", n), ("W", w)]
        return Plan(
            shape: shape, w: w, tiles: "\(16 * tiles)x\(32 * side)" + (registers ? " in registers" : ""), absorbing: absorb != nil,
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: rowsSource,
                header: plain, ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", block)] + bound, grid: (k / 8, rows, 1), threadGroup: (min(k / 8, 256), 1, 1),
                outputShapes: [[rows * k], [rows * groups], [rows * shape.factors], [w, k / 8], [rows, k / 256]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: one ? MLXFast.metalKernel(
                name: "qwen4_settled_whole" + (absorb == nil ? "" : "_absorb"),
                inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "sp", "wild"] + (absorb == nil ? [] : ["hyper", "inject"]), outputNames: ["y"],
                source: wholeSource, header: matrixHeader + (absorb == nil ? "" : absorbedSource) + columns + "#define ABSORB \(absorb == nil ? 0 : 1)\n", ensureRowContiguous: true
            ).prepare(
                template: template + bound, grid: (128, n / 16, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16]) : MLXFast.metalKernel(
                name: "qwen4_settled_product" + (registers ? "_registers" : "") + (absorb == nil ? "" : "_absorb"),
                inputNames: ["xp", "gx", "lim", "cs", "co", "caps"] + (absorb == nil ? [] : ["hyper", "inject"]), outputNames: ["y", "opened"],
                source: productSource, header: matrixHeader + (absorb == nil ? "" : absorbedSource) + "#define ABSORB \(absorb == nil ? 0 : 1)\n#define REGISTERS \(registers ? 1 : 0)\n", ensureRowContiguous: true
            ).prepare(
                template: template + bound + [("TILES", tiles), ("SIDE", side), ("BLOCKS", blocks)],
                grid: (side == 1 ? 32 * blocks : 32 * tiles * side * ((blocks + tiles - 1) / tiles), n / 32 / side, 1), threadGroup: (32 * tiles * side, 1, 1),
                outputShapes: [[1, w, n], [w, n / 32]], outputDTypes: [.bfloat16, .uint32]),
            again: (one ? [] : Array(zip(shape.passes, absorb.map { [$0] } ?? shape.lists))).map { words, span in
                let part = template + [("FIRST", words.lowerBound), ("WORDS", words.count)], listed = span > 0
                return MLXFast.metalKernel(
                    name: "qwen4_settled_again" + (listed ? "_list" : "") + shape.label,
                    inputNames: ["y1", "open", "wild", "sp", "x", "sc", "bi", "codes"], outputNames: ["y"],
                    source: listed ? againListSource : againSource, header: plain + columns + "#define TURNS \(turns ? 1 : 0)\n#define ONE_LISTS \(oneLists ? (turns && k == 4096 && w == 104 ? 2 : 1) : 0)\n", ensureRowContiguous: true
                ).prepare(
                    template: listed ? part + [("SPAN", span)] : part,
                    grid: listed ? (128 * w * ((words.count * 32 + span - 1) / span), 1, 1) : (16 * words.count, w, 1),
                    threadGroup: listed ? (128, 1, 1) : (32, shape.together, 1), outputShapes: [[1, w, words.count * 32]], outputDTypes: [.bfloat16])
            })
    }

    // MARK: Tables, once a layer

    static func makeTables(_ shape: Shape) -> Launch {
        let (k, n, groups) = (shape.k, shape.n, shape.groups)
        return MLXFast.metalKernel(
            name: "qwen4_settled_tables" + shape.label, inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"],
            source: tableSource, header: "using namespace metal;\n#define COLUMN(o) \(shape.column)\n", ensureRowContiguous: true
        ).prepare(
            template: [("K", k), ("N", n), ("JOIN", shape.join)], grid: (groups, n, 1), threadGroup: (groups, 4, 1),
            outputShapes: [[n * k], [n * groups * 2], [n * shape.factors]], outputDTypes: [.int8, .bfloat16, .bfloat16])
    }

    // MARK: Serving

    private struct Layer {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let key: Bank.Key
        let bank: [MLXArray], tables: [MLXArray]
        let summed: Bool  // its caller has the octet sums and hands them to the present kernel: only the recurrence does
        /// By width, for a query: the launches beside it.
        let beside: [Int: Beside]
    }
    private struct State {
        var layers = [ObjectIdentifier: Layer]()
        var plans = [Int: Plan]()  // by width; absent: the present kernel serves
        var absorbing = [Int: Plan]()  // by width, for a branch with a sink; absent: every branch exact
        var stream: StreamOrDevice?
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var states = [String: State]()  // by shape

    static func reset() { lock.withLock { states.removeAll(); kviLayers.removeAll(); kviPlans.removeAll() } }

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

    /// An output projection, or the input or the query at 24 rows. nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        guard let shape = [output, input, query].first(where: { $0.k == k && $0.n == n }),
            shape.name != query.name || x.dim(1) == small else { return nil }
        if shape.name == output.name, let sink, let (layer, plan) = find(shape, q, biases, x.dim(1), absorbing: true),
            let y = plan(x, [q.weight, q.scales, biases], layer.tables, sink)
        {
            Qwen4ExpServedLog.note(.q8, "settled, absorbed", (k, n, x.dim(1)))
            return y
        }
        guard let (layer, plan) = find(shape, q, biases, x.dim(1)), !plan.inParts, let y = plan(x, [q.weight, q.scales, biases], layer.tables) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled", (k, n, x.dim(1)))
        return y
    }

    /// The query at 24 rows with the launches for the keys beside it, or nil: `Qwen4ExpAccelQ8.serve` goes on.
    static func smallQuery(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, beside: Beside) -> (MLXArray, [MLXArray])? {
        guard smallQueryBeside, x.dim(1) == small, let (layer, plan) = find(query, q, biases, small) else { return nil }
        if let (kLayer, kPlan) = findKVI(q, small), let y = runQueryWithKVIWhole(plan, layer, kPlan, kLayer, x) {
            Qwen4ExpServedLog.note(.q8, "settled, kvi shared rows", (query.k, query.n, small))
            return y
        }
        guard let y = plan.whole(x, layer.tables, beside) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, keys beside", (query.k, query.n, small))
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
        guard let (layer, plan) = find(query, q, biases, x.dim(1)) else { return nil }
        if let (kLayer, kPlan) = findKVI(q, x.dim(1)),
            let y = runQueryWithKVIApart(plan, layer, kPlan, kLayer, x, [q.weight, q.scales, biases])
        {
            Qwen4ExpServedLog.note(.q8, "settled, query+kvi shared rows", (query.k, query.n, x.dim(1)))
            return (Array(y[..<2]), Array(y[2...]))
        }
        guard let y = plan.query(x, [q.weight, q.scales, biases], layer.tables, beside) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, query and gate", (query.k, query.n, x.dim(1)))
        return (Array(y[..<2]), Array(y[2...]))
    }

    /// For `Qwen4ExpFirstUse`: every launch that serves, once on every layer, so that a request is not the first to read a layer's tables
    /// since the load checks. One layer at a time, so that the next one takes its buffers. Returns the last layer's results.
    static func firstUse() -> [MLXArray] {
        lock.withLock { states }.values.flatMap { now in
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

    /// The projection as it serves, in one array or in its parts, and what runs beside it; empty: a launch failed.
    private static func outputs(_ plan: Plan, _ x: MLXArray, _ layer: Layer) -> [MLXArray] {
        if plan.absorbing {
            func zeros(_ size: Int) -> MLXArray { MLXArray.zeros([1, plan.w, size], dtype: .bfloat16) }
            return plan(x, layer.bank, layer.tables, Sink(hyper: zeros(4 * output.n), injection: zeros(4))).map { [$0] } ?? []
        }
        if let beside = layer.beside[plan.w] { return plan.query(x, layer.bank, layer.tables, beside) ?? [] }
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
    }

    /// The same for the fused input projections against the parts of `Qwen4ExpAccelQ8.apart`. `prepareParts` calls it before it compares
    /// the parts that serve through the whole step.
    static func prepareInputs(_ linears: [Linear]) { prepare(input, linears) }

    /// The same for the attention queries, each with the launches beside it by width, against `Qwen4ExpAccelQ8.queryApart`.
    static func prepareQueries(_ all: [(linear: Linear, beside: [Int: Beside])]) { prepare(query, all.map(\.linear), besides: all.map(\.beside)) }

    /// The input projection at one width back to `Qwen4ExpAccelQ8.apart`. True if that changed anything.
    static func dropInput(_ w: Int) -> Bool {
        lock.withLock {
            guard states[input.name]?.plans.removeValue(forKey: w) != nil else { return false }
            if states[input.name]?.plans.isEmpty == true { states[input.name] = nil }
            return true
        }
    }

    /// `only`: that width beside those that serve already, on their tables where there are any.
    private static func prepare(_ shape: Shape, _ linears: [Linear], summed: [Bool]? = nil, besides: [[Int: Beside]] = [], only: Int? = nil) {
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
        guard let layers = made, layers.count == banks.count else { return say("no tables") }

        var plans = [Int: Plan](), absorbing = [Int: Plan]()
        for w in widths {
            func attempt<T>(_ body: () throws -> T) -> T? {
                try? withError { fault -> T in
                    let value = try body()
                    try fault.check()
                    return value
                }
            }
            var plan = makePlan(shape, w: w), tiles: (rows: Int, side: Int)?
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
                for group in extraTiles where shape.n / 32 % group.side == 0 && (group.rows, group.side) != (shape.tiles[w] ?? 2, 1) {
                    if serves(makePlan(shape, w: w, group: group)) { tiles = group }
                }
                // Then the winner's tiles with the nodes in registers.
                if registers { _ = serves(makePlan(shape, w: w, group: tiles, registers: true)) }
            }
            let faster = differs == "" ? attempt { try race(plan, layers) } : nil
            if faster == true { plans[w] = plan }
            say("W=\(w): " + (differs == "" ? "bit-exact on \(layers.count) layers" : differs ?? "a launch failed")
                + (faster == true ? ", serves" + (w == small ? "" : " in \(plan.tiles)") : ", present kernel stays"))
            guard faster == true, shape.name == output.name, absorbEnabled, shape.lists[0] > 0 else { continue }
            // The same product, and less of it formed again: two layers' check, the race, then the check on all of them.
            var lists = 0
            for span in absorbSpans {
                let next = makePlan(shape, w: w, group: tiles, absorb: span)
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
            lock.withLock { for (w, plan) in plans { states[shape.name]?.plans[w] = plan } }
            return
        }
        lock.withLock {
            states[shape.name] = State(
                layers: Dictionary(uniqueKeysWithValues: layers.map { (ObjectIdentifier($0.linear), $0) }), plans: plans, absorbing: absorbing,
                stream: .default)
        }
        say("tables \((layers.count * shape.tableBytes) >> 20) MiB")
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

    /// Whether `plan` is faster than what serves now. Each projection reads the output of the one before, as in a
    /// round, where it is alone between barriers. Plain normal values leave 8 % of an output's values open, real inputs somewhat more (above).
    private static func race(_ plan: Plan, _ layers: [Layer], against other: Plan? = nil) throws -> Bool {
        let shape = plan.shape, apart = plan.inParts || layers[0].beside[plan.w] != nil
        let xs = (0 ..< 2).map { i -> MLXArray in
            let v: MLXArray = MLXRandom.normal([1, plan.w, shape.k], key: MLXRandom.key(UInt64(0x5351_0000 + plan.w * 4 + i))) * Float(0.25)
            return contiguous(v.asType(.bfloat16))
        }
        let sums = xs.map(octetSums), zero = MLXArray(Float(0)).asType(.bfloat16)
        try checkedEval(xs + sums + [zero])
        return try Qwen4ExpKernelChoice.preferAlternative(
            "settled \(shape.name) \(plan.w)" + (other.map { " \(plan.tiles) vs \($0.tiles)" } ?? ""), outputs: 5 * (apart ? 2 : 1), trials: 12,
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
    private static func checked(_ shape: Shape, _ q: QuantizedLinear) -> [MLXArray]? {
        guard ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self), q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
            q.weight.shape == [shape.n, shape.k / 4], q.weight.dtype == .uint32, q.scales.shape == [shape.n, shape.groups], q.scales.dtype == .bfloat16,
            let b = q.biases, b.shape == q.scales.shape, b.dtype == .bfloat16 else { return nil }
        let inside = [q.scales, b].map { v -> MLXArray in
            let size: MLXArray = abs(v.asType(.float32))
            return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
        }
        guard (try? checkedEval(inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
        return [q.weight, q.scales, b]
    }

    /// Equal bits; any NaN equals any other.
    private static func alike(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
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
    private static func probes(w: Int, _ shape: Shape) -> [(name: String, x: MLXArray)] {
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
    //   |b| (octet sums of x)            the engine's bias terms,
    //   |b + 128 s| |sum x|              the product's.
    // JOIN neighbouring groups share their factors. No term is negative, and for two groups
    //   r c + r' c'  <=  sqrt(r r + r' r') sqrt(c c + c' c')      the norms,
    //   r c + r' c'  <=  (r + r') max(c, c')                      the other lines.
    // `lim` holds the row factors, `caps` the column factors, both rounded up after that: K / 64 / JOIN of each kind, one kind after the other,
    // for a row and for an output. The nodes' parts are only ever added, so the kernels take any split of the product of the two. The sizes of
    // the running sums are added there.

    private static let tableSource = """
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
        device bfloat* to = caps + n * 4u * Kind + g / uint(JOIN);
        to[0] = UP16(sqrt(square));
        to[Kind] = UP16(scale);
        to[2u * Kind] = UP16(plain);
        to[3u * Kind] = UP16(shifted);
        """

    /// One thread takes eight neighbouring values of x, a SIMD group four groups of 64.
    private static let rowsSource = """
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
        #define LOSET(side, unit) ((side) >= 16777216.0f * UNIT(unit) ? (side) : 0.0f)
        float pre = LOSES(max(p2, n2), u2) + LOSES(max(p3, n3), u3) + LOSES(max(p4, n4), u4) + LOSES(max(p5, n5), u5)
          + LOSES(max(p6, n6), u6) + LOSES(max(p7, n7), u7) + LOSES(max(p8, n8), u8);
        float walk = LOSET(max(p2, n2), u2) + LOSET(max(p3, n3), u3) + LOSET(max(p4, n4), u4) + LOSET(max(p5, n5), u5)
          + LOSET(max(p6, n6), u6) + LOSET(max(p7, n7), u7) + LOSET(max(p8, n8), u8);
        #define SUM8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
        float mass = p8 + n8, along = fabs(s), total = s, square = dot(a, a) + dot(b, b);
        uint fine = u8;
        // An octet's product is in every lane sum from its step on, but for the first (added to 0), in its own rounding and in two levels
        // of the tree. The levels above are counted in the product.
        const float count = float(uint(K / 256) - max(i, 1u)) + 3.0f, one = (inside ? sqrt(square) + 0x1p-60f : INFINITY) * count;
        float ao = one * one;
        float half_mass = mass;      // of the 32 columns the matrix units take at once
        half_mass += simd_shuffle_xor(half_mass, 1);
        half_mass += simd_shuffle_xor(half_mass, 2);
        SUM8(mass) SUM8(along) SUM8(total) SUM8(ao) SUM8(pre) SUM8(walk) LOW8(fine)
        // The matrix units, in any order: a rounding at spacing v uses up a value that is no multiple of v and loses v / 2 at most.
        // 2^eh: half the largest spacing that sums up to 128 half_mass can have, in units of 2^-24; all smaller ones count once more.
        const uint eh = (as_type<uint>(half_mass * (128.0f + 0x1p-3f)) >> 23u);
        const uint4 hu = select(uint4(0u), uint4(1u), cu + 16u < eh) + select(uint4(0u), uint4(1u), cu + 17u < eh);
        const uint4 hw = select(uint4(0u), uint4(1u), cw + 16u < eh) + select(uint4(0u), uint4(1u), cw + 17u < eh);
        const float off = float(hu.x + hu.y + hu.z + hu.w + hw.x + hw.y + hw.z + hw.w);
        float cost = off == 0.0f ? 0.0f : off * as_type<float>(eh << 23u);
        SUM8(cost)
        const bool whole = mass < 16777216.0f * UNIT(fine);
        const float bias = 2.0f * fabs(total) + (whole ? 0.0f : 3.0f * along + walk);
        // the factors of JOIN groups, lane 0 of 8 with the same lane of the next group
        float4 r = float4(ao, 255.0f * pre + cost, along + walk, bias);
        for (ushort i = 8; i < 8 * JOIN; i *= 2) r += simd_shuffle_xor(r, i);
        if (o == 0u) {
          if (m < uint(W) && g % uint(JOIN) == 0u) {
            #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
            device bfloat* to = lim + m * 4u * Kind + g / uint(JOIN);
            to[0] = UP16(sqrt(r.x));
            to[Kind] = UP16(r.y);
            to[2u * Kind] = UP16(r.z);
            to[3u * Kind] = UP16(r.w);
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

    private static let matrixHeader = """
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
        const uint mt = threadgroup_position_in_grid.x * uint(TILES) + own % uint(TILES), nt = threadgroup_position_in_grid.y * uint(SIDE) + own / uint(TILES);
        if (SIDE > 1 && mt >= uint(BLOCKS)) return;
        constexpr uint C = 4u, G = uint(K / 64);      // a lane holds C vectors of four outputs
        constexpr int Factors = K / 16 / JOIN;
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        #define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
        #define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
        ushort ni[C], mi[C];
        float size[C];      // sizes of the running sums, added up: the largest of a vector's four each time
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
              size[c] += LARGEST(tot[c]);
            }
            RUN(1u)
            EACH {
              tot[c] = fma(gm[c & 1u], bp[c >> 1u], fma(FOUR(d), s[c >> 1u], tot[c]));
              size[c] = fma(LARGEST(tot[c]), 2.0f, size[c]);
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
          if (row < uint(W)) *(device bfloat4*)(y + row * uint(N) + n0) = lo;
          #else
          if (row < uint(W)) *(device bfloat4*)(y + row * uint(N) + n0) = bfloat4(v);
          #endif
          const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
          bits |= (bit.x | bit.y | bit.z | bit.w) << (8u * c + (ni[c] & 4u));
        }
        bits |= simd_shuffle_xor(bits, ushort(1));
        if (!simd_all(alike)) {
          if (lane < 16u && mt * 16u + lane < uint(W)) opened[(mt * 16u + lane) * uint(N / 32) + nt] = ~0u;
        } else if ((ni[0] & 4u) == 0u) {
          EACH {
            const uint row = mt * 16u + mi[c];
            if (row < uint(W)) ((device uchar*)opened)[(row * uint(N / 32) + nt) * 4u + (ni[c] >> 3u)] = uchar(bits >> (8u * c));
          }
        }
        """

    /// An octet of the engine: eight fused steps from the first column on, then the scale, and the bias times the octet sum.
    private static let octetSteps = """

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
        constexpr int Factors = K / 16 / JOIN;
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
        float most[C];      // sizes of its running sums: the largest of a vector's four each time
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
            most[c] += LARGEST(tot[c]);
          }
          RUN(1u)
          EACH {
            tot[c] = fma(gm[c], bp[c], fma(FOUR(d), s[c], tot[c]));
            most[c] = fma(LARGEST(tot[c]), 2.0f, most[c]);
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
        threadgroup float4 value[4 * C * 32], size[4 * C * 32];
        threadgroup uint marked[Words];
        EACH {
          value[(p * C + c) * 32u + lane] = tot[c];
          size[(p * C + c) * 32u + lane] = run[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p == 0u) {
          uint bits[Words];
          ALL for (uint j = 0; j < Words; ++j) bits[j] = 0u;
          EACH {
            #define NODE(of, q) of[((q) * C + c) * 32u + lane]
            const float4 l = tot[c] + NODE(value, 1u), h = NODE(value, 2u) + NODE(value, 3u), v = l + h;
            const float4 all = run[c] + NODE(size, 1u) + NODE(size, 2u) + NODE(size, 3u) + 2.0f * (fabs(l) + fabs(h));
            const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
            #if ABSORB
            const bfloat4 lo = bfloat4(v - D), hi = bfloat4(v + D);
            const bool4 bounded = D > 0x1p-100f && D < INFINITY;
            bool4 same = as_type<ushort4>(lo) == as_type<ushort4>(hi) && bounded;
            if (!metal::all(same)) same = same || (bounded && absorbed(lo, hi, hyper + uint(mi[c]) * uint(4 * N) + first + ni[c], inject + uint(mi[c]) * 4u));
            *(device bfloat4*)(y + uint(mi[c]) * uint(N) + first + ni[c]) = lo;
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
        uint open[Words], word = 0u, turn = 0u;
        ALL for (uint j = 0; j < Words; ++j) open[j] = simd_broadcast_first(marked[j]);
        const uint half_block = ((lane >> 2u) & 1u) * 32u, column = (lane & 3u) * 8u;
        _Pragma("clang loop unroll(disable)")
        while (true) {
          while (open[word] == 0u && word + 1u < Words) ++word;
          if (open[word] == 0u) return;
          const uint at = word * 32u + ctz(open[word]), m = at >> 4u, n = at & 15u;
          open[word] &= open[word] - 1u;
          if ((turn++ & 3u) != p) continue;
          // a value outside 2^-93 ... 2^60: codes are then read as they are
          const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
          float sum = 0.0f;
          // At most eight steps of a lane at a time.
          constexpr uint Steps = P < 8u ? P : 8u;
          static_assert(P % Steps == 0u, "steps");
          ALL for (uint from = 0; from < P; from += Steps) {
          uint2 ww[Steps];
          uint4 xw[Steps];
          float s1[Steps], b1[Steps], sm[Steps];
          ALL for (uint i = 0; i < Steps; ++i) {
            const uint step = from + i, g = 4u * step + (lane >> 3u), wb = block * G + g;
            ww[i] = *(const device uint2*)(cs + (wb * 64u + half_block + j0 + n) * 32u + column) ^ 0x80808080u;
            xw[i] = *(const device uint4*)(xp + (g * uint(2 * W) + (half_block >> 5u) * uint(W) + m) * 32u + column);
            s1[i] = float(co[wb * 64u + j0 + n]);
            b1[i] = float(co[wb * 64u + 32u + j0 + n]);
            sm[i] = sp[m * uint(K / 8) + step * 32u + lane];
          }
          #define FORM(STEP) ALL for (uint i = 0; i < Steps; ++i) { \\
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
          mark[i] = open[m * uint(N / 32) + uint(FIRST) + word];
          any_open |= mark[i];
          if (((mark[i] >> lane) & 1u) == 0u) y[m * Wide + at] = y1[m * uint(N) + From + at];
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
          constexpr uint Step = P < 8u ? P : 8u; \\
          _Pragma("clang loop unroll(full)") \\
          for (uint i0 = 0; i0 < P; i0 += Step) { \\
            uint2 ww[Step]; \\
            float s1[Step], b1[Step]; \\
            _Pragma("clang loop unroll(full)") \\
            for (uint a = 0; a < Step; ++a) { \\
              const uint i = i0 + a; \\
              ww[a] = *(const device uint2*)((const device uchar*)codes + from * uint(K) + i * 256u + 8u * lane); \\
              s1[a] = float(sc[at + 4u * i]); \\
              b1[a] = float(bi[at + 4u * i]); \\
            } \\
            _Pragma("clang loop unroll(full)") \\
            for (uint a = 0; a < Step; ++a) { \\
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
        static_assert(Own >= 1u && Own <= 16u && SPAN % 128 == 0 && K % 512 == 0, "layout");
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
        const uint c0 = first + me * Own;
        #if ONE_LISTS == 2
        // From `133958f7` (akki-rock05): each SIMD group scans all the mask's words and places its own columns.
        static_assert(TURNS && SPAN <= 1024, "a word a lane");
        const uint word = first / 32u + lane;
        const uint raw = lane < uint(SPAN / 32) && word < uint(WORDS) ? open[m * uint(N / 32) + uint(FIRST) + word] : 0u;
        const uint n = popcount(raw), offset = simd_prefix_exclusive_sum(n), total = simd_sum(n), bit = c0 & 31u;
        const ushort at0 = ushort((me * Own) >> 5u);
        const uint data = simd_shuffle(raw, at0);
        uint mine = (data >> bit) & ((1u << Own) - 1u);
        const uint start = simd_shuffle(offset, at0) + popcount(data & ((1u << bit) - 1u));
        if (c0 < Wide) {
          ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) y[m * Wide + c0 + j] = y1[m * uint(N) + From + c0 + j];
        }
        for (uint at = start; mine != 0u; mine &= mine - 1u) list[at++] = ushort(c0 + ctz(mine));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #elif ONE_LISTS
        // From `133958f7` (akki-rock05): one SIMD group writes the list while all four copy the row, behind one barrier instead of two.
        static_assert(SPAN <= 1024, "a word a lane");
        threadgroup uint found;
        if (sid == 0u) {
          const uint word = first / 32u + lane;
          uint raw = lane < uint(SPAN / 32) && word < uint(WORDS) ? open[m * uint(N / 32) + uint(FIRST) + word] : 0u;
          const uint n = popcount(raw), offset = simd_prefix_exclusive_sum(n), all = simd_sum(n);
          if (lane == 0u) found = all;
          for (uint at = offset; raw != 0u; raw &= raw - 1u) list[at++] = ushort(32u * word + ctz(raw));
        }
        if (c0 < Wide) {
          ALL for (uint j = 0; j < Own; ++j) y[m * Wide + c0 + j] = y1[m * uint(N) + From + c0 + j];
        }
        #if !TURNS
        if (me == 0u) atomic_store_explicit(&next, 0u, memory_order_relaxed);
        #endif
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const uint total = found;
        #else
        uint mine = 0u;
        if (c0 < Wide) {
          mine = (open[m * uint(N / 32) + uint(FIRST) + (c0 >> 5u)] >> (c0 & 31u)) & ((1u << Own) - 1u);
          ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) y[m * Wide + c0 + j] = y1[m * uint(N) + From + c0 + j];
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
        #define FORM(STEP) \\
          constexpr uint Step = P < 4u ? P : 4u; \\
          _Pragma("clang loop unroll(disable)") \\
          for (uint i0 = 0; i0 < P; i0 += Step) { \\
            uint4 xw[Step]; \\
            uint2 ww[4][Step]; \\
            float sm[Step], scale[4][Step], bias[4][Step]; \\
            ALL for (uint i = 0; i < Step; ++i) { \\
              xw[i] = xt[(i0 + i) * 32u + lane]; \\
              sm[i] = st[(i0 + i) * 32u + lane]; \\
              ALL for (uint b = 0; b < 4u; ++b) { \\
                const uint at = from[b] * uint(K / 64) + 4u * (i0 + i) + (lane >> 3u); \\
                ww[b][i] = *(const device uint2*)((const device uchar*)codes + from[b] * uint(K) + (i0 + i) * 256u + 8u * lane); \\
                scale[b][i] = float(sc[at]); \\
                bias[b][i] = float(bi[at]); \\
              } \\
            } \\
            ALL for (uint i = 0; i < Step; ++i) { \\
              const uint a = i; \\
              const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
              ALL for (uint b = 0; b < 4u; ++b) { \\
                const uint2 wv = ww[b][i]; \\
                const thread float* s1 = scale[b]; \\
                const thread float* b1 = bias[b]; \\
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
          if (lane < 4u && b0 + lane < total) y[m * Wide + to[lane]] = bfloat(v);
        }
        """

    // MARK: - QSA K+V+Idx (shared rows with query), Shared Expert Front, and Shared Expert Down

    struct KVILayer {
        let qLinear: QuantizedLinear
        let bank: [MLXArray]    // concatenated [1152, 512] w, [1152, 32] s, [1152, 32] b
        let tables: [MLXArray]  // cs, co, caps
    }
    nonisolated(unsafe) private static var kviLayers = [ObjectIdentifier: KVILayer]()
    nonisolated(unsafe) private static var kviPlans = [Int: Plan]()

    private static func findKVI(_ q: QuantizedLinear, _ w: Int) -> (KVILayer, Plan)? {
        lock.withLock {
            guard let plan = kviPlans[w], let layer = kviLayers[ObjectIdentifier(q)] else { return nil }
            return (layer, plan)
        }
    }

    private static func sliceKVI(_ y: MLXArray) -> [MLXArray] {
        [y[0..., 0..., 0 ..< 512], y[0..., 0..., 512 ..< 1024], y[0..., 0..., 1024 ..< 1152]]
    }

    private static func runQueryWithKVIWhole(
        _ qPlan: Plan, _ qLayer: Layer, _ kPlan: Plan, _ kLayer: KVILayer, _ x: MLXArray
    ) -> (MLXArray, [MLXArray])? {
        guard qPlan.again.isEmpty, kPlan.again.isEmpty, x.dtype == .bfloat16, x.shape == [1, qPlan.w, query.k] else { return nil }
        let r = qPlan.rows([x])
        guard r.count == 5,
            let qy = qPlan.product([r[0], r[1], r[2]] + qLayer.tables + [r[3], r[4]]).first
        else { return nil }
        let rk = [depends(input: r[0], dependencies: [qy]), r[1], r[2], r[3], r[4]]
        guard let ky = kPlan.applyWithRows(rk, x, kLayer.bank, kLayer.tables) else { return nil }
        return (qy, sliceKVI(ky))
    }

    private static func runQueryWithKVIApart(
        _ qPlan: Plan, _ qLayer: Layer, _ kPlan: Plan, _ kLayer: KVILayer, _ x: MLXArray, _ qBank: [MLXArray]
    ) -> [MLXArray]? {
        guard qPlan.again.count == 1, kPlan.again.count == 1, x.dtype == .bfloat16, x.shape == [1, qPlan.w, query.k] else { return nil }
        let r = qPlan.rows([x])
        guard r.count == 5 else { return nil }
        let qp = qPlan.product([r[0], r[1], r[2]] + qLayer.tables)
        guard qp.count == 2 else { return nil }
        let rk = [depends(input: r[0], dependencies: qp), r[1], r[2], r[3], r[4]]
        guard let ky = kPlan.applyWithRows(rk, x, kLayer.bank, kLayer.tables) else { return nil }
        let qWait = depends(inputs: qp, dependencies: [ky])
        guard let qy = qPlan.again[0]([qWait[0], qWait[1], r[4], r[3], x, qBank[1], qBank[2], qBank[0]]).first else { return nil }
        return [qy[0..., 0..., 0 ..< 4096], qy[0..., 0..., 4096 ..< 8192]] + sliceKVI(ky)
    }

    /// Prepare `SettledQ8.kvi` for all 10 QSA layers (reusing `query`'s `rows([x])`), bit-verified and raced against `KeyFragments`.
    static func prepareKVI(_ all: [Qwen4ExpAttention], besides: (Qwen4ExpAttention, Int) -> Beside?) {
        guard kvi.enabled, !all.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        let qState = lock.withLock { states[query.name] }
        guard let qState, !qState.plans.isEmpty else { return }
        let make = makeTables(kvi)
        var built = [(attn: Qwen4ExpAttention, qLayer: Layer, kLayer: KVILayer)]()
        for a in all {
            guard let qLin = a.qProj as? QuantizedLinear, let qLayer = qState.layers[ObjectIdentifier(qLin)],
                let kLin = a.kProj as? QuantizedLinear, let vLin = a.vProj as? QuantizedLinear,
                let iLin = a.indexer.denseKeyOnlyLinear() as? QuantizedLinear,
                let kb = kLin.biases, let vb = vLin.biases, let ib = iLin.biases,
                kLin.bits == 8, kLin.groupSize == 64, vLin.bits == 8, vLin.groupSize == 64,
                iLin.bits == 8, iLin.groupSize == 64,
                kLin.weight.shape == [512, 512], vLin.weight.shape == [512, 512], iLin.weight.shape == [128, 512]
            else { return }
            let w = contiguous(concatenated([kLin.weight, vLin.weight, iLin.weight], axis: 0))
            let s = contiguous(concatenated([kLin.scales, vLin.scales, iLin.scales], axis: 0))
            let b = contiguous(concatenated([kb, vb, ib], axis: 0))
            let inside = [s, b].map { v -> MLXArray in
                let sz: MLXArray = abs(v.asType(.float32))
                return ((sz .== 0) .|| ((sz .>= Float(0x1p-40)) .&& (sz .<= Float(256)))).all()
            }
            let t = make([w, s, b])
            guard t.count == 3, (try? checkedEval(t + inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return }
            built.append((a, qLayer, KVILayer(qLinear: qLin, bank: [w, s, b], tables: t)))
        }
        var wonPlans = [Int: Plan]()
        let widthsToTry = qState.plans.keys.sorted()
        for w in widthsToTry {
            guard let qPlan = qState.plans[w] else { continue }
            let isWhole = (w == small)
            let basePlan = makePlan(kvi, w: w)
            let kinds = probes(w: w, kvi)
            guard (try? checkedEval(kinds.map(\.x))) != nil else { continue }
            func runCand(_ kPlan: Plan, _ item: (attn: Qwen4ExpAttention, qLayer: Layer, kLayer: KVILayer), _ x: MLXArray) -> [MLXArray] {
                if isWhole {
                    guard let res = runQueryWithKVIWhole(qPlan, item.qLayer, kPlan, item.kLayer, x) else { return [] }
                    return [res.0] + res.1
                } else {
                    return runQueryWithKVIApart(qPlan, item.qLayer, kPlan, item.kLayer, x, item.qLayer.bank) ?? []
                }
            }
            func runRef(_ item: (attn: Qwen4ExpAttention, qLayer: Layer, kLayer: KVILayer), _ x: MLXArray) -> [MLXArray] {
                guard let beside = item.qLayer.beside[w] ?? besides(item.attn, w) else { return [] }
                if isWhole {
                    guard let res = qPlan.whole(x, item.qLayer.tables, beside) else { return [] }
                    return [res.0] + res.1
                } else {
                    return qPlan.query(x, item.qLayer.bank, item.qLayer.tables, beside) ?? []
                }
            }
            func exact(_ kPlan: Plan) -> Bool {
                for item in built {
                    guard (item.qLayer.beside[w] ?? besides(item.attn, w)) != nil else { return false }
                    var eq = [MLXArray]()
                    for kind in kinds {
                        let ref = runRef(item, kind.x), got = runCand(kPlan, item, kind.x)
                        guard !ref.isEmpty, ref.count == got.count else { return false }
                        eq += zip(ref, got).map(alike)
                    }
                    guard (try? checkedEval(eq)) != nil, eq.allSatisfy({ $0.item(Bool.self) }) else { return false }
                }
                return true
            }
            guard exact(basePlan) else {
                FileHandle.standardError.write(Data("[qwen4-settled-q8] QSA kvi \(w) rows: MISMATCH, fragment stays\n".utf8))
                continue
            }
            let xs = (0 ..< 2).map { i in contiguous((MLXRandom.normal([1, w, kvi.k], key: MLXRandom.key(UInt64(0x5351_7000 + w * 4 + i))) * Float(0.25)).asType(.bfloat16)) }
            let zero = MLXArray(Float(0)).asType(.bfloat16)
            guard (try? checkedEval(xs + [zero])) != nil else { continue }
            func racePair(_ cand: Plan, against other: Plan?) -> Bool {
                (try? Qwen4ExpKernelChoice.preferAlternative(
                    "settled QSA kvi \(w)" + (other.map { " \(cand.tiles) vs \($0.tiles)" } ?? ""),
                    outputs: 5 * 2, trials: 12, cutoff: other == nil ? 0.985 : 0.99
                ) { alt, t in
                    var out = [MLXArray](), last: MLXArray?
                    for j in 0 ..< 5 {
                        let item = built[(5 * t + j) % built.count]
                        let x = last.map { xs[j % 2] + $0[0, 0, 0] * zero } ?? xs[j % 2]
                        let y = alt ? runCand(cand, item, x) : (other.map { runCand($0, item, x) } ?? runRef(item, x))
                        guard let end = y.last else { return [] }
                        last = depends(input: end, dependencies: Array(y.dropLast()))
                        out += [y[0], last!]
                    }
                    return out
                }) ?? false
            }
            guard racePair(basePlan, against: nil) else {
                FileHandle.standardError.write(Data("[qwen4-settled-q8] QSA kvi \(w) rows: bit-exact, fragment kept\n".utf8))
                continue
            }
            var best = basePlan
            if !isWhole {
                var tiles: (rows: Int, side: Int)? = nil
                for group in extraTiles {
                    let alt = makePlan(kvi, w: w, group: group)
                    if exact(alt), racePair(alt, against: best) { best = alt; tiles = group }
                }
                if registers {
                    let alt = makePlan(kvi, w: w, group: tiles, registers: true)
                    if exact(alt), racePair(alt, against: best) { best = alt }
                }
            }
            wonPlans[w] = best
            FileHandle.standardError.write(Data("[qwen4-settled-q8] QSA kvi \(w) rows: bit-exact, serves in \(best.tiles)\n".utf8))
        }
        if !wonPlans.isEmpty {
            lock.withLock {
                kviLayers = Dictionary(uniqueKeysWithValues: built.map { (ObjectIdentifier($0.kLayer.qLinear), $0.kLayer) })
                kviPlans = wonPlans
            }
        }
    }

    // MARK: - Shared Expert Front (K=2048 -> N=1024, 40 MoE layers)

    struct SharedFrontLayer {
        let bank: [MLXArray]    // [1024, 512] uint32, [1024, 32] bf16, [1024, 32] bf16
        let tables: [MLXArray]  // cs, co, caps
    }

    struct SharedFrontPlan {
        let plan: Plan
        let epi: Launch
        let layers: [Bank.Key: SharedFrontLayer]
        var bound: SharedFrontLayer?

        func lookup(_ a: [MLXArray]) -> SharedFrontLayer? {
            guard a.count >= 6, let k = Bank.key(a[0], a[1], a[2]) else { return nil }
            return layers[k]
        }

        func prep(_ x: MLXArray) -> [MLXArray] { plan.rows([x]) }

        func apply(_ packed: [MLXArray], _ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? {
            guard packed.count == 5, let layer = bound ?? lookup(Array(a[1 ... 6])),
                let gu = plan.applyWithRows(packed, x, layer.bank, layer.tables)
            else { return nil }
            let out = epi([gu, x, a[7], a[8], a[9]])
            return out.count == 2 ? out : nil
        }
    }

    private static let sharedFrontEpiKernel: MLXFast.MLXFastKernel? = {
        guard let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_settled_shared_front_epi",
            inputNames: ["gu", "raw", "w_l", "s_l", "b_l"],
            outputNames: ["y", "yl"],
            source: """
                const uint row = threadgroup_position_in_grid.y;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const uint idx = sg * 32u + lane;
                const bfloat4 g = *(const device bfloat4*)(gu + row * 1024u + idx * 4u);
                const bfloat4 u = *(const device bfloat4*)(gu + row * 1024u + 512u + idx * 4u);
                const bfloat4 sv = bfloat4(
                    Qwen4SharedSigmoid()(g[0]), Qwen4SharedSigmoid()(g[1]),
                    Qwen4SharedSigmoid()(g[2]), Qwen4SharedSigmoid()(g[3]));
                const bfloat4 gv = g * sv;
                *(device bfloat4*)(y + row * 512u + idx * 4u) = gv * u;
                if (sg == 0u) {
                  float logit[4] = {};
                  qwen4_qmv_rows<bfloat, 8, 64, PPT2, 2048, 1>(
                      raw + row * 2048u, w_l, s_l, b_l, 0, lane, logit);
                  const float r = simd_sum(logit[0]);
                  if (lane == 0u) yl[row] = bfloat(r);
                }
                """,
            header: base,
            ensureRowContiguous: true)
    }()

    static func makeSharedFrontTables(_ blocks: [Qwen35SparseMoeBlock]) -> [Bank.Key: SharedFrontLayer]? {
        // The bound rests on it, as in `prepare`.
        guard sharedFront.enabled, Qwen4ExpAccelQ8.nearest32, !blocks.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
        let make = makeTables(sharedFront)
        var out = [Bank.Key: SharedFrontLayer]()
        for block in blocks {
            guard let g = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
                let u = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: 4),
                g.bits == 8, u.bits == 8, g.groupSize == 128, u.groupSize == 128,
                g.weight.shape == [512, 512], u.weight.shape == [512, 512],
                let key = Bank.key(g.weight, g.scales, g.biases)
            else { return nil }
            let gs64 = repeated(g.scales, count: 2, axis: 1)
            let gb64 = repeated(g.biases, count: 2, axis: 1)
            let us64 = repeated(u.scales, count: 2, axis: 1)
            let ub64 = repeated(u.biases, count: 2, axis: 1)
            let w = contiguous(concatenated([g.weight, u.weight], axis: 0))
            let s = contiguous(concatenated([gs64, us64], axis: 0))
            let b = contiguous(concatenated([gb64, ub64], axis: 0))
            let inside = [s, b].map { v -> MLXArray in
                let sz: MLXArray = abs(v.asType(.float32))
                return ((sz .== 0) .|| ((sz .>= Float(0x1p-40)) .&& (sz .<= Float(256)))).all()
            }
            let t = make([w, s, b])
            guard t.count == 3, (try? checkedEval(t + inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
            out[key] = SharedFrontLayer(bank: [w, s, b], tables: t)
        }
        return out
    }

    static func makeSharedFrontPlan(
        rows w: Int, layers: [Bank.Key: SharedFrontLayer], group: (rows: Int, side: Int)? = nil, registers: Bool = false
    ) -> SharedFrontPlan? {
        guard sharedFront.enabled, w == small || widths.contains(w), let epiK = sharedFrontEpiKernel else { return nil }
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let epi = epiK.prepare(
            template: [("PPT2", packs)],
            grid: (128, w, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, w, 512], [1, w, 1]], outputDTypes: [.bfloat16, .bfloat16])
        return SharedFrontPlan(plan: makePlan(sharedFront, w: w, group: group, registers: registers), epi: epi, layers: layers)
    }

    // MARK: - Shared Expert Down (K=512 -> N=2048, 40 MoE layers)

    struct SharedDownLayer {
        let bank: [MLXArray]    // [2048, 128] uint32, [2048, 8] bf16, [2048, 8] bf16
        let tables: [MLXArray]  // cs, co, caps
    }

    struct SharedDownPlan {
        let plan: Plan
        let layers: [Bank.Key: SharedDownLayer]
        var bound: SharedDownLayer?

        func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> SharedDownLayer? {
            guard let k = Bank.key(w, s, b) else { return nil }
            return layers[k]
        }

        func prep(_ x: MLXArray) -> [MLXArray] { plan.rows([x.reshaped([1, plan.w, 512])]) }

        func apply(_ packed: [MLXArray], _ x: MLXArray, _ a: [MLXArray]) -> MLXArray? {
            guard packed.count == 5, let layer = bound ?? lookup(a[1], a[2], a[3]),
                let y = plan.applyWithRows(packed, x.reshaped([1, plan.w, 512]), layer.bank, layer.tables)
            else { return nil }
            return y.reshaped([plan.w, 2048])
        }
    }

    static func makeSharedDownTables(_ blocks: [Qwen35SparseMoeBlock]) -> [Bank.Key: SharedDownLayer]? {
        // The bound rests on it, as in `prepare`.
        guard sharedDown.enabled, Qwen4ExpAccelQ8.nearest32, !blocks.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
        let make = makeTables(sharedDown)
        var out = [Bank.Key: SharedDownLayer]()
        for block in blocks {
            guard let d = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.downProj, rows: 4),
                d.bits == 8, d.groupSize == 128, d.weight.shape == [2048, 128],
                let key = Bank.key(d.weight, d.scales, d.biases)
            else { return nil }
            let s64 = contiguous(repeated(d.scales, count: 2, axis: 1))
            let b64 = contiguous(repeated(d.biases, count: 2, axis: 1))
            let inside = [s64, b64].map { v -> MLXArray in
                let sz: MLXArray = abs(v.asType(.float32))
                return ((sz .== 0) .|| ((sz .>= Float(0x1p-40)) .&& (sz .<= Float(256)))).all()
            }
            let t = make([d.weight, s64, b64])
            guard t.count == 3, (try? checkedEval(t + inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
            out[key] = SharedDownLayer(bank: [d.weight, s64, b64], tables: t)
        }
        return out
    }

    static func makeSharedDownPlan(
        rows w: Int, layers: [Bank.Key: SharedDownLayer], group: (rows: Int, side: Int)? = nil, registers: Bool = false
    ) -> SharedDownPlan? {
        guard sharedDown.enabled, w == small || widths.contains(w) else { return nil }
        return SharedDownPlan(plan: makePlan(sharedDown, w: w, group: group, registers: registers), layers: layers)
    }

}

// MARK: - The shared expert's gate and up, from `efd2b9fa` (Meganpark980320)

// The shared expert's gate and up projections (2048 -> 512 each, 8-bit, groups of 128) of a wide window on the GPU's matrix units, with the
// engine's bits, their activation and the gate logit in the same launch. The method is that of `Qwen4ExpSettledQ8`: a tile forms its outputs
// and a bound on the difference to the engine's order, and forms again, in that order, every output whose bf16 the bound does not settle.
// A tile of 16 outputs is eight gates and the same eight ups, so it holds both factors of its activations.
// Two launches, as before: the rows' pass takes the place of the present packing, the tiles that of the present product.
//
// The bound counts half a spacing for each loss of a sum on the units, so nothing here serves where they do not round to nearest (`nearest`).
//
// `DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP` (default `1`): `0` off, `1` on if it wins the race at load, `force` on without the race. `_104=0`, `_128=0`
// after the name: not at that width. Load log: `[qwen4-settled-gate-up]`.
enum Qwen4ExpSettledGateUp {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank
    /// By the gate's weight, scales and biases: codes, scales and biases, column factors.
    typealias Table = [Bank.Key: [MLXArray]]

    static let k = 2048, n = 1024
    static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP"] ?? "1").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = ["1", "on", "true", "yes", "force"].contains(mode)
    static let widths = [104, 128].filter { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP_\($0)") }
    /// The units round to nearest, in this product's shape too.
    static let nearest = Qwen4ExpAccelQ8.nearest32 && Qwen4ExpAccelQ8.checkNearest(16, 16, 32)

    struct Plan {
        let w: Int
        fileprivate let rows: Launch, product: Launch
        fileprivate let tables: Table

        func table(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> [MLXArray]? { Bank.key(w, s, b).flatMap { tables[$0] } }

        /// Activations [1, w, 512] and gate logits [1, w, 1]. `x`: what the rows' pass reads. `a`: the front's inputs, `x` first.
        /// `bound`: the layer's tables, looked up before a trace.
        func apply(_ x: MLXArray, _ a: [MLXArray], bound: [MLXArray]? = nil) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.size == w * k, a.count >= 10, let t = bound ?? table(a[1], a[2], a[3]), t.count == 3 else { return nil }
            let r = rows([x])
            guard r.count == 5 else { return nil }
            Qwen4ExpServedLog.note(.q8, "settled, shared expert's gate and up", (k, n, w))
            let y = product([r[0], r[1], r[2]] + t + [r[3], r[4], a[0], a[7], a[8], a[9]])
            return y.count == 2 ? y : nil
        }
    }

    static func makePlan(w: Int, tables: Table) -> Plan? {
        guard w % 8 == 0, let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        let across = (w + 15) / 16, padded = across * 16, packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: k, outputDim: 1, bits: 8)
        return Plan(
            w: w,
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_gate_up_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: rowsSource,
                header: "using namespace metal;\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", 16)], grid: (k / 8, padded, 1), threadGroup: (k / 8, 1, 1),
                outputShapes: [[padded * k], [padded * 32], [padded * 128], [padded * 256], [padded * 8]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: MLXFast.metalKernel(
                name: "qwen4_settled_gate_up_whole",
                inputNames: ["xp0", "gx0", "lim0", "cs", "co", "caps", "sp0", "wild0", "x", "w_l", "s_l", "b_l"], outputNames: ["act", "yl"],
                source: productSource,
                header: base + "\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                    + "using namespace metal;\nusing namespace mpp::tensor_ops;\n",
                ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("N", n), ("W", 16), ("ROWS", w), ("PACKS", packs)],
                grid: (128 * across, n / 16 + (w + 4 * across - 1) / (4 * across), 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, w, 512], [1, w, 1]], outputDTypes: [.bfloat16, .bfloat16]),
            tables: tables)
    }

    // MARK: Tables and checks, at load

    /// Codes less 128 in blocks, scale and bias of each group of 64, 64 column factors an output: 2.375 MiB a layer.
    static let tableBytes = n * k + n * 64 * 2 + n * 128 * 2

    /// Weight, scales and biases of one projection, if the shape is right and every scale and bias is 0 or in the range the bound needs.
    static func checked(_ linear: Linear, k: Int, n: Int) -> [MLXArray]? {
        guard let q = linear as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bits == 8, q.groupSize == 128, q.mode == .affine, q.bias == nil, q.weight.shape == [n, k / 4], q.weight.dtype == .uint32,
            q.scales.shape == [n, k / 128], q.scales.dtype == .bfloat16, let b = q.biases, b.shape == q.scales.shape, b.dtype == .bfloat16
        else { return nil }
        let inside = [q.scales, b].map { v -> MLXArray in
            let size: MLXArray = abs(v.asType(.float32))
            return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
        }
        guard (try? checkedEval(inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
        return [q.weight, q.scales, b]
    }

    /// Tables of all layers, one set for both widths; nil without room. `layers`: gate's, then up's weight, scales and biases.
    static func pack(_ layers: [[MLXArray]]) throws -> Table? {
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (layers.count + 4) * tableBytes <= cap / 10 * 8 else { return nil }
        let launch = MLXFast.metalKernel(
            name: "qwen4_settled_gate_up_tables", inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"], source: tableSource,
            header: "using namespace metal;\n#define COLUMN(o) ((((o) >> 4u) << 3u) + ((o) & 7u) + (((o) & 8u) << 6u))\n", ensureRowContiguous: true
        ).prepare(
            template: [("K", k)], grid: (32, n, 1), threadGroup: (32, 1, 1),
            outputShapes: [[n * k], [n * 64], [n * 128]], outputDTypes: [.int8, .bfloat16, .bfloat16])
        var out = Table()
        for a in layers {
            // Each group of 128 twice: the kernels count in groups of 64.
            let t = launch([
                concatenated([a[0], a[3]], axis: 0), repeated(concatenated([a[1], a[4]], axis: 0), count: 2, axis: 1),
                repeated(concatenated([a[2], a[5]], axis: 0), count: 2, axis: 1),
            ])
            guard t.count == 3, let key = Bank.key(a[0], a[1], a[2]) else { return nil }
            try checkedEval(t)
            out[key] = t
        }
        return out
    }

    /// The plan of one width if every layer gives the bits of the present pair on every kind of input; nil otherwise.
    /// `fronts`: each layer's front inputs without `x`: gate, up and gate logit, weight, scales and biases of each.
    static func plan(w: Int, fronts: [[MLXArray]], tables: Table, present: ([MLXArray]) -> [MLXArray]?) throws -> Plan? {
        guard let plan = makePlan(w: w, tables: tables) else { return nil }
        let kinds = probes(w: w, k: k)
        try checkedEval(kinds)
        for bank in fronts {
            for x in kinds {
                let a = [x] + bank
                guard let now = present(a), let next = plan.apply(x, a), now.count == 2 else { return nil }
                let equal = zip(now, next).map { same($0, $1) }
                try checkedEval(equal)
                guard equal.allSatisfy({ $0.item(Bool.self) }) else { return nil }
            }
        }
        return plan
    }

    /// Whether two bf16 arrays have the same bits, or NaN in the same places.
    static func same(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let u = a.reshaped([-1]), v = b.reshaped([-1])
        guard u.size == v.size, u.dtype == .bfloat16, v.dtype == .bfloat16 else { return MLXArray(false) }
        return ((u.view(dtype: .uint16) .== v.view(dtype: .uint16)) .|| (isNaN(u) .&& isNaN(v))).all()
    }

    /// Plain values, sizes spread over 2^24, sums that cancel, zeros of both signs with empty groups, level rows, and the ends of the range
    /// with infinities and NaN in some rows.
    static func probes(w: Int, k: Int) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5353_8000 + w * 16 + i))) }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5353_C000 + w * 16 + i))) }
        let spread: MLXArray = exp(pick(0, [1, w, k]) * Float(16.6) - Float(11))
        let half: MLXArray = normal(2).reshaped([1, w, k / 2, 2])[0..., 0..., 0..., 0 ..< 1]
        let nudge: MLXArray = which(pick(1, [1, w, k / 2, 1]) .< Float(0.1), Float(-1.0078125), Float(-1))
        let cancel: MLXArray = concatenated([half, half * nudge], axis: 3).reshaped([1, w, k])
        let empty: MLXArray = repeated(which(pick(2, [1, w, k / 64]) .< Float(0.3), Float(0), Float(1)), count: 64, axis: 2)
        let zeros: MLXArray = which(pick(3, [1, w, k]) .< Float(0.5), Float(0), normal(3)) * empty * which(pick(4, [1, w, k]) .< Float(0.5), Float(-1), Float(1))
        let level: MLXArray = broadcast(normal(5)[0..., 0..., 0 ..< 1], to: [1, w, k])
        var ends = (normal(4) * Float(0.25)).asType(.bfloat16)
        let chosen: MLXArray = pick(6, [1, w, k]) + which(pick(7, [1, w, 1]) .< Float(0.5), Float(1), Float(0))
        for (i, bits) in ([0x0001, 0x0080, 0x8D00, 0x5D80, 0xFB00, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0] as [UInt16]).enumerated() {
            let row: MLXArray = (MLXArray(0 ..< Int32(w)).reshaped([1, w, 1]) % 8) .== Int32(i % 8)
            let here: MLXArray = (chosen .>= Float(i) * Float(4e-3)) .&& (chosen .< Float(i + 1) * Float(4e-3))
            ends = which(i < 5 ? here : here .&& row, MLXArray([bits]).view(dtype: .bfloat16), ends)
        }
        return [normal(0) * Float(0.25), normal(1) * spread, cancel, zeros, level, ends].map { contiguous($0.asType(.bfloat16)) }
    }

    static func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-gate-up] \(text)\n".utf8)) }

    // MARK: Metal

    static let tableSource = #"""
const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u;
constexpr uint G = uint(K / 64), LS = G;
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
// up to the next bf16, after a margin for the FP32 steps above
#define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
const uint to = ((n >> 5u) * 4u + (g & 3u)) * 32u * LS + j * LS + (g >> 2u);
caps[to] = UP16(sqrt(square));
caps[to + G / 4u] = UP16(fabs(s));
const float shifted = fabs(fma(s, 128.0f, b));
caps[to + G / 2u] = UP16(fabs(b));
caps[to + 3u * G / 4u] = UP16(shifted);
"""#

    static let rowsSource = #"""
const uint lane = thread_index_in_simdgroup;
const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u, g = j >> 3u, o = j & 7u;
constexpr uint G = uint(K / 64), LS = G;
const uint block = m / uint(R), t = m % uint(R);
const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u);
*(device uint4*)(xp + (block * G + g) * uint(64 * R) + (o / 4u) * uint(32 * R) + t * 32u + (o % 4u) * 8u) = raw;
// the engine's octet sum
const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w, s5 = s4 + b.x, s6 = s5 + b.y, s7 = s6 + b.z, s = s7 + b.w;
sp[m * uint(K / 8) + j] = s;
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
#define LOSET(side, unit) ((side) >= 16777216.0f * UNIT(unit) ? (side) : 0.0f)
float pre = LOSES(max(p2, n2), u2) + LOSES(max(p3, n3), u3) + LOSES(max(p4, n4), u4) + LOSES(max(p5, n5), u5)
  + LOSES(max(p6, n6), u6) + LOSES(max(p7, n7), u7) + LOSES(max(p8, n8), u8);
float walk = LOSET(max(p2, n2), u2) + LOSET(max(p3, n3), u3) + LOSET(max(p4, n4), u4) + LOSET(max(p5, n5), u5)
  + LOSET(max(p6, n6), u6) + LOSET(max(p7, n7), u7) + LOSET(max(p8, n8), u8);
#define SUM8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
#define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
float mass = p8 + n8, along = fabs(s), total = s, square = dot(a, a) + dot(b, b);
uint fine = u8;
// An octet's product is in every lane sum from its step on, but for the first (added to 0), in its own rounding and in two levels
// of the tree. The levels above are counted in the product.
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
SUM8(mass) SUM8(along) SUM8(total) SUM8(square) SUM8(ao) SUM8(pre) SUM8(walk) LOW8(fine)
// The matrix units, in any order: a rounding at spacing v uses up a value that is no multiple of v and loses v / 2 at most.
// 2^eh: half the largest spacing that sums up to 128 half_mass can have, in units of 2^-24; all smaller ones count once more.
const uint eh = (as_type<uint>(half_mass * (128.0f + 0x1p-3f)) >> 23u);
const uint4 hu = select(uint4(0u), uint4(1u), cu + 16u < eh) + select(uint4(0u), uint4(1u), cu + 17u < eh);
const uint4 hw = select(uint4(0u), uint4(1u), cw + 16u < eh) + select(uint4(0u), uint4(1u), cw + 17u < eh);
const float off = float(hu.x + hu.y + hu.z + hu.w + hw.x + hw.y + hw.z + hw.w);
float cost = off == 0.0f ? 0.0f : off * as_type<float>(eh << 23u);
SUM8(cost)
if (o == 0u) {
  #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
  const bool whole = mass < 16777216.0f * UNIT(fine);
  const float bias = 2.0f * fabs(total) + fabs(half_sum) + 0x1p-18f * half_mass + (whole ? 0.0f : 3.0f * along + walk);
  device bfloat* to = lim + block * uint(4 * R) * G + (g & 3u) * uint(R) * LS + t * LS + (g >> 2u);
  to[0] = UP16(sqrt(ao) + (sqrt(half_square) + 0x1p-60f));
  to[G / 4u] = UP16(255.0f * pre + cost);
  to[G / 2u] = UP16(along + walk);
  to[3u * G / 4u] = UP16(bias);
  gx[(block * G + g) * uint(R) + t] = total;
}
const bool odd = simd_any(!inside);
if (lane == 0u) wild[m * uint(K / 256) + i] = odd ? 1 : 0;
"""#

    static let productSource = #"""
// Threadgroups past the last tile form the shared expert's gate logits as they are formed now, a row a SIMD group.
if (threadgroup_position_in_grid.y >= uint(N) / 16u) {
  const uint token = ((threadgroup_position_in_grid.y - uint(N) / 16u) * ((uint(ROWS) + 15u) / 16u) + threadgroup_position_in_grid.x) * 4u + simdgroup_index_in_threadgroup;
  if (token < uint(ROWS)) {
    float logit[4] = {};
    qwen4_qmv_rows<bfloat, 8, 64, PACKS, 2048, 1>(x + token * 2048u, w_l, s_l, b_l, 0, thread_index_in_simdgroup, logit);
    const float r = simd_sum(logit[0]);
    if (thread_index_in_simdgroup == 0u) yl[token] = bfloat(r);
  }
  return;
}
const uint r0=16u*threadgroup_position_in_grid.x;
auto xp=xp0+r0*2048u;
auto gx=gx0+r0*32u;
auto lim=lim0+r0*128u;
auto sp=sp0+r0*256u;
auto wild=wild0+r0*8u;
const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, nt = threadgroup_position_in_grid.y;
constexpr uint C = uint(W) / 8u, G = uint(K / 64), LS = G, P = uint(K / 256), Words = uint(W) / 2u;
const uint block = nt >> 1u, j0 = (nt & 1u) * 16u;
constexpr auto desc = matmul2d_descriptor(W, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
using AT = tensor<device bfloat, extents<int32_t, 32, W>, tensor_inline>;
using YT = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
#define ALL _Pragma("clang loop unroll(full)")
#define EACH ALL for (uint c = 0; c < C; ++c)
ushort ni[C], mi[C];
float4 run[C], tot[C];      // sizes of the running sums, and the node's value
float most[C];      // 3 x the largest of a vector's four running sums, added up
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
  #define RUN(h) { \
    AT as(const_cast<device bfloat*>(xp) + g * uint(64 * W) + (h) * uint(32 * W), extents<int32_t, 32, W>()); \
    YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u + j0 * 32u, extents<int32_t, 32, 16>()); \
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
  EACH tot[c] = fma(FOUR(d), s[c], tot[c]);
  RUN(1u)
  EACH {
    tot[c] = fma(gm[c], bp[c], fma(FOUR(d), s[c], tot[c]));
    const float4 z = fabs(tot[c]);
    most[c] = fma(max(max(z.x, z.y), max(z.z, z.w)), 3.0f, most[c]);
  }
}
{
  // this node's part of row factors x column factors
  using LT = tensor<device bfloat, extents<int32_t, int(LS), W>, tensor_inline>;
  using ZT = tensor<device bfloat, extents<int32_t, int(LS), 16>, tensor_inline>;
  LT l0(const_cast<device bfloat*>(lim) + p * uint(W) * LS, extents<int32_t, int(LS), W>());
  ZT z0(const_cast<device bfloat*>(caps) + (block * 4u + p) * 32u * LS + j0 * LS, extents<int32_t, int(LS), 16>());
  constexpr auto small = matmul2d_descriptor(W, 16, int(LS), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<small, execution_simdgroup> bop;
  auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
  bop.run(l0, z0, e);
  EACH {
    // Both products must place their results alike and four outputs of a row together; if not, everything is open.
    bool alike = true;
    ALL for (uint16_t j = 0; j < 4; ++j) {
      const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
      alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
    }
    run[c] = most[c] + (alike ? 0.0f : INFINITY) + fabs(tot[c]) + FOUR(e);
  }
}
// The first SIMD group adds the nodes as the engine does and marks the open outputs: bit 16 m + n of the tile.
threadgroup float4 value[4 * C * 32], size[4 * C * 32];
threadgroup uint marked[Words];
threadgroup bfloat4 formed[4 * uint(W)];
EACH {
  value[(p * C + c) * 32u + lane] = tot[c];
  size[(p * C + c) * 32u + lane] = run[c];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (p == 0u) {
  uint bits[Words];
  ALL for (uint j = 0; j < Words; ++j) bits[j] = 0u;
  EACH {
    #define NODE(of, q) of[((q) * C + c) * 32u + lane]
    const float4 l = tot[c] + NODE(value, 1u), h = NODE(value, 2u) + NODE(value, 3u), v = l + h;
    const float4 all = run[c] + NODE(size, 1u) + NODE(size, 2u) + NODE(size, 3u) + 2.0f * (fabs(l) + fabs(h));
    formed[uint(mi[c]) * 4u + ni[c] / 4u] = bfloat4(v);
    const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-6f));
    const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
    const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
    const uint at = uint(mi[c]) * 16u + ni[c], four = (bit.x | bit.y | bit.z | bit.w) << (at & 31u);
    ALL for (uint j = 0; j < Words; ++j) bits[j] |= j == (at >> 5u) ? four : 0u;
  }
  ALL for (uint j = 0; j < Words; ++j) {
    const uint all = simd_or(bits[j]);
    if (lane == j) marked[j] = all;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint turn = 0u;
const uint half_block = ((lane >> 2u) & 1u) * 32u, column = (lane & 3u) * 8u;
_Pragma("clang loop unroll(disable)")
for(uint word=0;word<Words && r0+2u*word<uint(ROWS);++word){
  uint wordBits=simd_broadcast_first(marked[word]);
  _Pragma("clang loop unroll(disable)")
  while(wordBits!=0u) {
    const uint at = word * 32u + ctz(wordBits), m = at >> 4u, n = at & 15u;
    wordBits &= wordBits - 1u;
    if ((turn++ & 3u) != p) continue;
    // a value outside 2^-93 ... 2^60: codes are then read as they are
    const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
    uint2 ww[P];
    uint4 xw[P];
    float s1[P], b1[P], sm[P], sum = 0.0f;
    ALL for (uint i = 0; i < P; ++i) {
      const uint g = 4u * i + (lane >> 3u), wb = block * G + g;
      ww[i] = *(const device uint2*)(cs + (wb * 64u + half_block + j0 + n) * 32u + column) ^ 0x80808080u;
      xw[i] = *(const device uint4*)(xp + (g * uint(2 * W) + (half_block >> 5u) * uint(W) + m) * 32u + column);
      s1[i] = float(co[wb * 64u + j0 + n]);
      b1[i] = float(co[wb * 64u + 32u + j0 + n]);
      sm[i] = sp[m * uint(K / 8) + i * 32u + lane];
    }
    #define FORM(STEP) ALL for (uint i = 0; i < P; ++i) { \
      const uint a = i; \
      const uint2 wv = ww[i]; \
      const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \
      STEP }
    #define CHAIN(c0, c1, c2, c3, c4, c5, c6, c7) \
      float r = e.x * c0; r = fma(e.y, c1, r); r = fma(e.z, c2, r); r = fma(e.w, c3, r); \
      r = fma(f.x, c4, r); r = fma(f.y, c5, r); r = fma(f.z, c6, r); r = fma(f.w, c7, r);
    // A code byte as the low bits of a half is c 2^-24, exact, and the scale takes the 2^24 back.
    #define SMALL \
      const uint2 ev = wv & 0x00FF00FFu, od = (wv >> 8u) & 0x00FF00FFu; \
      const half2 h0 = as_type<half2>(ev.x), h1 = as_type<half2>(od.x), h2 = as_type<half2>(ev.y), h3 = as_type<half2>(od.y); \
      CHAIN(float(h0.x), float(h1.x), float(h0.y), float(h1.y), float(h2.x), float(h3.x), float(h2.y), float(h3.y)) \
      sum += fma(s1[a] * 0x1p24f, r, sm[i] * b1[a]);
    #define PLAIN \
      const float4 c = float4(as_type<uchar4>(wv.x)), d = float4(as_type<uchar4>(wv.y)); \
      CHAIN(c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w) \
      sum += fma(s1[a], r, sm[i] * b1[a]);
    if (!odd) FORM(SMALL) else FORM(PLAIN)
    ALL for (ushort j = 1; j < 32; j *= 2) sum += simd_shuffle_xor(sum, j);
    if (lane == 0u) ((threadgroup bfloat*)formed)[m * 16u + n] = bfloat(sum);
  }
}
// Both factors of every activation are settled or formed again by now.
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint me = p * 32u + lane, m = me >> 3u, c = me & 7u;
if (r0 + m < uint(ROWS)) {
  const threadgroup bfloat* both = (const threadgroup bfloat*)formed + m * 16u;
  const bfloat gate = both[c], open = bfloat(Qwen4SharedSigmoid()(gate)), half_way = gate * open;
  act[(r0 + m) * 512u + nt * 8u + c] = half_way * both[8u + c];
}
"""#
}
