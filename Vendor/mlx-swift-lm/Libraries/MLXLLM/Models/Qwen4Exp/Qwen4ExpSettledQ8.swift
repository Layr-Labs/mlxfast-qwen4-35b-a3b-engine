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
// At 104 and 128 rows an output y is read only by the next mixer, as h + y j on its four streams. An output whose two ends v - D and v + D give
// the same bits there needs no second pass either (`Reader`): about 60 % of the open ones. y itself may then be any value between the two
// ends, far from the engine's where all four gains are near 0; h + y j has the engine's bits. That h + y j follows y in one direction is
// proved; that nothing else reads y was seen in a trace of real rounds, and `Qwen4ExpDecoderLayer` hands h and j over only where its code
// has no other reader. `DARKBLOOM_QWEN4_SETTLED_READER_GDN=0`, `DARKBLOOM_QWEN4_SETTLED_READER_ATTENTION=0`: off.
//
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
    /// The query's outputs, then the attention's keys, values and index keys as more columns of its product, in place of the launch beside it.
    /// Its second pass reads four banks and fills four arrays. The tables follow each other, so the query's plans take the first part of them.
    /// Races against the query's plan at 104 and 128 rows. `DARKBLOOM_QWEN4_SETTLED_QUERY_KEYS=0`: no.
    static let joint = Shape(
        name: "query with keys", k: 2048, n: query.n + keyColumns.reduce(0, +), label: "_joint", join: query.join, tiles: query.tiles, column: query.column,
        passes: [0 ..< 292], together: 1, lists: [256], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY_KEYS"))
    private static let keyColumns = [512, 512, 128]

    // MARK: The reader of an output

    /// What the next mixer makes of an output projection's y: h + y j on four streams. Only the decoder layer sets it, for its one projection,
    /// and only where that mixer is y's one reader.
    struct Reader: @unchecked Sendable {
        let linear: ObjectIdentifier
        let hyper: MLXArray, gains: MLXArray  // h [1, W, 4 x 2048] and j [1, W, 4], the very arrays the mixer gets

        /// nil: the switch is off, or not the shapes of a wide window.
        init?(_ linear: Linear?, recurrent: Bool, hyper: MLXArray, gains: MLXArray) {
            guard recurrent ? Self.recurrent : Self.attention, let linear, hyper.ndim == 3, widths.contains(hyper.dim(1)), hyper.dim(0) == 1,
                hyper.dim(2) == 4 * output.n, gains.shape == [1, hyper.dim(1), 4], hyper.dtype == .bfloat16, gains.dtype == .bfloat16 else { return nil }
            (self.linear, self.hyper, self.gains) = (ObjectIdentifier(linear), hyper, gains)
        }
        static let recurrent = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_READER_GDN")
        static let attention = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_READER_ATTENTION")
    }
    @TaskLocal static var reader: Reader?

    // MARK: Launches of one width

    /// Rows, product with its bound, open outputs again. `again` empty: the product's launch does that too.
    struct Plan {
        let shape: Shape, w: Int
        let tiles: String
        fileprivate let group: (rows: Int, side: Int)?, registers: Bool
        /// Its product takes h and j as well and settles by them.
        let reads: Bool
        fileprivate let rows: Launch, product: Launch, again: [Launch]
        var inParts: Bool { again.count == 2 }

        /// What the passes read: v and the open outputs, rows out of range, octet sums. `beside`: as in `Qwen4ExpAccelQ8.Plan.together`.
        private func start(
            _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside? = nil, reader: Reader? = nil
        ) -> (read: [MLXArray], beside: [MLXArray])? {
            guard x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3, reads == (reader != nil),
                reader.map({ $0.hyper.dim(1) == w }) ?? true else { return nil }
            var r = rows([x])  // blocks, group sums, row factors, octet sums, rows out of range
            guard r.count == 5 else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            var p = product([r[0], r[1], r[2]] + tables + (reader.map { [$0.hyper, $0.gains] } ?? [])), second = [MLXArray]()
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

        /// The whole projection in one array. `bank`: weight, scales, biases. `tables`: as `makeTables` returns them.
        func callAsFunction(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], reader: Reader? = nil) -> MLXArray? {
            if again.isEmpty { return whole(x, tables)?.y }
            guard again.count == 1, let p = start(x, bank, tables, reader: reader)?.read else { return nil }
            return pass(0, p, x, bank)
        }

        /// How many outputs the product leaves open.
        func open(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], reader: Reader? = nil) -> MLXArray? {
            guard let marks = start(x, bank, tables, reader: reader)?.read[1] else { return nil }
            let bits: MLXArray = (marks.expandedDimensions(axis: 2) >> MLXArray((0 ..< 32).map { UInt32($0) })) & MLXArray(UInt32(1))
            return bits.sum()
        }

        /// The one launch of 24 rows behind its rows pass, with others beside the two.
        func whole(_ x: MLXArray, _ tables: [MLXArray], _ beside: Beside? = nil) -> (y: MLXArray, beside: [MLXArray])? {
            guard again.isEmpty, x.dtype == .bfloat16, x.shape == [1, w, shape.k], tables.count == 3 else { return nil }
            var r = rows([x])
            guard r.count == 5 else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            guard let y = product([r[0], r[1], r[2]] + tables + [r[3], r[4]]).first else { return nil }
            guard let beside else { return (y, []) }
            guard !first.isEmpty else { return nil }
            let second = beside.second(depends(inputs: first, dependencies: [y]))
            return second.isEmpty ? nil : (y, second)
        }

        /// The attention query, its gate, then what `beside` makes, or the same three from this product. `keys`: their banks, for `joint`.
        func query(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside, keys: [MLXArray]) -> [MLXArray]? {
            let half = Qwen4ExpSettledQ8.query.n / 2
            if shape.n == joint.n {
                guard again.count == 1, keys.count == 9, let p = start(x, bank, tables)?.read else { return nil }
                let y = again[0](p + [x, bank[1], bank[2], bank[0]] + keys)
                return y.count == 4 ? [y[0][0..., 0..., 0 ..< half], y[0][0..., 0..., half...]] + y[1...] : nil
            }
            guard again.count == 1, let p = start(x, bank, tables, beside), let y = pass(0, p.read, x, bank) else { return nil }
            return [y[0..., 0..., 0 ..< half], y[0..., 0..., half...]] + p.beside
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

    static func makePlan(_ shape: Shape, w: Int, group: (rows: Int, side: Int)? = nil, registers: Bool = false, reads: Bool = false) -> Plan {
        let (k, n, groups) = (shape.k, shape.n, shape.groups), bound = [("JOIN", shape.join)], tiles = group?.rows ?? shape.tiles[w] ?? 2, side = group?.side ?? 1
        let one = w == small, block = one ? w : 16, blocks = (w + block - 1) / block, rows = blocks * block
        let plain = "using namespace metal;\n", columns = "#define COLUMN(o) \(shape.column)\n"
        let template = [("K", k), ("N", n), ("W", w)], joined = n == joint.n
        return Plan(
            shape: shape, w: w, tiles: "\(16 * tiles)x\(32 * side)" + (registers ? " in registers" : ""), group: group, registers: registers, reads: reads,
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: rowsSource,
                header: plain, ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", block)] + bound, grid: (k / 8, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows * k], [rows * groups], [rows * shape.factors], [w, k / 8], [rows, k / 256]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: one ? MLXFast.metalKernel(
                name: "qwen4_settled_whole", inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "sp", "wild"], outputNames: ["y"],
                source: wholeSource, header: matrixHeader + columns, ensureRowContiguous: true
            ).prepare(
                template: template + bound, grid: (128, n / 16, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16]) : MLXFast.metalKernel(
                name: "qwen4_settled_product" + (registers ? "_registers" : "") + (reads ? "_read" : ""),
                inputNames: ["xp", "gx", "lim", "cs", "co", "caps"] + (reads ? ["hyper", "gains"] : []), outputNames: ["y", "opened"],
                source: productSource, header: matrixHeader + "#define REGISTERS \(registers ? 1 : 0)\n#define READS \(reads ? 1 : 0)\n",
                ensureRowContiguous: true
            ).prepare(
                template: template + bound + [("TILES", tiles), ("SIDE", side), ("BLOCKS", blocks)],
                grid: (side == 1 ? 32 * blocks : 32 * tiles * side * ((blocks + tiles - 1) / tiles), n / 32 / side, 1), threadGroup: (32 * tiles * side, 1, 1),
                outputShapes: [[1, w, n], [w, n / 32]], outputDTypes: [.bfloat16, .uint32]),
            again: (one ? [] : Array(zip(shape.passes, shape.lists))).map { words, span in
                let part = template + [("FIRST", words.lowerBound), ("WORDS", words.count)], listed = span > 0
                return MLXFast.metalKernel(
                    name: "qwen4_settled_again" + (listed ? "_list" : "") + shape.label,
                    inputNames: ["y1", "open", "wild", "sp", "x"] + (joined ? ["qs", "qb", "qw", "ks", "kb", "kw", "vs", "vb", "vw", "is", "ib", "iw"] : ["sc", "bi", "codes"]),
                    outputNames: joined ? ["query", "keys", "values", "index_keys"] : ["y"],
                    source: joined ? jointSource + againListSource : listed ? againListSource : againSource,
                    header: plain + columns + "#define TURNS \(turns ? 1 : 0)\n" + (joined ? jointPlaces : onePlace), ensureRowContiguous: true
                ).prepare(
                    template: listed ? part + [("SPAN", span)] : part,
                    grid: listed ? (128 * w * ((words.count * 32 + span - 1) / span), 1, 1) : (16 * words.count, w, 1),
                    threadGroup: listed ? (128, 1, 1) : (32, shape.together, 1),
                    outputShapes: joined ? ([query.n] + keyColumns).map { [1, w, $0] } : [[1, w, words.count * 32]],
                    outputDTypes: Array(repeating: .bfloat16, count: joined ? 4 : 1))
            })
    }

    // MARK: Tables, once a layer

    /// `columns`: of a bank with that many outputs in their own order, for `joint`.
    static func makeTables(_ shape: Shape, columns: Int? = nil) -> Launch {
        let (k, n, groups) = (shape.k, columns ?? shape.n, shape.groups)
        return MLXFast.metalKernel(
            name: "qwen4_settled_tables" + (columns == nil ? shape.label : joint.label), inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"],
            source: tableSource, header: "using namespace metal;\n#define COLUMN(o) \(columns == nil ? shape.column : "(o)")\n", ensureRowContiguous: true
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
        var keys = [MLXArray]()  // for `joint`: scales, biases and weight of the keys, the values and the index keys
    }
    private struct State {
        var layers = [ObjectIdentifier: Layer]()
        var plans = [Int: Plan]()  // by width; absent: the present kernel serves
        var reading = [Int: Plan]()  // the outputs' with their reader; absent: `plans` serves
        var stream: StreamOrDevice?
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var states = [String: State]()  // by shape

    static func reset() { lock.withLock { states.removeAll() } }

    private static func find(_ shape: Shape, _ q: QuantizedLinear, _ biases: MLXArray, _ w: Int, reads: Bool = false) -> (Layer, Plan)? {
        guard let (layer, plan) = lock.withLock({ () -> (Layer, Plan)? in
            guard let state = states[shape.name], let plan = (reads ? state.reading : state.plans)[w], let layer = state.layers[ObjectIdentifier(q)],
                state.stream == .default else { return nil }
            return (layer, plan)
        }) else { return nil }
        // As in `Qwen4ExpAccelQ8.find`: inside a compiled trace the parameters have no identity and the layer alone is trusted.
        if let id = Bank.key(q.weight, q.scales, biases), id != layer.key { return nil }
        return (layer, plan)
    }

    /// An output projection, or the input or the query at 24 rows. nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        if let reader, reader.linear == ObjectIdentifier(q), k == output.k, n == output.n, let (layer, plan) = find(output, q, biases, x.dim(1), reads: true),
            let y = plan(x, [q.weight, q.scales, biases], layer.tables, reader: reader)
        {
            Qwen4ExpServedLog.note(.q8, layer.summed ? "settled by its reader, GDN" : "settled by its reader, attention", (k, n, x.dim(1)))
            return y
        }
        guard let shape = [output, input, query].first(where: { $0.k == k && $0.n == n }),
            shape.name != query.name || x.dim(1) == small, let (layer, plan) = find(shape, q, biases, x.dim(1)),
            !plan.inParts, let y = plan(x, [q.weight, q.scales, biases], layer.tables) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled", (k, n, x.dim(1)))
        return y
    }

    /// The query at 24 rows with the launches for the keys beside it, or nil: `Qwen4ExpAccelQ8.serve` goes on.
    static func smallQuery(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, beside: Beside) -> (MLXArray, [MLXArray])? {
        guard smallQueryBeside, x.dim(1) == small, let (layer, plan) = find(query, q, biases, small), let y = plan.whole(x, layer.tables, beside) else { return nil }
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
        guard let (layer, plan) = find(query, q, biases, x.dim(1)),
            let y = plan.query(x, [q.weight, q.scales, biases], layer.tables, beside, keys: layer.keys) else { return nil }
        Qwen4ExpServedLog.note(.q8, plan.shape.n == joint.n ? "settled, query, gate and keys" : "settled, query and gate", (query.k, plan.shape.n, x.dim(1)))
        return (Array(y[..<2]), Array(y[2...]))
    }

    /// For `Qwen4ExpFirstUse`: every launch that serves, once on every layer, so that a request is not the first to read a layer's tables
    /// since the load checks. One layer at a time, so that the next one takes its buffers. Returns the last layer's results.
    static func firstUse() -> [MLXArray] {
        lock.withLock { states }.values.flatMap { now in
            now.reading.values.compactMap { plan -> MLXArray? in  // the tables' pages follow below
                guard let layer = now.layers.values.first else { return nil }
                let x = MLXArray.zeros([1, plan.w, plan.shape.k], dtype: .bfloat16), h = MLXArray.zeros([1, plan.w, 4 * plan.shape.n], dtype: .bfloat16)
                return Reader(layer.linear, recurrent: Reader.recurrent, hyper: h, gains: h[0..., 0..., 0 ..< 4]).flatMap { plan(x, layer.bank, layer.tables, reader: $0) }
            } + now.plans.values.flatMap { plan -> [MLXArray] in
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
        if Reader.recurrent || Reader.attention {
            prepareReading(all.compactMap { ($0.linearAttn?.outProj ?? $0.selfAttn?.oProj) as? QuantizedLinear }, all.map(\.mlpHyperConnection))
        }
        if smallQueryEnabled { prepare(query, all.compactMap { $0.selfAttn?.qProj }, only: small) }
    }

    /// The same for the fused input projections against the parts of `Qwen4ExpAccelQ8.apart`. `prepareParts` calls it before it compares
    /// the parts that serve through the whole step.
    static func prepareInputs(_ linears: [Linear]) { prepare(input, linears) }

    /// The same for the attention queries, each with the launches beside it by width, against `Qwen4ExpAccelQ8.queryApart`.
    /// `keys`: the projections those launches serve, for `joint`.
    static func prepareQueries(_ all: [(linear: Linear, beside: [Int: Beside], keys: [Linear])]) {
        prepare(query, all.map(\.linear), besides: all.map(\.beside), keys: all.map(\.keys))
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
    private static func prepare(_ shape: Shape, _ linears: [Linear], summed: [Bool]? = nil, besides: [[Int: Beside]] = [], keys: [[Linear]] = [], only: Int? = nil) {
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
        func fits(_ shape: Shape) -> Bool { Memory.activeMemory + (banks.count + 4) * shape.tableBytes <= cap / 10 * 8 }
        // The banks for `joint`, by layer; empty: off, no room, or one of them has another shape or range.
        var others = !joint.enabled ? [] : keys.compactMap { three -> [[MLXArray]]? in
            let made = zip(three, keyColumns).compactMap { linear, n in (linear as? QuantizedLinear).flatMap { checked(shape, $0, columns: n) } }
            return made.count == keyColumns.count ? made : nil
        }
        if others.count != banks.count || !fits(joint) { others = [] }
        let held = before.map { state in banks.compactMap { state.layers[ObjectIdentifier($0.0)] } } ?? []
        guard before == nil || held.count == banks.count else { return say("other layers serve") }
        guard before != nil || fits(shape) else { return say("no room") }

        let made: [Layer]? = before != nil ? held : (try? withError { fault -> [Layer] in
            let launch = makeTables(shape), more = others.isEmpty ? [] : keyColumns.map { makeTables(shape, columns: $0) }
            var layers = [Layer]()
            for (i, (q, bank)) in banks.enumerated() {
                var tables = launch(bank)
                if !others.isEmpty {
                    let parts = [tables] + zip(more, others[i]).map { $0($1) }
                    guard parts.allSatisfy({ $0.count == 3 }) else { return [] }
                    tables = (0 ..< 3).map { j in contiguous(concatenated(parts.map { $0[j] }, axis: 0)) }
                }
                guard tables.count == 3, let key = Bank.key(bank[0], bank[1], bank[2]) else { return [] }
                try checkedEval(tables)
                layers.append(Layer(
                    linear: q, key: key, bank: bank, tables: tables, summed: summed?[i] ?? false, beside: besides.isEmpty ? [:] : besides[i],
                    keys: others.isEmpty ? [] : others[i].flatMap { [$0[1], $0[2], $0[0]] }))
            }
            try fault.check()
            return layers
        })
        guard let layers = made, layers.count == banks.count else { return say("no tables") }

        var plans = [Int: Plan]()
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
            if faster == true, !others.isEmpty {
                let one = makePlan(joint, w: w), wrong = attempt { try difference(one, layers) ?? "" }
                let wins = wrong == "" ? attempt { try race(one, layers, against: plan) } : nil
                if wins == true { plans[w] = one }
                say("W=\(w), the keys in the product: " + (wrong == "" ? "bit-exact on \(layers.count) layers" : wrong ?? "a launch failed")
                    + (wins == true ? ", serves" : ", they stay beside it"))
            }
            say("W=\(w): " + (differs == "" ? "bit-exact on \(layers.count) layers" : differs ?? "a launch failed")
                + (faster == true ? ", serves" + (w == small ? "" : " in \(plan.tiles)") : ", present kernel stays"))
        }
        guard !plans.isEmpty else { return }
        if before != nil {
            lock.withLock { for (w, plan) in plans { states[shape.name]?.plans[w] = plan } }
            return
        }
        lock.withLock {
            states[shape.name] = State(
                layers: Dictionary(uniqueKeysWithValues: layers.map { (ObjectIdentifier($0.linear), $0) }), plans: plans, stream: .default)
        }
        say("tables \((layers.count * (others.isEmpty ? shape : joint).tableBytes) >> 20) MiB")
    }

    /// The outputs settled by their reader, on the tiles that serve: every layer whose switch is on, then the time. `mixers`: the readers.
    private static func prepareReading(_ linears: [QuantizedLinear], _ mixers: [Qwen4ExpGatedResidual]) {
        guard linears.count == mixers.count, let state = lock.withLock({ states[output.name] }) else { return }
        let all = zip(linears, mixers).compactMap { q, mixer -> (layer: Layer, mixer: Qwen4ExpGatedResidual)? in
            state.layers[ObjectIdentifier(q)].flatMap { ($0.summed ? Reader.recurrent : Reader.attention) ? ($0, mixer) : nil }
        }
        guard !all.isEmpty else { return }
        for (w, plan) in state.plans.sorted(by: { $0.key < $1.key }) where widths.contains(w) {
            let next = makePlan(output, w: w, group: plan.group, registers: plan.registers, reads: true)
            let found = try? withError { fault -> (differs: String?, left: Double, faster: Bool) in
                var (differs, left) = try readDifference(next, plan, all)
                if differs == nil, left > 0.95 { differs = "settles nothing" }
                let faster = differs == nil ? try readRace(next, plan, all) : false
                try fault.check()
                return (differs, left, faster)
            }
            if found?.faster == true { lock.withLock { states[output.name]?.reading[w] = next } }
            FileHandle.standardError.write(Data((
                "[qwen4-settled-q8] \(output.k)x\(output.n) W=\(w) by its reader: "
                    + (found.map { f in
                        (f.differs ?? "h + y j bit-exact on \(all.count) layers, \(Int((100 * f.left).rounded())) % of the open outputs left")
                            + (f.faster ? ", serves" : ", stays off")
                    } ?? "a launch failed") + "\n").utf8))
        }
    }

    /// Streams and gains for a check of y: |y j| from an eightieth of |h| to half of it, and in one row of eight each, for a value in fifty,
    /// h = -y j, zeros of both signs, subnormals, infinities and NaN. Gains between 0 and 2, in some rows 0, subnormal, 2 or negative.
    private static func streams(_ y: MLXArray, seed: Int, plain: Bool = false) -> (h: MLXArray, j: MLXArray) {
        let w = y.dim(1), n = y.dim(2)
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5352_0000 + seed * 16 + i))) }
        let v = y.asType(.float32).reshaped([1, w, 1, n]), rows = MLXArray(0 ..< Int32(w)).reshaped([1, w, 1]) % 8
        var size: MLXArray = abs(v).mean(axis: 3, keepDims: true)
        size = which(size .< Float(1e30), size, Float(1))  // NaN and infinity as well
        var j: MLXArray = pick(0, [1, w, 4]) * Float(2)
        if !plain {
            for (i, value) in ([0, 1e-39, 2, -0.75] as [Float]).enumerated() { j = which((rows .== Int32(2 * i)) .&& (pick(1, [1, w, 4]) .< Float(0.5)), value, j) }
        }
        let gains = j.asType(.bfloat16)
        let ratio = MLXArray([2, 20, 40, 80] as [Float]).reshaped([1, 1, 4, 1])
        var h = (MLXRandom.normal([1, w, 4, n], key: MLXRandom.key(UInt64(0x5352_8000 + seed))) * size * ratio).asType(.bfloat16)
        if !plain {
            let here: MLXArray = pick(2, [1, w, 4, n]) .< Float(0.02), row = rows.reshaped([1, w, 1, 1])
            h = which(here .&& (row .== Int32(0)), -(y.reshaped([1, w, 1, n]) * gains.reshaped([1, w, 4, 1])), h)
            for (i, bits) in ([0x0000, 0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC0] as [UInt16]).enumerated() {
                h = which(here .&& (row .== Int32(i + 1)), MLXArray([bits]).view(dtype: .bfloat16), h)
            }
        }
        return (contiguous(h.reshaped([1, w, 4 * n])), contiguous(gains))
    }

    /// What the serving mixer makes of the new y and of the engine's, for the same h and j: nil if all bits agree, and the share of the outputs
    /// open today that stays open on plain values. `today` has just been checked on these inputs, so it gives the engine's y.
    /// y itself has to differ somewhere, or the test was never at work.
    private static func readDifference(_ plan: Plan, _ today: Plan, _ all: [(layer: Layer, mixer: Qwen4ExpGatedResidual)]) throws -> (String?, Double) {
        let kinds = probes(w: plan.w, output)
        try checkedEval(kinds.map(\.x))
        var (open, left, moved) = (0, 0, 0)
        for (i, (layer, mixer)) in all.enumerated() {
            var equal = [MLXArray](), counts = [MLXArray]()
            for (c, kind) in kinds.enumerated() {
                guard let now = today(kind.x, layer.bank, layer.tables) else { return ("no output", 1) }
                let (h, j) = streams(now, seed: 8 * i + c)
                guard let reader = Reader(layer.linear, recurrent: layer.summed, hyper: h, gains: j),
                    let next = plan(kind.x, layer.bank, layer.tables, reader: reader) else { return ("no output", 1) }
                // The launches of a wide round, and no others: without them the outputs keep today's plan.
                guard Qwen4ExpWideWindow.hcChunks, let a = Qwen4ExpHCFused.applyWide(mixer, hyper: h, pending: (now, j)),
                    let b = Qwen4ExpHCFused.applyWide(mixer, hyper: h, pending: (next, j)) else { return ("the wide mixer does not serve", 1) }
                let same: MLXArray = alike(a.0, b.0) .&& alike(a.1, b.1) .&& alike(a.2, b.2)
                equal.append(same)
                if c == 0 {
                    guard let n = today.open(kind.x, layer.bank, layer.tables), let m = plan.open(kind.x, layer.bank, layer.tables, reader: reader) else { return ("no output", 1) }
                    counts = [n, m, (now.view(dtype: .uint16) .!= next.view(dtype: .uint16)).sum()]
                }
            }
            try checkedEval(equal + counts)
            if let c = equal.firstIndex(where: { !$0.item(Bool.self) }) { return ("what the mixer makes of projection \(i) differs on \(kinds[c].name)", 1) }
            open += counts[0].item(Int.self)
            left += counts[1].item(Int.self)
            moved += counts[2].item(Int.self)
        }
        return (moved > 0 ? nil : "no y differs", Double(left) / Double(max(open, 1)))
    }

    /// As `race`, for the plan with the reader against the same one without, |y j| from an eightieth of |h| to half of it.
    private static func readRace(_ plan: Plan, _ today: Plan, _ all: [(layer: Layer, mixer: Qwen4ExpGatedResidual)]) throws -> Bool {
        let v: MLXArray = MLXRandom.normal([1, plan.w, output.k], key: MLXRandom.key(UInt64(0x5353_0000 + plan.w))) * Float(0.25)
        let x = contiguous(v.asType(.bfloat16)), zero = MLXArray(Float(0)).asType(.bfloat16)
        let readers = all.enumerated().compactMap { i, one -> Reader? in
            today(x, one.layer.bank, one.layer.tables).flatMap { y in
                let (h, j) = streams(y, seed: i, plain: true)
                return Reader(one.layer.linear, recurrent: one.layer.summed, hyper: h, gains: j)
            }
        }
        guard readers.count == all.count else { return false }
        try checkedEval([x, zero] + readers.flatMap { [$0.hyper, $0.gains] })
        return try Qwen4ExpKernelChoice.preferAlternative("settled \(output.name) \(plan.w) by its reader", outputs: 5, trials: 12, cutoff: 0.97) { reads, t in
            var out = [MLXArray]()
            for i in 0 ..< 5 {
                let at = (5 * t + i) % all.count, layer = all[at].layer, input = out.last.map { x + $0[0, 0, 0] * zero } ?? x
                guard let y = reads ? plan(input, layer.bank, layer.tables, reader: readers[at]) : today(input, layer.bank, layer.tables) else { return [] }
                out.append(y)
            }
            return out
        }
    }

    /// What serves now, in the arrays of `outputs`. `sums`: the octet sums, for the layers whose caller has them.
    private static func present(_ plan: Plan, _ layer: Layer, _ x: MLXArray, _ sums: MLXArray) -> [MLXArray] {
        let shape = plan.shape
        if let beside = layer.beside[plan.w] {
            let y = Qwen4ExpAccelQ8.queryApart(layer.linear, layer.bank[2], x, k: shape.k, n: query.n, beside: beside)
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

    /// Weight, scales and biases, if the shape is right and every scale and bias is 0 or in the range the bound was proved for.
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
          if (row < uint(W)) *(device bfloat4*)(y + row * uint(N) + n0) = bfloat4(v);
          const float4 D = (size[c] + FOUR(e) + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
          bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
          #if READS
          // The engine's y and the one stored above both lie between the ends. For a fixed h and j neither y j nor its sum with h ever turns
          // back as y rises, rounded or not, so equal bits at the ends leave one result. Rounded twice, as the mixer does. A zero (its
          // sign could change), an infinity or NaN stays open.
          if (row < uint(W) && !all(same)) {
            const bfloat4 low = bfloat4(v - D), high = bfloat4(v + D);
            bool4 fixed = D > 0x1p-100f && D < INFINITY;
            _Pragma("clang loop unroll(full)")
            for (uint stream = 0u; stream < 4u; ++stream) {
              const bfloat4 h = *(const device bfloat4*)(hyper + (row * 4u + stream) * uint(N) + n0);
              const bfloat j = gains[row * 4u + stream];
              const bfloat4 yl = low * j, yh = high * j;
              const bfloat4 a = h + yl, b = h + yh;
              const ushort4 u = as_type<ushort4>(a);
              fixed = fixed && u == as_type<ushort4>(b) && ushort4((u & ushort4(0x7fff)) - ushort4(1)) < ushort4(0x7f7f);
            }
            same = same || fixed;
          }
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
        static_assert(Factors % 16 == 0 && Factors <= 64, "factors");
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
          LT l0(const_cast<device bfloat*>(lim) + p * 16u, extents<int32_t, 16, W>(), array<int32_t, 2>{1, Factors});
          ZT z0(const_cast<device bfloat*>(caps) + nt * uint(16 * Factors) + p * 16u, extents<int32_t, 16, 16>(), array<int32_t, 2>{1, Factors});
          constexpr auto small = matmul2d_descriptor(W, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<small, execution_simdgroup> bop;
          auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
          const bool part = p < uint(Factors / 16);
          if (part) bop.run(l0, z0, e);
          EACH {
            // Both products must place their results alike and four outputs of a row together; if not, everything is open.
            bool alike = true;
            ALL for (uint16_t j = 0; j < 4; ++j) {
              const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
              alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
            }
            run[c] = most[c] + (alike ? 0.0f : INFINITY) + fabs(tot[c]);
            if (part) run[c] += FOUR(e);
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
            *(device bfloat4*)(y + uint(mi[c]) * uint(N) + first + ni[c]) = bfloat4(v);
            const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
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
          #define FORM(STEP) ALL for (uint i = 0; i < P; ++i) { \\
            const uint a = i; \\
            const uint2 wv = ww[i]; \\
            const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
            STEP }
        """ + octetSteps + """
          if (!odd) FORM(SMALL) else FORM(PLAIN)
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

    /// Where the list's pass puts output o of its row, and the row of the bank it is formed from.
    private static let onePlace = "#define SLOT(o) (m * Wide + (o))\n#define SOURCE(o) COLUMN(From + (o))\n"
    private static let jointPlaces = "#define SLOT(o) (m * size + (o) - start)\n#define SOURCE(o) (start == 0u ? COLUMN(o) : (o) - start)\n"
    /// For `joint`: a threadgroup's outputs belong to one projection, with its own bank and array.
    private static let jointSource = """
        static_assert(FIRST == 0 && 512 % SPAN == 0, "one projection a list");
        const uint begin = threadgroup_position_in_grid.x / uint(W) * uint(SPAN);
        const uint start = begin < 8192u ? 0u : begin < 8704u ? 8192u : begin < 9216u ? 8704u : 9216u;
        const uint size = start == 0u ? 8192u : start == 9216u ? 128u : 512u;
        device bfloat* y = start == 0u ? query : start == 8192u ? keys : start == 8704u ? values : index_keys;
        const device uint* codes = start == 0u ? qw : start == 8192u ? kw : start == 8704u ? vw : iw;
        const device bfloat* sc = start == 0u ? qs : start == 8192u ? ks : start == 8704u ? vs : is;
        const device bfloat* bi = start == 0u ? qb : start == 8192u ? kb : start == 8704u ? vb : ib;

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
        const uint c0 = first + me * Own;
        uint mine = 0u;
        if (c0 < Wide) {
          mine = (open[m * uint(N / 32) + uint(FIRST) + (c0 >> 5u)] >> (c0 & 31u)) & ((1u << Own) - 1u);
          ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) y[SLOT(c0 + j)] = y1[m * uint(N) + From + c0 + j];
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
        if (total == 0u) return;
        // a value outside 2^-93 ... 2^60: codes are then read as they are
        const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
        // Four outputs: 32 lanes, K / 256 fused octets each. Four steps of codes and coefficients are read ahead.
        #define FORM(STEP) \\
          _Pragma("clang loop unroll(disable)") \\
          for (uint i0 = 0; i0 < P; i0 += 4u) { \\
            uint4 xw[4]; \\
            uint2 ww[4][4]; \\
            float sm[4], scale[4][4], bias[4][4]; \\
            ALL for (uint i = 0; i < 4u; ++i) { \\
              xw[i] = xt[(i0 + i) * 32u + lane]; \\
              sm[i] = st[(i0 + i) * 32u + lane]; \\
              ALL for (uint b = 0; b < 4u; ++b) { \\
                const uint at = from[b] * uint(K / 64) + 4u * (i0 + i) + (lane >> 3u); \\
                ww[b][i] = *(const device uint2*)((const device uchar*)codes + from[b] * uint(K) + (i0 + i) * 256u + 8u * lane); \\
                scale[b][i] = float(sc[at]); \\
                bias[b][i] = float(bi[at]); \\
              } \\
            } \\
            ALL for (uint i = 0; i < 4u; ++i) { \\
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
            from[b] = SOURCE(to[b]);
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
          if (lane < 4u && b0 + lane < total) y[SLOT(to[lane])] = bfloat(v);
        }
        """
}
