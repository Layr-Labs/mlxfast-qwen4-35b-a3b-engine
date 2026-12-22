// Copyright © 2026 Eigen Labs.
//
// The output projections (4096 -> 2048, 8-bit) of the GDN and the attention and the GDN input projection (2048 -> 12352, 8-bit) in a wide window
// on the GPU's matrix units, with the engine's bits.
//
// The matrix units add in another order than the engine, so their FP32 result can differ from the engine's. The product also forms a bound D
// on that difference. An output is settled if v - D and v + D round to the same bf16. The others are formed again in the engine's order: on real
// inputs 7 to 16 % of a GDN output's (median 10 %), 10 to 23 % of an attention output's (median 14 %) and 3 to 4 % of a GDN input's.
//
// The input is one product and two such passes: q, k, the gates and v first, z after them beside the recurrence, which does not read it.
// At 24 rows it is one launch behind the rows' own: each threadgroup forms its open outputs again itself, while their codes are near.
//
// From `0d35f03a` (akki-rock05): the bound as row factors times column factors on the matrix units, and the argument that a product added in
// any order loses at most one spacing for each value off that grid. From main: z's pass beside the recurrence.
//
// `DARKBLOOM_QWEN4_SETTLED_GDN_OUT=0` turns the outputs off, `DARKBLOOM_QWEN4_SETTLED_ATTENTION_OUT=0` only the attention's, and
// `DARKBLOOM_QWEN4_SETTLED_GDN_IN=0` the input, `DARKBLOOM_QWEN4_SETTLED_GDN_IN_24=0` only its 24 rows. Load log: `[qwen4-settled-q8]`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledQ8 {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank

    static let widths = [104, 128]
    /// The input and attention query only, in one launch. An output has twice the columns, few tiles and 10 % open: there the present kernels are faster.
    static let small = 24
    private static let smallEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_IN_24")
    private static let querySmallEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QSA_Q_24")

    /// One projection.
    struct Shape {
        let name: String, suffix: String, k: Int, n: Int
        /// Column factors of the bound a group: 3, or 4 with |b| and |b + 128 s| apart. A node's factors, sets * k / 256, must be a multiple of 16.
        let sets: Int
        /// Metal: the checkpoint's row of output o.
        let column: String
        /// The outputs formed again together, in words of 32, and the rows a threadgroup of that pass takes.
        let passes: [Range<Int>], together: Int
        /// By pass: how many outputs share a list of the open ones (`againListSource`); 0: `againSource`, better with few of them.
        let lists: [Int]
        let enabled: Bool

        var groups: Int { k / 64 }  // groups of 64 columns
        /// Codes less 128 in blocks, scales and biases by block, the column factors: 9.25 MiB for the output, 28.65 MiB for the input, 19 MiB for QSA query.
        var tableBytes: Int { n * k + n * groups * 2 * 2 + n * groups * sets * 2 }
    }
    private static let shared = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LISTS")
    static let output = Shape(
        name: "out", suffix: "", k: 4096, n: 2048, sets: 3, column: "(o)", passes: [0 ..< 64], together: 8,
        lists: [shared ? 512 : 0], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_OUT"))
    private static let attention = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ATTENTION_OUT")
    /// Attention output (4096 -> 2048, 10 layers): raced separately from GDN output because its caller has no prepared octet sums.
    static let attentionOut = Shape(
        name: "attention out", suffix: "", k: 4096, n: 2048, sets: 3, column: "(o)", passes: [0 ..< 64], together: 8,
        lists: [shared ? 512 : 0], enabled: output.enabled && attention)
    /// Outputs in the order q and k (4096), gates (64), v (4096), z (4096); the checkpoint has the gates last.
    static let input = Shape(
        name: "GDN in", suffix: "_in", k: 2048, n: 12_352, sets: 4, column: "((o) < 4096u ? (o) : ((o) < 4160u ? (o) + 8192u : (o) - 64u))",
        passes: [0 ..< 258, 258 ..< 386], together: 1, lists: [shared ? 1024 : 0, 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_IN"))
    /// Attention query (4096) then gate (4096); the checkpoint interleaves 256 query and 256 gate columns for each of 16 heads.
    static let query = Shape(
        name: "QSA Q", suffix: "_q", k: 2048, n: 8192, sets: 4,
        column: "(((((o) & 4095u) >> 8u) << 9u) | (((o) >> 12u) << 8u) | ((o) & 255u))",
        passes: [0 ..< 128, 128 ..< 256], together: 1, lists: [shared ? 512 : 0, 0],
        enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QSA_Q"))

    // MARK: Launches of one width

    /// Threadgroup tile layout (TM row-tiles x TN col-tiles of 16x32). (1,1): two SIMD groups share one 16x32 tile;
    /// larger grids assign one SIMD group per 16x32 tile so lockstep SGs share L1 weight/activation loads with zero cross-SG barriers.
    struct TileGrid: Hashable {
        let tm: Int, tn: Int
        var total: Int { tm * tn }
        var label: String { tm == 1 && tn == 1 ? "16x32s2" : "\(16 * tm)x\(32 * tn)s\(total)" }
    }
    private static let extraTilesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_EXTRA_TILES")

    /// Rows, product with its bound, open outputs again. `again` empty: the product's launch does that too.
    struct Plan {
        let shape: Shape, w: Int
        /// Tile grid of 16x32 tiles a threadgroup of the product forms (see `productSource`).
        let grid: TileGrid
        var tiles: Int { grid.total }
        fileprivate let rows: Launch, product: Launch, again: [Launch]
        var inParts: Bool { again.count == 2 }

        /// What the passes read: v and the open outputs, rows out of range, octet sums; plus any beside launch's outputs.
        private func start(
            _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], beside: Qwen4ExpAccelQ8.Beside? = nil
        ) -> (state: [MLXArray], beside: [MLXArray])? {
            guard x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3 else { return nil }
            var r = rows([x])  // blocks, group sums, row factors, octet sums, rows out of range
            guard r.count == 5 else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            var p = product([r[0], r[1], r[2]] + tables)
            guard p.count == 2 else { return nil }
            var second = [MLXArray]()
            if let beside, !first.isEmpty {
                second = beside.second(depends(inputs: first, dependencies: p))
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
        func callAsFunction(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]) -> MLXArray? {
            together(x, bank, tables, beside: nil)?.0
        }

        /// The whole projection with optional launches beside `rows` and `product`.
        func together(
            _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], beside: Qwen4ExpAccelQ8.Beside?
        ) -> (MLXArray, [MLXArray])? {
            if again.isEmpty {
                guard x.dtype == .bfloat16, x.shape == [1, w, shape.k], tables.count == 3 else { return nil }
                var r = rows([x])
                guard r.count == 5 else { return nil }
                let first = beside?.first(x) ?? []
                if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
                guard let y = product([r[0], r[1], r[2]] + tables + [r[3], r[4]]).first else { return nil }
                var second = [MLXArray]()
                if let beside, !first.isEmpty {
                    second = beside.second(depends(inputs: first, dependencies: [y]))
                    guard !second.isEmpty else { return nil }
                }
                return (y, second)
            }
            guard again.count == 1, let started = start(x, bank, tables, beside: beside),
                let y = pass(0, started.state, x, bank) else { return nil }
            return (y, started.beside)
        }

        /// The split projection: GDN input as [q, k, gates], [v], [z], or attention query as [query], [gate].
        /// `late`: second pass right behind the launches that made the given arrays.
        func apart(
            _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], beside: Qwen4ExpAccelQ8.Beside? = nil
        ) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late, beside: [MLXArray])? {
            guard again.count == 2, let started = start(x, bank, tables, beside: beside), let front = pass(0, started.state, x, bank),
                let back = pass(1, depends(inputs: started.state, dependencies: [front]), x, bank) else { return nil }
            let p = started.state
            let parts = shape.n == input.n
                ? [front[0..., 0..., 0 ..< 4160], front[0..., 0..., 4160...], back]
                : [front, back]
            return (
                parts,
                { launches in
                    // `depends` runs on the stream of its first input's maker, and the product may have been submitted by now.
                    guard !launches.isEmpty else { return nil }
                    return pass(1, Array(depends(inputs: launches + p, dependencies: [front])[launches.count...]), x, bank)
                },
                started.beside
            )
        }
    }

    /// The product's form with several tiles a threadgroup: two, or all if their number is odd, so that every threadgroup is full.
    static func tilesTogether(_ w: Int) -> Int {
        let blocks = (w + 15) / 16
        return blocks % 2 == 0 ? 2 : blocks
    }

    /// Candidate multi-SG tile grids for `shape` at width `w` (all within 28 KB threadgroup memory; `tm * tn` SGs per threadgroup).
    static func candidateGrids(_ shape: Shape, w: Int) -> [TileGrid] {
        let blocks = (w + 15) / 16, colTiles = shape.n / 32
        guard extraTilesEnabled else { return [TileGrid(tm: tilesTogether(w), tn: 1)] }
        var list = [TileGrid(tm: 2, tn: 1), TileGrid(tm: 4, tn: 1)]
        if colTiles % 2 == 0 { list.append(TileGrid(tm: 2, tn: 2)) }
        if blocks % 2 != 0 && blocks <= 7 { list.append(TileGrid(tm: blocks, tn: 1)) }
        return list
    }

    static func makePlan(_ shape: Shape, w: Int, tiles: Int) -> Plan {
        makePlan(shape, w: w, grid: TileGrid(tm: tiles, tn: 1))
    }

    static func makePlan(_ shape: Shape, w: Int, grid: TileGrid) -> Plan {
        let (k, n, groups, sets) = (shape.k, shape.n, shape.groups, shape.sets)
        let one = w == small, block = one ? w : 16, blocks = (w + block - 1) / block, rows = blocks * block
        let plain = "using namespace metal;\n", columns = "#define COLUMN(o) \(shape.column)\n"
        let template = [("K", k), ("N", n), ("W", w)], label = shape.suffix
        let sgs = max(grid.total, 2), gridX = (blocks + grid.tm - 1) / grid.tm
        return Plan(
            shape: shape, w: w, grid: grid,
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: rowsSource,
                header: plain, ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", block), ("SETS", sets)], grid: (k / 8, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows * k], [rows * groups], [rows * sets * groups], [w, k / 8], [rows, k / 256]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: one ? MLXFast.metalKernel(
                name: "qwen4_settled_whole" + label, inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "sp", "wild"], outputNames: ["y"],
                source: wholeSource, header: matrixHeader + columns, ensureRowContiguous: true
            ).prepare(
                template: template + [("SETS", sets)], grid: (128, n / 16, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16]) : MLXFast.metalKernel(
                name: "qwen4_settled_product", inputNames: ["xp", "gx", "lim", "cs", "co", "caps"], outputNames: ["y", "opened"],
                source: productSource, header: matrixHeader, ensureRowContiguous: true
            ).prepare(
                template: template + [("SETS", sets), ("TILES", grid.tm), ("TILES_N", grid.tn), ("BLOCKS", blocks)],
                grid: (32 * sgs * gridX, (n / 32) / grid.tn, 1), threadGroup: (32 * sgs, 1, 1),
                outputShapes: [[1, w, n], [w, n / 32]], outputDTypes: [.bfloat16, .uint32]),
            again: (one ? [] : Array(zip(shape.passes, shape.lists))).map { words, span in
                let part = template + [("FIRST", words.lowerBound), ("WORDS", words.count)], listed = span > 0
                return MLXFast.metalKernel(
                    name: "qwen4_settled_again" + (listed ? "_list" : "") + label,
                    inputNames: ["y1", "open", "wild", "sp", "x", "sc", "bi", "codes"], outputNames: ["y"],
                    source: listed ? againListSource : againSource, header: plain + columns, ensureRowContiguous: true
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
            name: "qwen4_settled_tables" + shape.suffix, inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"],
            source: tableSource, header: "using namespace metal;\n#define COLUMN(o) \(shape.column)\n", ensureRowContiguous: true
        ).prepare(
            template: [("K", k), ("N", n), ("SETS", shape.sets)], grid: (groups, n, 1), threadGroup: (groups, 4, 1),
            outputShapes: [[n * k], [n * groups * 2], [n * groups * shape.sets]], outputDTypes: [.int8, .bfloat16, .bfloat16])
    }

    // MARK: Serving

    private struct Layer {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let key: Bank.Key
        let bank: [MLXArray], tables: [MLXArray]
    }
    private struct State {
        var layers = [ObjectIdentifier: Layer]()
        var plans = [Int: Plan]()  // by width; absent: the present kernel serves
        var stream: StreamOrDevice?
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var states = [String: State]()  // by shape

    static func reset() { lock.withLock { states.removeAll() } }

    private final class TrialQuery: @unchecked Sendable {
        let plan: Plan
        let layers: [ObjectIdentifier: Layer]
        var hits = 0
        init(plan: Plan, layers: [ObjectIdentifier: Layer]) { self.plan = plan; self.layers = layers }
    }
    /// Load only: runs a candidate QSA query plan through `Qwen4ExpWideWindow.attentionProjections` (with keys beside).
    @TaskLocal private static var trialQuery: TrialQuery?

    private static func find(_ shape: Shape, _ q: QuantizedLinear, _ biases: MLXArray, _ w: Int) -> (Layer, Plan)? {
        if shape.name == query.name, let trial = trialQuery {
            guard trial.plan.w == w, let layer = trial.layers[ObjectIdentifier(q)] else { return nil }
            if let id = Bank.key(q.weight, q.scales, biases), id != layer.key { return nil }
            trial.hits += 1
            return (layer, trial.plan)
        }
        guard let (layer, plan) = lock.withLock({ () -> (Layer, Plan)? in
            guard let state = states[shape.name], let plan = state.plans[w], let layer = state.layers[ObjectIdentifier(q)],
                state.stream == .default else { return nil }
            return (layer, plan)
        }) else { return nil }
        // As in `Qwen4ExpAccelQ8.find`: inside a compiled trace the parameters have no identity and the layer alone is trusted.
        if let id = Bank.key(q.weight, q.scales, biases), id != layer.key { return nil }
        return (layer, plan)
    }

    /// An output projection, or the input/query at 24 rows. nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        serve(q, biases, x, k: k, n: n, beside: nil)?.0
    }

    /// Whole projection with optional launches beside `rows` and `product` (used by `SplitQSA` at 24 rows).
    static func serve(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int, beside: Qwen4ExpAccelQ8.Beside?
    ) -> (MLXArray, [MLXArray])? {
        let w = x.dim(1)
        let matched: (Layer, Plan)?
        if k == output.k && n == output.n {
            matched = find(output, q, biases, w) ?? find(attentionOut, q, biases, w)
        } else if k == input.k && n == input.n {
            matched = find(input, q, biases, w)
        } else if k == query.k && n == query.n {
            matched = find(query, q, biases, w)
        } else {
            return nil
        }
        guard let (layer, plan) = matched, !plan.inParts,
            let y = plan.together(x, [q.weight, q.scales, biases], layer.tables, beside: beside) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled", (k, n, w))
        return y
    }

    /// The GDN input projection in the parts of `Qwen4ExpAccelQ8.apart`, or nil: that one serves.
    static func apart(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int
    ) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late)? {
        guard k == input.k, n == input.n, let (layer, plan) = find(input, q, biases, x.dim(1)),
            let y = plan.apart(x, [q.weight, q.scales, biases], layer.tables) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, z apart", (k, n, x.dim(1)))
        return (y.parts, y.late)
    }

    /// The attention query and gate apart, with keys beside the product, or nil: `Qwen4ExpAccelQ8.queryApart` serves.
    static func queryApart(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int, beside: Qwen4ExpAccelQ8.Beside
    ) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late, beside: [MLXArray])? {
        guard k == query.k, n == query.n, let (layer, plan) = find(query, q, biases, x.dim(1)),
            let y = plan.apart(x, [q.weight, q.scales, biases], layer.tables, beside: beside) else { return nil }
        Qwen4ExpServedLog.note(.q8, "settled, gate apart", (k, n, x.dim(1)))
        return y
    }

    /// For `Qwen4ExpFirstUse`: every launch that serves, once on every layer, so that a request is not the first to read a layer's tables
    /// since the load checks. One layer at a time, so that the next one takes its buffers. Returns the last layer's results.
    static func firstUse() -> [MLXArray] {
        lock.withLock { states }.values.flatMap { now in
            now.plans.values.flatMap { plan -> [MLXArray] in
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

    /// The projection as it serves, in one array or in its parts; empty: a launch failed.
    private static func outputs(_ plan: Plan, _ x: MLXArray, _ layer: Layer) -> [MLXArray] {
        plan.inParts ? plan.apart(x, layer.bank, layer.tables)?.parts ?? [] : plan(x, layer.bank, layer.tables).map { [$0] } ?? []
    }

    // MARK: Checks and choice, at load

    /// The output projections, after `prepareWideQ8` and `prepareParts`, which chooses between the other output kernels: every layer
    /// against what `applyWideQ8` serves now, then the time: the product's two forms against each other, the faster one against what
    /// serves now, each time with the passes behind it. All layers or none.
    static func prepare(_ all: [Qwen4ExpDecoderLayer]) {
        prepare(output, all.compactMap { $0.linearAttn?.outProj })
        prepare(attentionOut, all.compactMap { $0.selfAttn?.oProj })
        prepareQuery(all.compactMap(\.selfAttn))
    }

    /// The attention query projections (2048 -> 8192) checked and raced through `Qwen4ExpWideWindow.attentionProjections`
    /// so the key fragments run beside the product exactly as in a wide verify round.
    static func prepareQuery(_ all: [Qwen4ExpAttention]) {
        let shape = query
        lock.withLock { states[shape.name] = nil }
        let candidateWidths = ((querySmallEnabled ? [small] : []) + widths).filter {
            CBv2CopiedWide.widths.contains($0) && Qwen4ExpWideWindow.hasSplitQSA($0, apart: $0 != small)
        }
        guard shape.enabled, !all.isEmpty, !candidateWidths.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-settled-q8] \(shape.name) \(shape.k)x\(shape.n) \(text)\n".utf8))
        }
        let banks = all.compactMap { a in (a.qProj as? QuantizedLinear).flatMap { q in checked(shape, q).map { (q, $0) } } }
        guard banks.count == all.count else { return say("a layer has another shape or range") }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (banks.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return say("no room") }

        let made = try? withError { fault -> [Layer] in
            let launch = makeTables(shape)
            var layers = [Layer]()
            for (q, bank) in banks {
                let tables = launch(bank)
                guard tables.count == 3, let key = Bank.key(bank[0], bank[1], bank[2]) else { return [] }
                try checkedEval(tables)
                layers.append(Layer(linear: q, key: key, bank: bank, tables: tables))
            }
            try fault.check()
            return layers
        }
        guard let layers = made, layers.count == banks.count else { return say("no tables") }
        let layerMap = Dictionary(uniqueKeysWithValues: layers.map { (ObjectIdentifier($0.linear), $0) })

        var plans = [Int: Plan]()
        for w in candidateWidths {
            func attempt<T>(_ body: () throws -> T) -> T? {
                try? withError { fault -> T in
                    let value = try body()
                    try fault.check()
                    return value
                }
            }
            func queryDifference(_ plan: Plan, _ subset: [Qwen4ExpAttention]) throws -> String? {
                let kinds = probes(w: w, shape)
                try checkedEval(kinds.map(\.x))
                let trial = TrialQuery(plan: plan, layers: layerMap)
                for (i, a) in subset.enumerated() {
                    var equal = [MLXArray](), names = [String]()
                    for kind in kinds {
                        let base = Qwen4ExpWideWindow.$rows.withValue(w) { Qwen4ExpWideWindow.attentionProjections(a, kind.x) }
                        let cand = Qwen4ExpWideWindow.$rows.withValue(w) {
                            $trialQuery.withValue(trial) { Qwen4ExpWideWindow.attentionProjections(a, kind.x) }
                        }
                        guard let base, let cand, base.keys.count == 3, cand.keys.count == 3, (base.gate == nil) == (cand.gate == nil) else {
                            return "no output"
                        }
                        var want = [base.query] + base.keys, got = [cand.query] + cand.keys
                        if let bg = base.gate, let cg = cand.gate {
                            want.append(bg); got.append(cg)
                            if let late = cand.lateGate?([cand.query]) {
                                want.append(bg); got.append(late)
                            } else if base.lateGate != nil {
                                return "no late gate"
                            }
                        }
                        equal += zip(want, got).map(alike)
                        names += want.map { _ in kind.name }
                    }
                    try checkedEval(equal)
                    if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "projection \(i) differs on \(names[j])" }
                }
                return trial.hits >= subset.count * kinds.count ? nil : "settled path not reached"
            }
            func queryRace(_ plan: Plan, against other: Plan?) throws -> Bool {
                let xs = (0 ..< 2).map { i -> MLXArray in
                    let v: MLXArray = MLXRandom.normal([1, w, shape.k], key: MLXRandom.key(UInt64(0x5351_2000 + w * 4 + i))) * Float(0.25)
                    return contiguous(v.asType(.bfloat16))
                }
                try checkedEval(xs)
                let perLayer = plan.inParts ? 5 : 4
                let aTrial = TrialQuery(plan: plan, layers: layerMap)
                let bTrial = other.map { TrialQuery(plan: $0, layers: layerMap) }
                var last: MLXArray?
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "settled \(shape.name) \(w)" + (other == nil ? "" : " tiles"), outputs: 4 * perLayer, trials: 14,
                    cutoff: other == nil ? 0.97 : 0.985
                ) { settled, t in
                    if t == 0 { last = nil }
                    return (0 ..< 4).flatMap { j -> [MLXArray] in
                        let a = all[(4 * t + j) % all.count]
                        let x = last.map { xs[j % 2] + $0 } ?? xs[j % 2]
                        let res = Qwen4ExpWideWindow.$rows.withValue(w) {
                            $trialQuery.withValue(settled ? aTrial : bTrial) { Qwen4ExpWideWindow.attentionProjections(a, x) }
                        }
                        guard let res else { return [] }
                        let out = [res.query] + (res.gate.map { [$0] } ?? []) + res.keys
                        guard out.count == perLayer else { return [] }
                        last = out.dropFirst().reduce(Qwen4ExpAccelQ8.link(after: out[0])) { $0 + Qwen4ExpAccelQ8.link(after: $1) }
                        return out
                    }
                }
            }
            var plan = makePlan(shape, w: w, grid: TileGrid(tm: 1, tn: 1)), faster: Bool?
            let differs = attempt { try queryDifference(plan, all) ?? "" }
            if differs == "" {
                if w != small {
                    let quick = Array(all.prefix(2))
                    for g in candidateGrids(shape, w: w) {
                        let cand = makePlan(shape, w: w, grid: g)
                        let quickDiff = attempt { try queryDifference(cand, quick) ?? "" }
                        guard quickDiff == "" else {
                            say("W=\(w), \(g.label): " + (quickDiff ?? "a launch failed"))
                            continue
                        }
                        if attempt({ try queryRace(cand, against: plan) }) == true {
                            let restDiff = all.count > 2 ? attempt { try queryDifference(cand, Array(all.dropFirst(2))) ?? "" } : ""
                            if restDiff == "" {
                                plan = cand
                            } else {
                                say("W=\(w), \(g.label): " + (restDiff ?? "a launch failed"))
                            }
                        }
                    }
                }
                faster = attempt { try queryRace(plan, against: nil) }
            }
            if faster == true { plans[w] = plan }
            say("W=\(w): " + (differs == "" ? "bit-exact on \(layers.count) layers" : differs ?? "a launch failed")
                + (faster == true ? ", serves" + (w == small ? "" : " with \(plan.grid.label)") : ", present kernel stays"))
        }
        guard !plans.isEmpty else { return }
        lock.withLock {
            states[shape.name] = State(layers: layerMap, plans: plans, stream: .default)
        }
        say("tables \((layers.count * shape.tableBytes) >> 20) MiB")
    }

    /// The same for the fused input projections against the parts of `Qwen4ExpAccelQ8.apart`. `prepareParts` calls it before it compares
    /// the parts that serve through the whole step.
    static func prepareInputs(_ linears: [Linear]) { prepare(input, linears) }

    /// The input projection at one width back to `Qwen4ExpAccelQ8.apart`. True if that changed anything.
    static func dropInput(_ w: Int) -> Bool {
        lock.withLock {
            guard states[input.name]?.plans.removeValue(forKey: w) != nil else { return false }
            if states[input.name]?.plans.isEmpty == true { states[input.name] = nil }
            return true
        }
    }

    private static func prepare(_ shape: Shape, _ linears: [Linear]) {
        lock.withLock { states[shape.name] = nil }
        let widths = ((shape.n == input.n && smallEnabled ? [small] : []) + widths).filter { CBv2CopiedWide.widths.contains($0) }
        guard shape.enabled, !widths.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-settled-q8] \(shape.name) \(shape.k)x\(shape.n) \(text)\n".utf8))
        }
        let banks = linears.compactMap { linear in (linear as? QuantizedLinear).flatMap { q in checked(shape, q).map { (q, $0) } } }
        guard !banks.isEmpty, banks.count == linears.count else { return say("a layer has another shape or range") }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (banks.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return say("no room") }

        let made = try? withError { fault -> [Layer] in
            let launch = makeTables(shape)
            var layers = [Layer]()
            for (q, bank) in banks {
                let tables = launch(bank)
                guard tables.count == 3, let key = Bank.key(bank[0], bank[1], bank[2]) else { return [] }
                try checkedEval(tables)
                layers.append(Layer(linear: q, key: key, bank: bank, tables: tables))
            }
            try fault.check()
            return layers
        }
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
            var plan = makePlan(shape, w: w, grid: TileGrid(tm: 1, tn: 1)), faster: Bool?
            // What differs, "" if nothing; nil: a launch failed.
            let differs = attempt { try difference(plan, layers) ?? "" }
            if differs == "" {
                if w != small {  // one launch there, and one form
                    let quick = Array(layers.prefix(2))
                    for g in candidateGrids(shape, w: w) {
                        let cand = makePlan(shape, w: w, grid: g)
                        let quickDiff = attempt { try difference(cand, quick) ?? "" }
                        guard quickDiff == "" else {
                            say("W=\(w), \(g.label): " + (quickDiff ?? "a launch failed"))
                            continue
                        }
                        if attempt({ try race(cand, against: plan, layers) }) == true {
                            let restDiff = layers.count > 2 ? attempt { try difference(cand, Array(layers.dropFirst(2))) ?? "" } : ""
                            if restDiff == "" {
                                plan = cand
                            } else {
                                say("W=\(w), \(g.label): " + (restDiff ?? "a launch failed"))
                            }
                        }
                    }
                }
                faster = attempt { try race(plan, against: nil, layers) }
            }
            if faster == true { plans[w] = plan }
            say("W=\(w): " + (differs == "" ? "bit-exact on \(layers.count) layers" : differs ?? "a launch failed")
                + (faster == true ? ", serves" + (w == small ? "" : " with \(plan.grid.label)") : ", present kernel stays"))
        }
        guard !plans.isEmpty else { return }
        lock.withLock {
            states[shape.name] = State(
                layers: Dictionary(uniqueKeysWithValues: layers.map { (ObjectIdentifier($0.linear), $0) }), plans: plans, stream: .default)
        }
        say("tables \((layers.count * shape.tableBytes) >> 20) MiB")
    }

    /// What serves now, in the arrays of `outputs`. `sums`: the octet sums, which only GDN output's caller has.
    private static func present(_ plan: Plan, _ layer: Layer, _ x: MLXArray, _ sums: MLXArray) -> [MLXArray] {
        let shape = plan.shape
        guard plan.inParts else {
            return Qwen4ExpWideWindow.applyWideQ8(layer.linear, x, plain: true, sums: shape.name == output.name ? sums : nil).map { [$0] } ?? []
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

    /// Whether `plan` is faster than the other plan, or than what serves now. Each projection reads the output of the one before, as in a
    /// round, where it is alone between barriers. Plain normal values leave 8 % of an output's values open, real inputs somewhat more (above).
    private static func race(_ plan: Plan, against other: Plan?, _ layers: [Layer]) throws -> Bool {
        let shape = plan.shape
        let xs = (0 ..< 2).map { i -> MLXArray in
            let v: MLXArray = MLXRandom.normal([1, plan.w, shape.k], key: MLXRandom.key(UInt64(0x5351_0000 + plan.w * 4 + i))) * Float(0.25)
            return contiguous(v.asType(.bfloat16))
        }
        let sums = xs.map(octetSums), zero = MLXArray(Float(0)).asType(.bfloat16)
        try checkedEval(xs + sums + [zero])
        return try Qwen4ExpKernelChoice.preferAlternative(
            "settled \(shape.name) \(plan.w)" + (other == nil ? "" : " tiles"), outputs: 5 * (plan.inParts ? 2 : 1), trials: 12,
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
    //   max(|b|, |b + 128 s|) |sum x|    for the bias terms.
    // `lim` holds the row factors, `caps` the column factors, both rounded up; with SETS 4 the last line is two, |b| and |b + 128 s| apart. The
    // sizes of the running sums are added in the kernel.

    private static let tableSource = """
        const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u;
        constexpr uint G = uint(K / 64), LS = uint(SETS) * G / 4u;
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
        caps[to + G / 2u] = UP16(SETS == 3 ? max(fabs(b), shifted) : fabs(b));
        if (SETS == 4) caps[to + 3u * G / 4u] = UP16(shifted);
        """

    /// One thread takes eight neighbouring values of x, a SIMD group four groups of 64.
    private static let rowsSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u, g = j >> 3u, o = j & 7u;
        constexpr uint G = uint(K / 64), LS = uint(SETS) * G / 4u;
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
        #define UNIT(c) as_type<float>(((c) - 7u) << 23u)
        #define LOSES(side, unit) ((side) > 65793.0f * UNIT(unit) ? (side) : 0.0f)
        #define LOSET(side, unit) ((side) > 16777216.0f * UNIT(unit) ? (side) : 0.0f)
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
          if (m < uint(W)) {
            #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
            const bool whole = mass <= 16777216.0f * UNIT(fine);
            const float bias = 2.0f * fabs(total) + fabs(half_sum) + 0x1p-18f * half_mass + (whole ? 0.0f : 3.0f * along + walk);
            device bfloat* to = lim + block * uint(R * SETS) * G + (g & 3u) * uint(R) * LS + t * LS + (g >> 2u);
            to[0] = UP16(sqrt(ao) + (sqrt(half_square) + 0x1p-60f));
            to[G / 4u] = UP16(255.0f * pre + cost);
            to[G / 2u] = UP16(SETS == 3 ? along + walk + bias : along + walk);
            if (SETS == 4) to[3u * G / 4u] = UP16(bias);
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

    /// A tile is 16 rows x 32 outputs. TILES 1: two SIMD groups share the threadgroup's tile, each forms two nodes of the engine's tree.
    /// TILES 2 or more: every SIMD group forms a tile alone, and the threadgroup's tiles read the same codes at about the same time.
    /// Group g of 64 columns goes into its node's sum in three fused steps: s d1, s d2, (b + 128 s) sum x, with d1 and d2 the matrix
    /// units' dots of 32 columns.
    /// Both forms make the same FP32 sums in the same tree and charge each of them alike, so y is the same. A SIMD group with a whole tile adds
    /// the charges itself in FP32, and no sizes are raised for the way through bf16: its D is slightly smaller, and a few outputs fewer are open.
    private static let productSource = """
        constexpr bool alone = TILES * TILES_N > 1;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, own = alone ? 0u : sg;
        const uint sm = alone ? sg % uint(TILES) : 0u, sn = alone ? sg / uint(TILES) : 0u;
        const uint mt = threadgroup_position_in_grid.x * uint(TILES) + sm, nt = threadgroup_position_in_grid.y * uint(TILES_N) + sn;
        if (mt >= uint(BLOCKS)) return;
        constexpr uint C = 4u, G = uint(K / 64), LS = uint(SETS) * G / 4u;      // a lane holds C vectors of four outputs
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        #define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
        ushort ni[C], mi[C];
        float4 run[C], v[C];      // sizes of the running sums, and the value
        threadgroup float4 hold_[2 * C * 32 * (alone ? TILES * TILES_N : 2)];
        threadgroup float4* hold = hold_ + sg * (2u * C * 32u) + lane;      // finished nodes wait here, not in registers
        EACH {
          const auto at = d.get_multidimensional_index(uint16_t(4 * c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          run[c] = 0.0f;
        }
        _Pragma("clang loop unroll(disable)")
        for (uint q = 0; q < (alone ? 4u : 2u); ++q) {
          const uint p = own * 2u + q;
          float4 tot[C];
          float most[C];      // 3 x the largest of a vector's four running sums, added up
          EACH { tot[c] = 0.0f; most[c] = 0.0f; }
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
            EACH tot[c] = fma(FOUR(d), s[c >> 1u], tot[c]);
            RUN(1u)
            EACH {
              tot[c] = fma(gm[c & 1u], bp[c >> 1u], fma(FOUR(d), s[c >> 1u], tot[c]));
              const float4 z = fabs(tot[c]);
              most[c] = fma(max(max(z.x, z.y), max(z.z, z.w)), 3.0f, most[c]);
            }
          }
          {
            // this node's part of row factors x column factors
            using LT = tensor<device bfloat, extents<int32_t, int(LS), 16>, tensor_inline>;
            using ZT = tensor<device bfloat, extents<int32_t, int(LS), 32>, tensor_inline>;
            LT l0(const_cast<device bfloat*>(lim) + (mt * 4u + p) * 16u * LS, extents<int32_t, int(LS), 16>());
            ZT z0(const_cast<device bfloat*>(caps) + (nt * 4u + p) * 32u * LS, extents<int32_t, int(LS), 32>());
            constexpr auto small = matmul2d_descriptor(16, 32, int(LS), false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<small, execution_simdgroup> bop;
            auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
            bop.run(l0, z0, e);
            EACH {
              // Both products must place their results alike, and as assumed above; if not, everything is open.
              bool alike = ni[c] == ni[c & 2u] && mi[c] == mi[c & 1u];
              _Pragma("clang loop unroll(full)")
              for (uint16_t j = 0; j < 4; ++j) {
                const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
                alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
              }
              run[c] += most[c];
              run[c] += (alike ? 0.0f : INFINITY) + fabs(tot[c]) + FOUR(e);
            }
          }
          // Levels 4 and 5 of the tree: nodes 0 + 1, nodes 2 + 3, then both.
          if ((q & 1u) == 0u) {
            EACH hold[(q / 2u * C + c) * 32u] = tot[c];
          } else {
            EACH {
              const float4 l = hold[(q / 2u * C + c) * 32u] + tot[c];
              run[c] += 2.0f * fabs(l);      // this level of the tree, in both orders
              if (q == 1u) hold[c * 32u] = l; else hold[c * 32u] += l;
            }
          }
        }
        EACH v[c] = hold[c * 32u];
        // The second SIMD group of a tile hands over. Sizes travel as bf16, raised first so that rounding cannot lower them.
        threadgroup float4 part[alone ? 1 : C * 32];
        threadgroup bfloat4 raise[alone ? 1 : C * 32];
        if (own == 1u) EACH {
          part[c * 32u + lane] = v[c];
          raise[c * 32u + lane] = bfloat4(run[c] * (1.0f + 0x1p-7f));
        }
        if (!alone) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (own == 0u) {
          uint bits[16];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 16u; ++j) bits[j] = 0u;
          EACH {
            if (!alone) {
              v[c] += part[c * 32u + lane];
              run[c] += float4(raise[c * 32u + lane]);
            }
            const uint row = mt * 16u + mi[c], n0 = nt * 32u + ni[c];
            if (row < uint(W)) *(device bfloat4*)(y + row * uint(N) + n0) = bfloat4(v[c]);
            const float4 D = (run[c] + 3.0f * fabs(v[c])) * (0x1p-24f * (1.0f + 0x1p-6f));
            const bool4 same = (as_type<ushort4>(bfloat4(v[c] - D)) == as_type<ushort4>(bfloat4(v[c] + D))) && D > 0x1p-100f && D < INFINITY;
            const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
            const uint four = (bit.x | bit.y | bit.z | bit.w) << ni[c];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 16u; ++j) bits[j] |= j == mi[c] ? four : 0u;
          }
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 16u; ++j) {
            const uint all = simd_or(bits[j]);
            if (lane == j && mt * 16u + j < uint(W)) opened[(mt * 16u + j) * uint(N / 32) + nt] = all;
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
        constexpr uint C = uint(W) / 8u, G = uint(K / 64), LS = uint(SETS) * G / 4u, P = uint(K / 256), Words = uint(W) / 2u;
        const uint block = nt >> 1u, j0 = (nt & 1u) * 16u, first = COLUMN(nt * 16u);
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
        threadgroup atomic_uint next;
        ALL for (uint i = me; i < uint(K / 8); i += 128u) {
          xt[i] = ((const device uint4*)(x + m * uint(K)))[i];
          st[i] = sp[m * uint(K / 8) + i];
        }
        const uint c0 = first + me * Own;
        uint mine = 0u;
        if (c0 < Wide) {
          mine = (open[m * uint(N / 32) + uint(FIRST) + (c0 >> 5u)] >> (c0 & 31u)) & ((1u << Own) - 1u);
          ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) y[m * Wide + c0 + j] = y1[m * uint(N) + From + c0 + j];
        }
        const uint count = popcount(mine), before = simd_prefix_exclusive_sum(count), all = simd_sum(count);
        if (lane == 0u) counts[sid] = all;
        if (me == 0u) atomic_store_explicit(&next, 0u, memory_order_relaxed);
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
        while (true) {
          uint b0 = 0u;
          if (lane == 0u) b0 = atomic_fetch_add_explicit(&next, 4u, memory_order_relaxed);
          b0 = simd_broadcast_first(b0);
          if (b0 >= total) return;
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
}
