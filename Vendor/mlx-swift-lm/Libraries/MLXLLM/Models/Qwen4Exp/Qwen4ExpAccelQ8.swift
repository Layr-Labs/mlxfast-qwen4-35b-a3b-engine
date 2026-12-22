// Copyright © 2026 Eigen Labs.
//
// Wide 8-bit projections on the GPU's matrix units, with the fragment kernel's bf16 output.
//
// The matrix units add in their own order, so their sums can differ from the fragment kernel's in the last bits of
// FP32. The product therefore carries an allowance d for that distance (row and column norms, plus the partial
// sums it really formed), derived for the worst case of every rounding step. Where bf16(sum - d) == bf16(sum + d)
// every value within d rounds to the same bf16 number; everywhere else, about 4 % of the outputs, `redo` recomputes
// the value in the fragment kernel's own order.
//
// Per row and 64-column group, x is written as signed bytes times a power of two; the codes are used less 128:
//   sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x.
// The top byte of x goes through an int8 x int8 -> int32 product, which is exact. The rest is a bf16 value and goes
// through a bf16 x int8 -> FP32 product; d assumes that this one adds with FP32 precision or better, in any order, and
// carries four times what that can lose (REST).
// `DARKBLOOM_QWEN4_WIDE_Q8_ACCEL=0` turns it off; `=three` takes the rest through two more integer products instead,
// so that no FP32 sum of the matrix units enters the result.
//
// A second form for the large split projections tries two 32-column products of x itself by signed bytes.
// It accounts for low bits of x in the FP32 reduction, keeps the same reference and recompute, and has
// its own layout, accuracy and timing checks. DARKBLOOM_QWEN4_DIRECT_DOT=0 disables that choice.
//
// The single variant uses one 64-column direct dot. Its extra error term depends on the
// norm of the signed weight group. It competes with the winner above on complete parts.
// DARKBLOOM_QWEN4_SINGLE_DOT=0 leaves the two-product choice in place.
// Its tile is 16x32 with one SIMD group; DARKBLOOM_QWEN4_WIDE_Q8_SINGLE_TILES (default 16x64x2 at 104, then 32x64x4, 64x32x2 and 64x32x4) adds tiles, each
// checked at load as the 16-row one is and raced against the winner so far; =0 keeps the 16-row tile alone.
// The attention query at 104 rows chooses its tile once more with the keys beside it (`chooseQueryTile`).
//
// Buffers, W tokens, K inputs, N outputs (row-contiguous):
//   rows:    x bf16 [1, W, K]
//            -> top int8 [W, K]; rest bf16 [W, K] (three: int8 [2, W, K]); grp f32 [W, K / 64, 2] = sum, unit;
//               lim bf16 [W, factors] = the row half of the allowance, one factor for each of `caps`;
//               brief: octets f32 [W, K / 8 + K / 64] = the sums of eight columns, then the smallest |x| that is not 0 of each group
//   product: top, rest, grp, lim, codes, pairs, caps -> y1 bf16 [1, W, N], mask uint8 [W, N / 4], 4 bits an entry
//   redo:    x, codes, scales, biases, mask, y1 (brief: octets) -> y bf16 [1, W, N]
// For a part of a projection (`Cut`), N is the part's number of outputs in y1, mask and y; the tables stay whole.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelQ8 {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    private static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_ACCEL"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    static let three = mode == "three"
    /// `redo` with the octet sums from `rows` and a shorter form of its products; `DARKBLOOM_QWEN4_WIDE_Q8_BRIEF_REDO=0`: as before.
    private static func flagOn(_ key: String) -> Bool {
        let raw = (Qwen4ExpEnvironment.snapshot[key] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw)
    }
    static let brief = flagOn("DARKBLOOM_QWEN4_WIDE_Q8_BRIEF_REDO")
    static let colRedoEnabled = enabled && brief && flagOn("DARKBLOOM_QWEN4_WIDE_Q8_COL_REDO")
    static let extraTilesEnabled = enabled && flagOn("DARKBLOOM_QWEN4_WIDE_Q8_TILES")

    // Tighten the partial-sum bound with the observed signed group dot.
    // The old interval and layout remain available for comparison.
    static let signedRange = !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_SIGNED_RANGE"] ?? "").lowercased())
    // Place neighbouring correction groups on a small strip of rows.
    // Zero keeps the earlier order. Other values are checked before use.
    private static let retryRows = Int(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_RETRY_ROWS"] ?? "1") ?? 1
    // Control the output projection independently of the input projections.
    private static let signedOut = !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_SIGNED_OUT"] ?? "").lowercased())
    private static let strideList = !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_LIST_STRIDE"] ?? "").lowercased())
    /// Compact open columns into shared lists for 2048-wide inputs when using a single product.
    /// A list carries original unsigned weight bytes and preserves the per-output dot order.
    static let poolInput = !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_POOL_INPUT"] ?? "").lowercased())

    /// One projection's immutable tables, made once at load.
    struct Table {
        let scales, biases: MLXArray
        let originalBytes: MLXArray
        let codes: MLXArray  // [N, K] int8: the codes less 128
        let pairs: MLXArray  // [N / 32][K / 64][32 scales, 32 biases] bf16
        let singleCaps: MLXArray  // The second block holds abs(scale) only for code norms above 480.
        let caps: MLXArray  // [N][K / block norms of s q + b, K / 64 norms of s (q - 128), K / 64 |b|, K / 64 |b + 128 s|] bf16, rounded up
    }

    /// Columns that share one norm in the allowance: 4, 8 or 64. Fewer give a smaller allowance and a longer product for it.
    private static let block = 64
    /// Factors a row or a column brings to the allowance: its norms, then three for each 64-column group.
    private static func factors(_ k: Int) -> Int { k / block + 3 * (k / 64) }

    /// nil when a coefficient is outside the range the allowance was derived for.
    static func makeTable(weight: MLXArray, scales: MLXArray, biases: MLXArray, k: Int, n: Int) throws -> Table? {
        guard k % 2048 == 0 || k == 256, n % 32 == 0, weight.shape == [n, k / 4], weight.dtype == .uint32,
            scales.shape == [n, k / 64], biases.shape == scales.shape,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        // At most 256, and not so small that a square vanishes in `columns`.
        func within(_ a: MLXArray) -> MLXArray {
            let size: MLXArray = abs(a.asType(.float32))
            return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
        }
        let inside = within(scales) .&& within(biases)
        let out = columns(
            [weight, scales, biases], template: [("K", k), ("N", n), ("LIM", factors(k))], grid: (k / 64, n, 1),
            threadGroup: (k / 64, 1, 1), outputShapes: [[n, k], [n / 32, k / 64, 64], [n, factors(k)], k == 2048 || k == 4096 || k == 256 ? [n, factors(k)] : [1]],
            outputDTypes: [.int8, .bfloat16, .bfloat16, .bfloat16])
        guard out.count == 4 else { return nil }
        try checkedEval(out + [inside])
        guard inside.item(Bool.self) else { return nil }
        let needsBytes = (k == 4096 && strideList) || (k == 2048 && poolInput && brief)
        let bytes = needsBytes ? weight.view(dtype: .int8).contiguous() : out[0]
        if needsBytes { try checkedEval(bytes) }
        return Table(scales: scales, biases: biases, originalBytes: bytes, codes: out[0], pairs: out[1], singleCaps: out[3], caps: out[2])
    }

    /// Two launches in a row for `Plan.together`. MLX sets its barriers from the order of the launches. Left to itself it may put
    /// these between or behind the projection's three; so the first goes beside `rows` and the second behind `product`, whose
    /// group it joins: rows, first | product, second | redo. The order changes no value.
    struct Beside {
        let first: (MLXArray) -> [MLXArray]
        let second: ([MLXArray]) -> [MLXArray]
    }

    /// `count` of a projection's outputs: output i is column i of the tables, `skip` more from `low` on, and `gap` more for each
    /// whole 256 below it.
    struct Cut {
        let count: Int, low: Int, skip: Int
        var gap = 0
        /// The GDN input projection as q, k and the two gates | v | z. The attention query as query | gate: each head's 512
        /// columns are 256 of the one, then 256 of the other.
        static func parts(k: Int, n: Int) -> [Cut] {
            switch [k, n] {
            case [2048, 12_352] where partsEnabled:
                [Cut(count: 4160, low: 4096, skip: 8192), Cut(count: 4096, low: 0, skip: 4096), Cut(count: 4096, low: 0, skip: 8192)]
            case [2048, 8192] where queryPartsEnabled:
                [Cut(count: 4096, low: 0, skip: 0, gap: 256), Cut(count: 4096, low: 0, skip: 256, gap: 256)]
            default: []
            }
        }
    }
    /// The outputs of one cut as a product and a recompute of their own. The product reads one array more, `after`, without using it.
    struct Part {
        let product, redo: Launch
    }
    /// The widths where the parts were timed, 128 and 104 rows: GDN input 326 and 317 us instead of 377 and 360, attention query
    /// 224 and 218 us instead of 244 and 235.
    static let partWidths = [104, 128]
    /// `DARKBLOOM_QWEN4_WIDE_GDN_PARTS=0`: the GDN input stays one product.
    static let partsEnabled = brief && !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_GDN_PARTS"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    /// `DARKBLOOM_QWEN4_WIDE_QSA_PARTS=0`: the attention query and its gate stay one product.
    static let queryPartsEnabled = brief && !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_QSA_PARTS"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased())

    /// `DARKBLOOM_QWEN4_WIDE_PARTS_LATE=0`: z's recompute stays beside the tape and the gate's where the graph puts it, not beside
    /// the recurrence and the attention scores.
    static let lateEnabled = !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PARTS_LATE"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    /// One part, recomputed right behind the launches that made the given arrays. At least one, each just made in this graph.
    typealias Late = ([MLXArray]) -> MLXArray?
    /// A tile of the product: rows, outputs, SIMD groups.
    struct TileSpec: Hashable {
        let mt, nt, sg: Int
    }

    struct Plan {
        let w: Int, k: Int, n: Int
        /// Named in the races' log lines; `wideSingleCutoff` and the direct forms' recompute read it.
        let label: String
        let layout: TileSpec
        let rows, product, redo: Launch
        let direct: Bool
        let single: Bool
        let pooled: Bool
        /// The product again, with the places of its results compared (CHECK).
        let checked: Launch
        /// Empty: one product only.
        let parts: [Part]
        // Direct uses only the padded activations, group sums and limits, followed by the optional octets.
        private var bands: Int { direct ? 3 : 4 }
        private var outputs: Int { bands + (Qwen4ExpAccelQ8.brief ? 1 : 0) }

        func callAsFunction(_ x: MLXArray, _ t: Table) -> MLXArray? { together(x, t, nil)?.0 }

        /// The projection, and beside it two launches that read none of its results.
        func together(_ x: MLXArray, _ t: Table, _ beside: Beside?) -> (MLXArray, [MLXArray])? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            var r = rows([x])
            guard r.count == outputs else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            var p = product(r[0 ..< bands] + [t.codes, t.pairs, single ? t.singleCaps : t.caps])
            guard p.count == 2 else { return nil }
            var second = [MLXArray]()
            if let beside, !first.isEmpty {
                second = beside.second(depends(inputs: first, dependencies: p))
                guard !second.isEmpty else { return nil }
                p = depends(inputs: p, dependencies: second)
            }
            guard let y = redo([x, (k == 4096 || pooled) ? t.originalBytes : t.codes, t.scales, t.biases, p[1], p[0]] + r[bands...]).first else { return nil }
            return (y, second)
        }

        /// The projection in its parts: rows | product 1 | product 2, recompute 1 | product 3, recompute 2 | recompute 3.
        /// A product keeps the matrix units busy and a recompute the rest, but only with the product launched first. MLX sets a
        /// barrier before a launch that reads what the present group wrote. `after` makes every product do so and open its
        /// group; `depends` keeps the order. `lastFirst`: the last recompute goes right before the launch that reads the other
        /// parts, else the graph decides. `beside`: as in `together`, the first beside `rows`, the second beside product 1.
        /// `late` makes the last part again, its recompute right behind the launches named: for a caller that knows a better place.
        func apart(
            _ x: MLXArray, _ t: Table, _ beside: Beside?, lastFirst: Bool
        ) -> (parts: [MLXArray], late: Late, beside: [MLXArray])? {
            guard !parts.isEmpty, x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            var r = rows([x])
            guard r.count == outputs else { return nil }
            let first = beside?.first(x) ?? []
            if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
            var second = [MLXArray]()
            var done = [MLXArray](), open = [MLXArray](), after = r[0]
            func recompute(_ part: Part, _ p: [MLXArray]) -> MLXArray? {
                part.redo([x, pooled ? t.originalBytes : t.codes, t.scales, t.biases, p[1], p[0]] + r[bands...]).first
            }
            func close(_ part: Part, _ p: [MLXArray]) -> Bool {
                guard let y = recompute(part, p) else { return false }
                done.append(y)
                return true
            }
            for (i, part) in parts.enumerated() {
                var p = part.product(r[0 ..< bands] + [t.codes, t.pairs, single ? t.singleCaps : t.caps, after])
                guard p.count == 2 else { return nil }
                if i == 0, let beside, !first.isEmpty {
                    second = beside.second(depends(inputs: first, dependencies: p))
                    guard !second.isEmpty else { return nil }
                    p = depends(inputs: p, dependencies: second)
                }
                after = p[1]
                if i > 0 {
                    guard close(parts[i - 1], depends(inputs: open, dependencies: p)) else { return nil }
                    after = depends(input: p[1], dependencies: [done[i - 1]])
                }
                open = p
            }
            let products = open, before = Array(done.suffix(1)), end = parts[parts.count - 1]
            guard close(end, depends(inputs: products, dependencies: before)) else { return nil }
            let last = done[done.count - 1]
            return (
                lastFirst ? done.dropLast().map { depends(input: $0, dependencies: [last]) } + [last] : done,
                { launches in
                    // `depends` runs on the stream of its first input's maker. The products may have been submitted by now and have none
                    // left; the launches named have just been made.
                    guard !launches.isEmpty else { return nil }
                    return recompute(end, Array(depends(inputs: launches + products, dependencies: before)[launches.count...]))
                }, second
            )
        }

        /// Load only: whether every lane holds its results where the product reads them. If so, the checked form marks the same outputs.
        func placesAgree(_ x: MLXArray, _ t: Table) throws -> Bool {
            let r = rows([x])
            guard r.count == outputs else { return false }
            let a = product(r[0 ..< bands] + [t.codes, t.pairs, single ? t.singleCaps : t.caps]), b = checked(r[0 ..< bands] + [t.codes, t.pairs, single ? t.singleCaps : t.caps])
            guard a.count == 2, b.count == 2 else { return false }
            let plain: MLXArray = a[1][0 ..< w], marked: MLXArray = b[1][0 ..< w]  // the rows in use
            let some: MLXArray = (marked .!= 15).any()
            let same: MLXArray = arrayEqual(plain, marked) .&& some
            try checkedEval(same)
            return same.item(Bool.self)
        }
    }

    // MARK: Serving

    /// The GDN input projection, the attention query and, as one product of x itself only, the output projections.
    static let shapes = [[2048, 12_352], [2048, 8192]] + (outputEnabled ? [[4096, 2048]] : [])
    /// `DARKBLOOM_QWEN4_SINGLE_DOT_OUT=0`: the output projections (4096 -> 2048) keep the fragment kernel. Else they are tried at 104 and
    /// 128 rows, with the recompute from lists. They serve once `chooseOut` has timed them.
    static let outputEnabled = !three && brief && !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SINGLE_DOT_OUT"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    static let widths = (accel24 == "0" ? [] : [24]) + [32, 64, 96, 104, 128]

    /// 24 rows (the opening round of a copied window). `DARKBLOOM_QWEN4_WIDE_Q8_ACCEL24=0` leaves them to the present
    /// kernel, as before; `=pad32` runs them as the 32-row product (the 104-as-128 way); `=pin` serves them after the bit
    /// check without the race. Their race runs its samples one after the other (`chained`).
    static let accel24 = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_ACCEL24"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

    /// Whether the race of width `w` runs its samples as a round does: each projection takes its input from the one before
    /// it. Left side by side, the 12 projections of a sample run as 12 rows passes, then 12 products, then 12 recomputes
    /// (MLX builds its tape breadth first), so every recompute reads its codes again from DRAM after eleven other layers'
    /// products have streamed past them; in a round it follows its own product. The present kernel has no such pass.
    /// `DARKBLOOM_QWEN4_WIDE_Q8_CHAINED=all` chains every width, `=0` none.
    static func chained(_ w: Int) -> Bool {
        switch (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_CHAINED"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "all": return true
        case "0", "off", "false", "no": return false
        default: return w == 24
        }
    }

    /// An exact +0 that the GPU can only make after `y`: a race sample's link from one projection to the next.
    static func link(after y: MLXArray) -> MLXArray {
        bitwiseAnd(y.reshaped(-1)[0 ..< 1].view(dtype: .uint16), MLXArray(UInt16(0))).view(dtype: .bfloat16)
    }

    private struct Site {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let key: Qwen4ExpWideWindow.MatrixBank.Key
        let table: Table
        let stream: StreamOrDevice
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var sites = [ObjectIdentifier: Site]()
    nonisolated(unsafe) private static var plans = [[Int]: Plan]()

    /// Widths whose parts were compared with the whole on every layer (`Qwen4ExpGDNWideSplit.prepareParts`).
    nonisolated(unsafe) private static var partsServed = Set<Int>()

    /// Widths where the output projections won (`chooseOut`).
    nonisolated(unsafe) private static var outServed = Set<Int>()
    /// Load only: whether a sample runs the output projections on the matrix units, whatever serves.
    @TaskLocal private static var trialOut: Bool?

    /// The single tiles of the attention query at 104 rows that passed the bit check, whichever won in `prepare`: `chooseQueryTile` times
    /// them again with the keys beside the product, which changes the order. The projection alone is fastest as 32x64x4; from the layer's
    /// input to its scores 64x32x4 takes 267 us, 64x32x2 274, 32x64x4 281 and 16x32x1 294 (recorded inputs).
    nonisolated(unsafe) private static var queryTiles = [Int: [Plan]]()
    /// Load only: the place in `queryTiles` of the tile a sample runs, whatever serves.
    @TaskLocal private static var trialTile: Int?

    static func reset() {
        lock.withLock { sites.removeAll(); plans.removeAll(); partsServed.removeAll(); outServed.removeAll(); queryTiles.removeAll() }
    }
    static func serveParts(_ widths: Set<Int>) { lock.withLock { partsServed = widths } }
    static func plans(_ w: Int, k: Int, n: Int) -> Bool { lock.withLock { plans[[w, k, n]] != nil } }

    /// The projection of a wide window, or nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        serve(q, biases, x, k: k, n: n, beside: nil)?.0
    }

    /// The same with two launches beside it, whose results come second.
    static func serve(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int, beside: Beside?
    ) -> (MLXArray, [MLXArray])? {
        if let beside, k == Qwen4ExpSettledQ8.query.k, n == Qwen4ExpSettledQ8.query.n, let y = Qwen4ExpSettledQ8.smallQuery(q, biases, x, beside: beside) { return y }
        if k == 4096, !(trialOut ?? lock.withLock { outServed.contains(x.dim(1)) }) { return nil }
        guard let (site, plan) = find(q, biases, x, k: k, n: n) else { return nil }
        guard let y = plan.together(x, site.table, beside) else { return nil }
        Qwen4ExpServedLog.note(.q8, three ? "matrix units, three integers" : "matrix units", (k, n, x.dim(1)))
        return y
    }

    /// The GDN input projection in its parts, `checking` also before they were compared. `late`: the last part, recomputed later.
    static func apart(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int, checking: Bool
    ) -> (parts: [MLXArray], late: Late?)? {
        guard partsEnabled, n == 12_352, checking || lock.withLock({ partsServed.contains(x.dim(1)) }) else { return nil }
        if let y = Qwen4ExpSettledQ8.apart(q, biases, x, k: k, n: n) { return (y.parts, lateEnabled ? y.late : nil) }
        guard let (site, plan) = find(q, biases, x, k: k, n: n),
            let y = plan.apart(x, site.table, nil, lastFirst: !lateEnabled) else { return nil }
        Qwen4ExpServedLog.note(.q8, "matrix units, in parts", (k, n, x.dim(1)))
        return (y.parts, lateEnabled ? y.late : nil)
    }

    /// The attention query and its gate apart, with the launches beside them. The caller has compared them (`SplitQSA`). No `late`: the gate
    /// was finished with the query.
    static func queryApart(
        _ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int, beside: Beside
    ) -> (parts: [MLXArray], late: Late?, beside: [MLXArray])? {
        guard queryPartsEnabled, n == 8192 else { return nil }
        if k == Qwen4ExpSettledQ8.query.k, trialTile == nil, let y = Qwen4ExpSettledQ8.queryApart(q, biases, x, beside: beside) {
            return (y.parts, nil, y.beside)
        }
        guard let (site, served) = find(q, biases, x, k: k, n: n) else { return nil }
        let plan = trialTile.flatMap { i in lock.withLock { queryTiles[x.dim(1)]?[i] } } ?? served
        return plan.apart(x, site.table, beside, lastFirst: false).map { ($0.parts, $0.late, $0.beside) }
    }

    private static func find(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> (Site, Plan)? {
        guard enabled, let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
            guard let site = sites[ObjectIdentifier(q)], let plan = plans[[x.dim(1), k, n]] else { return nil }
            return (site, plan)
        }), site.stream == .default else { return nil }
        // The parameters have no identity inside a compiled trace; the layer has one everywhere. There the layer alone
        // is trusted, which holds as long as nothing replaces its weights after load; nothing here does.
        if let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, biases), id != site.key { return nil }
        return (site, plan)
    }

    static func candidateSpecs(w: Int, k: Int, n: Int) -> [(TileSpec, Bool)] {
        let p = rowsLaunched(w)
        let def = tile(p)
        let defTile = TileSpec(mt: def.0, nt: def.1, sg: def.2)
        var out: [(TileSpec, Bool)] = [(defTile, false)]
        if colRedoEnabled && k == 2048 {
            out.append((defTile, true))
        }
        if extraTilesEnabled && k == 2048 {
            if p == 128 && n % 64 == 0 {
                out.append((TileSpec(mt: 64, nt: 64, sg: 4), colRedoEnabled))
            } else if p == 64 || p == 96 {
                out.append((TileSpec(mt: 32, nt: 32, sg: 2), colRedoEnabled))
            }
        }
        return out
    }

    /// Builds the tables, compares every layer at every width with the kernel that serves it now, bit for bit, and keeps
    /// a width where it is also faster. Any failure leaves the shape or the width to that kernel.
    static func prepare(
        _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int, widths served: [Int],
        incumbent: (Int) -> (([MLXArray]) -> [MLXArray])?
    ) {
        guard enabled, shapes.contains([k, n]), !all.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-accel-q8] \(k)x\(n) layers=\(all.count) \(text)\n".utf8))
        }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (all.count + 4) * n * (k + k / 2) <= cap / 10 * 8 else { return say("no room") }
        let made: [ObjectIdentifier: Site]? = try? withError { fault -> [ObjectIdentifier: Site]? in
            var made = [ObjectIdentifier: Site]()
            for (q, b) in all {
                guard let key = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b),
                    let table = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: k, n: n) else { return nil }
                try fault.check()
                made[ObjectIdentifier(q)] = Site(linear: q, key: key, table: table, stream: .default)
            }
            return made
        }
        guard let made, made.count == all.count else { return say("no table: a layer is outside the checked range") }
        var kept = [[Int]: Plan](), exactTiles = [Int: [Plan]]()
        for w in widths where served.contains(w) {
            let alone = k == 4096   // the output projections: the single product or nothing
            if alone, !partWidths.contains(w) || !checkDirect || !checkedSixteen { continue }
            guard let now = incumbent(w) else {
                say("W=\(w) -> not tried: no present kernel")
                continue
            }
            let xs = probes(w: w, k: k)
            guard let first = made[ObjectIdentifier(all[0].0)] else { continue }
            var tileOK = [TileSpec: Bool]()
            var candidates = [Plan]()
            // The output projections keep the 16x32 single tile (the one `checkedSixteen` passed); `chooseOut` times that one alone.
            let specs: [(TileSpec, Bool)] = alone ? [(TileSpec(mt: 16, nt: 32, sg: 1), false)] : candidateSpecs(w: w, k: k, n: n)
            for (ts, useCol) in specs {
                guard let plan = makePlan(w: w, k: k, n: n, tile: ts, colRedo: useCol, direct: alone, single: alone) else { continue }
                let ok: Bool
                if let cached = tileOK[ts] {
                    ok = cached
                } else {
                    let agreed = (try? withError { _ in try plan.placesAgree(xs[0], first.table) }) == true
                    tileOK[ts] = agreed
                    ok = agreed
                }
                if ok { candidates.append(plan) }
            }
            guard !candidates.isEmpty else {
                say("W=\(w) -> not tried: the products do not place their results alike")
                continue
            }
            func evalWhole(_ plan: Plan, _ i: Int, _ x: MLXArray) -> [MLXArray] {
                made[ObjectIdentifier(all[i].0)].flatMap { plan(x, $0.table) }.map { [$0] } ?? []
            }
            func evalRace(_ plan: Plan, _ i: Int, _ x: MLXArray) -> [MLXArray] {
                guard let site = made[ObjectIdentifier(all[i].0)] else { return [] }
                if !plan.parts.isEmpty {
                    return plan.apart(x, site.table, nil, lastFirst: n == 12_352)?.parts ?? []
                }
                return plan(x, site.table).map { [$0] } ?? []
            }
            func want(_ i: Int, _ x: MLXArray) -> [MLXArray] { now([x, all[i].0.weight, all[i].0.scales, all[i].1]) }
            var differs = ""
            let picked: Plan? = try? withError { fault -> Plan? in
                try checkedEval(xs)
                // Quick layer-0 5-probe 0-ULP filter across candidates before head-to-head racing.
                let ref0: [MLXArray] = try xs.map { x in
                    guard let b = want(0, x).first else { throw CancellationError() }
                    try checkedEval(b)
                    try fault.check()
                    return b
                }
                var verified = [Plan]()
                for cand in candidates {
                    var ok = true
                    for (j, x) in xs.enumerated() where ok {
                        guard let a = evalWhole(cand, 0, x).first else { ok = false; break }
                        let same = arrayEqual(a.view(dtype: .uint16), ref0[j].view(dtype: .uint16))
                        try checkedEval(same)
                        try fault.check()
                        if !same.item(Bool.self) { ok = false }
                    }
                    if ok { verified.append(cand) }
                }
                guard !verified.isEmpty else { differs = ", layer 0 probe differs"; return nil }
                // Head-to-head tournament on the actual served schedule (apart when split parts exist, else whole).
                var best = verified[0]
                let chain = chained(w)
                if verified.count > 1 {
                    let outs = best.parts.isEmpty ? 4 : 4 * best.parts.count
                    for cand in verified.dropFirst() where cand.parts.count == best.parts.count {
                        // At a chained width (`chained`, 24 rows by default) each sample's projections run one after the other, as
                        // in the race against the present kernel below. Plans in parts are never chained here.
                        let linked = chain && cand.parts.isEmpty
                        var prev: MLXArray?
                        let beats = try Qwen4ExpKernelChoice.preferAlternative(
                            "wide Q8 accel\(w) \(k)x\(n) \(cand.label) vs \(best.label)",
                            outputs: outs, timeGraphConstruction: false, trials: linked ? 16 : 12, cutoff: 0.985
                        ) { alt, t in
                            if t == 0 { prev = nil }
                            let p = alt ? cand : best
                            return (0 ..< 4).flatMap { j -> [MLXArray] in
                                let i = (4 * t + j) % all.count
                                guard linked else { return evalRace(p, i, xs[j % 2]) }
                                let x = prev.map { xs[j % 2] + $0 } ?? xs[j % 2]
                                guard let y = evalRace(p, i, x).first else { return [] }
                                prev = link(after: y)
                                return [y]
                            }
                        }
                        try fault.check()
                        if beats { best = cand }
                    }
                }
                // Full all-layer x all-5-probe 0-ULP bit-check on the selected candidate.
                for i in all.indices {
                    for (j, x) in xs.enumerated() {
                        guard let a = evalWhole(best, i, x).first, let b = want(i, x).first else {
                            differs = ", no output"; return nil
                        }
                        let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        try checkedEval(same)
                        try fault.check()
                        guard same.item(Bool.self) else { differs = ", layer \(i) input \(j) differs"; return nil }
                    }
                }
                if w == 24, accel24 == "pin" {
                    FileHandle.standardError.write(Data("[qwen4-kernel-choice] wide Q8 accel24 \(k)x\(n) pinned selected\n".utf8))
                    return best
                }
                // Only the bits here. `chooseOut` takes the time on a step's own results, the present kernel with its sums given.
                if alone { return best }
                var last: MLXArray?
                let wins = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide Q8 accel\(w) \(k)x\(n)", outputs: 4, timeGraphConstruction: false, trials: chain ? 16 : 12, cutoff: 0.985
                ) { alt, t in
                    if t == 0 { last = nil }
                    return (0 ..< 4).flatMap { j -> [MLXArray] in
                        let i = (4 * t + j) % all.count
                        guard chain else { return alt ? evalWhole(best, i, xs[j % 2]) : want(i, xs[j % 2]) }
                        let x = last.map { xs[j % 2] + $0 } ?? xs[j % 2]
                        let y = alt ? evalWhole(best, i, x) : want(i, x)
                        guard let first = y.first else { return [] }
                        last = link(after: first)
                        return [first]
                    }
                }
                try fault.check()
                return wins ? best : nil
            }
            if let picked {
                let plan = picked
                var winner = plan
                let slim = TileSpec(mt: 16, nt: 64, sg: 2)
                let choices = singleTiles.filter { w == 104 || $0 != slim }
                let forms: [(Bool, TileSpec?)] = [(false, nil), (true, nil)] + choices.map { (true, $0) }
                for (single, ts) in forms where !three && brief && !plan.parts.isEmpty && checkDirect {
                    // Keep the two short products as a fallback. As in a3fb69dc the 16-row
                    // tile leaves only eight unused rows at width 104.
                    if single && (w != 104 && w != 128) { continue }
                    if single && !(ts.map { singleTileChecked[$0] == true } ?? checkedSixteen) { continue }
                    guard let direct = makePlan(w: w, k: k, n: n, tile: ts, colRedo: plan.label.contains("col32"), direct: true, single: single) else { continue }
                    let prior = winner
                    // akki-rock05 f6ef6c6f's margins come with its layout list (the 16x64x2 tile in it); without that tile the
                    // race keeps 0.97 and 16 trials as before.
                    let wideTile = singleTiles.contains(slim) && w == 128 && ts == TileSpec(mt: 32, nt: 64, sg: 4)
                    let margin = ts == slim ? 0.987 : (wideTile ? 0.98 : 0.97)
                    var exact = false
                    let faster = (try? withError { fault -> Bool in
                        guard try direct.placesAgree(xs[0], first.table) else { return false }
                        func parts(_ candidate: Plan, _ i: Int, _ x: MLXArray) -> [MLXArray] {
                            guard let t = made[ObjectIdentifier(all[i].0)]?.table else { return [] }
                            return candidate.apart(x, t, nil, lastFirst: true)?.parts ?? []
                        }
                        for i in all.indices {
                            guard let t = made[ObjectIdentifier(all[i].0)]?.table else { return false }
                            for x in xs {
                                guard let a = direct(x, t), let b = want(i, x).first else { return false }
                                let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                                try checkedEval(same)
                                try fault.check()
                                guard same.item(Bool.self) else { return false }
                            }
                            let a = parts(direct, i, xs[i % 2]), b = parts(plan, i, xs[i % 2])
                            guard a.count == plan.parts.count, a.count == b.count else { return false }
                            let same = zip(a, b).map { arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16)) }
                            try checkedEval(same)
                            try fault.check()
                            guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
                        }
                        exact = true
                        return try Qwen4ExpKernelChoice.preferAlternative(
                            "wide Q8 direct \(w) \(k)x\(n) \(direct.label) vs \(prior.label)", outputs: 4 * plan.parts.count,
                            timeGraphConstruction: false, trials: ts == slim || wideTile ? 32 : 16,
                            cutoff: wideSingleCutoff(w: w, n: n, tile: ts, prior: prior, otherwise: margin)
                        ) { alt, t in
                            (0 ..< 4).flatMap { j in
                                parts(alt ? direct : prior, (4 * t + j) % all.count, xs[j % 2])
                            }
                        }
                    }) ?? false
                    if faster { winner = direct }
                    if exact, single, w == 104, n == 8192 { exactTiles[w, default: []].append(direct) }
                }
                kept[[w, k, n]] = winner
                say("W=\(w) \(three ? "three integers" : alone ? "single" : "mixed") \(winner.label) -> \(alone ? "bit-exact, to be timed" : "serves")")
            } else {
                say("W=\(w) \(three ? "three integers" : alone ? "single" : "mixed") -> present kernel stays\(differs)")
            }
        }
        guard !kept.isEmpty else { return }
        lock.withLock { sites.merge(made) { $1 }; plans.merge(kept) { $1 }; queryTiles.merge(exactTiles) { $1 } }
    }

    /// Load only. The tiles of the attention query at `w` against each other as a round runs them. `run` makes the query, the gate and
    /// the keys of four layers in a chain. `check` compares what then serves on every layer; if it fails, the tile before serves again.
    static func chooseQueryTile(_ w: Int, outputs: Int, check: () -> Bool, run: (Int) throws -> [MLXArray]) {
        let (tiles, served) = lock.withLock { (queryTiles[w] ?? [], plans[[w, 2048, 8192]]) }
        // Only among the single tiles: another winner of `prepare` stays.
        guard let served, served.single, let before = tiles.firstIndex(where: { $0.label == served.label }) else { return }
        var best = before
        for i in tiles.indices where i != best {
            let won = (try? withError { fault -> Bool in
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide QSA tile \(w) \(tiles[i].label) vs \(tiles[best].label)", outputs: outputs, timeGraphConstruction: false,
                    trials: 16, cutoff: 0.985
                ) { alt, t in try $trialTile.withValue(alt ? i : best) { try run(t) } }
                try fault.check()
                return won
            }) ?? false
            if won { best = i }
        }
        var note = "as before"
        if best != before {
            lock.withLock { plans[[w, 2048, 8192]] = tiles[best] }
            note = "bit-exact on every layer"
            if !check() {
                lock.withLock { plans[[w, 2048, 8192]] = served }
                note = "\(tiles[best].label) MISMATCH"
                best = before
            }
        }
        FileHandle.standardError.write(Data("[qwen4-accel-q8] 2048x8192 W=\(w) beside the keys: \(tiles[best].label) serves, \(note)\n".utf8))
    }

    /// Load only. The output projections at `w` against the present kernel. `run` projects a step's results as a round does. Nothing runs
    /// beside them there, so a gain here is a gain of the round.
    static func chooseOut(_ w: Int, outputs: Int, run: (Int) throws -> [MLXArray]) {
        guard plans(w, k: 4096, n: 2048) else { return }
        let won = (try? withError { fault -> Bool in
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "wide Q8 out\(w) 4096x2048", outputs: outputs, timeGraphConstruction: false, trials: 20, cutoff: 0.97
            ) { alt, t in try $trialOut.withValue(alt) { try run(t) } }
            try fault.check()
            return won
        }) ?? false
        if won { lock.withLock { _ = outServed.insert(w) } }
        FileHandle.standardError.write(Data("[qwen4-accel-q8] 4096x2048 W=\(w) single -> \(won ? "serves" : "present kernel stays")\n".utf8))
    }

    /// Plain values, values with a few large columns, sizes spread over 2^24, an offset with empty groups, and rows with a
    /// few values too small for the brief form of `redo` beside rows without.
    static func probes(w: Int, k: Int) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_AC00 + w * 8 + i))) }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5751_AD00 + w * 8 + i))) }
        let plain: MLXArray = normal(0) * Float(0.25)
        let peaks: MLXArray = which(pick(1, [1, 1, k]) .< Float(0.004), Float(64), Float(1))
        let spread: MLXArray = exp(pick(2, [1, w, k]) * Float(16.6) - Float(11))
        let filled: MLXArray = repeated(which(pick(3, [1, w, k / 64]) .< Float(0.2), Float(0), Float(1)), count: 64, axis: 2)
        let odds: MLXArray = (pick(5, [1, w, 1]) .< Float(0.5)).asType(.float32) * Float(0.01)
        let specks: MLXArray = which(pick(4, [1, w, k]) .< odds, Float(0x1p-95), Float(1))
        return [plain, normal(1) * peaks, normal(2) * spread, (normal(3) + Float(1.5)) * filled, normal(4) * specks]
            .map { contiguous($0.asType(.bfloat16)) }
    }

    /// Load only. Test both the no-loss case and isolated low bits against integer accumulation.
    /// A dot must also have the same coordinates as its allowance and cover every column exactly once.
    static let checkDirect: Bool = {
        guard !["0", "false", "off", "no"].contains(
            (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DIRECT_DOT"] ?? "").lowercased()) else { return false }
        return (try? withError { fault -> Bool in
            let test = MLXFast.metalKernel(
                name: "qwen4_accel_direct_dot_check", inputNames: ["x", "w", "lim", "cl"],
                outputNames: ["places", "values"], source: """
                constexpr int MT = 64, NT = 32, SG = 2, LIM = 128;
                const uint r = threadgroup_position_in_grid.x, m = r * 64u, n = r * 32u;
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(x) + m * 32u, dextents<int32_t, 2>(32, MT));
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n * 32u, dextents<int32_t, 2>(32, NT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim), dextents<int32_t, 2>(LIM, MT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl), dextents<int32_t, 2>(LIM, NT));
                constexpr auto d = matmul2d_descriptor(MT, NT, 32, false, true, false, matmul2d_descriptor::mode::multiply);
                constexpr auto s = matmul2d_descriptor(MT, NT, LIM, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<d, execution_simdgroups<SG>> op;
                matmul2d<s, execution_simdgroups<SG>> bop;
                auto a = L.template slice<32, MT>(0, 0); auto b = Y.template slice<32, NT>(0, 0);
                auto p = P.template slice<LIM, MT>(0, 0); auto q = Z.template slice<LIM, NT>(0, 0);
                auto y = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
                auto z = bop.template get_destination_cooperative_tensor<decltype(p), decltype(q), float>();
                op.run(a, b, y); bop.run(p, q, z);
                for (uint16_t j = 0; j < 32; ++j) {
                  const uint index = thread_position_in_grid.x * 32u + j;
                  uint at = 0xffffffffu;
                  float value = 0.0f;
                  if (y.get_capacity() == 32 && z.get_capacity() == 32 && y.is_valid_element(j) && z.is_valid_element(j)) {
                    const auto u = y.get_multidimensional_index(j), v = z.get_multidimensional_index(j);
                    if (u[0] == v[0] && u[1] == v[1] && z[j] == float(LIM) && uint(u[0]) < 32u && uint(u[1]) < 64u) {
                      at = uint(u[1]) * 32u + uint(u[0]);
                      value = y[j];
                    }
                  }
                  places[index] = at; values[index] = value;
                }
                """, header: header(false), ensureRowContiguous: true)
            let tiles = 8, size = tiles * 2048
            var x = [Float](repeating: 0, count: size)
            var code = [Int8](repeating: 0, count: tiles * 1024)
            var limits = [Int](repeating: 0, count: tiles * 64)
            for m in 0 ..< tiles * 64 {
                let shift = (m / 64) % 4
                let grid = 1 << (1 + shift)
                for i in 0 ..< 32 {
                    let j = (i + m * 7) % 32
                    let small = 1 + (j * 13 + m * 5) % 15
                    var a = j == 0 ? 128_000 * grid : small * grid
                    if j > 0 && j <= m % 8 { a += 1 }
                    x[m * 32 + i] = Float((m + i) % 3 == 0 ? -a : a)
                    if a % grid != 0 { limits[m] += grid * 4 }
                }
            }
            for i in code.indices {
                let j = i / 32
                code[i] = j % 7 == 0 ? -128 : (j % 7 == 1 ? 127 : Int8((i * 97 + j * 51) % 256 - 128))
            }
            let ones = MLXArray.ones([64, 128], dtype: .bfloat16)
            let out = test([MLXArray(x, [tiles * 64, 32]).asType(.bfloat16), MLXArray(code, [tiles * 32, 32]), ones, ones],
                           grid: (64 * tiles, 1, 1), threadGroup: (64, 1, 1),
                           outputShapes: [[size], [size]], outputDTypes: [.uint32, .float32])
            guard out.count == 2 else { return false }
            try checkedEval(out)
            try fault.check()
            let map = out[0].asArray(UInt32.self), value = out[1].asArray(Float.self)
            var used = [Bool](repeating: false, count: size)
            for i in 0 ..< size {
                let tile = i / 2048, pos = Int(map[i])
                guard pos < 2048, !used[tile * 2048 + pos], pos % 4 == i % 4,
                      pos == Int(map[i - i % 4]) + i % 4 else { return false }
                used[tile * 2048 + pos] = true
                let m = tile * 64 + pos / 32, n = tile * 32 + pos % 32
                var truth = 0
                for j in 0 ..< 32 { truth += Int(x[m * 32 + j]) * Int(code[n * 32 + j]) }
                guard abs(Double(value[i]) - Double(truth)) <= Double(limits[m]) else { return false }
            }
            return true
        }) ?? false
    }()

    // Check the single-product layout independently. The reference sums below are
    // signed integers and include both exact dots and isolated off-grid leaves.
    private static let checkedSixteen = checkSingle(16)
    /// Cutoff of the single-tile race. The race times the four parts alone; in the served order the 64x32x2 single tile
    /// overlaps the recomputes better than the parts-alone timing shows. For the GDN input at 104 rows the race measured
    /// 0.978-0.983 against the 16x32 single tile while the decode gained 0.9 ms a round, so there the larger tile only
    /// has to be no slower. `DARKBLOOM_QWEN4_WIDE_Q8_SINGLE_EVEN=0` keeps 0.97 everywhere.
    static let singleEven = !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_SINGLE_EVEN"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    static func wideSingleCutoff(w: Int, n: Int, tile: TileSpec?, prior: Plan, otherwise: Double = 0.97) -> Double {
        guard singleEven, w == 104, n == 12_352, prior.single else { return otherwise }
        // Key the comparison by geometry so that a change to the log name
        // (for instance +pool on a pooled correction) cannot disable it.
        if prior.layout == TileSpec(mt: 16, nt: 64, sg: 2), tile == TileSpec(mt: 32, nt: 64, sg: 4) { return 1.0 }
        if prior.layout == TileSpec(mt: 16, nt: 32, sg: 1), tile == TileSpec(mt: 64, nt: 32, sg: 2) { return 1.0 }
        return otherwise
    }
    /// More tiles for the single product, `MTxNTxSG` apart by commas, each checked at load as the 16-row one and raced against the
    /// winner so far: `DARKBLOOM_QWEN4_WIDE_Q8_SINGLE_TILES=0` keeps the 16x32 tile alone.
    static let singleTiles: [TileSpec] = {
        let text = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_SINGLE_TILES"] ?? "16x64x2,32x64x4,64x32x2,64x32x4,64x64x4").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !["0", "false", "off", "no", ""].contains(text) else { return [] }
        return text.split(separator: ",").compactMap { item -> TileSpec? in
            let f = item.split(separator: "x").compactMap { Int($0) }
            guard f.count == 3, [16, 32, 64].contains(f[0]), [32, 64].contains(f[1]), [1, 2, 4].contains(f[2]), !(f[0] == 16 && f[1] == 32 && f[2] == 1) else { return nil }
            return TileSpec(mt: f[0], nt: f[1], sg: f[2])
        }
    }()
    private static let singleTileChecked: [TileSpec: Bool] = Dictionary(singleTiles.map { ($0, checkSingle($0.mt, $0.nt, $0.sg)) }) { a, _ in a }

    static func checkSingle(_ mt: Int, _ nt: Int = 32, _ groups: Int? = nil) -> Bool {
        guard [16, 32, 64].contains(mt), [32, 64].contains(nt), !["0", "false", "off", "no"].contains(
            (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SINGLE_DOT"] ?? "").lowercased()) else { return false }
        let sg = groups ?? (mt == 16 ? 1 : 2)
        return (try? withError { fault -> Bool in
            let test = MLXFast.metalKernel(
                name: "qwen4_accel_single_dot_check", inputNames: ["x", "w", "lim", "cl"],
                outputNames: ["places", "values"], source: """
                constexpr int LIM = 128, C = (MT < 16 ? 16 : MT) * NT / (32 * SG);
                const uint r = threadgroup_position_in_grid.x, m = r * uint(MT), n = r * uint(NT);
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(x) + m * 64u, dextents<int32_t, 2>(64, MT));
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n * 64u, dextents<int32_t, 2>(64, NT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim), dextents<int32_t, 2>(LIM, MT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl), dextents<int32_t, 2>(LIM, NT));
                constexpr auto d = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
                constexpr auto s = matmul2d_descriptor(MT, NT, LIM, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<d, execution_simdgroups<SG>> op;
                matmul2d<s, execution_simdgroups<SG>> bop;
                auto a = L.template slice<64, MT>(0, 0); auto b = Y.template slice<64, NT>(0, 0);
                auto p = P.template slice<LIM, MT>(0, 0); auto q = Z.template slice<LIM, NT>(0, 0);
                auto y = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
                auto z = bop.template get_destination_cooperative_tensor<decltype(p), decltype(q), float>();
                op.run(a, b, y); bop.run(p, q, z);
                for (uint16_t j = 0; j < C; ++j) {
                  const uint index = thread_position_in_grid.x * uint(C) + j;
                  uint at = 0xffffffffu;
                  float value = 0.0f;
                  if (y.get_capacity() == C && z.get_capacity() == C && y.is_valid_element(j) && z.is_valid_element(j)) {
                    const auto u = y.get_multidimensional_index(j), v = z.get_multidimensional_index(j);
                    if (u[0] == v[0] && u[1] == v[1] && z[j] == float(LIM) && uint(u[0]) < uint(NT) && uint(u[1]) < uint(MT)) {
                      at = uint(u[1]) * uint(NT) + uint(u[0]);
                      value = y[j];
                    }
                  }
                  places[index] = at; values[index] = value;
                }
                """, header: header(false), ensureRowContiguous: true)
            let tiles = 512 / mt, width = nt * mt, size = tiles * width
            var x = [Float](repeating: 0, count: tiles * mt * 64)
            var code = [Int8](repeating: 0, count: tiles * nt * 64)
            var limits = [Int](repeating: 0, count: tiles * mt)
            for m in 0 ..< tiles * mt {
                let shift = (m / mt) % 4
                let grid = 1 << (1 + shift)
                for i in 0 ..< 64 {
                    let j = (i + m * 7) % 64
                    let small = 1 + (j * 13 + m * 5) % 15
                    var a = j == 0 ? 128_000 * grid : small * grid
                    if j > 0 && j <= m % 8 { a += 1 }
                    x[m * 64 + i] = Float((m + i) % 3 == 0 ? -a : a)
                    if a % grid != 0 { limits[m] += grid }
                    if a % (grid / 2) != 0 { limits[m] += grid }
                }
            }
            for i in code.indices {
                let j = i / 64
                code[i] = j % 7 == 0 ? -128 : (j % 7 == 1 ? 127 : Int8((i * 97 + j * 51) % 256 - 128))
            }
            let ones = MLXArray.ones([64, 128], dtype: .bfloat16)
            let out = test([MLXArray(x, [tiles * mt, 64]).asType(.bfloat16), MLXArray(code, [tiles * nt, 64]), ones, ones],
                           template: [("MT", mt), ("NT", nt), ("SG", sg)], grid: (32 * sg * tiles, 1, 1), threadGroup: (32 * sg, 1, 1),
                           outputShapes: [[size], [size]], outputDTypes: [.uint32, .float32])
            guard out.count == 2 else { return false }
            try checkedEval(out)
            try fault.check()
            let map = out[0].asArray(UInt32.self), value = out[1].asArray(Float.self)
            var used = [Bool](repeating: false, count: size)
            for i in 0 ..< size {
                let tile = i / width, pos = Int(map[i])
                guard pos < width, !used[tile * width + pos], pos % 4 == i % 4,
                      pos == Int(map[i - i % 4]) + i % 4 else { return false }
                used[tile * width + pos] = true
                let m = tile * mt + pos / nt, n = tile * nt + pos % nt
                var truth = 0
                for j in 0 ..< 64 { truth += Int(x[m * 64 + j]) * Int(code[n * 64 + j]) }
                guard abs(Double(value[i]) - Double(truth)) <= Double(limits[m]) else { return false }
            }
            return true
        }) ?? false
    }

    /// Load only: whether the units round every addition to nearest, for products of 64 and of 32 columns. Three bounds count half a
    /// spacing for each loss of a sum on them: form `runs` of `Qwen4ExpHCFront` and `Qwen4ExpSettledQ8` (32 columns), and the rows pass of the
    /// mixers' up projection (64). `checkSingle` allows a whole one, so units that cut off would pass it.
    /// Proved: if every addition rounds to nearest, no order of them loses more than the half count. Measured, by this check: that they do.
    static let nearest64 = checkNearest(16, 32, 64)
    static let nearest32 = checkNearest(16, 32, 32) && checkNearest(24, 16, 32)
    /// The same for bf16 with bf16.
    static let nearestHalves = checkNearest(16, 32, 32, halves: true)
    /// What the rows pass of the mixers' up projection charges for each loss: half a spacing, or a whole one where the units fail the check
    /// or with `DARKBLOOM_QWEN4_HC_UP_HALF_LOSS=0`. `upLoss`: the same for Metal.
    static let halfUpLoss = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_HALF_LOSS") && nearest64
    static let upLoss = "#define UP_LOSS \(halfUpLoss ? "0.5f" : "1.0f")\n"

    /// Half of the tiles have rows of two inputs other than 0. Those leave one rounding in any order, so the result must be the exact sum
    /// rounded to nearest; cutting off would give another number in half of the cases. The others have one large input and many at or beside half
    /// a spacing of the sum, all pulling one way: they must stay within the half count.
    /// `halves`: the codes as bf16, which holds them, in place of int8. `nibbles`: codes of four bits.
    static func checkNearest(_ mt: Int, _ nt: Int, _ columns: Int, _ groups: Int = 1, halves: Bool = false, nibbles: Bool = false) -> Bool {
        (try? withError { fault -> Bool in
            let test = MLXFast.metalKernel(
                name: "qwen4_accel_nearest_check" + (halves ? "_halves" : "") + (nibbles ? "_4" : ""), inputNames: ["x", "w"], outputNames: ["values"], source: """
                const uint r = threadgroup_position_in_grid.x, m = r * uint(MT), n = r * uint(NT);
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(x) + m * uint(D), dextents<int32_t, 2>(D, MT));
                #if NIBBLES
                tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint8_t*>(w) + n * uint(D) / 2u, dextents<int32_t, 2>(D, NT));
                #else
                tensor<device CODE, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device CODE*>(w) + n * uint(D), dextents<int32_t, 2>(D, NT));
                #endif
                constexpr auto d = matmul2d_descriptor(MT, NT, D, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<d, execution_simdgroups<SG>> op;
                auto a = L.template slice<D, MT>(0, 0); auto b = Y.template slice<D, NT>(0, 0);
                auto y = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
                op.run(a, b, y);
                for (uint16_t j = 0; j < y.get_capacity(); ++j) if (y.is_valid_element(j)) {
                  const auto at = y.get_multidimensional_index(j);
                  values[(m + uint(at[1])) * uint(NT) + uint(at[0])] = y[j];
                }
                """, header: header(false) + "\n#define CODE \(halves ? "bfloat" : "int8_t")\n#define NIBBLES \(nibbles ? 1 : 0)\n", ensureRowContiguous: true)
            let tiles = 64, rows = tiles * mt
            var seed: UInt32 = 79
            func next(_ n: Int) -> Int { seed = seed &* 1_664_525 &+ 1_013_904_223; return Int(seed >> 8) % n }
            func signed(_ v: Double) -> Double { next(2) == 0 ? v : -v }
            let spacing = nibbles ? 0x1p-19 : 0x1p-16  // of sums in 16 ..< 32, 128 ..< 256
            let parts: [Double] = [1, 129.0 / 128, 255.0 / 256, 1.5]  // of half a spacing
            var x = [Double](repeating: 0, count: rows * columns), limit = [Double](repeating: 0, count: rows)
            var code = [Int8](repeating: 0, count: tiles * nt * columns)
            for t in 0 ..< tiles {
                let large = next(columns), pairs = t % 2 == 0
                for m in t * mt ..< (t + 1) * mt {
                    let size = signed(1 + Double(next(128)) / 128), part = parts[next(4)], small = 0.5 * spacing * part
                    if pairs {
                        x[m * columns + (large + 1 + next(columns - 1)) % columns] = signed(1 + Double(next(128)) / 128) * pow(0.5, Double(14 + next(18)))
                    } else {
                        for c in 0 ..< columns { x[m * columns + c] = size < 0 ? -small : small }
                        limit[m] = Double(columns - 1) * 0.5 * spacing * (part == 1 ? 1 : 2)
                    }
                    x[m * columns + large] = size
                }
                for n in t * nt ..< (t + 1) * nt {
                    let sign = nibbles || next(2) == 0 ? 1 : -1, half = nibbles ? 8 : 64
                    for c in 0 ..< columns { code[n * columns + c] = Int8(sign * (c == large ? half + next(half) : (pairs ? next(2 * half) : 1))) }
                }
            }
            let out = test(
                [MLXArray(x.map { Float($0) }, [rows, columns]).asType(.bfloat16), nibbles
                    ? MLXArray(stride(from: 0, to: code.count, by: 2).map { UInt8(code[$0]) | UInt8(code[$0 + 1]) << 4 }, [tiles * nt, columns / 2])
                    : MLXArray(code, [tiles * nt, columns]).asType(halves ? .bfloat16 : .int8)],
                template: [("MT", mt), ("NT", nt), ("D", columns), ("SG", groups)], grid: (32 * groups * tiles, 1, 1), threadGroup: (32 * groups, 1, 1),
                outputShapes: [[rows * nt]], outputDTypes: [.float32])
            guard out.count == 1 else { return false }
            try checkedEval(out)
            try fault.check()
            let value = out[0].asArray(Float.self)
            var telling = 0
            for m in 0 ..< rows { for j in 0 ..< nt {
                let n = m / mt * nt + j, v = value[m * nt + j]
                var truth = 0.0
                for c in 0 ..< columns { truth += x[m * columns + c] * Double(code[n * columns + c]) }
                if m / mt % 2 == 0 {
                    guard v == Float(truth) else { return false }
                    if abs(Double(Float(truth))) > abs(truth) { telling += 1 }  // cutting off would show here
                } else {
                    guard abs(Double(v) - truth) <= limit[m] else { return false }
                }
            } }
            return telling > rows * nt / 16
        }) ?? false
    }

    /// Tile rows, tile columns and SIMD groups of one product.
    static func tile(_ w: Int) -> (Int, Int, Int) {
        switch w {
        case 24: (24, 16, 1)
        case 32: (32, 16, 1)
        case 64, 96: (32, 32, 1)
        case 112: (16, 32, 1)
        default: (64, 32, 2)
        }
    }

    /// Rows of the product. 104 rows have no tile of a good size; 24 unused rows more cost less than small tiles do.
    /// Nothing writes or reads those rows outside the product, and no row of a product depends on another.
    static func rowsLaunched(_ w: Int) -> Int { w == 104 ? 128 : (w == 24 && accel24 == "pad32" ? 32 : w) }

    static func makePlan(
        w: Int, k: Int, n: Int, tile ts: TileSpec? = nil, colRedo: Bool = false, direct: Bool = false, single: Bool = false
    ) -> Plan? {
        guard !single || (direct && (k == 2048 || k == 4096) && (w == 104 || w == 128)) else { return nil }
        let fence = single && signedRange && (k != 4096 || signedOut) ? 1 : 0
        let def = single ? (16, 32, 1) : tile(rowsLaunched(w))
        let chosen = ts ?? TileSpec(mt: def.0, nt: def.1, sg: def.2)
        let (mt, nt, sg) = (chosen.mt, chosen.nt, chosen.sg), span = 1
        let p = single ? ((w + mt - 1) / mt) * mt : rowsLaunched(w)
        guard p >= w, p % mt == 0, n % nt == 0, n % 32 == 0, k % 2048 == 0 else { return nil }
        func product(_ kernel: MLXFast.MLXFastKernel, check: Int, _ part: Cut) -> Launch {
            kernel.prepare(
                template: [("K", k), ("N", part.count), ("W", p), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", max(mt, 16) * nt / (32 * sg)), ("LIM", factors(k)), ("FENCE", fence), ("CHECK", check),
                    ("LOW", part.low), ("SKIP", part.skip), ("GAP", part.gap)],
                grid: (32 * sg * (p / mt), part.count / nt, 1), threadGroup: (32 * sg, 1, 1),
                outputShapes: [[1, p, part.count], [p, part.count / 4]], outputDTypes: [.bfloat16, .uint8])
        }
        let pooled = k == 2048 && single && brief && poolInput && (n == 12352 || n == 8192)
        func redo(_ part: Cut) -> Launch {
            if pooled || k == 4096 {
                // Four outputs at once, four SIMD groups, 512 outputs a threadgroup, of which some 70 are open. On recorded inputs with the
                // rows pass and the product 163 us at 128 rows and 149 at 104; the fragments take 198 and 167, `briefKernel` 260 and 230.
                // Each input list uses two columns per SIMD group. Larger input
                // banks share the row across four groups, smaller ones across two.
                let large = n == 12352
                let groups = pooled && !large ? 2 : 4
                let columns = 512
                return ((pooled || strideList) ? strideKernel : listKernel).prepare(
                    template: [("K", k), ("N", part.count), ("W", w), ("LOW", part.low), ("SKIP", part.skip), ("GAP", part.gap),
                        ("TAKE", pooled ? 2 : 4), ("SGS", groups), ("SPAN", columns)],
                    grid: (32 * groups * w * ((part.count + columns - 1) / columns), 1, 1), threadGroup: (32 * groups, 1, 1),
                    outputShapes: [[1, w, part.count]], outputDTypes: [.bfloat16])
            }
            if colRedo && brief && k == 2048 {
                return colBriefKernel.prepare(
                    template: [("K", k), ("N", part.count), ("W", w), ("LOW", part.low), ("SKIP", part.skip), ("GAP", part.gap)],
                    grid: (256 * (part.count / 32), 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[1, w, part.count]], outputDTypes: [.bfloat16])
            }
            // akki-rock05 f6ef6c6f's strip of rows (`DARKBLOOM_QWEN4_Q8_RETRY_ROWS`, 0: the launch below as before) in a kernel of
            // its own; the brief kernel's text stays as it was.
            let strip = brief && k == 2048 && partWidths.contains(w) && [1, 2, 4, 8, 16, 32, 64].contains(retryRows) ? retryRows : 0
            if strip > 0, let stripKernel = briefStripKernel {
                return stripKernel.prepare(
                    template: [("K", k), ("N", part.count), ("SPAN", span), ("LOW", part.low), ("SKIP", part.skip), ("GAP", part.gap),
                        ("STRIP", strip), ("REORDER", 1), ("LIVE", w)],
                    grid: (part.count * strip, (w + strip - 1) / strip, 1), threadGroup: (32, 1, 1),
                    outputShapes: [[1, w, part.count]], outputDTypes: [.bfloat16])
            }
            return (brief ? briefKernel : redoKernel).prepare(
                template: [("K", k), ("N", part.count), ("SPAN", span), ("LOW", part.low), ("SKIP", part.skip), ("GAP", part.gap)],
                grid: (32 * w, (part.count + 32 * span - 1) / (32 * span), 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, part.count]], outputDTypes: [.bfloat16])
        }
        if direct && (three || !brief || (!single && (mt != 64 || nt != 32 || sg != 2 || k != 2048))) { return nil }
        let whole = Cut(count: n, low: 0, skip: 0)
        let one = single ? singleProduct : (direct ? directProduct : (three ? productThree : productMixed))
        let part = single ? singlePart : (direct ? directPart : productPart)
        let cuts = partWidths.contains(w) ? Cut.parts(k: k, n: n) : []
        guard cuts.allSatisfy({ $0.count % nt == 0 && $0.low % nt == 0 && $0.count % 32 == 0 && $0.low % 32 == 0 }) else { return nil }
        return Plan(
            w: w, k: k, n: n,
            label: "\(mt)x\(nt)s\(sg)+\(k == 4096 ? "list" : (pooled ? "pool" : (colRedo && brief && k == 2048 ? "col32" : (brief ? "brief" : "orig"))))\(single ? "+single" : (direct ? "+direct" : ""))",
            layout: TileSpec(mt: mt, nt: nt, sg: sg),
            rows: (single ? singleRows : (direct ? directRows : (three ? rowsThree : rowsMixed))).prepare(
                template: [("W", p), ("K", k), ("LIM", factors(k)), ("FENCE", fence)], grid: (w * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: (direct ? [] : [[p, k]]) + [three ? [2, p, k] : [p, k], [p, k / 64, fence == 0 ? 2 : 4], [p, factors(k)]]
                    + (brief ? [[p, k / 8 + k / 64]] : []),
                outputDTypes: (direct ? [] : [DType.int8]) + [three ? .int8 : .bfloat16, .float32, .bfloat16]
                    + (brief ? [.float32] : [])),
            product: product(one, check: 0, whole),
            redo: redo(whole), direct: direct, single: single, pooled: pooled,
            checked: product(one, check: 1, whole),
            parts: cuts.map { Part(product: product(part, check: 0, $0), redo: redo($0)) })
    }

    /// The rows pass by itself, without the octet sums, for the mixers. 256 columns a SIMD group: eight groups for K = 2048 and more, one for K = 256.
    static func rowsLaunch(w: Int, padded p: Int, k: Int) -> Launch {
        let lanes = min(k / 8, 256)
        return rowsPlain.prepare(
            template: [("W", p), ("K", k), ("LIM", factors(k))], grid: (w * lanes, 1, 1), threadGroup: (lanes, 1, 1),
            outputShapes: [[p, k], three ? [2, p, k] : [p, k], [p, k / 64, 2], [p, factors(k)]],
            outputDTypes: [.int8, three ? .int8 : .bfloat16, .float32, .bfloat16])
    }

    /// The rows pass of the single product for the mixers: x itself, each group's sum and loss, the row factors, the octet sums. nil
    /// where that product did not pass its own check at load.
    static func singleRowsLaunch(w: Int, k: Int) -> Launch? {
        guard brief, !three, checkDirect, checkedSixteen else { return nil }
        let lanes = min(k / 8, 256)
        return singleRows.prepare(
            template: [("W", w), ("K", k), ("LIM", factors(k)), ("FENCE", 0)], grid: (w * lanes, 1, 1), threadGroup: (lanes, 1, 1),
            outputShapes: [[w, k], [w, k / 64, 2], [w, factors(k)], [w, k / 8 + k / 64]],
            outputDTypes: [.bfloat16, .float32, .bfloat16, .float32])
    }

    /// The same pass, which first forms x itself: the mixers' activations, from `parts` partial sums [W, parts, 256] of the down projection, added
    /// in the order of `MatrixBank.dotSource`. `rest` is then x.
    static func lateRowsLaunch(w: Int, parts: Int) -> Launch? {
        guard brief, !three, checkDirect, checkedSixteen, [2, 4, 8].contains(parts) else { return nil }
        let own = qwen4HCActHeader + """

            template <int S>
            inline uint4 late_octet(const device float* x, uint m, uint col) {
              float4 a[S], b[S];
              _Pragma("clang loop unroll(full)")
              for (uint s = 0; s < uint(S); ++s) {
                const device float4* p = (const device float4*)(x + (m * uint(S) + s) * 256u + col); a[s] = p[0]; b[s] = p[1];
              }
              // Neighbours first, as the threadgroup of the undivided launch adds its SIMD groups.
              _Pragma("clang loop unroll(full)")
              for (int n = S / 2; n > 0; n /= 2) {
                _Pragma("clang loop unroll(full)")
                for (int s = 0; s < n; ++s) { a[s] = a[2 * s] + a[2 * s + 1]; b[s] = b[2 * s] + b[2 * s + 1]; }
              }
              const bfloat4 u = bfloat4(a[0]), v = bfloat4(b[0]);
              return uint4(
                as_type<uint2>(bfloat4(hca_activate(u.x), hca_activate(u.y), hca_activate(u.z), hca_activate(u.w))),
                as_type<uint2>(bfloat4(hca_activate(v.x), hca_activate(v.y), hca_activate(v.z), hca_activate(v.w))));
            }
            """
        return MLXFast.metalKernel(
            name: "qwen4_accel_q8_rows_late_\(parts)", inputNames: ["x"], outputNames: ["rest", "grp", "lim", "octets"], source: rowsSource,
            header: header(false) + upLoss + "#define DIRECT 1\n#define SINGLE 1\n#define OCTETS 1\n#define LATE \(parts)\n" + own, ensureRowContiguous: true
        ).prepare(
            template: [("W", w), ("K", 256), ("LIM", factors(256)), ("FENCE", 0)], grid: (w * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, w, 256], [w, 4, 2], [w, factors(256)], [w, 36]], outputDTypes: [.bfloat16, .float32, .bfloat16, .float32])
    }

    private static func header(_ three: Bool) -> String {
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
            + "using namespace mpp::tensor_ops;\n#define THREE \(three ? 1 : 0)\n#define REST 252.0f\n#define BLK \(block)\n"
    }
    private static func rowsKernel(_ three: Bool, octets: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_rows_\(three ? 3 : 2)" + (octets ? "_octets" : ""), inputNames: ["x"],
            outputNames: ["top", "rest", "grp", "lim"] + (octets ? ["octets"] : []),
            source: rowsSource, header: header(three) + "#define OCTETS \(octets ? 1 : 0)\n", ensureRowContiguous: true)
    }
    private static func productKernel(_ three: Bool, part: Bool = false) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_product_\(three ? 3 : 2)" + (part ? "_part" : ""),
            inputNames: ["top", "rest", "grp", "lim", "w", "co", "cl"] + (part ? ["after"] : []),
            outputNames: ["y", "mask"], source: productSource, header: header(three), ensureRowContiguous: true)
    }
    private static let directRows = MLXFast.metalKernel(
        name: "qwen4_accel_q8_rows_direct", inputNames: ["x"],
        outputNames: ["rest", "grp", "lim", "octets"],
        source: rowsSource, header: header(false) + "#define DIRECT 1\n#define OCTETS 1\n", ensureRowContiguous: true)
    private static func directKernel(_ part: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_product_direct" + (part ? "_part" : ""),
            inputNames: ["rest", "grp", "lim", "w", "co", "cl"] + (part ? ["after"] : []),
            outputNames: ["y", "mask"], source: productSource, header: header(false) + "#define DIRECT 1\n", ensureRowContiguous: true)
    }
    private static let directProduct = directKernel(false), directPart = directKernel(true)
    private static let singleRows = MLXFast.metalKernel(
        name: "qwen4_accel_q8_rows_single", inputNames: ["x"],
        outputNames: ["rest", "grp", "lim", "octets"],
        source: rowsSource, header: header(false) + upLoss + "#define DIRECT 1\n#define SINGLE 1\n#define OCTETS 1\n", ensureRowContiguous: true)
    private static func singleKernel(_ part: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_product_single" + (part ? "_part" : ""),
            inputNames: ["rest", "grp", "lim", "w", "co", "cl"] + (part ? ["after"] : []),
            outputNames: ["y", "mask"], source: productSource, header: header(false) + "#define DIRECT 1\n#define SINGLE 1\n", ensureRowContiguous: true)
    }
    private static let singleProduct = singleKernel(false), singlePart = singleKernel(true)
    private static let rowsThree = rowsKernel(true, octets: brief), rowsMixed = rowsKernel(false, octets: brief), rowsPlain = rowsKernel(three, octets: false)
    private static let productThree = productKernel(true), productMixed = productKernel(false), productPart = productKernel(three, part: true)
    private static let redoKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo", inputNames: ["x", "w", "sc", "bi", "mask", "y1"], outputNames: ["y"],
        source: redoSource, header: "using namespace metal;\n", ensureRowContiguous: true)
    private static let briefKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo_brief", inputNames: ["x", "w", "sc", "bi", "mask", "y1", "octets"], outputNames: ["y"],
        source: briefSource, header: "using namespace metal;\n", ensureRowContiguous: true)
    /// `briefSource` with akki-rock05 f6ef6c6f's strip of rows: a threadgroup's row is `ty * STRIP + tx % STRIP` and its 32
    /// outputs start at `tx / STRIP * 32`, so neighbouring threadgroups take a few rows of one column block. nil (the strip is
    /// not used) if the line it replaces is not found once.
    private static let briefStripKernel: MLXFast.MLXFastKernel? = {
        let head = "const uint lane = thread_index_in_simdgroup, m = threadgroup_position_in_grid.x, first = threadgroup_position_in_grid.y * 32u;"
        guard briefSource.components(separatedBy: head).count == 2 else { return nil }
        let strip = [
            "const uint lane = thread_index_in_simdgroup, tx = threadgroup_position_in_grid.x, ty = threadgroup_position_in_grid.y;",
            "const uint m = REORDER ? ty * uint(STRIP) + tx % uint(STRIP) : tx;",
            "const uint first = (REORDER ? tx / uint(STRIP) : ty) * 32u;",
            "if (m >= uint(LIVE)) return;",
        ].joined(separator: "\n")
        return MLXFast.metalKernel(
            name: "qwen4_accel_q8_redo_brief_strip", inputNames: ["x", "w", "sc", "bi", "mask", "y1", "octets"], outputNames: ["y"],
            source: briefSource.replacingOccurrences(of: head, with: strip), header: "using namespace metal;\n", ensureRowContiguous: true)
    }()
    private static let colBriefKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo_col_brief", inputNames: ["x", "w", "sc", "bi", "mask", "y1", "octets"], outputNames: ["y"],
        source: colBriefSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let strideKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_list_stride", inputNames: ["x", "w", "sc", "bi", "mask", "y1", "octets"], outputNames: ["y"],
        source: strideSource, header: "using namespace metal;\n", ensureRowContiguous: true)
    private static let listKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo_list", inputNames: ["x", "w", "sc", "bi", "mask", "y1", "octets"], outputNames: ["y"],
        source: listSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    /// Load only. The integer sums are exact; a norm adds 2^-20 of the terms it was formed from before it is rounded up.
    private static let columns = MLXFast.metalKernel(
        name: "qwen4_accel_q8_columns", inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps", "alternate"],
        source: """
            const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, at = ((n >> 5u) * uint(K / 64) + g) * 64u + (n & 31u);
            const bfloat s0 = sc[n * uint(K / 64) + g], b0 = bi[n * uint(K / 64) + g];
            pairs[at] = s0; pairs[at + 32u] = b0;
            const float s = float(s0), b = float(b0), shifted = fma(s, 128.0f, b), square = float(BLK) * shifted * shifted;
            device bfloat* c = caps + n * uint(LIM);
            int whole = 0;
            for (uint h = 0; h < uint(64 / BLK); ++h) {
                int s1 = 0, s2 = 0;
                for (uint i = 0; i < uint(BLK / 4); ++i) {
                    const uint word = n * uint(K / 4) + g * 16u + h * uint(BLK / 4) + i, v = w[word] ^ 0x80808080u;
                    ((device uint*)codes)[word] = v;
                    const int4 q = int4(as_type<char4>(v));
                    s1 += q.x + q.y + q.z + q.w; s2 += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
                }
                whole += s2;
                const float own = s * s * float(s2);
                const float both = own + 2.0f * s * shifted * float(s1) + square;
                const float norm = sqrt(max(both, 0.0f) + 0x1p-20f * (own + square)) * (1.0f + 0x1p-20f);
                c[g * uint(64 / BLK) + h] = as_type<bfloat>(ushort((as_type<uint>(norm) + 0xffffu) >> 16));
            }
            const float rest = sqrt(s * s * float(whole)) * (1.0f + 0x1p-20f), level = metal::abs(shifted) * (1.0f + 0x1p-20f);
            c[uint(K / BLK) + g] = as_type<bfloat>(ushort((as_type<uint>(rest) + 0xffffu) >> 16));
            c[uint(K / BLK + K / 64) + g] = bfloat(metal::abs(b));   // exact
            c[uint(K / BLK + K / 32) + g] = as_type<bfloat>(ushort((as_type<uint>(level) + 0xffffu) >> 16));
            if (K == 2048 || K == 4096 || K == 256) {
                device bfloat* d = alternate + n * uint(LIM);
                for (uint h = 0; h < uint(64 / BLK); ++h)
                    d[g * uint(64 / BLK) + h] = c[g * uint(64 / BLK) + h];
                d[uint(K / BLK) + g] = whole > 480 * 480 ? bfloat(metal::abs(s)) : bfloat(0.0f);
                d[uint(K / BLK + K / 64) + g] = c[uint(K / BLK + K / 64) + g];
                d[uint(K / BLK + K / 32) + g] = c[uint(K / BLK + K / 32) + g];
            } else if (n == 0u && g == 0u) alternate[0] = bfloat(0.0f);
            """,
        header: "using namespace metal;\n#define BLK \(block)\n", ensureRowContiguous: true)

    /// x as bytes, each group's sum and unit, and the row half of the allowance.
    private static let rowsSource = """
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
        for (uint kk = 0; kk < uint(max(K / 2048, 1)); ++kk) {
          const uint col = (kk * 8u + sid) * 256u + lane * 8u;
        #if LATE
          const uint4 raw = late_octet<LATE>(x, m, col);   // x: the partial sums of `Qwen4ExpHCFused.WideLate`
        #else
          const uint4 raw = *(const device uint4*)(x + m * uint(K) + col);
        #endif
          const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
          const float4 aa = abs(a), ab = abs(b);
          float gm = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
          gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2)); gm = max(gm, simd_shuffle_xor(gm, 4));
          const int ex = int(as_type<uint>(gm) >> 23) - 127;
          const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
        #if DIRECT
        #if SINGLE
          // For each partial dot use U = 128 sum |x|. When the code norm is at
          // most 480, Cauchy also gives U = 480 ||x||. The extra table selects
          // the difference for larger code norms. Squaring is safe in the admitted
          // range. Leave space for the norm calculation and at most 63 additions.
          float piece = (aa.x + aa.y) + (aa.z + aa.w) + (ab.x + ab.y) + (ab.z + ab.w);
          float power = dot(a, a) + dot(b, b);
          for (uint u = 1; u <= 4; u *= 2) {
            piece += simd_shuffle_xor(piece, u);
            power += simd_shuffle_xor(power, u);
          }
          const float limit = 128.0f * piece;
          const float smaller = FENCE == 1 ? limit : min(limit, 480.0f * sqrt(power));
          float2 cost;
          float fine_cost = 0.0f, room = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint level = 0; level < 2; ++level) {
            const float bound = level == 0 ? smaller : limit;
            const int e = int(as_type<uint>(bound * (1.0f + 0x1p-10f)) >> 23) - 127;
            const bool regular = some && e > -80 && e < 90;
            const float inv = regular ? as_type<float>(uint(23 - e + 127) << 23) : 0.0f;
            const float h = regular ? as_type<float>(uint(e - 23 + 127) << 23) : 0.0f;
            // As below, a loss at spacing h consumes one leaf off that grid.
            // All smaller spacings together sum to h. Their losses can only
            // consume leaves also off the h/2 grid. Allow a full spacing per loss,
            // or at K = 256 what `upLoss` says.
            const float4 xa = rint(a * inv) * h, xb = rint(b * inv) * h;
            const float4 ya = rint(a * (2.0f * inv)) * (h * 0.5f), yb = rint(b * (2.0f * inv)) * (h * 0.5f);
            const float4 due = select(float4(0), float4(h), a != xa) + select(float4(0), float4(h), b != xb);
            const float4 extra = select(float4(0), float4(h), a != ya) + select(float4(0), float4(h), b != yb);
            cost[level] = regular ? dot(due + extra, float4(K == 256 ? UP_LOSS : 1.0f)) : limit;
            if (level == 0 && FENCE != 0 && regular) {
              // For any subset of the signed products, the exact sum has
              // magnitude <= (total absolute mass + |full signed dot|)/2.
              // The guard includes room for both the full dot and an
              // arbitrary partial sum to have had FP32 rounding error.
              // If |D| + U * (1 + 2^-8) < 2^(e+1), each subtree
              // remains below 2^e. The largest spacing is then h/2.
              // Count off-grid inputs for h/2 and h/4 in that case.
              const float ceiling = h * 0x1p24f;
              room = ceiling - bound * (1.0f + 0x1p-8f);
              const float4 za = rint(a * (4.0f * inv)) * (h * 0.25f);
              const float4 zb = rint(b * (4.0f * inv)) * (h * 0.25f);
              const float4 tail = select(float4(0), float4(h), a != za) + select(float4(0), float4(h), b != zb);
              fine_cost = dot(extra + tail, float4(0.5f));
            }
          }
        #else
          // Keep x unchanged. For 32 values of absolute mass M, all intermediate magnitudes are
          // at most 128 M times the allowance for 31 additions. The 2^-10 margin also covers
          // formation of M. One ULP at the resulting binade is h = 2^(floor(log2(M padded)) - 16).
          // On an FP32 addition tree a rounding with spacing u consumes an input not divisible by
          // u and returns a multiple of u. For each u <= h the number of such roundings is bounded
          // by the count of leaves off the h grid. Sum u over the binary spacings, at most 2h.
          // Charge 4h per off-grid input, allowing twice that sum even for a full ULP per rounding.
          // Integer codes can only reduce the number off grid. Check this assumption at load too.
          float piece = (aa.x + aa.y) + (aa.z + aa.w) + (ab.x + ab.y) + (ab.z + ab.w);
          piece += simd_shuffle_xor(piece, 1); piece += simd_shuffle_xor(piece, 2);
          const int e = int(as_type<uint>(piece * (1.0f + 0x1p-10f)) >> 23) - 127;
          const bool regular = some && e > -80 && e < 80;
          const float inv = regular ? as_type<float>(uint(16 - e + 127) << 23) : 0.0f;
          const float h = regular ? as_type<float>(uint(e - 16 + 127) << 23) : 0.0f;
          const float4 xa = rint(a * inv) * h, xb = rint(b * inv) * h;
          const float4 cost = select(float4(0), float4(h), a != xa) + select(float4(0), float4(h), b != xb);
        #endif
          *(device uint4*)(rest + m * uint(K) + col) = raw;
        #else
          const float up = some ? as_type<float>(uint(6 - ex + 127) << 23) : 0.0f, unit = some ? as_type<float>(uint(ex - 6 + 127) << 23) : 0.0f;
        #if THREE
          // A 24-bit whole number as three signed bytes, unit = the top one's. Half the scale of the mixed form, so the top byte stays below 65.
          // Only values below 2^-14 of the group's largest lose anything here; what they lose is la, lb.
          const float4 fa = rint(a * (up * 0x1p15f)), fb = rint(b * (up * 0x1p15f));
          const float fine = unit * 0x1p-15f;
          int4 ia = int4(fa), ib = int4(fb);
          const int4 ra = ((ia + 128) & 255) - 128, rb = ((ib + 128) & 255) - 128; ia = (ia - ra) >> 8; ib = (ib - rb) >> 8;
          const int4 qa = ((ia + 128) & 255) - 128, qb = ((ib + 128) & 255) - 128; ia = (ia - qa) >> 8; ib = (ib - qb) >> 8;
          *(device char4*)(top + m * uint(K) + col) = char4(ia); *(device char4*)(top + m * uint(K) + col + 4u) = char4(ib);
          *(device char4*)((device int8_t*)rest + m * uint(K) + col) = char4(qa); *(device char4*)((device int8_t*)rest + m * uint(K) + col + 4u) = char4(qb);
          *(device char4*)((device int8_t*)rest + (m + uint(W)) * uint(K) + col) = char4(ra); *(device char4*)((device int8_t*)rest + (m + uint(W)) * uint(K) + col + 4u) = char4(rb);
          const float4 la = a - fa * fine, lb = b - fb * fine;
        #else
          const float4 fa = min(rint(a * up), 127.0f), fb = min(rint(b * up), 127.0f);
          *(device char4*)(top + m * uint(K) + col) = char4(int4(fa)); *(device char4*)(top + m * uint(K) + col + 4u) = char4(int4(fb));
          const float4 la = a - fa * unit, lb = b - fb * unit;   // exact, and a bf16 value: a multiple of x's last bit, at most 2^7 of them
          ((device bfloat4*)(rest + m * uint(K) + col))[0] = bfloat4(la); ((device bfloat4*)(rest + m * uint(K) + col))[1] = bfloat4(lb);
        #endif
        #endif
          // Row factors of the allowance, in units of 2^-24. All partial sums of the octet's products are exact as long as they fit 24 bits
          // above the lowest bit in use; only the prefixes that do not are counted: pre (against the norm of w), walkP and walkT (against |b|).
        #define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))
        #define RED8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
          const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          constexpr int B = BLK < 8 ? BLK : 8, Parts = 8 / B;   // the octet's part of the blocks that share one norm
          float sq[Parts] = {}, pre[Parts] = {};
          float s = 0.0f, mass = 0.0f, low = INFINITY, walkP = 0.0f, walkT = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) {
            sq[j / B] = fma(v[j], v[j], sq[j / B]); s = j == 0 ? v[0] : s + v[j]; mass += abs(v[j]); low = v[j] == 0.0f ? low : min(low, abs(v[j]));
            const float cap = LSB(low) * 131072.0f; const bool deep = low > 0x1p-100f;
            if (j != 0 && !(mass * 256.0f < cap && deep)) {
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h <= j / B; ++h) pre[h] += sqrt(sq[h]) + 0x1p-60f;
              walkP += abs(s);
            }
            if (j != 0 && !(mass * 1.01f < cap && deep)) walkT += abs(s);
          }
          // Two roundings of scale * p + bias * t (it need not be fused), the additions into the lane's sum, and the first two levels of the closing tree.
          const uint step = kk * 8u + sid, steps = uint(K / 256);
          const float count = float(steps - max(step, 1u) + 4u), grow = 1.0f + 0x1p-10f;
          float along = abs(s), total = s;
        #if OCTETS
          octets[m * uint(K / 8 + K / 64) + (col >> 3u)] = s;
        #endif
        #if DIRECT
        #if SINGLE
          float2 loss = cost;
          RED8(fine_cost)
        #else
          float loss = regular ? dot(cost, float4(4.0f)) : piece * 128.0f;
        #endif
          RED8(total) RED8(along) RED8(walkP) RED8(walkT) RED8(mass) RED8(loss) LOW8(low)
        #else
          const float4 ea = abs(la), eb = abs(lb);
          float rmass = (ea.x + ea.y + ea.z + ea.w) + (eb.x + eb.y + eb.z + eb.w), rsq = dot(la, la) + dot(lb, lb);
          RED8(total) RED8(along) RED8(walkP) RED8(walkT) RED8(mass) RED8(rmass) RED8(rsq) LOW8(low)
        #endif
        #if OCTETS
          if ((lane & 7u) == 0u) octets[m * uint(K / 8 + K / 64) + uint(K / 8) + (col >> 6u)] = usable ? low : 0.0f;
        #endif
          const bool sumExact = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);
        #if BLK == 64
          float ao = fma(sqrt(sq[0]) + 0x1p-60f, count, pre[0]); ao *= ao; RED8(ao)
          if ((lane & 7u) == 0u) lim[m * uint(LIM) + (col >> 6u)] = UP16(usable ? sqrt(ao) * grow : 0.0f);
        #else
          _Pragma("clang loop unroll(full)")
          for (int h = 0; h < Parts; ++h) lim[m * uint(LIM) + (col + uint(h * B)) / uint(B)] = UP16(usable ? fma(sqrt(sq[h]) + 0x1p-60f, count, pre[h]) * grow : 0.0f);
        #endif
        #if DIRECT
        #if SINGLE
          const float least = FENCE == 0 ? loss.x : fine_cost;
          const float left = FENCE == 1 ? 0.0f : max(0.0f, loss.y - least) * 0x1p24f;
          const float scaled = loss.x * (0x1p24f * grow);
        #else
          // The direct loss multiplies abs(scale) inside the product. No extra column table.
          const float left = 0.0f, scaled = loss * (0x1p24f * grow);
        #endif
        #else
        #if THREE
          // The part left out multiplies s (q - 128) only. 2^-10: the int32 to float conversion's share of the lowest byte.
          float gsq = dot(a, a) + dot(b, b); RED8(gsq)
          const float left = 0x1p24f * (rmass == 0.0f ? 0.0f : sqrt(rsq) + 0x1p-58f) + 0x1p-10f * (sqrt(gsq) + 0x1p-60f), scaled = unit * 0x1p-7f;
        #else
          // REST: the allowance for the FP32 product of the rest, in units of 2^-24 * sum |r q'|. 63 is what 64 FP32 additions can lose in any
          // order; four times that is carried in every group, also where the sums fit 24 bits and would come out exact.
          const float left = rmass == 0.0f ? 0.0f : REST * (sqrt(rsq) + 0x1p-58f), scaled = unit;
        #endif
        #endif
          if ((lane & 7u) == 0u) {
            const uint g = col >> 6u, at = m * uint(LIM) + uint(K / BLK) + g;
        #if DIRECT
            // The mixers' 256 columns: values however far below the group's largest need no test. Each is charged one or two spacings of the product and
            // its prefixes as ones that round. What is flushed to 0 adds up to less than 2^-100, and an output settled above 2^-60 has 2^-89 to spare.
            const bool valid = usable && (K == 256 || low >= 0x1p-80f);
        #if SINGLE
            if (FENCE == 0) {
              ((device float2*)grp)[m * uint(K / 64) + g] = float2(valid ? total : NAN, valid ? scaled : INFINITY);
            } else {
              ((device float4*)grp)[m * uint(K / 64) + g] = float4(valid ? total : NAN, valid ? scaled : INFINITY, valid ? least * (0x1p24f * grow) : INFINITY, room);
            }
        #else
            ((device float2*)grp)[m * uint(K / 64) + g] = float2(valid ? total : NAN, valid ? scaled : INFINITY);
        #endif
        #else
            ((device float2*)grp)[m * uint(K / 64) + g] = float2(usable ? total : NAN, scaled);   // an unusable group sends its row to the redo stage
        #endif
            lim[at] = UP16(usable ? left * grow : 0.0f);                                                        // against |s (q - 128)|
            lim[at + uint(K / 64)] = UP16(usable ? (2.0f * along + walkP + walkT) * grow : 0.0f);                      // against |b|
            lim[at + uint(K / 32)] = UP16(usable ? ((THREE ? 4.0f : 3.0f) * abs(total) + (sumExact ? 0.0f : abs(total) + 2.0f * along + walkT)) * grow : 0.0f);   // against |b + 128 s|
          }
        }
        """

    /// The accelerator product, the allowance, and one bit per output that has to be recomputed.
    private static let productSource = """
        const uint m0 = threadgroup_position_in_grid.x * uint(MT), o0 = threadgroup_position_in_grid.y * uint(NT);
        const uint n0 = o0 + (o0 >= uint(LOW) ? uint(SKIP) : 0u) + (o0 >> 8u) * uint(GAP);   // the first output, and its column of the tables
        #if DIRECT
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
        #if SINGLE
        constexpr int DOT = 64;
        #else
        constexpr int DOT = 32;
        #endif
        constexpr auto desc = matmul2d_descriptor(MT, NT, DOT, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<SG>> op;
        auto l0 = L.template slice<DOT, MT>(0, 0); auto y0 = Y.template slice<DOT, NT>(0, 0);
        auto ih = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        #else
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>(top) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        #if THREE
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> L(const_cast<device int8_t*>((const device int8_t*)rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> R(const_cast<device int8_t*>((const device int8_t*)rest) + (m0 + uint(W)) * uint(K), dextents<int32_t, 2>(K, MT));
        #else
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        #endif
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
        constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<SG>> op;
        auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
        auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #if THREE
        auto il = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        auto ir = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #else
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        #endif
        #endif
        constexpr uint C = uint(CAP);
        // Which lane holds which output, and where, is the library's choice, and the products are combined entry by entry. CHECK, at load:
        // a four counts only if all products place it alike; whatever else a lane holds is marked.
        #define HOLDS(T, i) (uint(i) < uint(T.get_capacity()) && T.is_valid_element(uint16_t(i)))
        #define PLACED(T, i, m, n) (HOLDS(T, i) && uint(T.get_multidimensional_index(uint16_t(i))[0]) == uint(n) && uint(T.get_multidimensional_index(uint16_t(i))[1]) == uint(m))
        #define REOPEN(i) { const auto to = ih.get_multidimensional_index(uint16_t(i)); mask[(m0 + uint(to[1])) * uint(N / 4) + ((o0 + uint(to[0])) >> 2u)] = 15u; }
        float4 tot[C / 4]; ushort mi[C / 4], ni[C / 4]; bool fits[C / 4];
        float4 run[C / 4];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 4; ++c) { const auto at = ih.get_multidimensional_index(uint16_t(4 * c)); tot[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
          run[c] = 0;
          if (CHECK == 0) continue;
          bool ok = (ni[c] & 3u) == 0u;
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < 4; ++j) {
            ok = ok && PLACED(ih, 4 * c + j, mi[c], ni[c] + j) && PLACED(il, 4 * c + j, mi[c], ni[c] + j);
        #if THREE
            ok = ok && PLACED(ir, 4 * c + j, mi[c], ni[c] + j);
        #endif
          }
          fits[c] = ok;
        }
        _Pragma("clang loop unroll(disable)")
        for (int g = 0; g < K / 64; ++g) {
        #if DIRECT
          auto a0 = L.template slice<DOT, MT>(g * 64, 0); auto b0 = Y.template slice<DOT, NT>(g * 64, 0);
        #if SINGLE
          op.run(a0, b0, ih);
        #else
          auto a1 = L.template slice<DOT, MT>(g * 64 + 32, 0); auto b1 = Y.template slice<DOT, NT>(g * 64 + 32, 0);
          op.run(a0, b0, ih);
          op.run(a1, b1, il);
        #endif
        #else
          auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
          op.run(hs, ys, ih);
          op.run(ls, ys, il);
        #if THREE
          auto rs = R.template slice<64, MT>(g * 64, 0);
          op.run(rs, ys, ir);
        #endif
        #endif
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
            const float4 sv = float4(*(const device bfloat4*)(co + at)), bv = float4(*(const device bfloat4*)(co + at + 32u));
        #if SINGLE
            const uint pos = (m0 + mi[c]) * uint(K / 64) + uint(g);
            const float4 gx = FENCE == 0 ? float4(((const device float2*)grp)[pos], 0.0f, 0.0f)
                : ((const device float4*)grp)[pos];
        #else
            const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
        #endif
            // sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
            const float4 bp = fma(sv, 128.0f, bv);
        #if DIRECT
        #if SINGLE
            const float4 dg = float4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3]);
            const float4 paid = FENCE == 0 ? float4(gx.y)
                : select(float4(gx.y), float4(gx.z), abs(dg) < gx.w);
            run[c] += paid * abs(sv);
        #else
            const float4 high = float4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3]);
            const float4 low = float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]);
            const float4 dg = high + low;
            // Charge for the two partial dots and the addition combining them, in units of 2^-24.
            run[c] += (gx.y + abs(dg)) * abs(sv);
        #endif
        #elif THREE
            const int4 hl = (int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3]) << 8) + int4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]);
            const float4 dg = fma(float4(hl), gx.y, float4(int4(ir[4 * c], ir[4 * c + 1], ir[4 * c + 2], ir[4 * c + 3])) * (gx.y * 0x1p-8f));
        #else
            const float4 dg = fma(float4(int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3])), gx.y, float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]));
        #endif
            const float4 t = fma(dg, sv, gx.x * bp);
            tot[c] += t;
            run[c] += fma(abs(t), THREE ? 6.0f : 5.0f, abs(tot[c]));
          }
        }
        // Row factors times column factors: non-negative terms, both factors bf16 and rounded up; the final factor carries 2^-6.
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(LIM), dextents<int32_t, 2>(LIM, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(LIM), dextents<int32_t, 2>(LIM, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, LIM, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<LIM, MT>(0, 0); auto zs = Z.template slice<LIM, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        bop.run(ps, zs, ib);
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 4; ++c) {
          if (CHECK != 0) {
            bool ok = fits[c];
            for (uint16_t j = 0; j < 4; ++j) ok = ok && PLACED(ib, 4 * c + j, mi[c], ni[c] + j);
            if (!ok) {
              for (uint16_t j = 0; j < 4; ++j) if (HOLDS(ih, 4 * c + j)) REOPEN(4 * c + j)
              continue;
            }
          } else if (!ih.is_valid_element(uint16_t(4 * c))) continue;
          const uint m = m0 + mi[c], n = o0 + ni[c];
          const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]));
          const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d);
          *(device bfloat4*)(y + m * uint(N) + n) = a;
          const bool4 same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
          mask[m * uint(N / 4) + (n >> 2u)] = uchar((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u));
        }
        if (CHECK != 0) for (uint i = C; i < uint(ih.get_capacity()); ++i) if (HOLDS(ih, i)) REOPEN(i)
        """

    /// The marked outputs again, in the fragment kernel's order: 32 lanes of eight columns, then pairs of lanes.
    private static let redoSource = """
        const uint lane = thread_index_in_simdgroup, m = threadgroup_position_in_grid.x, first = threadgroup_position_in_grid.y * uint(32 * SPAN);
        uint open[SPAN]; uint any_open = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint p = 0; p < uint(SPAN); ++p) {
          const uint nb = first + p * 32u;
          const uint own = lane < 8u && nb < uint(N) ? uint(mask[m * uint(N / 4) + (nb >> 2u) + lane]) << (lane * 4u) : 0u;
          open[p] = simd_or(own); any_open |= open[p];
          if (nb < uint(N)) y[m * uint(N) + nb + lane] = y1[m * uint(N) + nb + lane];
        }
        simdgroup_barrier(mem_flags::mem_device);
        if (any_open == 0u) return;
        const device bfloat* xr = x + m * uint(K) + lane * 8u;

        uint4 xw[K / 256]; float sm[K / 256];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < uint(K / 256); ++i) {
          xw[i] = *(const device uint4*)(xr + i * 256u);
          const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
          float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w; sm[i] = s;
        }
        uint p = 0u, bits = open[0];
        #define RECOMPUTE(OCTET) \\
        while (true) { \\
          while (bits == 0u) { if (++p >= uint(SPAN)) return; bits = open[p]; } \\
          const uint n = first + p * 32u + ctz(bits); bits &= bits - 1u; \\
          const device int8_t* wr = w + n * uint(K) + lane * 8u; \\
          const uint c0 = n * uint(K / 64) + (lane >> 3u); \\
          float sum = 0.0f; \\
          _Pragma("clang loop unroll(full)") \\
          for (uint i = 0; i < uint(K / 256); ++i) { \\
            const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw)); \\
            const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u; \\
            const float4 wa = float4(as_type<uchar4>(ww.x)), wc = float4(as_type<uchar4>(ww.y)); \\
            float q; OCTET \\
            sum += fma(float(sc[c0 + i * 4u]), q, sm[i] * float(bi[c0 + i * 4u])); \\
          } \\
          sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4); \\
          sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16); \\
          if (lane == 0u) y[m * uint(N) + n] = bfloat(sum); \\
        }
        #define CHAIN q = xa.x * wa.x; q = fma(xa.y, wa.y, q); q = fma(xa.z, wa.z, q); q = fma(xa.w, wa.w, q); \\
          q = fma(xc.x, wc.x, q); q = fma(xc.y, wc.y, q); q = fma(xc.z, wc.z, q); q = fma(xc.w, wc.w, q);
        // Fused, as MLX's own sum is: from |x| of about 2^120 on x c alone can overflow, and a product rounded by itself gave NaN for its infinity.
        RECOMPUTE(CHAIN)
        """

    /// The same values with fewer steps. `rows` has formed the octet sums already, in the engine kernel's order. Each output is
    /// written once: by its own lane when it is not marked, by lane 0 when it is (akki-rock05, 8ae9192d).
    /// A byte c is read as the half c 2^-24, and the scale takes the 2^24. A bf16 times a byte is exact, so it may be fused into
    /// the addition. Every sum of an octet is then the engine's times 2^-24, rounding included, as long as none falls below
    /// FP32's normal range: with every x zero or at least 2^-93 all of them are multiples of 2^-124. Other rows, and those
    /// with a group out of range (0 in `octets`), take the engine's steps one by one.
    private static let briefSource = """
        const uint lane = thread_index_in_simdgroup, m = threadgroup_position_in_grid.x, first = threadgroup_position_in_grid.y * 32u;
        constexpr uint P = uint(K / 256);
        const uint skip = (first >= uint(LOW) ? uint(SKIP) : 0u) + (first >> 8u) * uint(GAP);   // from an output to its column of the tables
        uint bits = simd_or(lane < 8u ? uint(mask[m * uint(N / 4) + (first >> 2u) + lane]) << (lane * 4u) : 0u);
        if (((bits >> lane) & 1u) == 0u) y[m * uint(N) + first + lane] = y1[m * uint(N) + first + lane];
        if (bits == 0u) return;
        const device bfloat* xr = x + m * uint(K) + lane * 8u;
        const device float* octet = octets + m * uint(K / 8 + K / 64);
        uint4 xw[P]; float sm[P];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < P; ++i) { xw[i] = *(const device uint4*)(xr + i * 256u); sm[i] = octet[i * 32u + lane]; }
        #define RECOMPUTE(OCTET, SCALE) \\
        while (bits != 0u) { \\
          const uint n = first + ctz(bits); bits &= bits - 1u; \\
          const device int8_t* wr = w + (n + skip) * uint(K) + lane * 8u; \\
          const uint c0 = (n + skip) * uint(K / 64) + (lane >> 3u); \\
          float sum = 0.0f; \\
          _Pragma("clang loop unroll(full)") \\
          for (uint i = 0; i < P; ++i) { \\
            const float4 a = float4(as_type<bfloat4>(xw[i].xy)), b = float4(as_type<bfloat4>(xw[i].zw)); \\
            const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u; \\
            float q; OCTET \\
            sum += fma(float(sc[c0 + i * 4u]) * SCALE, q, sm[i] * float(bi[c0 + i * 4u])); \\
          } \\
          sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4); \\
          sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16); \\
          if (lane == 0u) y[m * uint(N) + n] = bfloat(sum); \\
        }
        #define BRIEF const uint2 even = ww & 0x00FF00FFu, odd = (ww >> 8u) & 0x00FF00FFu; \\
          const half2 h0 = as_type<half2>(even.x), h1 = as_type<half2>(odd.x), h2 = as_type<half2>(even.y), h3 = as_type<half2>(odd.y); \\
          q = a.x * float(h0.x); q = fma(a.y, float(h1.x), q); q = fma(a.z, float(h0.y), q); q = fma(a.w, float(h1.y), q); \\
          q = fma(b.x, float(h2.x), q); q = fma(b.y, float(h3.x), q); q = fma(b.z, float(h2.y), q); q = fma(b.w, float(h3.y), q);
        // Fused, as MLX's own sum is: from |x| of about 2^120 on x c alone can overflow, and a product rounded by itself gave NaN for its infinity.
        #define WHOLE const float4 ca = float4(as_type<uchar4>(ww.x)), cb = float4(as_type<uchar4>(ww.y)); \\
          q = a.x * ca.x; q = fma(a.y, ca.y, q); q = fma(a.z, ca.z, q); q = fma(a.w, ca.w, q); \\
          q = fma(b.x, cb.x, q); q = fma(b.y, cb.y, q); q = fma(b.z, cb.z, q); q = fma(b.w, cb.w, q);
        if (simd_all(octet[uint(K / 8) + lane] >= 0x1p-93f)) { RECOMPUTE(BRIEF, 0x1p24f) } else { RECOMPUTE(WHOLE, 1.0f) }
        """

    /// Column-major work-stealing weight-reusing brief redo for K == 2048.
    /// Caches each dirty column's full weight row (16 regs) + scales/biases once across all dirty rows, reads precomputed
    /// octet sums from `rows`, uses half-precision byte decode when row min-|x| >= 2^-93, and falls back per-row to the
    /// engine's own steps otherwise. Bit-identical to `briefSource` for every whole projection and every `Cut` (LOW/SKIP/GAP).
    private static let colBriefSource = """
        const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
        const uint nb = threadgroup_position_in_grid.x * 32u;
        if (nb >= uint(N)) return;

        threadgroup uint tg_dirty[32][4];
        threadgroup uint tg_row_brief[4];
        threadgroup atomic_uint tg_next;
        if (sid == 0u && lane == 0u) atomic_store_explicit(&tg_next, 0u, memory_order_relaxed);
        if (sid < 4u && lane == 0u) tg_row_brief[sid] = 0xffffffffu;

        // Phase 1a: Coalesced copy y1 -> y across 8 SIMD groups (256 threads).
        for (uint m = sid; m < uint(W); m += 8u) {
          y[m * uint(N) + nb + lane] = y1[m * uint(N) + nb + lane];
        }

        // Phase 1b: Transpose per-row dirty masks into per-column 128-bit bitmasks via simd_ballot (zero atomics).
        if (sid < 4u) {
          const uint my_row = sid * 32u + lane;
          _Pragma("clang loop unroll(full)")
          for (uint q = 0u; q < 8u; ++q) {
            const uchar b = (my_row < uint(W)) ? mask[my_row * uint(N / 4) + (nb >> 2u) + q] : uchar(0);
            const uint m0 = uint(simd_vote::vote_t(simd_ballot((b & 1u) != 0u)));
            const uint m1 = uint(simd_vote::vote_t(simd_ballot((b & 2u) != 0u)));
            const uint m2 = uint(simd_vote::vote_t(simd_ballot((b & 4u) != 0u)));
            const uint m3 = uint(simd_vote::vote_t(simd_ballot((b & 8u) != 0u)));
            if (lane == 0u) {
              tg_dirty[q * 4u + 0u][sid] = m0; tg_dirty[q * 4u + 1u][sid] = m1;
              tg_dirty[q * 4u + 2u][sid] = m2; tg_dirty[q * 4u + 3u][sid] = m3;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1c: Check per-row brief eligibility (all 32 group min-|x| >= 2^-93) across 8 SIMD groups.
        for (uint m = sid; m < uint(W); m += 8u) {
          const bool ok = simd_all(octets[m * uint(K / 8 + K / 64) + uint(K / 8) + lane] >= 0x1p-93f);
          if (!ok && lane == 0u) {
            atomic_fetch_and_explicit((threadgroup atomic_uint*)&tg_row_brief[m >> 5u], ~(1u << (m & 31u)), memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        const bool all_brief = (tg_row_brief[0] & tg_row_brief[1] & tg_row_brief[2] & tg_row_brief[3]) == 0xffffffffu;

        constexpr uint P = uint(K / 256);
        const uint skip = (nb >= uint(LOW) ? uint(SKIP) : 0u) + (nb >> 8u) * uint(GAP);

        // Phase 2: Dynamic work-stealing across 32 columns; cache full K=2048 weight row once per dirty column.
        while (true) {
          uint c = 0u;
          if (lane == 0u) c = atomic_fetch_add_explicit(&tg_next, 1u, memory_order_relaxed);
          c = simd_broadcast_first(c);
          if (c >= 32u) break;
          uint b0 = tg_dirty[c][0], b1 = tg_dirty[c][1], b2 = tg_dirty[c][2], b3 = tg_dirty[c][3];
          if ((b0 | b1 | b2 | b3) == 0u) continue;
          const uint n = nb + c;
          const uint tbl_n = n + skip;
          const device int8_t* wr = w + tbl_n * uint(K) + lane * 8u;
          const uint c0 = tbl_n * uint(K / 64) + (lane >> 3u);

          uint2 ww[P]; float sc_v[P], bi_v[P];
          _Pragma("clang loop unroll(full)")
          for (uint i = 0u; i < P; ++i) {
            ww[i] = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;
            sc_v[i] = float(sc[c0 + i * 4u]);
            bi_v[i] = float(bi[c0 + i * 4u]);
          }
          if (all_brief) {
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < P; ++i) sc_v[i] *= 0x1p24f;
            while ((b0 | b1 | b2 | b3) != 0u) {
              uint r0 = 0u;
              if (b0) { r0 = ctz(b0); b0 &= b0 - 1u; }
              else if (b1) { r0 = 32u + ctz(b1); b1 &= b1 - 1u; }
              else if (b2) { r0 = 64u + ctz(b2); b2 &= b2 - 1u; }
              else { r0 = 96u + ctz(b3); b3 &= b3 - 1u; }
              const device bfloat* xr = x + r0 * uint(K) + lane * 8u;
              const device float* oc = octets + r0 * uint(K / 8 + K / 64) + lane;
              float sum = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (uint i = 0u; i < P; ++i) {
                const uint4 xw = *(const device uint4*)(xr + i * 256u);
                const float4 a = float4(as_type<bfloat4>(xw.xy)), b = float4(as_type<bfloat4>(xw.zw));
                const uint2 even = ww[i] & 0x00FF00FFu, odd = (ww[i] >> 8u) & 0x00FF00FFu;
                const half2 h0 = as_type<half2>(even.x), h1 = as_type<half2>(odd.x), h2 = as_type<half2>(even.y), h3 = as_type<half2>(odd.y);
                float q = a.x * float(h0.x); q = fma(a.y, float(h1.x), q); q = fma(a.z, float(h0.y), q); q = fma(a.w, float(h1.y), q);
                q = fma(b.x, float(h2.x), q); q = fma(b.y, float(h3.x), q); q = fma(b.z, float(h2.y), q); q = fma(b.w, float(h3.y), q);
                sum += fma(sc_v[i], q, oc[i * 32u] * bi_v[i]);
              }
              sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
              sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
              if (lane == 0u) y[r0 * uint(N) + n] = bfloat(sum);
            }
          } else {
            while ((b0 | b1 | b2 | b3) != 0u) {
              uint r0 = 0u;
              if (b0) { r0 = ctz(b0); b0 &= b0 - 1u; }
              else if (b1) { r0 = 32u + ctz(b1); b1 &= b1 - 1u; }
              else if (b2) { r0 = 64u + ctz(b2); b2 &= b2 - 1u; }
              else { r0 = 96u + ctz(b3); b3 &= b3 - 1u; }
              const bool rb = ((tg_row_brief[r0 >> 5u] >> (r0 & 31u)) & 1u) != 0u;
              const device bfloat* xr = x + r0 * uint(K) + lane * 8u;
              const device float* oc = octets + r0 * uint(K / 8 + K / 64) + lane;
              float sum = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (uint i = 0u; i < P; ++i) {
                const uint4 xw = *(const device uint4*)(xr + i * 256u);
                const float4 a = float4(as_type<bfloat4>(xw.xy)), b = float4(as_type<bfloat4>(xw.zw));
                if (rb) {
                  const uint2 even = ww[i] & 0x00FF00FFu, odd = (ww[i] >> 8u) & 0x00FF00FFu;
                  const half2 h0 = as_type<half2>(even.x), h1 = as_type<half2>(odd.x), h2 = as_type<half2>(even.y), h3 = as_type<half2>(odd.y);
                  float q = a.x * float(h0.x); q = fma(a.y, float(h1.x), q); q = fma(a.z, float(h0.y), q); q = fma(a.w, float(h1.y), q);
                  q = fma(b.x, float(h2.x), q); q = fma(b.y, float(h3.x), q); q = fma(b.z, float(h2.y), q); q = fma(b.w, float(h3.y), q);
                  sum += fma(sc_v[i] * 0x1p24f, q, oc[i * 32u] * bi_v[i]);
                } else {
                  const float4 ca = float4(as_type<uchar4>(ww[i].x)), cb = float4(as_type<uchar4>(ww[i].y));   // fused, as in `briefSource`
                  float q = a.x * ca.x; q = fma(a.y, ca.y, q); q = fma(a.z, ca.z, q); q = fma(a.w, ca.w, q);
                  q = fma(b.x, cb.x, q); q = fma(b.y, cb.y, q); q = fma(b.z, cb.z, q); q = fma(b.w, cb.w, q);
                  sum += fma(sc_v[i], q, oc[i * 32u] * bi_v[i]);
                }
              }
              sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
              sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
              if (lane == 0u) y[r0 * uint(N) + n] = bfloat(sum);
            }
          }
        }
        """

    /// Keep the producer's BF16 row and its eight-term sums. One group takes
    /// two or four open columns at a time and advances by the number
    /// handled by all SIMD groups. This is valid on each output cut,
    /// including the disjoint interleaved query and gate columns.
    /// The sum, scale and byte expansion follow the brief kernel. Each nonzero
    /// activation is at least 2^-93 on the fast path, so multiplying by a
    /// byte times 2^-24 has normal FP32 quantum at least 2^-124. Other rows
    /// take the original operations. The input codes here are the unchanged
    /// bytes of the packed weight. Only the product uses centred codes.
    private static let strideSource = """
        const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup, me = sid * 32u + lane;
        const uint m = threadgroup_position_in_grid.x % uint(W), first = threadgroup_position_in_grid.x / uint(W) * uint(SPAN);
        constexpr uint P = uint(K / 256), T = uint(SGS) * 32u, EACH = uint(SPAN) / (T * 4u);   // EACH: fours of outputs a lane looks after
        static_assert(EACH > 0u && EACH <= 8u && EACH * T * 4u == uint(SPAN), "whole fours a lane");
        threadgroup uint4 row[K / 8]; threadgroup float sums[K / 8];
        threadgroup ushort list[SPAN]; threadgroup uint counts[SGS];

        const device uint4* xr = (const device uint4*)(x + m * uint(K));
        const device float* octet = octets + m * uint(K / 8 + K / 64);
        #define COLUMN(c) ((c) + ((c) >= uint(LOW) ? uint(SKIP) : 0u) + ((c) >> 8u) * uint(GAP))   // from an output to its column of the tables
        uint own = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < EACH; ++j) {
          const uint c = first + (me * EACH + j) * 4u, at = m * uint(N) + c;
          if (c < uint(N)) { own |= uint(mask[at >> 2u]) << (j * 4u); *(device bfloat4*)(y + at) = *(const device bfloat4*)(y1 + at); }
        }
        const uint before = simd_prefix_exclusive_sum(popcount(own)), mine = simd_sum(popcount(own));
        _Pragma("clang loop unroll(full)")
        for (uint i = me; i < uint(K / 8); i += T) {
          row[i] = xr[i];
          sums[i] = octet[i];
        }
        const device float* scale_test = octet + uint(K / 8);
        bool allowed = true;
        for (uint i = lane; i < uint(K / 64); i += 32u) allowed = allowed && scale_test[i] >= 0x1p-93f;
        const bool fits = simd_all(allowed);
        if (lane == 0u) counts[sid] = mine;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        uint base = 0u, total = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0; s < uint(SGS); ++s) { base += s < sid ? counts[s] : 0u; total += counts[s]; }
        if (total == 0u) return;
        for (uint at = base + before; own != 0u; own &= own - 1u) list[at++] = ushort(first + me * EACH * 4u + ctz(own));
        constexpr float back = 0x1p24f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (fits) {
          for (uint b0 = sid * uint(TAKE); b0 < total; b0 += uint(TAKE * SGS)) {
            uint to[TAKE], from[TAKE]; float sum[TAKE];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(TAKE); ++r) { to[r] = uint(list[b0 + r < total ? b0 + r : b0]); from[r] = COLUMN(to[r]); sum[r] = 0.0f; }
            for (uint i = 0; i < P; ++i) {   // keep the input groups in order
              const uint4 xw = row[i * 32u + lane]; const bfloat4 a = as_type<bfloat4>(xw.xy), b = as_type<bfloat4>(xw.zw);
              const float sm = sums[i * 32u + lane];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0; r < uint(TAKE); ++r) {
                const uint2 ww = *(const device uint2*)(w + from[r] * uint(K) + i * 256u + lane * 8u);
                const uint2 even = ww & 0x00FF00FFu, odd = (ww >> 8u) & 0x00FF00FFu;
                const half2 h0 = as_type<half2>(even.x), h1 = as_type<half2>(odd.x), h2 = as_type<half2>(even.y), h3 = as_type<half2>(odd.y);
                float q = float(a.x) * float(h0.x); q = fma(float(a.y), float(h1.x), q); q = fma(float(a.z), float(h0.y), q); q = fma(float(a.w), float(h1.y), q);
                q = fma(float(b.x), float(h2.x), q); q = fma(float(b.y), float(h3.x), q); q = fma(float(b.z), float(h2.y), q); q = fma(float(b.w), float(h3.y), q);
                const uint c = from[r] * uint(K / 64) + i * 4u + (lane >> 3u);
                sum[r] += fma(float(sc[c]) * back, q, sm * float(bi[c]));
              }
            }
            // One closing tree for all TAKE sums: at each level a lane keeps one output of a pair and hands the other to its partner.
            _Pragma("clang loop unroll(full)")
            for (uint b = 1; b < uint(TAKE); b *= 2) {
              _Pragma("clang loop unroll(full)")
              for (uint r = 0; r < uint(TAKE) / (2u * b); ++r) {
                const float keep = (lane & b) != 0u ? sum[2u * r + 1u] : sum[2u * r], give = (lane & b) != 0u ? sum[2u * r] : sum[2u * r + 1u];
                sum[r] = keep + simd_shuffle_xor(give, ushort(b));
              }
            }
            float v = sum[0];
            _Pragma("clang loop unroll(full)")
            for (uint b = uint(TAKE); b < 32u; b *= 2) v += simd_shuffle_xor(v, ushort(b));
            if (lane < uint(TAKE) && b0 + lane < total) y[m * uint(N) + to[lane]] = bfloat(v);
          }
          return;
        }
        for (uint b0 = sid; b0 < total; b0 += uint(SGS)) {
          const uint to = uint(list[b0]), from = COLUMN(to);
          float sum = 0.0f;
          for (uint i = 0; i < P; ++i) {
            const uint4 xw = xr[i * 32u + lane]; const float4 a = float4(as_type<bfloat4>(xw.xy)), b = float4(as_type<bfloat4>(xw.zw));
            const uint2 ww = *(const device uint2*)(w + from * uint(K) + i * 256u + lane * 8u);
            const float4 ca = float4(as_type<uchar4>(ww.x)), cb = float4(as_type<uchar4>(ww.y));   // fused, as in `briefSource`
            float q = a.x * ca.x; q = fma(a.y, ca.y, q); q = fma(a.z, ca.z, q); q = fma(a.w, ca.w, q);
            q = fma(b.x, cb.x, q); q = fma(b.y, cb.y, q); q = fma(b.z, cb.z, q); q = fma(b.w, cb.w, q);
            const uint c = from * uint(K / 64) + i * 4u + (lane >> 3u);
            sum += fma(float(sc[c]), q, sums[i * 32u + lane] * float(bi[c]));
          }
          sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4); sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
          if (lane == 0u) y[m * uint(N) + to] = bfloat(sum);
        }
        """

    /// The same values from lists. A threadgroup has one row and SPAN outputs. It keeps the row in threadgroup memory, lists the
    /// marked outputs, and its SIMD groups take TAKE of them at a time from a counter (as joshuaswarren's 3e8c7123 hands out the
    /// columns of a strip), so x is read and converted once for all of them.
    ///
    /// x is held as a half, times a power of two of the row's own. That and the code c read as the half c 2^-24 need no conversion
    /// in the products, and the scale takes both factors back. A row goes this way only if every value converts exactly, its
    /// largest is in 2^-60 ..< 2^60 (or all are 0) and none is subnormal. Its values are then multiples of 2^-98, and every sum of an octet is the
    /// engine's times one power of two, rounding included. Any other row takes the engine's steps one by one.
    private static let listSource = """
        const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup, me = sid * 32u + lane;
        const uint m = threadgroup_position_in_grid.x % uint(W), first = threadgroup_position_in_grid.x / uint(W) * uint(SPAN);
        constexpr uint P = uint(K / 256), T = uint(SGS) * 32u, EACH = uint(SPAN) / (T * 4u);   // EACH: fours of outputs a lane looks after
        static_assert(EACH > 0u && EACH <= 8u && EACH * T * 4u == uint(SPAN), "whole fours a lane");
        threadgroup uint4 row[K / 8]; threadgroup float sums[K / 8];
        threadgroup ushort list[SPAN]; threadgroup uint counts[SGS]; threadgroup float tops[SGS]; threadgroup uint odd_ones[SGS];
        threadgroup atomic_uint next;
        const device uint4* xr = (const device uint4*)(x + m * uint(K));
        const device float* octet = octets + m * uint(K / 8 + K / 64);
        #define COLUMN(c) ((c) + ((c) >= uint(LOW) ? uint(SKIP) : 0u) + ((c) >> 8u) * uint(GAP))   // from an output to its column of the tables
        uint own = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < EACH; ++j) {
          const uint c = first + (me * EACH + j) * 4u, at = m * uint(N) + c;
          if (c < uint(N)) { own |= uint(mask[at >> 2u]) << (j * 4u); *(device bfloat4*)(y + at) = *(const device bfloat4*)(y1 + at); }
        }
        const uint before = simd_prefix_exclusive_sum(popcount(own)), mine = simd_sum(popcount(own));
        float top = 0.0f; uint tiny = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = me; i < uint(K / 8); i += T) {
          const uint4 raw = xr[i];
          row[i] = raw; sums[i] = octet[i];
          const float4 a = abs(float4(as_type<bfloat4>(raw.xy))), b = abs(float4(as_type<bfloat4>(raw.zw)));
          top = max(top, max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w))));
          const ushort4 u = as_type<ushort4>(raw.xy) & ushort(0x7fff), v = as_type<ushort4>(raw.zw) & ushort(0x7fff);
          tiny |= (any(u != ushort4(0) && u < ushort4(0x80)) || any(v != ushort4(0) && v < ushort4(0x80))) ? 1u : 0u;
        }
        top = simd_max(top); tiny = simd_or(tiny);
        if (lane == 0u) { counts[sid] = mine; tops[sid] = top; odd_ones[sid] = tiny; }
        if (me == 0u) atomic_store_explicit(&next, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        uint base = 0u, total = 0u; tiny = 0u; top = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0; s < uint(SGS); ++s) { base += s < sid ? counts[s] : 0u; total += counts[s]; top = max(top, tops[s]); tiny |= odd_ones[s]; }
        if (total == 0u) return;
        for (uint at = base + before; own != 0u; own &= own - 1u) list[at++] = ushort(first + me * EACH * 4u + ctz(own));
        const int ex = top == 0.0f ? 0 : int(as_type<uint>(top) >> 23) - 127;
        bool fits = tiny == 0u && ex >= -60 && ex < 60;
        const float up = as_type<float>(uint(14 - (fits ? ex : 0) + 127) << 23), back = as_type<float>(uint(10 + (fits ? ex : 0) + 127) << 23);
        if (fits) {
          uint lost = 0u;
          _Pragma("clang loop unroll(full)")
          for (uint i = me; i < uint(K / 8); i += T) {
            const uint4 raw = row[i];
            const float4 a = float4(as_type<bfloat4>(raw.xy)) * up, b = float4(as_type<bfloat4>(raw.zw)) * up;
            const half4 ha = half4(a), hb = half4(b);
            lost |= (all(float4(ha) == a) && all(float4(hb) == b)) ? 0u : 1u;
            row[i] = uint4(as_type<uint2>(ha), as_type<uint2>(hb));
          }
          lost = simd_or(lost);
          if (lane == 0u) odd_ones[sid] = lost;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (fits) {
          uint lost = 0u;
          _Pragma("clang loop unroll(full)")
          for (uint s = 0; s < uint(SGS); ++s) lost |= odd_ones[s];
          fits = lost == 0u;
        }
        while (fits) {
          uint b0 = 0u;
          if (lane == 0u) b0 = atomic_fetch_add_explicit(&next, uint(TAKE), memory_order_relaxed);
          b0 = simd_broadcast_first(b0);
          if (b0 >= total) return;
          uint to[TAKE], from[TAKE]; float sum[TAKE];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < uint(TAKE); ++r) { to[r] = uint(list[b0 + r < total ? b0 + r : b0]); from[r] = COLUMN(to[r]); sum[r] = 0.0f; }
          for (uint i = 0; i < P; ++i) {   // unrolled, 4096 columns do not fit the registers
            const uint4 xw = row[i * 32u + lane]; const half4 a = as_type<half4>(xw.xy), b = as_type<half4>(xw.zw);
            const float sm = sums[i * 32u + lane];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(TAKE); ++r) {
              const uint2 ww = *(const device uint2*)(w + from[r] * uint(K) + i * 256u + lane * 8u) ^ 0x80808080u;
              const uint2 even = ww & 0x00FF00FFu, odd = (ww >> 8u) & 0x00FF00FFu;
              const half2 h0 = as_type<half2>(even.x), h1 = as_type<half2>(odd.x), h2 = as_type<half2>(even.y), h3 = as_type<half2>(odd.y);
              float q = float(a.x) * float(h0.x); q = fma(float(a.y), float(h1.x), q); q = fma(float(a.z), float(h0.y), q); q = fma(float(a.w), float(h1.y), q);
              q = fma(float(b.x), float(h2.x), q); q = fma(float(b.y), float(h3.x), q); q = fma(float(b.z), float(h2.y), q); q = fma(float(b.w), float(h3.y), q);
              const uint c = from[r] * uint(K / 64) + i * 4u + (lane >> 3u);
              sum[r] += fma(float(sc[c]) * back, q, sm * float(bi[c]));
            }
          }
          // One closing tree for all TAKE sums: at each level a lane keeps one output of a pair and hands the other to its partner.
          _Pragma("clang loop unroll(full)")
          for (uint b = 1; b < uint(TAKE); b *= 2) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(TAKE) / (2u * b); ++r) {
              const float keep = (lane & b) != 0u ? sum[2u * r + 1u] : sum[2u * r], give = (lane & b) != 0u ? sum[2u * r] : sum[2u * r + 1u];
              sum[r] = keep + simd_shuffle_xor(give, ushort(b));
            }
          }
          float v = sum[0];
          _Pragma("clang loop unroll(full)")
          for (uint b = uint(TAKE); b < 32u; b *= 2) v += simd_shuffle_xor(v, ushort(b));
          if (lane < uint(TAKE) && b0 + lane < total) y[m * uint(N) + to[lane]] = bfloat(v);
        }
        for (uint b0 = sid; b0 < total; b0 += uint(SGS)) {
          const uint to = uint(list[b0]), from = COLUMN(to);
          float sum = 0.0f;
          for (uint i = 0; i < P; ++i) {
            const uint4 xw = xr[i * 32u + lane]; const float4 a = float4(as_type<bfloat4>(xw.xy)), b = float4(as_type<bfloat4>(xw.zw));
            const uint2 ww = *(const device uint2*)(w + from * uint(K) + i * 256u + lane * 8u) ^ 0x80808080u;
            const float4 ca = float4(as_type<uchar4>(ww.x)), cb = float4(as_type<uchar4>(ww.y));   // fused, as in `briefSource`
            float q = a.x * ca.x; q = fma(a.y, ca.y, q); q = fma(a.z, ca.z, q); q = fma(a.w, ca.w, q);
            q = fma(b.x, cb.x, q); q = fma(b.y, cb.y, q); q = fma(b.z, cb.z, q); q = fma(b.w, cb.w, q);
            const uint c = from * uint(K / 64) + i * 4u + (lane >> 3u);
            sum += fma(float(sc[c]), q, sums[i * 32u + lane] * float(bi[c]));
          }
          sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4); sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
          if (lane == 0u) y[m * uint(N) + to] = bfloat(sum);
        }
        """
}
