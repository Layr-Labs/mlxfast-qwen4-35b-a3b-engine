// Copyright © 2026 Eigen Labs.
//
// The GDN output projection (4096 -> 2048, 8-bit) of a wide window on the GPU's matrix units, with the engine's bits.
//
// The matrix units add in another order than the engine, so their FP32 result can differ from the engine's. The product also forms a bound D
// on that difference. An output is settled if v - D and v + D round to the same bf16. The others, 7 to 16 % of a layer's on real inputs (median
// 10 %), are formed again in the engine's order.
//
// `DARKBLOOM_QWEN4_SETTLED_GDN_OUT=0` turns it off. Load log: `[qwen4-settled-q8]`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledQ8 {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank

    static let k = 4096, n = 2048, groups = 64  // groups of 64 columns
    static let widths = [104, 128]  // at 24 rows the present kernel is faster
    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_OUT")
    /// Also apply settled 4096 -> 2048 projection to the 10 full-attention output layers (`selfAttn.oProj`),
    /// independently bit-checked and raced at load. `DARKBLOOM_QWEN4_SETTLED_QSA_OUT=0` keeps GDN output only.
    static let qsaEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QSA_OUT")
    /// Self-race multi-SG shared-weight product tiles (`32x32x2`, `64x32x4`, `32x64x4`: lockstep L1 weight sharing,
    /// zero cross-SG barrier, no bf16 raise inflation) against original `16x32`. `DARKBLOOM_QWEN4_SETTLED_SHARED_TILES=0` keeps `16x32`.
    static let sharedTilesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED_TILES")
    static let sharedTileShapes: [(rowsSG: Int, colsSG: Int)] = [(2, 1), (4, 1), (2, 2)]

    // MARK: Launches of one width

    /// Rows, product with its bound, open outputs again.
    struct Plan {
        let w: Int
        let label: String
        fileprivate let rows: Launch, product: Launch, again: Launch

        /// `bank`: weight, scales, biases. `tables`: as `makeTables` returns them.
        func callAsFunction(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]) -> MLXArray? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k], bank.count == 3, tables.count == 3 else { return nil }
            let r = rows([x])  // blocks, group sums, row factors, octet sums, rows out of range
            guard r.count == 5 else { return nil }
            let p = product([r[0], r[1], r[2]] + tables)
            guard p.count == 2 else { return nil }
            let y = again([p[0], p[1], r[4], r[3], x, bank[1], bank[2], bank[0]])
            return y.count == 1 ? y[0] : nil
        }
    }

    static func makePlan(w: Int) -> Plan {
        let tiles = (w + 15) / 16, rows = tiles * 16
        let template = [("K", k), ("N", n), ("W", w)]
        return Plan(
            w: w, label: "16x32",
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: rowsSource,
                header: "using namespace metal;\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w)], grid: (k / 8, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows * k], [rows * groups], [rows * 3 * groups], [w, k / 8], [rows, k / 256]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: MLXFast.metalKernel(
                name: "qwen4_settled_product", inputNames: ["xp", "gx", "lim", "cs", "co", "caps"], outputNames: ["y", "opened"],
                source: productSource, header: matrixHeader, ensureRowContiguous: true
            ).prepare(
                template: template, grid: (64 * tiles, n / 32, 1), threadGroup: (64, 1, 1),
                outputShapes: [[1, w, n], [w, n / 32]], outputDTypes: [.bfloat16, .uint32]),
            again: MLXFast.metalKernel(
                name: "qwen4_settled_again", inputNames: ["y1", "open", "wild", "sp", "x", "sc", "bi", "codes"], outputNames: ["y"],
                source: againSource, header: "using namespace metal;\n", ensureRowContiguous: true
            ).prepare(
                template: template, grid: (32 * 32, w, 1), threadGroup: (32, 8, 1), outputShapes: [[1, w, n]], outputDTypes: [.bfloat16]))
    }

    private static let sharedProductKernel = MLXFast.metalKernel(
        name: "qwen4_settled_product_shared", inputNames: ["xp", "gx", "lim", "cs", "co", "caps"], outputNames: ["y", "opened"],
        source: sharedProductSource, header: matrixHeader, ensureRowContiguous: true)

    static func makeSharedPlan(w: Int, base: Plan, rowsSG: Int, colsSG: Int) -> Plan? {
        guard rowsSG >= 1, colsSG >= 1, rowsSG * colsSG > 1, (n / 32) % colsSG == 0 else { return nil }
        let tiles16 = (w + 15) / 16
        let rowGroups = (tiles16 + rowsSG - 1) / rowsSG
        let colGroups = (n / 32) / colsSG
        let totalSG = rowsSG * colsSG
        let prod = sharedProductKernel.prepare(
            template: [("K", k), ("N", n), ("W", w), ("TILES16", tiles16), ("ROWS_SG", rowsSG), ("COLS_SG", colsSG)],
            grid: (32 * totalSG * rowGroups, colGroups, 1), threadGroup: (32 * totalSG, 1, 1),
            outputShapes: [[1, w, n], [w, n / 32]], outputDTypes: [.bfloat16, .uint32])
        return Plan(w: w, label: "\(rowsSG * 16)x\(colsSG * 32)s\(totalSG)", rows: base.rows, product: prod, again: base.again)
    }

    // MARK: Tables, once a layer

    /// 9.25 MiB: codes less 128 in blocks, scales and biases by block, the column factors of the bound.
    static let tableBytes = n * k + n * groups * 2 * 2 + n * groups * 3 * 2

    static func makeTables() -> Launch {
        MLXFast.metalKernel(
            name: "qwen4_settled_tables", inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"], source: tableSource,
            header: "using namespace metal;\n", ensureRowContiguous: true
        ).prepare(
            template: [("K", k), ("N", n)], grid: (groups, n, 1), threadGroup: (groups, 4, 1),
            outputShapes: [[n * k], [n * groups * 2], [n * groups * 3]], outputDTypes: [.int8, .bfloat16, .bfloat16])
    }

    // MARK: Serving

    private struct Layer {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let key: Bank.Key
        let bank: [MLXArray], tables: [MLXArray]
        let isQSA: Bool
    }
    private struct State {
        var layers = [ObjectIdentifier: Layer]()
        var gdnPlans = [Int: Plan]()  // by width; absent: the present kernel serves
        var qsaPlans = [Int: Plan]()  // by width; absent: the present kernel serves
        var stream: StreamOrDevice?
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var state = State()

    static func reset() { lock.withLock { state = State() } }

    /// The projection, or nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        guard k == Self.k, n == Self.n else { return nil }
        let w = x.dim(1)
        guard let (layer, plan) = lock.withLock({ () -> (Layer, Plan)? in
            guard state.stream == .default, let layer = state.layers[ObjectIdentifier(q)],
                let plan = layer.isQSA ? state.qsaPlans[w] : state.gdnPlans[w] else { return nil }
            return (layer, plan)
        }) else { return nil }
        // As in `Qwen4ExpAccelQ8.find`: inside a compiled trace the parameters have no identity and the layer alone is trusted.
        if let id = Bank.key(q.weight, q.scales, biases), id != layer.key { return nil }
        guard let y = plan(x, [q.weight, q.scales, biases], layer.tables) else { return nil }
        Qwen4ExpServedLog.note(.q8, layer.isQSA ? "settled-qsa" : "settled", (k, n, w))
        return y
    }

    /// For `Qwen4ExpFirstUse`: every launch that serves, once.
    static func firstUse() -> [MLXArray] {
        let now = lock.withLock { state }
        var out = [MLXArray]()
        for (isQSA, plans) in [(false, now.gdnPlans), (true, now.qsaPlans)] {
            let family = now.layers.values.filter { $0.isQSA == isQSA }
            guard !family.isEmpty else { continue }
            for plan in plans.values {
                let x = MLXRandom.normal([1, plan.w, k], key: MLXRandom.key(UInt64(0x5351_4000 + plan.w))).asType(.bfloat16)
                var last: MLXArray?
                for layer in family {
                    if let y = plan(x, layer.bank, layer.tables) {
                        eval(y)
                        last = y
                    }
                }
                if let last { out.append(last) }
            }
        }
        return out
    }

    // MARK: Checks and choice, at load

    private static func buildLayers(_ linears: [Linear], isQSA: Bool, launch: Launch) -> [Layer]? {
        let banks = linears.compactMap { linear in (linear as? QuantizedLinear).flatMap { q in checked(q).map { (q, $0) } } }
        guard !banks.isEmpty, banks.count == linears.count else { return nil }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (banks.count + 4) * tableBytes <= cap / 10 * 8 else { return nil }
        let made = try? withError { fault -> [Layer] in
            var layers = [Layer]()
            for (q, bank) in banks {
                let tables = launch(bank)
                guard tables.count == 3, let key = Bank.key(bank[0], bank[1], bank[2]) else { return [] }
                try checkedEval(tables)
                layers.append(Layer(linear: q, key: key, bank: bank, tables: tables, isQSA: isQSA))
            }
            try fault.check()
            return layers
        }
        guard let layers = made, layers.count == banks.count else { return nil }
        return layers
    }

    /// After `prepareWideQ8` and `prepareParts`, which chooses between the other output kernels: every GDN output layer
    /// (and, independently, every QSA output layer) against what `applyWideQ8` serves now, then the time. All layers of a family or none.
    static func prepare(_ all: [Qwen4ExpDecoderLayer]) {
        reset()
        let widths = widths.filter { CBv2CopiedWide.widths.contains($0) }
        guard enabled, !widths.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        let tableLaunch = makeTables()
        let gdnLinears = all.compactMap { $0.linearAttn?.outProj }
        guard let gdnLayers = buildLayers(gdnLinears, isQSA: false, launch: tableLaunch) else {
            return say("GDN out: a layer has another shape, range, or no room")
        }
        let qsaLinears = qsaEnabled ? all.compactMap { $0.selfAttn?.oProj } : []
        let qsaLayers = qsaLinears.isEmpty ? [] : (buildLayers(qsaLinears, isQSA: true, launch: tableLaunch) ?? [])

        var gdnPlans = [Int: Plan]()
        var qsaPlans = [Int: Plan]()
        for w in widths {
            let basePlan = makePlan(w: w)
            var bestPlan = basePlan
            var differs: String?
            let baseExact = (try? withError { fault -> Bool in
                differs = try difference(basePlan, gdnLayers, tag: "GDN")
                try fault.check()
                return differs == nil
            }) ?? false
            if baseExact, sharedTilesEnabled {
                for (rowsSG, colsSG) in sharedTileShapes {
                    guard let cand = makeSharedPlan(w: w, base: basePlan, rowsSG: rowsSG, colsSG: colsSG) else { continue }
                    let won = (try? withError { fault -> Bool in
                        guard try difference(cand, gdnLayers, tag: "GDN \(cand.label)") == nil else { return false }
                        try fault.check()
                        let faster = try racePlans(cand, vs: bestPlan, layers: gdnLayers, tag: "GDN")
                        try fault.check()
                        return faster
                    }) ?? false
                    if won { bestPlan = cand }
                }
            }
            let faster: Bool? = baseExact ? (try? withError { fault -> Bool in
                let won = try race(bestPlan, gdnLayers, tag: "GDN")
                try fault.check()
                return won
            }) : false
            if faster == true { gdnPlans[w] = bestPlan }
            say("GDN W=\(w) \(bestPlan.label): " + (faster == nil ? "a launch failed" : differs ?? "bit-exact on \(gdnLayers.count) layers") + (faster == true ? ", serves" : ", present kernel stays"))

            if !qsaLayers.isEmpty {
                var qDiffers: String?
                let qFaster = try? withError { fault -> Bool in
                    qDiffers = try difference(bestPlan, qsaLayers, tag: "QSA")
                    try fault.check()
                    guard qDiffers == nil else { return false }
                    let faster = try race(bestPlan, qsaLayers, tag: "QSA")
                    try fault.check()
                    return faster
                }
                if qFaster == true { qsaPlans[w] = bestPlan }
                say("QSA W=\(w) \(bestPlan.label): " + (qFaster == nil ? "a launch failed" : qDiffers ?? "bit-exact on \(qsaLayers.count) layers") + (qFaster == true ? ", serves" : ", present kernel stays"))
            }
        }
        guard !gdnPlans.isEmpty || !qsaPlans.isEmpty else { return }
        let activeLayers = (gdnPlans.isEmpty ? [] : gdnLayers) + (qsaPlans.isEmpty ? [] : qsaLayers)
        lock.withLock {
            state = State(
                layers: Dictionary(uniqueKeysWithValues: activeLayers.map { (ObjectIdentifier($0.linear), $0) }),
                gdnPlans: gdnPlans, qsaPlans: qsaPlans, stream: .default)
        }
        say("tables \(activeLayers.count * tableBytes >> 20) MiB (\(activeLayers.count) layers)")
    }

    private static func present(_ layer: Layer, _ x: MLXArray, _ sums: MLXArray) -> MLXArray? {
        Qwen4ExpWideWindow.applyWideQ8(layer.linear, x, plain: true, sums: sums)
    }

    /// What differs, on every layer and every kind of `probes`; nil: nothing.
    private static func difference(_ plan: Plan, _ layers: [Layer], tag: String = "GDN") throws -> String? {
        let kinds = probes(w: plan.w), sums = kinds.map { octetSums($0.x) }
        try checkedEval(kinds.map(\.x) + sums)
        for (i, layer) in layers.enumerated() {
            var equal = [MLXArray]()
            for (kind, octets) in zip(kinds, sums) {
                guard let now = present(layer, kind.x, octets), let next = plan(kind.x, layer.bank, layer.tables) else { return "no output" }
                equal.append(alike(now, next))
            }
            try checkedEval(equal)
            if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "\(tag) layer \(i) differs on \(kinds[j].name)" }
        }
        return nil
    }

    /// Chained head-to-head race between two settled tile plans on the same real layers.
    private static func racePlans(_ candidate: Plan, vs prior: Plan, layers: [Layer], tag: String) throws -> Bool {
        let xs = (0 ..< 2).map { i -> MLXArray in
            let v: MLXArray = MLXRandom.normal([1, candidate.w, k], key: MLXRandom.key(UInt64(0x5351_2000 + candidate.w * 4 + i))) * Float(0.25)
            return contiguous(v.asType(.bfloat16))
        }
        let zero = MLXArray(Float(0)).asType(.bfloat16)
        try checkedEval(xs + [zero])
        return try Qwen4ExpKernelChoice.preferAlternative(
            "settled \(tag) \(candidate.w) \(candidate.label) vs \(prior.label)", outputs: 5, trials: 12, cutoff: 0.985
        ) { alt, t in
            var out = [MLXArray]()
            let chosen = alt ? candidate : prior
            for j in 0 ..< 5 {
                let layer = layers[(5 * t + j) % layers.count], x = out.last.map { xs[j % 2] + $0[0, 0, 0] * zero } ?? xs[j % 2]
                guard let y = chosen(x, layer.bank, layer.tables) else { return [] }
                out.append(y)
            }
            return out
        }
    }

    /// Each projection reads the output of the one before, as in a round, where it is alone between barriers. Plain normal values
    /// leave 8 % of the outputs open, real inputs 7 to 16 % (median 10 %).
    private static func race(_ plan: Plan, _ layers: [Layer], tag: String = "GDN") throws -> Bool {
        let xs = (0 ..< 2).map { i -> MLXArray in
            let v: MLXArray = MLXRandom.normal([1, plan.w, k], key: MLXRandom.key(UInt64(0x5351_0000 + plan.w * 4 + i))) * Float(0.25)
            return contiguous(v.asType(.bfloat16))
        }
        let sums = xs.map(octetSums), zero = MLXArray(Float(0)).asType(.bfloat16)
        try checkedEval(xs + sums + [zero])
        return try Qwen4ExpKernelChoice.preferAlternative("settled \(tag) out \(plan.w)", outputs: 5, trials: 12, cutoff: 0.97) { settled, t in
            var out = [MLXArray]()
            for j in 0 ..< 5 {
                let layer = layers[(5 * t + j) % layers.count], x = out.last.map { xs[j % 2] + $0[0, 0, 0] * zero } ?? xs[j % 2]
                guard let y = settled ? plan(x, layer.bank, layer.tables) : present(layer, x, sums[j % 2]) else { return [] }
                out.append(y)
            }
            return out
        }
    }

    /// Weight, scales and biases, if the shape is right and every scale and bias is 0 or in the range the bound was proved for.
    private static func checked(_ q: QuantizedLinear) -> [MLXArray]? {
        guard ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self), q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
            q.weight.shape == [n, k / 4], q.weight.dtype == .uint32, q.scales.shape == [n, groups], q.scales.dtype == .bfloat16,
            let b = q.biases, b.shape == q.scales.shape, b.dtype == .bfloat16 else { return nil }
        let inside = [q.scales, b].map { v -> MLXArray in
            let size: MLXArray = abs(v.asType(.float32))
            return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
        }
        guard (try? checkedEval(inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
        return [q.weight, q.scales, b]
    }

    private static func say(_ text: String) {
        FileHandle.standardError.write(Data("[qwen4-settled-q8] GDN out \(k)x\(n) \(text)\n".utf8))
    }

    /// Equal bits; any NaN equals any other.
    private static func alike(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16 else { return MLXArray(false) }
        return ((a.view(dtype: .uint16) .== b.view(dtype: .uint16)) .|| (isNaN(a) .&& isNaN(b))).all()
    }

    /// Sums of eight neighbours [W, K / 8] in the engine's order.
    private static func octetSums(_ x: MLXArray) -> MLXArray {
        let v = x.asType(.float32).reshaped([x.dim(1), k / 8, 8])
        var s: MLXArray = v[0..., 0..., 0]
        for j in 1 ..< 8 { s = s + v[0..., 0..., j] }
        return contiguous(s)
    }

    /// Plain values, sizes spread over 2^24, sums that cancel, zeros of both signs with empty groups, one value for a whole row, and
    /// values from the ends of the range, infinities and NaN in some rows.
    private static func probes(w: Int) -> [(name: String, x: MLXArray)] {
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
    // `lim` holds the three row factors, `caps` the three column factors, both rounded up. The sizes of the running sums are added in the kernel.

    private static let tableSource = """
        const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u;
        constexpr uint G = uint(K / 64), LS = 3u * G / 4u;
        const uint block = (n >> 5u) * G + g;
        const device uchar* c = (const device uchar*)w + n * uint(K) + g * 64u;
        const bfloat s16 = sc[n * G + g], b16 = bi[n * G + g];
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
        caps[to + G / 2u] = UP16(max(fabs(b), fabs(fma(s, 128.0f, b))));
        """

    /// One thread takes eight neighbouring values of x, a SIMD group four groups of 64.
    private static let rowsSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u, g = j >> 3u, o = j & 7u;
        constexpr uint G = uint(K / 64), LS = 3u * G / 4u;
        const uint block = m / 16u, t = m % 16u;
        const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u);
        *(device uint4*)(xp + (block * G + g) * 1024u + (o / 4u) * 512u + t * 32u + (o % 4u) * 8u) = raw;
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
            device bfloat* to = lim + block * 48u * G + (g & 3u) * 16u * LS + t * LS + (g >> 2u);
            to[0] = UP16(sqrt(ao) + (sqrt(half_square) + 0x1p-60f));
            to[G / 4u] = UP16(255.0f * pre + cost);
            to[G / 2u] = UP16(along + walk + bias);
          }
          gx[(block * G + g) * 16u + t] = total;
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

    /// A threadgroup forms 16 rows x 32 outputs with two SIMD groups, each two nodes of the engine's tree. Group g of 64 columns goes into
    /// its node's sum in three fused steps: s d1, s d2, (b + 128 s) sum x, with d1 and d2 the matrix units' dots of 32 columns.
    private static let productSource = """
        const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
        const uint mt = threadgroup_position_in_grid.x, nt = threadgroup_position_in_grid.y;
        constexpr uint C = 4u, G = uint(K / 64), LS = 3u * G / 4u;      // a lane holds C vectors of four outputs
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        #define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
        ushort ni[C], mi[C];
        float4 run[C], v[C];      // sizes of the running sums, and the value
        threadgroup float4 hold_[2 * C * 32 * 2];
        threadgroup float4* hold = hold_ + own * (2u * C * 32u) + lane;      // finished nodes wait here, not in registers
        EACH {
          const auto at = d.get_multidimensional_index(uint16_t(4 * c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          run[c] = 0.0f;
        }
        _Pragma("clang loop unroll(disable)")
        for (uint q = 0; q < 2u; ++q) {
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
          if (q == 0u) {
            EACH hold[c * 32u] = tot[c];
          } else {
            EACH {
              const float4 l = hold[c * 32u] + tot[c];
              run[c] += 2.0f * fabs(l);      // this level of the tree, in both orders
              hold[c * 32u] = l;
            }
          }
        }
        EACH v[c] = hold[c * 32u];
        // The second SIMD group hands over. Sizes travel as bf16, raised first so that rounding cannot lower them.
        threadgroup float4 part[C * 32];
        threadgroup bfloat4 raise[C * 32];
        if (own == 1u) EACH {
          part[c * 32u + lane] = v[c];
          raise[c * 32u + lane] = bfloat4(run[c] * (1.0f + 0x1p-7f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (own == 0u) {
          uint bits[16];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 16u; ++j) bits[j] = 0u;
          EACH {
            v[c] += part[c * 32u + lane];
            run[c] += float4(raise[c * 32u + lane]);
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

    /// Multi-SG lockstep shared-weight product: `ROWS_SG * COLS_SG` SIMD groups per threadgroup, each running the exact
    /// 16x32 single-SG `matmul2d` over all four tree nodes `p = 0..3` in exact `(p0 + p1) + (p2 + p3)` order. All `ROWS_SG`
    /// SIMD groups read the same `cs`/`co`/`caps` weight block at the same cycle from L1 cache, with zero cross-SG barriers
    /// and full FP32 `run` accumulation (no bf16 `raise` inflation).
    private static let sharedProductSource = """
        const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
        const uint r_sg = own % uint(ROWS_SG), c_sg = own / uint(ROWS_SG);
        const uint mt = threadgroup_position_in_grid.x * uint(ROWS_SG) + r_sg;
        const uint nt = threadgroup_position_in_grid.y * uint(COLS_SG) + c_sg;
        if (mt >= uint(TILES16)) return;
        constexpr uint C = 4u, G = uint(K / 64), LS = 3u * G / 4u;
        constexpr uint SG = uint(ROWS_SG * COLS_SG);
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        #define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
        ushort ni[C], mi[C];
        float4 run[C], v[C];
        threadgroup float4 hold_[SG * 2u * C * 32u];
        threadgroup float4* hold0 = hold_ + (own * 2u) * (C * 32u) + lane;
        threadgroup float4* hold1 = hold_ + (own * 2u + 1u) * (C * 32u) + lane;
        EACH {
          const auto at = d.get_multidimensional_index(uint16_t(4 * c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          run[c] = 0.0f;
        }
        _Pragma("clang loop unroll(disable)")
        for (uint p = 0; p < 4u; ++p) {
          float4 tot[C];
          float most[C];
          EACH { tot[c] = 0.0f; most[c] = 0.0f; }
          _Pragma("clang loop unroll(disable)")
          for (uint i = 0; i < G / 4u; ++i) {
            const uint g = 4u * i + p, xb = mt * G + g, wb = nt * G + g;
            #define RUN(h) { \\
              AT as(const_cast<device bfloat*>(xp) + xb * 1024u + (h) * 512u, extents<int32_t, 32, 16>()); \\
              YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u, extents<int32_t, 32, 32>()); \\
              op.run(as, ys, d); }
            RUN(0u)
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
            using LT = tensor<device bfloat, extents<int32_t, int(LS), 16>, tensor_inline>;
            using ZT = tensor<device bfloat, extents<int32_t, int(LS), 32>, tensor_inline>;
            LT l0(const_cast<device bfloat*>(lim) + (mt * 4u + p) * 16u * LS, extents<int32_t, int(LS), 16>());
            ZT z0(const_cast<device bfloat*>(caps) + (nt * 4u + p) * 32u * LS, extents<int32_t, int(LS), 32>());
            constexpr auto small = matmul2d_descriptor(16, 32, int(LS), false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<small, execution_simdgroup> bop;
            auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
            bop.run(l0, z0, e);
            EACH {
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
          if (p == 0u) {
            EACH hold0[c * 32u] = tot[c];
          } else if (p == 1u) {
            EACH {
              const float4 l = hold0[c * 32u] + tot[c];
              run[c] += 2.0f * fabs(l);
              hold0[c * 32u] = l;
            }
          } else if (p == 2u) {
            EACH hold1[c * 32u] = tot[c];
          } else {
            EACH {
              const float4 r = hold1[c * 32u] + tot[c];
              run[c] += 2.0f * fabs(r);
              v[c] = hold0[c * 32u] + r;
            }
          }
        }
        uint bits[16];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 16u; ++j) bits[j] = 0u;
        EACH {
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
        """

    /// A SIMD group takes one row and 64 outputs: settled ones are copied, open ones formed in the engine's order. Scales and biases come
    /// from the checkpoint's own arrays, where an output's 64 values lie together.
    private static let againSource = """
        const uint lane = thread_index_in_simdgroup, m = thread_position_in_grid.y, slice = thread_position_in_grid.x >> 5u;
        constexpr uint Mine = uint(N / 32) / 32u, P = uint(K / 256);
        uint mark[Mine], any_open = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < Mine; ++i) {
          const uint word = slice * Mine + i, at = m * uint(N) + word * 32u + lane;
          mark[i] = open[m * uint(N / 32) + word];
          any_open |= mark[i];
          if (((mark[i] >> lane) & 1u) == 0u) y[at] = y1[at];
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
        // One output: 32 lanes, 16 fused octets each, then the lanes in pairs. Eight steps of codes and coefficients are read ahead.
        #define FORM(STEP) { \\
          float sum = 0.0f; \\
          const uint at = n * uint(K / 64) + (lane >> 3u); \\
          _Pragma("clang loop unroll(full)") \\
          for (uint i0 = 0; i0 < P; i0 += 8u) { \\
            uint2 ww[8]; \\
            float s1[8], b1[8]; \\
            _Pragma("clang loop unroll(full)") \\
            for (uint a = 0; a < 8u; ++a) { \\
              const uint i = i0 + a; \\
              ww[a] = *(const device uint2*)((const device uchar*)codes + n * uint(K) + i * 256u + 8u * lane); \\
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
          if (lane == 0u) y[m * uint(N) + n] = bfloat(sum); }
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
}
