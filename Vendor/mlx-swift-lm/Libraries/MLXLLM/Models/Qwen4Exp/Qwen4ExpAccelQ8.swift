// Copyright © 2026 Eigen Labs.
//
// Wide 8-bit projections on Apple GPU matrix units (`matmul2d`), with proven
// 0-ULP bit-identical bf16 output matching the fragment kernel.
//
// Builds on Meganpark980320's `Qwen4ExpAccelQ8` algorithm (`b2d51a36`) and
// akki-rock05's runtime cooperative-tensor layout probe + single-writer redo
// (`8ae9192d`):
//   sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
// 1. A startup `geometry` probe verifies exact cooperative-tensor capacity and
//    whether each thread owns 4 or 2 contiguous output columns (`PROJ_WIDTH`),
//    ensuring every tile (`64x32`, `32x32`, `8x64`) uses exact ownership.
// 2. The top byte of x goes through an exact int8 x int8 -> int32 product; the
//    remainder goes through bf16 x int8 -> FP32 (or two more int8 products when
//    `=three`). Extra padded rows (`W=104->128`, `W=24->32`) are cleanly filled
//    from `LIVE_ROWS - 1` so indeterminate memory never enters `matmul2d`.
// 3. An interval allowance `d` bounds the worst-case FP32 distance from the
//    reference kernel's exact summation order across every rounding step.
// 4. Wherever `bf16(sum - d) == bf16(sum + d)` the output is provably identical;
//    otherwise `redo` recomputes in the exact fragment order, with single-writer
//    ownership (clear bits copied directly, set bits written once by lane 0,
//    no device barrier needed).
//
// Extended beyond GDN input (`2048x12352`, 30 layers) to cover:
//   - GDN out_proj + QSA o_proj (`4096x2048`, 40 layers, racing `64x32` vs `32x32`
//     fairly against zero-pack `rawGDN` with precomputed 8-element sums)
//   - Joint QSA q+k+v+indexKey (`2048x9344`, 10 layers, shared `rows` + fused
//     4-output single-writer `redoAllQSAKernel`)
//   - Padded `W=24->32` (`32x32`) raced alongside unpadded `8x64` at `W=24`.
//
// Kill switches:
//   DARKBLOOM_QWEN4_WIDE_Q8_ACCEL=0|three
//   DARKBLOOM_QWEN4_WIDE_Q8_ACCEL_EXTENDED=0 (keeps only 2048x12352)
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
    static let extendedEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_Q8_ACCEL_EXTENDED")

    /// One projection's immutable tables, made once at load.
    struct Table {
        let scales, biases: MLXArray
        let codes: MLXArray  // [N, K] int8: the codes less 128
        let pairs: MLXArray  // [N / 32][K / 64][32 scales, 32 biases] bf16
        let caps: MLXArray  // [N][K / 64 norms, K / 64 largest of |b| and |b + 128 s|] bf16, rounded up
    }

    /// nil when a coefficient is outside the range the allowance was derived for.
    static func makeTable(weight: MLXArray, scales: MLXArray, biases: MLXArray, k: Int, n: Int) throws -> Table? {
        guard k % 2048 == 0, n % 32 == 0, weight.shape == [n, k / 4], weight.dtype == .uint32,
            scales.shape == [n, k / 64], biases.shape == scales.shape,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        func within(_ a: MLXArray) -> MLXArray {
            let size: MLXArray = abs(a.asType(.float32))
            return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
        }
        let inside = within(scales) .&& within(biases)
        let out = columns(
            [weight, scales, biases], template: [("K", k), ("N", n)],
            grid: (k / 64, n, 1), threadGroup: (k / 64, 1, 1),
            outputShapes: [[n, k], [n / 32, k / 64, 64], [n, k / 32]],
            outputDTypes: [.int8, .bfloat16, .bfloat16])
        guard out.count == 3 else { return nil }
        try checkedEval(out + [inside])
        guard inside.item(Bool.self) else { return nil }
        return Table(scales: scales, biases: biases, codes: out[0], pairs: out[1], caps: out[2])
    }

    struct Plan {
        let w: Int, k: Int, n: Int
        let columns: Int
        let label: String
        let rows, product, redo: Launch

        func callAsFunction(_ x: MLXArray, _ t: Table) -> MLXArray? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            return redo([x, t.codes, t.scales, t.biases, p[1], p[0]]).first
        }

        func callAllQSA(_ x: MLXArray, _ t: Table) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            let y = redo([x, t.codes, t.scales, t.biases, p[1], p[0]])
            return y.count == 4 ? y : nil
        }
    }

    // MARK: Serving

    static var shapes: [[Int]] {
        extendedEnabled
            ? [[2048, 12_352], [4096, 2048]]
            : [[2048, 12_352]]
    }
    static let widths = [24, 32, 104, 128]

    private struct Site {
        let linear: QuantizedLinear  // held so its ObjectIdentifier remains live
        let key: Qwen4ExpWideWindow.MatrixBank.Key
        let table: Table
        let stream: StreamOrDevice
    }
    private struct QSASite {
        let attention: Qwen4ExpAttention  // held so its ObjectIdentifier remains live
        let keys: [Qwen4ExpWideWindow.MatrixBank.Key]
        let table: Table
        let stream: StreamOrDevice
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var sites = [ObjectIdentifier: Site]()
    nonisolated(unsafe) private static var plans = [[Int]: Plan]()
    nonisolated(unsafe) private static var qsaSites = [ObjectIdentifier: QSASite]()
    nonisolated(unsafe) private static var qsaPlans = [Int: Plan]()
    nonisolated(unsafe) private static var geomCache = [[Int]: (Int, Int)?]()

    static func reset() {
        lock.withLock {
            sites.removeAll(); plans.removeAll()
            qsaSites.removeAll(); qsaPlans.removeAll()
            geomCache.removeAll()
        }
    }
    static func plans(_ w: Int, k: Int, n: Int) -> Bool { lock.withLock { plans[[w, k, n]] != nil } }

    /// Single-projection wide serve (`applyWideQ8` hook).
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        guard enabled, let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
            guard let site = sites[ObjectIdentifier(q)], let plan = plans[[x.dim(1), k, n]] else { return nil }
            return (site, plan)
        }), site.stream == .default else { return nil }
        if let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, biases), id != site.key { return nil }
        return plan(x, site.table)
    }

    /// Joint 4-output QSA wide serve (`attentionProjections` hook).
    static func serveAllQSA(_ a: Qwen4ExpAttention, _ x: MLXArray, width w: Int) -> [MLXArray]? {
        guard enabled, extendedEnabled, let (site, plan) = lock.withLock({ () -> (QSASite, Plan)? in
            guard let site = qsaSites[ObjectIdentifier(a)], let plan = qsaPlans[w] else { return nil }
            return (site, plan)
        }), site.stream == .default else { return nil }
        let linears: [Linear?] = [a.qProj, a.kProj, a.vProj, a.indexer.denseKeyOnlyLinear()]
        for (idx, lin) in linears.enumerated() {
            if let q = lin as? QuantizedLinear, let qb = q.biases,
                let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, qb), id != site.keys[idx]
            { return nil }
        }
        return plan.callAllQSA(x, site.table)
    }

    /// Observe cooperative-tensor element ownership on the active device before
    /// selecting 4-column vs 2-column vector loads and exact per-thread capacity.
    static func geometry(_ mt: Int, _ nt: Int, _ sg: Int, _ k: Int) -> (Int, Int)? {
        let cacheKey = [mt, nt, sg, k, three ? 1 : 0]
        if let cached = lock.withLock({ geomCache[cacheKey] }) { return cached }
        let limit = max(mt, 16) * nt / (32 * sg)
        let count = 32 * sg
        let result: (Int, Int)? = try? withError { fault -> (Int, Int)? in
            let fn = three ? layoutThree : layoutMixed
            let args = [
                MLXArray.zeros([mt, k], dtype: .int8),
                MLXArray.zeros([2 * mt, k], dtype: three ? .int8 : .bfloat16),
                MLXArray.zeros([mt, k / 32], dtype: .bfloat16),
                MLXArray.zeros([nt, k], dtype: .int8),
                MLXArray.zeros([nt, k / 32], dtype: .bfloat16),
            ]
            let out = fn(
                args,
                template: [("K", k), ("W", mt), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", limit)],
                grid: (count, 1, 1), threadGroup: (count, 1, 1),
                outputShapes: [[count, limit + 1]], outputDTypes: [.uint32])
            try fault.check()
            guard out.count == 1 else { return nil }
            try checkedEval(out)
            try fault.check()
            let data = out[0].asArray(UInt32.self)
            guard data.count == count * (limit + 1) else { return nil }
            let capacity = Int(data[0])
            guard capacity > 0, capacity <= limit else { return nil }
            for cols in [4, 2] where capacity % cols == 0 {
                if fits(data, count, limit + 1, capacity, mt * nt, cols) { return (capacity, cols) }
            }
            return nil
        }
        lock.withLock { geomCache[cacheKey] = result }
        return result
    }

    /// Accept only an exact partition of the tile where every live vector is
    /// aligned, fully active, and contiguous on a single row.
    static func fits(
        _ data: [UInt32], _ count: Int, _ strideSize: Int,
        _ capacity: Int, _ size: Int, _ cols: Int
    ) -> Bool {
        guard cols == 2 || cols == 4, capacity > 0, capacity % cols == 0,
            capacity < strideSize, count > 0, size > 0, size % cols == 0,
            data.count == strideSize * count
        else { return false }
        var seen = [Bool](repeating: false, count: size / cols)
        for thread in 0 ..< count {
            let j = thread * strideSize
            guard data[j] == UInt32(capacity) else { return false }
            for i in stride(from: j + 1, to: j + 1 + capacity, by: cols) {
                let first = data[i]
                if first == .max {
                    for u in 1 ..< cols where data[i + u] != .max { return false }
                    continue
                }
                let base = Int(first)
                guard base < size, base % cols == 0, !seen[base / cols] else { return false }
                for u in 1 ..< cols where data[i + u] != first + UInt32(u) { return false }
                seen[base / cols] = true
            }
        }
        return seen.allSatisfy { $0 }
    }

    /// Tile candidates per width/shape. Every candidate is layout-probed, 0-ULP checked, and raced on-device.
    static func tileCandidates(w: Int, k: Int, n: Int) -> [(p: Int, mt: Int, nt: Int, sg: Int, label: String)] {
        switch w {
        case 128:
            var out = [(128, 64, 32, 2, "64x32")]
            if n <= 2048 { out.append((128, 32, 32, 1, "32x32")) }
            return out
        case 104:
            var out = [(128, 64, 32, 2, "p128_64x32")]
            if n <= 2048 { out.append((128, 32, 32, 1, "p128_32x32")) }
            return out
        case 32:
            return [(32, 32, 32, 1, "32x32")]
        case 24:
            return [(24, 8, 64, 1, "8x64"), (32, 32, 32, 1, "p32_32x32")]
        default:
            let p = w == 104 ? 128 : w
            let (mt, nt, sg) = p % 64 == 0 ? (64, 32, 2) : (p % 32 == 0 ? (32, 32, 1) : (8, 64, 1))
            return [(p, mt, nt, sg, "\(mt)x\(nt)")]
        }
    }

    static func makePlan(
        w: Int, k: Int, n: Int, p: Int, mt: Int, nt: Int, sg: Int, label: String, allQSA: Bool = false
    ) -> Plan? {
        let span = 1
        guard p >= w, p % mt == 0, n % nt == 0, n % 32 == 0, k % 2048 == 0 else { return nil }
        guard let (capacity, cols) = geometry(mt, nt, sg, k) else { return nil }
        let prodKernel: MLXFast.MLXFastKernel = three
            ? (cols == 4 ? productThree4 : productThree2)
            : (cols == 4 ? productMixed4 : productMixed2)
        let redoLaunch: Launch
        if allQSA {
            guard n == 9344 else { return nil }
            redoLaunch = redoAllQSAKernel.prepare(
                template: [("K", k), ("N", n), ("SPAN", span), ("COLS", cols)],
                grid: (32 * w, (n + 32 * span - 1) / (32 * span), 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, 8192], [1, w, 512], [1, w, 512], [1, w, 128]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
        } else {
            redoLaunch = redoKernel.prepare(
                template: [("K", k), ("N", n), ("SPAN", span), ("COLS", cols)],
                grid: (32 * w, (n + 32 * span - 1) / (32 * span), 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
        }
        return Plan(
            w: w, k: k, n: n, columns: cols, label: "\(label)_c\(cols)",
            rows: (three ? rowsThree : rowsMixed).prepare(
                template: [("W", p), ("K", k), ("LIVE_ROWS", w)],
                grid: (p * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[p, k], three ? [2, p, k] : [p, k], [p, k / 64, 2], [p, k / 32]],
                outputDTypes: [.int8, three ? .int8 : .bfloat16, .float32, .bfloat16]),
            product: prodKernel.prepare(
                template: [
                    ("K", k), ("N", n), ("W", p), ("MT", mt), ("NT", nt), ("SG", sg),
                    ("CAP", capacity),
                ],
                grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
                outputShapes: [[1, p, n], [p, n / cols]], outputDTypes: [.bfloat16, .uint8]),
            redo: redoLaunch)
    }

    /// Build tables, bit-check every layer across 4 extreme probes against the active incumbent
    /// (passing precomputed 8-element sums when racing against `rawGDN`), and race on-device.
    static func prepare(
        _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int, widths served: [Int],
        incumbent: (Int) -> (([MLXArray], MLXArray?) -> [MLXArray])?
    ) {
        guard enabled, shapes.contains([k, n]), !all.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-accel-q8] \(k)x\(n) layers=\(all.count) \(text)\n".utf8))
        }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (all.count + 4) * n * (k + k / 4) <= cap / 10 * 8 else { return say("no room") }
        let made: [ObjectIdentifier: Site]? = try? withError { fault -> [ObjectIdentifier: Site]? in
            var made = [ObjectIdentifier: Site]()
            for (q, b) in all {
                guard let key = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b),
                    let table = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: k, n: n)
                else { return nil }
                try fault.check()
                made[ObjectIdentifier(q)] = Site(linear: q, key: key, table: table, stream: .default)
            }
            return made
        }
        guard let made, made.count == all.count else { return say("no table: a layer is outside the checked range") }
        var kept = [[Int]: Plan]()
        for w in widths where served.contains(w) {
            guard let now = incumbent(w) else {
                say("W=\(w) -> not tried: no present kernel")
                continue
            }
            let xs = probes(w: w, k: k)
            let preSums: [MLXArray]? = (k == 4096 && n == 2048) ? xs.map { sum8($0) } : nil
            let prepEvalOK = (try? withError { fault -> Bool in
                try checkedEval(xs + (preSums ?? []))
                try fault.check()
                return true
            }) ?? false
            guard prepEvalOK else { say("W=\(w) -> probe eval failed"); continue }

            func want(_ i: Int, _ j: Int) -> [MLXArray] {
                now([xs[j], all[i].0.weight, all[i].0.scales, all[i].1], preSums?[j])
            }

            var bestPlan: Plan? = nil
            var notes = [String]()
            for spec in tileCandidates(w: w, k: k, n: n) {
                guard let plan = makePlan(
                    w: w, k: k, n: n, p: spec.p, mt: spec.mt, nt: spec.nt, sg: spec.sg, label: spec.label)
                else {
                    notes.append("\(spec.label):no-layout")
                    continue
                }
                func got(_ plan: Plan, _ i: Int, _ j: Int) -> [MLXArray] {
                    made[ObjectIdentifier(all[i].0)].flatMap { plan(xs[j], $0.table) }.map { [$0] } ?? []
                }
                var differs = ""
                let wins = (try? withError { fault -> Bool in
                    for i in all.indices {
                        for j in xs.indices {
                            guard let a = got(plan, i, j).first, let b = want(i, j).first else {
                                differs = "no output"; return false
                            }
                            let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                            try checkedEval(same)
                            try fault.check()
                            guard same.item(Bool.self) else {
                                differs = "layer \(i) input \(j) differs"; return false
                            }
                        }
                    }
                    let prior = bestPlan
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        "wide Q8 accel\(w) \(k)x\(n) \(plan.label)", outputs: 4,
                        timeGraphConstruction: false, trials: 12, cutoff: prior == nil ? 0.985 : 0.99
                    ) { alt, t in
                        (0 ..< 4).flatMap { j -> [MLXArray] in
                            let i = (4 * t + j) % all.count
                            if alt { return got(plan, i, j % 2) }
                            if let prior { return got(prior, i, j % 2) }
                            return want(i, j % 2)
                        }
                    }
                }) ?? false
                if wins { bestPlan = plan }
                notes.append("\(plan.label):" + (wins ? "won" : (differs.isEmpty ? "slower" : differs)))
            }
            if let bestPlan { kept[[w, k, n]] = bestPlan }
            say("W=\(w) \(three ? "three" : "mixed") [\(notes.joined(separator: ", "))] -> \(bestPlan.map { "serves (\($0.label))" } ?? "incumbent stays")")
        }
        guard !kept.isEmpty else { return }
        lock.withLock { sites.merge(made) { $1 }; plans.merge(kept) { $1 } }
    }

    /// Joint 4-output QSA (`2048 -> 8192+512+512+128 = 9344`): stacks all 4 banks once per QSA layer,
    /// shares one `rows` pass, one `product`, and one 4-output single-writer `redoAllQSA`.
    static func prepareAllQSA(
        _ layers: [Qwen4ExpAttention], widths served: [Int],
        incumbent: (Int, Qwen4ExpAttention, MLXArray) -> [MLXArray]
    ) {
        guard enabled, extendedEnabled, !layers.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        let k = 2048, n = 9344
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-accel-q8-qsa] \(k)x\(n) layers=\(layers.count) \(text)\n".utf8))
        }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (layers.count + 2) * n * (k + k / 4) <= cap / 10 * 8 else { return say("no room") }
        let made: [ObjectIdentifier: QSASite]? = try? withError { fault -> [ObjectIdentifier: QSASite]? in
            var made = [ObjectIdentifier: QSASite]()
            for a in layers {
                guard let (q, qb, qk, qn) = Qwen4ExpWideWindow.asQ8(a.qProj), qk == 2048, qn == 8192,
                    let (kp, kb, kk, kn) = Qwen4ExpWideWindow.asQ8(a.kProj), kk == 2048, kn == 512,
                    let (v, vb, vk, vn) = Qwen4ExpWideWindow.asQ8(a.vProj), vk == 2048, vn == 512,
                    let (ix, ib, ik, iN) = Qwen4ExpWideWindow.asQ8(a.indexer.denseKeyOnlyLinear()), ik == 2048, iN == 128,
                    let kq = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, qb),
                    let kkp = Qwen4ExpWideWindow.MatrixBank.key(kp.weight, kp.scales, kb),
                    let kv = Qwen4ExpWideWindow.MatrixBank.key(v.weight, v.scales, vb),
                    let ki = Qwen4ExpWideWindow.MatrixBank.key(ix.weight, ix.scales, ib)
                else { return nil }
                let wCat = concatenated([q.weight, kp.weight, v.weight, ix.weight], axis: 0)
                let sCat = concatenated([q.scales, kp.scales, v.scales, ix.scales], axis: 0)
                let bCat = concatenated([qb, kb, vb, ib], axis: 0)
                guard let table = try makeTable(weight: wCat, scales: sCat, biases: bCat, k: k, n: n) else { return nil }
                try fault.check()
                made[ObjectIdentifier(a)] = QSASite(
                    attention: a, keys: [kq, kkp, kv, ki], table: table, stream: .default)
            }
            return made
        }
        guard let made, made.count == layers.count else { return say("no table") }
        var kept = [Int: Plan]()
        for w in widths where served.contains(w) {
            let xs = probes(w: w, k: k)
            guard (try? withError { f -> Bool in try checkedEval(xs); try f.check(); return true }) == true else { continue }
            var bestPlan: Plan? = nil
            var notes = [String]()
            for spec in tileCandidates(w: w, k: k, n: n) {
                guard let plan = makePlan(
                    w: w, k: k, n: n, p: spec.p, mt: spec.mt, nt: spec.nt, sg: spec.sg,
                    label: spec.label, allQSA: true)
                else {
                    notes.append("\(spec.label):no-layout")
                    continue
                }
                func got(_ plan: Plan, _ a: Qwen4ExpAttention, _ j: Int) -> [MLXArray] {
                    made[ObjectIdentifier(a)].flatMap { plan.callAllQSA(xs[j], $0.table) } ?? []
                }
                var differs = ""
                let wins = (try? withError { fault -> Bool in
                    for (i, a) in layers.enumerated() {
                        for j in xs.indices {
                            let g = got(plan, a, j)
                            let ref = incumbent(w, a, xs[j])
                            guard g.count == 4, ref.count == 4 else { differs = "no output"; return false }
                            let eqs = zip(g, ref).map { arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16)) }
                            try checkedEval(eqs)
                            try fault.check()
                            guard eqs.allSatisfy({ $0.item(Bool.self) }) else {
                                differs = "layer \(i) input \(j) differs"; return false
                            }
                        }
                    }
                    let prior = bestPlan
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        "wide QSA accel\(w) \(plan.label)", outputs: 4,
                        timeGraphConstruction: false, trials: 12, cutoff: prior == nil ? 0.985 : 0.99
                    ) { alt, t in
                        let a = layers[t % layers.count]
                        if alt { return got(plan, a, t % 2) }
                        if let prior { return got(prior, a, t % 2) }
                        return incumbent(w, a, xs[t % 2])
                    }
                }) ?? false
                if wins { bestPlan = plan }
                notes.append("\(plan.label):" + (wins ? "won" : (differs.isEmpty ? "slower" : differs)))
            }
            if let bestPlan { kept[w] = bestPlan }
            say("W=\(w) [\(notes.joined(separator: ", "))] -> \(bestPlan.map { "serves (\($0.label))" } ?? "incumbent stays")")
        }
        guard !kept.isEmpty else { return }
        lock.withLock { qsaSites.merge(made) { $1 }; qsaPlans.merge(kept) { $1 } }
    }

    private static let sum8Kernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_sum8", inputNames: ["x"], outputNames: ["sums"],
        source: """
            const uint j = thread_position_in_grid.x;
            const uint4 p = *(const device uint4*)(x + 8u * j);
            const float4 a = float4(as_type<bfloat4>(p.xy));
            const float4 b = float4(as_type<bfloat4>(p.zw));
            float s = 0;
            for (int i = 0; i < 4; ++i) s += a[i];
            for (int i = 0; i < 4; ++i) s += b[i];
            sums[j] = s;
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static func sum8(_ x: MLXArray) -> MLXArray {
        let flat = contiguous(x)
        let n = flat.size / 8
        return sum8Kernel([flat], template: [], grid: (n, 1, 1), threadGroup: (128, 1, 1),
                          outputShapes: [[n]], outputDTypes: [.float32])[0]
    }

    /// Plain values, values with a few large columns, sizes spread over 2^24, and an offset with empty groups.
    private static func probes(w: Int, k: Int) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_AC00 + w * 8 + i))) }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5751_AD00 + w * 8 + i))) }
        let plain: MLXArray = normal(0) * Float(0.25)
        let peaks: MLXArray = which(pick(1, [1, 1, k]) .< Float(0.004), Float(64), Float(1))
        let spread: MLXArray = exp(pick(2, [1, w, k]) * Float(16.6) - Float(11))
        let filled: MLXArray = repeated(which(pick(3, [1, w, k / 64]) .< Float(0.2), Float(0), Float(1)), count: 64, axis: 2)
        return [plain, normal(1) * peaks, normal(2) * spread, (normal(3) + Float(1.5)) * filled].map { contiguous($0.asType(.bfloat16)) }
    }

    private static func header(_ three: Bool) -> String {
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
            + "using namespace mpp::tensor_ops;\n#define THREE \(three ? 1 : 0)\n#define REST 252.0f\n"
    }
    private static func layoutKernel(_ three: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: three ? "qwen4_accel_q8_coords_3" : "qwen4_accel_q8_coords_2",
            inputNames: ["top", "rest", "lim", "w", "cl"], outputNames: ["result"],
            source: layoutSource, header: header(three), ensureRowContiguous: true)
    }
    private static func rowsKernel(_ three: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_rows_\(three ? 3 : 2)", inputNames: ["x"], outputNames: ["top", "rest", "grp", "lim"],
            source: rowsSource, header: header(three), ensureRowContiguous: true)
    }
    private static func productKernel(_ three: Bool, _ cols: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_product_\(three ? 3 : 2)_\(cols)",
            inputNames: ["top", "rest", "grp", "lim", "w", "co", "cl"],
            outputNames: ["y", "mask"], source: productSource,
            header: header(three) + "#define PROJ_WIDTH \(cols)\n", ensureRowContiguous: true)
    }
    private static let layoutThree = layoutKernel(true), layoutMixed = layoutKernel(false)
    private static let rowsThree = rowsKernel(true), rowsMixed = rowsKernel(false)
    private static let productThree4 = productKernel(true, 4), productThree2 = productKernel(true, 2)
    private static let productMixed4 = productKernel(false, 4), productMixed2 = productKernel(false, 2)
    static let redoKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo", inputNames: ["x", "w", "sc", "bi", "mask", "y1"], outputNames: ["y"],
        source: redoSource, header: "using namespace metal;\n#define ALL_QSA 0\n", ensureRowContiguous: true)
    static let redoAllQSAKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo_qsa", inputNames: ["x", "w", "sc", "bi", "mask", "y1"],
        outputNames: ["yq", "yk", "yv", "yi"],
        source: redoSource, header: "using namespace metal;\n#define ALL_QSA 1\n", ensureRowContiguous: true)

    private static let layoutSource = """
        const uint m0 = threadgroup_position_in_grid.x * uint(MT), n0 = threadgroup_position_in_grid.y * uint(NT);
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
        #else
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        #endif
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(K / 32), dextents<int32_t, 2>(K / 32, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(K / 32), dextents<int32_t, 2>(K / 32, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, K / 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<K / 32, MT>(0, 0); auto zs = Z.template slice<K / 32, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        const uint tid = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
        const uint j = tid * (1u + CAP);
        const uint len = ih.get_capacity();
        const bool sizeOK = len <= CAP && il.get_capacity() == len && ib.get_capacity() == len;
        result[j] = sizeOK ? len : 0u;
        for (ushort z = 0; z < CAP; ++z) {
          uint v = 0xffffffffu;
          if (sizeOK && z < len) {
            const bool valid = ih.is_valid_element(z);
            if (valid != il.is_valid_element(z) || valid != ib.is_valid_element(z)) {
              v = 0xfffffffeu;
            } else if (valid) {
              const auto a = ih.get_multidimensional_index(z);
              const auto b = il.get_multidimensional_index(z);
              const auto d = ib.get_multidimensional_index(z);
              const bool same = a[0] == b[0] && a[1] == b[1] && a[0] == d[0] && a[1] == d[1];
              v = same && uint(a[0]) < NT && uint(a[1]) < MT ? uint(a[1]) * NT + uint(a[0]) : 0xfffffffeu;
            }
          }
          result[j + 1u + z] = v;
        }
        """

    /// Load only. The integer sums are exact; the norm adds 2^-20 of the terms it was formed from before it is rounded up.
    private static let columns = MLXFast.metalKernel(
        name: "qwen4_accel_q8_columns", inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps"],
        source: """
            const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y;
            int s1 = 0, s2 = 0;
            for (uint i = 0; i < 16u; ++i) {
                const uint v = w[n * uint(K / 4) + g * 16u + i] ^ 0x80808080u;
                ((device uint*)codes)[n * uint(K / 4) + g * 16u + i] = v;
                const int4 q = int4(as_type<char4>(v));
                s1 += q.x + q.y + q.z + q.w; s2 += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            }
            const bfloat s0 = sc[n * uint(K / 64) + g], b0 = bi[n * uint(K / 64) + g];
            const float s = float(s0), b = float(b0), shifted = fma(s, 128.0f, b);
            const float own = s * s * float(s2), flat = 64.0f * shifted * shifted;
            const float whole = own + 2.0f * s * shifted * float(s1) + flat;
            const float norm = sqrt(max(own, whole) + 0x1p-20f * (own + flat)) * (1.0f + 0x1p-20f);
            const float level = max(metal::abs(b), metal::abs(shifted) * (1.0f + 0x1p-20f));
            const uint at = ((n >> 5u) * uint(K / 64) + g) * 64u + (n & 31u);
            pairs[at] = s0; pairs[at + 32u] = b0;
            caps[n * uint(K / 32) + g] = as_type<bfloat>(ushort((as_type<uint>(norm) + 0xffffu) >> 16));
            caps[n * uint(K / 32) + uint(K / 64) + g] = as_type<bfloat>(ushort((as_type<uint>(level) + 0xffffu) >> 16));
            """,
        header: "using namespace metal;\n", ensureRowContiguous: true)

    /// x as bytes, each group's sum and unit, and the row half of the allowance.
    /// Padded rows (`m >= LIVE_ROWS`) repeat row `LIVE_ROWS - 1` cleanly.
    private static let rowsSource = """
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
        for (uint kk = 0; kk < uint(K / 2048); ++kk) {
          const uint col = (kk * 8u + sid) * 256u + lane * 8u;
          const uint4 raw = *(const device uint4*)(x + min(m, uint(LIVE_ROWS - 1)) * uint(K) + col);
          const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
          const float4 aa = abs(a), ab = abs(b);
          float gm = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
          gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2)); gm = max(gm, simd_shuffle_xor(gm, 4));
          const int ex = int(as_type<uint>(gm) >> 23) - 127;
          const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
          const float up = some ? as_type<float>(uint(6 - ex + 127) << 23) : 0.0f, unit = some ? as_type<float>(uint(ex - 6 + 127) << 23) : 0.0f;
        #if THREE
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
          const float4 la = a - fa * unit, lb = b - fb * unit;
          ((device bfloat4*)(rest + m * uint(K) + col))[0] = bfloat4(la); ((device bfloat4*)(rest + m * uint(K) + col))[1] = bfloat4(lb);
        #endif
        #define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
          const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          float sq = v[0] * v[0], s = v[0], mass = abs(v[0]), low = v[0] == 0.0f ? INFINITY : abs(v[0]), pre = 0.0f, walk = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int j = 1; j < 8; ++j) {
            sq = fma(v[j], v[j], sq); s += v[j]; mass += abs(v[j]); low = v[j] == 0.0f ? low : min(low, abs(v[j]));
            const float cap = LSB(low) * 131072.0f; const bool deep = low > 0x1p-100f;
            if (!(mass * 256.0f < cap && deep)) { pre += sqrt(sq); walk += abs(s); }
            if (!(mass * 1.01f < cap && deep)) walk += abs(s);
          }
          const uint step = kk * 8u + sid, steps = uint(K / 256);
          float ao = fma(sqrt(sq), float(steps - max(step, 1u) + 4u), pre); ao *= ao;
          const float4 ea = abs(la), eb = abs(lb);
          float rmass = (ea.x + ea.y + ea.z + ea.w) + (eb.x + eb.y + eb.z + eb.w), rsq = dot(la, la) + dot(lb, lb);
          float along = abs(s), total = s;
        #define RED8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
          RED8(ao) RED8(total) RED8(along) RED8(walk) RED8(mass) RED8(rmass) RED8(rsq) LOW8(low)
          const bool sumExact = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);
        #if THREE
          float gsq = sq; RED8(gsq)
          const float left = 0x1p24f * (rmass == 0.0f ? 0.0f : sqrt(rsq) + 0x1p-58f) + 0x1p-10f * sqrt(gsq), scaled = unit * 0x1p-7f;
        #else
          const float left = rmass == 0.0f ? 0.0f : REST * (sqrt(rsq) + 0x1p-58f), scaled = unit;
        #endif
          const float grow = 1.0f + 0x1p-10f;
          const float weight = usable ? (sqrt(ao) + left) * grow : INFINITY;
          const float flat = usable ? ((THREE ? 4.0f : 3.0f) * abs(total) + 2.0f * along + walk + (sumExact ? 0.0f : abs(total) + 2.0f * along + walk)) * grow : INFINITY;
          const bool head = (lane & 7u) == 0u;
          if (head) {
            ((device float2*)grp)[m * uint(K / 64) + (col >> 6u)] = float2(usable ? total : NAN, scaled);
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))
            lim[m * uint(K / 32) + (col >> 6u)] = UP16(usable ? weight : 0.0f); lim[m * uint(K / 32) + uint(K / 64) + (col >> 6u)] = UP16(usable ? flat : 0.0f);
          }
        }
        """

    /// The accelerator product, the allowance, and one bit per output that has to be recomputed.
    private static let productSource = """
        #if PROJ_WIDTH == 4
        using BVec = bfloat4; using FVec = float4; using IVec = int4; using MaskVec = bool4;
        #define PROJ_ITEMS(v) v[4*c], v[4*c+1], v[4*c+2], v[4*c+3]
        #else
        using BVec = bfloat2; using FVec = float2; using IVec = int2; using MaskVec = bool2;
        #define PROJ_ITEMS(v) v[2*c], v[2*c+1]
        #endif
        const uint m0 = threadgroup_position_in_grid.x * uint(MT), n0 = threadgroup_position_in_grid.y * uint(NT);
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
        constexpr uint C = uint(CAP);
        FVec tot[C / PROJ_WIDTH]; ushort mi[C / PROJ_WIDTH], ni[C / PROJ_WIDTH]; bool on[C / PROJ_WIDTH];
        FVec run[C / PROJ_WIDTH];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / PROJ_WIDTH; ++c) { const auto at = ih.get_multidimensional_index(uint16_t(PROJ_WIDTH * c)); tot[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); on[c] = ih.is_valid_element(uint16_t(PROJ_WIDTH * c));
          run[c] = 0;
        }
        _Pragma("clang loop unroll(disable)")
        for (int g = 0; g < K / 64; ++g) {
          auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
          op.run(hs, ys, ih);
          op.run(ls, ys, il);
        #if THREE
          auto rs = R.template slice<64, MT>(g * 64, 0);
          op.run(rs, ys, ir);
        #endif
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / PROJ_WIDTH; ++c) {
            const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
            const FVec sv = FVec(*(const device BVec*)(co + at)), bv = FVec(*(const device BVec*)(co + at + 32u));
            const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
            const FVec bp = fma(sv, 128.0f, bv);
        #if THREE
            const IVec hl = (IVec(PROJ_ITEMS(ih)) << 8) + IVec(PROJ_ITEMS(il));
            const FVec dg = fma(FVec(hl), gx.y, FVec(IVec(PROJ_ITEMS(ir))) * (gx.y * 0x1p-8f));
        #else
            const FVec dg = fma(FVec(IVec(PROJ_ITEMS(ih))), gx.y, FVec(PROJ_ITEMS(il)));
        #endif
            const FVec t = fma(dg, sv, gx.x * bp);
            tot[c] += t;
            run[c] += fma(abs(t), THREE ? 6.0f : 5.0f, abs(tot[c]));
          }
        }
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(K / 32), dextents<int32_t, 2>(K / 32, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(K / 32), dextents<int32_t, 2>(K / 32, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, K / 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<K / 32, MT>(0, 0); auto zs = Z.template slice<K / 32, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        bop.run(ps, zs, ib);
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / PROJ_WIDTH; ++c) {
          if (!on[c]) continue;
          const uint m = m0 + mi[c], n = n0 + ni[c];
          const FVec d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + FVec(PROJ_ITEMS(ib)));
          const BVec a = BVec(tot[c] - d), b = BVec(tot[c] + d);
          *(device BVec*)(y + m * uint(N) + n) = a;
          const MaskVec same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
          uint bits = (same.x ? 0u : 1u) | (same.y ? 0u : 2u);
        #if PROJ_WIDTH == 4
          bits |= (same.z ? 0u : 4u) | (same.w ? 0u : 8u);
        #endif
          mask[m * uint(N / PROJ_WIDTH) + n / uint(PROJ_WIDTH)] = uchar(bits);
        }
        """

    /// The marked outputs again, in the fragment kernel's exact order: 32 lanes of eight columns,
    /// then pairs of lanes. Single-writer per element (no device barrier required).
    private static let redoSource = """
        const uint lane = thread_index_in_simdgroup, m = threadgroup_position_in_grid.x, first = threadgroup_position_in_grid.y * uint(32 * SPAN);
        uint open[SPAN]; uint any_open = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint p = 0; p < uint(SPAN); ++p) {
          const uint nb = first + p * 32u;
          const uint own = lane < uint(32 / COLS) && nb < uint(N)
              ? uint(mask[m * uint(N / COLS) + nb / uint(COLS) + lane]) << (lane * uint(COLS)) : 0u;
          open[p] = simd_or(own); any_open |= open[p];
          if (nb < uint(N) && (open[p] & (1u << lane)) == 0u) {
        #if ALL_QSA
            device bfloat* ydst = nb >= 9216u ? (yi + m * 128u + (nb - 9216u))
                                : nb >= 8704u ? (yv + m * 512u + (nb - 8704u))
                                : nb >= 8192u ? (yk + m * 512u + (nb - 8192u))
                                : (yq + m * 8192u + nb);
            ydst[lane] = y1[m * uint(N) + nb + lane];
        #else
            y[m * uint(N) + nb + lane] = y1[m * uint(N) + nb + lane];
        #endif
          }
        }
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
        while (true) {
          while (bits == 0u) { if (++p >= uint(SPAN)) return; bits = open[p]; }
          const uint n = first + p * 32u + ctz(bits); bits &= bits - 1u;
          const device int8_t* wr = w + n * uint(K) + lane * 8u;
          const uint c0 = n * uint(K / 64) + (lane >> 3u);
          float sum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < uint(K / 256); ++i) {
            const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
            const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;
            const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
            float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
            sum += fma(float(sc[c0 + i * 4u]), q, sm[i] * float(bi[c0 + i * 4u]));
          }
          sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
          sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
        #if ALL_QSA
          if (lane == 0u) {
            if (n >= 9216u) yi[m * 128u + (n - 9216u)] = bfloat(sum);
            else if (n >= 8704u) yv[m * 512u + (n - 8704u)] = bfloat(sum);
            else if (n >= 8192u) yk[m * 512u + (n - 8192u)] = bfloat(sum);
            else yq[m * 8192u + n] = bfloat(sum);
          }
        #else
          if (lane == 0u) y[m * uint(N) + n] = bfloat(sum);
        #endif
        }
        """
}
