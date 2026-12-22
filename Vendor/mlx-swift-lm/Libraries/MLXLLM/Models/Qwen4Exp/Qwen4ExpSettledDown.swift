// Copyright © 2026 Eigen Labs.
//
// The shared expert's down projection (512 -> 2048, 8-bit) of a wide window on the GPU's matrix units, as both ends of an interval that
// holds the engine's value. Nothing is formed again here: the sum over the experts, its only reader, does that where the ends matter.
//
// The product and its bound are those of `Qwen4ExpSettledQ8` at 512 columns. What changes is the count: a lane of the engine adds two octets,
// so an octet is in its own rounding, one addition and two levels of the tree, `K / 256 - max(i, 1) + 3` as there. The node, the two levels above
// it and the last step to bf16 are measured on the product.
//
// Proved for scales and biases of 0 or 2^-40 ... 2^8 and rows with values of 0 or 2^-93 ... 2^60; other rows are open, with ends that are not
// finite. Measured, not proved: that the matrix units round to nearest (`Qwen4ExpAccelQ8.nearest32`); without that nothing here serves.
import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledDown {
    typealias Bank = Qwen4ExpWideWindow.MatrixBank
    /// Weight, scales and biases of one layer, as in the checkpoint.
    typealias Source = (MLXArray, MLXArray, MLXArray)

    private static let shape = Qwen4ExpSettledQ8.Shape(
        name: "shared down", k: 512, n: 2048, label: "_shared", join: 2, tiles: [104: 2, 128: 2], column: "(o)", passes: [], together: 1, lists: [],
        enabled: true)

    struct Plan {
        let rows: Int
        fileprivate let bank: Bank, made: Qwen4ExpSettledQ8.Plan

        /// The codes less 128 in blocks, scales and biases by block, the column factors.
        func table(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> [MLXArray]? {
            bank.stream == .default ? bank.table(w, s, b, inTrace: true) : nil
        }
        /// `x`: rows * 512 plain values. The blocks, the group sums and the row factors.
        func pack(_ x: MLXArray) -> [MLXArray]? {
            guard bank.stream == .default, x.dtype == .bfloat16, x.size == rows * 512 else { return nil }
            let r = made.rows([x])
            return r.count == 5 ? Array(r[0 ..< 3]) : nil
        }
        /// The lower end [1, rows, 2048], a bit for each open output [rows, 64], the upper end [rows, 2048], which is written only near an open
        /// output. Where the bit is not set the lower end is the engine's value. Ends may be infinite or NaN; their bit is set.
        func callAsFunction(_ packed: [MLXArray], _ table: [MLXArray]) -> [MLXArray]? {
            guard packed.count == 3, table.count == 3 else { return nil }
            let y = made.product(packed + table)
            return y.count == 3 ? y : nil
        }
    }

    /// The product at 24 rows, whose sum has no closing form: one launch that forms its open outputs again itself.
    struct Whole {
        let rows: Int
        fileprivate let bank: Bank, made: Qwen4ExpSettledQ8.Plan

        func table(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> [MLXArray]? {
            bank.stream == .default ? bank.table(w, s, b, inTrace: true) : nil
        }
        /// `x`: rows * 512 plain values.
        func pack(_ x: MLXArray) -> [MLXArray]? {
            guard bank.stream == .default, x.dtype == .bfloat16, x.size == rows * 512 else { return nil }
            let r = made.rows([x])
            return r.count == 5 ? r : nil
        }
        /// The engine's values [1, rows, 2048].
        func callAsFunction(_ packed: [MLXArray], _ table: [MLXArray]) -> MLXArray? {
            guard packed.count == 5, table.count == 3 else { return nil }
            return made.product(Array(packed[0 ..< 3]) + table + Array(packed[3...])).first
        }
    }
    /// `DARKBLOOM_QWEN4_SETTLED_SHARED_DOWN_24=1`; default off: the present launch.
    static let few = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SHARED_DOWN_24"] == "1"

    /// `present`: as below. nil if any layer's values differ on any probe.
    static func prepareWhole(_ banks: [Source], rows: Int, present: (Int, MLXArray) -> MLXArray?) -> Whole? {
        func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-down] W=\(rows): \(text)\n".utf8)) }
        guard few, rows == Qwen4ExpSettledQ8.small, !banks.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
        guard Qwen4ExpSettledGateUp.nearest24 else { say("the matrix units do not round to nearest"); return nil }
        var note = "a launch failed"
        let plan: Whole? = try? withError { fault -> Whole? in
            guard let bank = try tables(banks) else { note = "a layer has another shape or range, or no room"; return nil }
            let plan = Whole(rows: rows, bank: bank, made: Qwen4ExpSettledQ8.makePlan(shape, w: rows, form: .init(steps: Qwen4ExpSettledQ8.roundingSteps(both: true))))
            let kinds = Qwen4ExpSettledQ8.probes(w: rows, shape)
            try checkedEval(kinds.map(\.x))
            for (i, b) in banks.enumerated() {
                var equal = [MLXArray]()
                for kind in kinds {
                    guard let table = plan.table(b.0, b.1, b.2), let y = present(i, kind.x), y.size == rows * shape.n, let packed = plan.pack(kind.x),
                        let z = plan(packed, table) else { note = "no output"; return nil }
                    equal.append(Qwen4ExpSettledQ8.alike(y.reshaped([1, rows, shape.n]), z))
                }
                try checkedEval(equal)
                if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { note = "layer \(i) differs on \(kinds[j].name)"; return nil }
            }
            try fault.check()
            note = "bit-exact on \(banks.count) layers"
            return plan
        }
        say(note)
        return plan
    }

    /// The rows this check runs on, without their names.
    static func probes(rows: Int) -> [MLXArray] { Qwen4ExpSettledQ8.probes(w: rows, shape).map(\.x) }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var held: Bank?  // one set of tables for both widths
    static func reset() { lock.withLock { held = nil } }

    /// `present`: the engine's own product of layer i, rows * 2048 values. nil if any layer's value lies outside its ends on any probe.
    static func prepare(_ banks: [Source], rows: Int, present: (Int, MLXArray) -> MLXArray?) -> Plan? {
        func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-down] W=\(rows): \(text)\n".utf8)) }
        guard shape.tiles[rows] != nil, !banks.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
        guard Qwen4ExpAccelQ8.nearest32 else { say("the matrix units do not round to nearest"); return nil }
        var note = "a launch failed"
        let plan: Plan? = try? withError { fault -> Plan? in
            guard let bank = try tables(banks) else { note = "a layer has another shape or range, or no room"; return nil }
            let downSteps = Qwen4ExpSettledQ8.roundingSteps(both: true)
            var best = Plan(rows: rows, bank: bank, made: Qwen4ExpSettledQ8.makePlan(shape, w: rows, form: .init(steps: downSteps), ends: true))
            var bestTag = "default"
            let wrong = try difference(best, banks, present)
            try fault.check()
            guard wrong == nil else { note = wrong!; return nil }
            if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_DOWN_TILES") {
                let xs = (0 ..< 2).map { i -> MLXArray in
                    contiguous((MLXRandom.normal([rows, 512], key: MLXRandom.key(UInt64(0x5344_0000 + rows * 4 + i))) * Float(0.25)).asType(.bfloat16))
                }
                let zero = MLXArray(Float(0)).asType(.bfloat16)
                let tables = banks.compactMap { best.table($0.0, $0.1, $0.2) }
                if tables.count == banks.count {
                    try checkedEval(xs + [zero])
                    let tileCands: [Int] = rows == 128 ? [2, 4, 8] : [2, 4, 7]
                    for r in tileCands {
                        let cand = Plan(rows: rows, bank: bank, made: Qwen4ExpSettledQ8.makePlan(shape, w: rows, form: .init(local: r, steps: downSteps), ends: true))
                        guard (try difference(cand, Array(banks.prefix(2)), present)) == nil else { continue }
                        let inc = best, tag = "local\(r)"
                        let won = try Qwen4ExpKernelChoice.preferAlternative(
                            "settled shared down \(rows) \(tag) vs \(bestTag)",
                            outputs: 5, trials: 12, cutoff: 0.985
                        ) { alt, t in
                            var out = [MLXArray](), last: MLXArray?
                            let pick = alt ? cand : inc
                            for j in 0 ..< 5 {
                                let idx = (5 * t + j) % tables.count
                                let x = last.map { xs[j % 2] + $0[0, 0, 0] * zero } ?? xs[j % 2]
                                guard let p = pick.pack(x), let y = pick(p, tables[idx]), let first = y.first else { return [] }
                                last = depends(input: first, dependencies: Array(y.dropFirst()))
                                out.append(last!)
                            }
                            return out
                        }
                        if won, (try difference(cand, banks, present)) == nil { best = cand; bestTag = tag }
                    }
                }
            }
            try fault.check()
            note = "the engine's values lie within their ends on \(banks.count) layers (\(bestTag))"
            return best
        }
        say(note)
        return plan
    }

    /// The same against the shared down that `matrix` serves on the same layers.
    static func prepare(_ banks: [Source], matrix: Qwen4ExpWideGroupTail.MatrixFinish) -> Plan? {
        prepare(banks, rows: matrix.rows) { i, x in
            let p = matrix.prep([x])
            guard p.count == 2, let t = matrix.lookup(banks[i].0, banks[i].1, banks[i].2), t.count == 2 else { return nil }
            return matrix.down([p[0], t[0], t[1], p[1]]).first
        }
    }

    private static func tables(_ banks: [Source]) throws -> Bank? {
        if let bank = lock.withLock({ held }), bank.stream == .default,
            banks.allSatisfy({ b in Bank.key(b.0, b.1, b.2).map { bank.entries[$0] != nil } ?? false }) { return bank }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (banks.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return nil }
        let launch = Qwen4ExpSettledQ8.makeTables(shape)
        var entries = [Bank.Key: [MLXArray]](), snapshots = [MLXArray]()
        for (w, s, b) in banks {
            // One scale and one bias for 128 columns in the checkpoint, so for two groups here; or for 64.
            guard w.shape == [shape.n, shape.k / 4], w.dtype == .uint32, s.ndim == 2, s.dim(0) == shape.n, [64, 128].contains(shape.k / max(s.dim(1), 1)),
                s.dtype == .bfloat16, b.shape == s.shape, b.dtype == .bfloat16, let key = Bank.key(w, s, b) else { return nil }
            let each = shape.groups / s.dim(1)
            if entries[key] != nil { continue }
            // The range the bound was proved for.
            let inside = [s, b].map { v -> MLXArray in
                let size: MLXArray = abs(v.asType(.float32))
                return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
            }
            let made = launch([w] + [s, b].map { each == 1 ? $0 : repeated($0, count: each, axis: 1) })
            guard made.count == 3 else { return nil }
            try checkedEval(inside + made)
            guard inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
            for input in [w, s, b] {  // held, so that the identity stays theirs
                var copy = mlx_array_new()
                guard mlx_array_set(&copy, input.ctx) == 0 else { mlx_array_free(copy); return nil }
                snapshots.append(MLXArray(copy))
            }
            entries[key] = made
        }
        let bank = Bank(k: shape.k, n: shape.n, stream: .default, entries: entries, snapshots: snapshots)
        lock.withLock { held = bank }
        return bank
    }

    /// What is wrong on every layer and every kind of probe; nil: nothing.
    private static func difference(_ plan: Plan, _ banks: [Source], _ present: (Int, MLXArray) -> MLXArray?) throws -> String? {
        let kinds = Qwen4ExpSettledQ8.probes(w: plan.rows, shape), size = [plan.rows, shape.n]
        try checkedEval(kinds.map(\.x))
        let bits = MLXArray((0 ..< 32).map { UInt32(1) << UInt32($0) })
        /// Finite values and infinities by size.
        func order(_ v: MLXArray) -> MLXArray {
            let u: MLXArray = v.reshaped(size).view(dtype: .uint16).asType(.int32), m: MLXArray = u % 32768
            return which(u .>= 32768, -m, m)
        }
        func finite(_ v: MLXArray) -> MLXArray { abs(order(v)) .< 0x7F80 }
        for (i, b) in banks.enumerated() {
            guard let table = plan.table(b.0, b.1, b.2) else { return "layer \(i) has no table" }
            var held = [MLXArray](), counts = [MLXArray]()
            for kind in kinds {
                guard let y = present(i, kind.x), y.dtype == .bfloat16, y.size == plan.rows * shape.n, let packed = plan.pack(kind.x),
                    let ends = plan(packed, table) else { return "no output" }
                let open: MLXArray = (bitwiseAnd(expandedDimensions(ends[1], axis: 2), bits) .!= 0).reshaped(size)
                let (low, high, now) = (order(ends[0]), order(ends[2]), order(y))
                let known: MLXArray = finite(ends[0]) .&& finite(ends[2])
                let within: MLXArray = (low .<= now) .&& (now .<= high)
                let same: MLXArray = ends[0].reshaped(size).view(dtype: .uint16) .== y.reshaped(size).view(dtype: .uint16)
                held.append(which(open, .!known .|| within, finite(ends[0]) .&& same).all())
                counts.append(open.sum())
            }
            try checkedEval(held + counts)
            if let j = held.firstIndex(where: { !$0.item(Bool.self) }) { return "layer \(i): a value outside its ends on \(kinds[j].name)" }
            // The check has something to see, and the product something to give: plain values open some outputs, and not half of them.
            let plain = counts[0].item(Int.self)
            guard plain > 0, plain < plan.rows * shape.n / 2 else { return "layer \(i): \(plain) outputs open on plain values" }
        }
        return nil
    }
}
