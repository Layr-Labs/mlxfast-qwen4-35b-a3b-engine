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
// Buffers, W tokens, K inputs, N outputs (row-contiguous):
//   rows:    x bf16 [1, W, K]
//            -> top int8 [W, K]; rest bf16 [W, K] (three: int8 [2, W, K]); grp f32 [W, K / 64, 2] = sum, unit;
//               lim bf16 [W, K / 32] = K / 64 weights, K / 64 flats
//   product: top, rest, grp, lim, codes, pairs, caps -> y1 bf16 [1, W, N], mask uint8 [W, N / GW]
//   redo:    x, codes, scales, biases, mask, y1 -> y bf16 [1, W, N] (or 4 contiguous QSA outputs for N=9344)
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
        // At most 256, and not so small that a square vanishes in `columns`.
        func within(_ a: MLXArray) -> MLXArray {
            let size: MLXArray = abs(a.asType(.float32))
            return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
        }
        let inside = within(scales) .&& within(biases)
        let out = columns(
            [weight, scales, biases], template: [("K", k), ("N", n)], grid: (k / 64, n, 1), threadGroup: (k / 64, 1, 1),
            outputShapes: [[n, k], [n / 32, k / 64, 64], [n, k / 32]], outputDTypes: [.int8, .bfloat16, .bfloat16])
        guard out.count == 3 else { return nil }
        try checkedEval(out + [inside])
        guard inside.item(Bool.self) else { return nil }
        return Table(scales: scales, biases: biases, codes: out[0], pairs: out[1], caps: out[2])
    }

    struct Plan {
        let w: Int, k: Int, n: Int
        let mt: Int, nt: Int, sg: Int, gw: Int
        let rows, product, redo: Launch

        var tag: String { "\(mt)x\(nt)s\(sg)g\(gw)" }

        func callAsFunction(_ x: MLXArray, _ t: Table) -> MLXArray? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            return redo([x, t.codes, t.scales, t.biases, p[1], p[0]]).first
        }

        func callQSA(_ x: MLXArray, _ t: Table) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            let out = redo([x, t.codes, t.scales, t.biases, p[1], p[0]])
            return out.count == 4 ? out : nil
        }
    }

    // MARK: Cooperative Tensor Layout Probe

    private struct LayoutKey: Hashable {
        let mt, nt, sg, k: Int
        let three: Bool
    }
    private struct LayoutInfo {
        let cap: Int
        let gw: Int
    }
    private static let layoutLock = NSLock()
    nonisolated(unsafe) private static var layoutCache = [LayoutKey: LayoutInfo?]()

    /// Probes the active GPU's cooperative tensor coordinate layout once per descriptor.
    /// Verifies `ih`, `il`, and `ib` share capacity, validity, and 1-to-1 coverage of `MT x NT`,
    /// selecting `gw = 4` (M5 matrix units) or `gw = 2` (SIMD fallback).
    private static func probeLayout(mt: Int, nt: Int, sg: Int, k: Int) -> LayoutInfo? {
        let key = LayoutKey(mt: mt, nt: nt, sg: sg, k: k, three: three)
        if let cached = layoutLock.withLock({ layoutCache[key] }) { return cached }
        let maxCap = 64
        let threads = 32 * sg
        let result: LayoutInfo? = try? withError { fault -> LayoutInfo? in
            let dummy = MLXArray.zeros([max(mt, nt) * max(64, k / 32)], dtype: .float32)
            let probe = (three ? layoutProbeThree : layoutProbeMixed).prepare(
                template: [("MT", mt), ("NT", nt), ("SG", sg), ("K", k), ("MAX_CAP", maxCap)],
                grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[3], [threads, maxCap]], outputDTypes: [.int32, .int32])
            let out = probe([dummy])
            guard out.count == 2 else { return nil }
            try checkedEval(out)
            try fault.check()
            let caps = out[0].asArray(Int32.self)
            guard caps.count == 3, caps[0] == caps[1], caps[1] == caps[2] else { return nil }
            let cap = Int(caps[0])
            guard cap > 0, cap <= maxCap else { return nil }
            let coords = out[1].asArray(Int32.self)
            guard coords.count == threads * maxCap else { return nil }
            var seen = [Int](repeating: 0, count: mt * nt)
            for tid in 0 ..< threads {
                let base = tid * maxCap
                for e in 0 ..< cap {
                    let v = Int(coords[base + e])
                    if v == -2 { return nil }
                    if v >= 0 {
                        guard v < mt * nt else { return nil }
                        seen[v] += 1
                    }
                }
            }
            guard seen.allSatisfy({ $0 == 1 }) else { return nil }
            func fits(gw: Int) -> Bool {
                guard cap % gw == 0 else { return false }
                for tid in 0 ..< threads {
                    let base = tid * maxCap
                    for g in 0 ..< (cap / gw) {
                        let v0 = Int(coords[base + g * gw])
                        if v0 < 0 {
                            for j in 1 ..< gw { if coords[base + g * gw + j] >= 0 { return false } }
                        } else {
                            let row = v0 / nt, col = v0 % nt
                            guard col % gw == 0, col + gw <= nt else { return false }
                            for j in 1 ..< gw {
                                let vj = Int(coords[base + g * gw + j])
                                if vj != v0 + j || vj / nt != row { return false }
                            }
                        }
                    }
                }
                return true
            }
            if fits(gw: 4) { return LayoutInfo(cap: cap, gw: 4) }
            if fits(gw: 2) { return LayoutInfo(cap: cap, gw: 2) }
            return nil
        }
        layoutLock.withLock { layoutCache[key] = result }
        return result
    }

    // MARK: Serving

    /// GDN input (2048x12352, 30 layers), GDN/Attention output (4096x2048, 40 layers),
    /// Attention query (2048x8192, 10 layers), and PLE value (2048x2048, 1 layer).
    static let shapes = [[2048, 12_352], [4096, 2048], [2048, 8192], [2048, 2048]]
    static let widths = [24, 32, 64, 96, 104, 128]

    private struct Site {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let key: Qwen4ExpWideWindow.MatrixBank.Key
        let table: Table
        let stream: StreamOrDevice
    }
    private struct QSASite {
        let attention: Qwen4ExpAttention  // held, so that its identity stays its own
        let qKey: Qwen4ExpWideWindow.MatrixBank.Key
        let table: Table
        let stream: StreamOrDevice
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var sites = [ObjectIdentifier: Site]()
    nonisolated(unsafe) private static var plans = [[Int]: Plan]()
    nonisolated(unsafe) private static var qsaSites = [ObjectIdentifier: QSASite]()
    nonisolated(unsafe) private static var qsaPlans = [Int: Plan]()

    static func reset() {
        lock.withLock {
            sites.removeAll(); plans.removeAll()
            qsaSites.removeAll(); qsaPlans.removeAll()
        }
    }
    static func plans(_ w: Int, k: Int, n: Int) -> Bool { lock.withLock { plans[[w, k, n]] != nil } }

    /// The projection of a wide window, or nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        guard enabled, let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
            guard let site = sites[ObjectIdentifier(q)], let plan = plans[[x.dim(1), k, n]] else { return nil }
            return (site, plan)
        }), site.stream == .default else { return nil }
        if let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, biases), id != site.key { return nil }
        guard let y = plan(x, site.table) else { return nil }
        Qwen4ExpServedLog.note(.q8, three ? "matrix units, three integers" : "matrix units \(plan.tag)", (k, n, x.dim(1)))
        return y
    }

    /// Fused single-pass QSA attention input projections (q 8192 + k 512 + v 512 + index_k 128 = 9344).
    static func serveQSA(_ a: Qwen4ExpAttention, _ x: MLXArray) -> (query: MLXArray, keys: [MLXArray])? {
        guard enabled, x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048,
            let (site, plan) = lock.withLock({ () -> (QSASite, Plan)? in
                guard let site = qsaSites[ObjectIdentifier(a)], let plan = qsaPlans[x.dim(1)] else { return nil }
                return (site, plan)
            }), site.stream == .default
        else { return nil }
        if let q = a.qProj as? QuantizedLinear, let qb = q.biases,
            let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, qb), id != site.qKey
        {
            return nil
        }
        guard let y = plan.callQSA(x, site.table) else { return nil }
        Qwen4ExpServedLog.note(.q8, "matrix units QSA \(plan.tag)", (2048, 9344, x.dim(1)))
        return (y[0], [y[1], y[2], y[3]])
    }

    /// Builds the tables, compares every layer at every width with the kernel that serves it now, bit for bit, and keeps
    /// the fastest tile where it beats the incumbent. Any failure leaves the shape or the width to that kernel.
    static func prepare(
        _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int, widths served: [Int],
        incumbent: (Int) -> (([MLXArray]) -> [MLXArray])?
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
                    let table = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: k, n: n) else { return nil }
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
            let cands = makePlans(w: w, k: k, n: n, qsa: false)
            guard !cands.isEmpty else {
                say("W=\(w) -> not tried: no valid tile layout")
                continue
            }
            let xs = probes(w: w, k: k)
            func want(_ i: Int, _ x: MLXArray) -> [MLXArray] { now([x, all[i].0.weight, all[i].0.scales, all[i].1]) }
            var best: Plan?
            var status = "present kernel stays"
            for plan in cands {
                func got(_ i: Int, _ x: MLXArray) -> [MLXArray] {
                    made[ObjectIdentifier(all[i].0)].flatMap { plan(x, $0.table) }.map { [$0] } ?? []
                }
                var differs = ""
                let wins = (try? withError { fault -> Bool in
                    try checkedEval(xs)
                    for i in all.indices {
                        for (j, x) in xs.enumerated() {
                            guard let a = got(i, x).first, let b = want(i, x).first else { differs = ", no output"; return false }
                            let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                            try checkedEval(same)
                            try fault.check()
                            guard same.item(Bool.self) else { differs = ", layer \(i) input \(j) differs"; return false }
                        }
                    }
                    let currentBest = best
                    let label = currentBest == nil
                        ? "wide Q8 accel\(w) \(k)x\(n) \(plan.tag)"
                        : "wide Q8 accel\(w) \(k)x\(n) \(plan.tag) vs \(currentBest!.tag)"
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        label, outputs: 4, timeGraphConstruction: false, trials: 12, cutoff: 0.985
                    ) { alt, t in
                        (0 ..< 4).flatMap { j -> [MLXArray] in
                            let i = (4 * t + j) % all.count
                            if alt { return got(i, xs[j % 2]) }
                            if let cur = currentBest {
                                return made[ObjectIdentifier(all[i].0)].flatMap { cur(xs[j % 2], $0.table) }.map { [$0] } ?? []
                            }
                            return want(i, xs[j % 2])
                        }
                    }
                }) ?? false
                if wins {
                    best = plan
                    status = "serves (\(plan.tag))"
                } else if best == nil, !differs.isEmpty {
                    status = "present kernel stays\(differs)"
                }
            }
            if let best { kept[[w, k, n]] = best }
            say("W=\(w) \(three ? "three integers" : "mixed") -> \(status)")
        }
        guard !kept.isEmpty else { return }
        lock.withLock { sites.merge(made) { $1 }; plans.merge(kept) { $1 } }
    }

    /// Prepares fused joined QSA (`2048 x 9344`: q 8192 + k 512 + v 512 + index_k 128) across all full-attention layers,
    /// racing directly against the active incumbent (`SplitQSA`, joint fragment launch, or separate launches).
    static func prepareQSA(
        _ all: [Qwen4ExpAttention], widths served: [Int],
        incumbent: (Int, Qwen4ExpAttention, MLXArray) -> [MLXArray]
    ) {
        guard enabled, !all.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-accel-q8] QSA 2048x9344 layers=\(all.count) \(text)\n".utf8))
        }
        let k = 2048, n = 9344
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (all.count + 4) * n * (k + k / 4) <= cap / 10 * 8 else { return say("no room") }
        func asQ8(_ l: Linear?) -> (QuantizedLinear, MLXArray, Int, Int)? {
            guard let q = l as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
                q.mode == .affine, q.bits == 8, q.groupSize == 64, q.bias == nil, let b = q.biases, q.scales.dtype == .bfloat16
            else { return nil }
            return (q, b, q.scales.dim(-1) * 64, q.shape.0)
        }
        let made: [ObjectIdentifier: QSASite]? = try? withError { fault -> [ObjectIdentifier: QSASite]? in
            var made = [ObjectIdentifier: QSASite]()
            for a in all {
                guard let (ql, qb, qk, qn) = asQ8(a.qProj), qk == 2048, qn == 8192,
                    let (kl, kb, kk, kn) = asQ8(a.kProj), kk == 2048, kn == 512,
                    let (vl, vb, vk, vn) = asQ8(a.vProj), vk == 2048, vn == 512,
                    let (il, ib, ik, in_) = asQ8(a.indexer.denseKeyOnlyLinear()), ik == 2048, in_ == 128,
                    let qKey = Qwen4ExpWideWindow.MatrixBank.key(ql.weight, ql.scales, qb)
                else { return nil }
                let wCat = concatenated([ql.weight, kl.weight, vl.weight, il.weight], axis: 0)
                let sCat = concatenated([ql.scales, kl.scales, vl.scales, il.scales], axis: 0)
                let bCat = concatenated([qb, kb, vb, ib], axis: 0)
                guard let table = try makeTable(weight: wCat, scales: sCat, biases: bCat, k: k, n: n) else { return nil }
                try fault.check()
                made[ObjectIdentifier(a)] = QSASite(attention: a, qKey: qKey, table: table, stream: .default)
            }
            return made
        }
        guard let made, made.count == all.count else { return say("no table: layer shape or range mismatch") }
        var kept = [Int: Plan]()
        for w in widths where served.contains(w) {
            let cands = makePlans(w: w, k: k, n: n, qsa: true)
            guard !cands.isEmpty else {
                say("W=\(w) -> not tried: no valid tile layout")
                continue
            }
            let xs = probes(w: w, k: k)
            var best: Plan?
            var status = "present kernel stays"
            for plan in cands {
                func got(_ i: Int, _ x: MLXArray) -> [MLXArray] {
                    made[ObjectIdentifier(all[i])].flatMap { plan.callQSA(x, $0.table) } ?? []
                }
                func want(_ i: Int, _ x: MLXArray) -> [MLXArray] { incumbent(w, all[i], x) }
                var differs = ""
                let wins = (try? withError { fault -> Bool in
                    try checkedEval(xs)
                    for i in all.indices {
                        for (j, x) in xs.enumerated() {
                            let ga = got(i, x), wb = want(i, x)
                            guard ga.count == 4, wb.count == 4 else { differs = ", no output"; return false }
                            let checks = zip(ga, wb).map { arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16)) }
                            try checkedEval(checks)
                            try fault.check()
                            guard checks.allSatisfy({ $0.item(Bool.self) }) else {
                                differs = ", layer \(i) input \(j) differs"
                                return false
                            }
                        }
                    }
                    let currentBest = best
                    let label = currentBest == nil
                        ? "wide QSA fused accel\(w) 2048x9344 \(plan.tag)"
                        : "wide QSA fused accel\(w) 2048x9344 \(plan.tag) vs \(currentBest!.tag)"
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        label, outputs: 16, timeGraphConstruction: false, trials: 12, cutoff: 0.985
                    ) { alt, t in
                        (0 ..< 4).flatMap { j -> [MLXArray] in
                            let i = (4 * t + j) % all.count
                            if alt { return got(i, xs[j % 2]) }
                            if let cur = currentBest {
                                return made[ObjectIdentifier(all[i])].flatMap { cur.callQSA(xs[j % 2], $0.table) } ?? []
                            }
                            return want(i, xs[j % 2])
                        }
                    }
                }) ?? false
                if wins {
                    best = plan
                    status = "serves (\(plan.tag))"
                } else if best == nil, !differs.isEmpty {
                    status = "present kernel stays\(differs)"
                }
            }
            if let best { kept[w] = best }
            say("W=\(w) \(three ? "three integers" : "mixed") -> \(status)")
        }
        guard !kept.isEmpty else { return }
        lock.withLock { qsaSites.merge(made) { $1 }; qsaPlans.merge(kept) { $1 } }
    }

    /// Plain values, values with a few large columns, sizes spread over 2^24, and an offset with empty groups.
    static func probes(w: Int, k: Int) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_AC00 + w * 8 + i))) }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5751_AD00 + w * 8 + i))) }
        let plain: MLXArray = normal(0) * Float(0.25)
        let peaks: MLXArray = which(pick(1, [1, 1, k]) .< Float(0.004), Float(64), Float(1))
        let spread: MLXArray = exp(pick(2, [1, w, k]) * Float(16.6) - Float(11))
        let filled: MLXArray = repeated(which(pick(3, [1, w, k / 64]) .< Float(0.2), Float(0), Float(1)), count: 64, axis: 2)
        return [plain, normal(1) * peaks, normal(2) * spread, (normal(3) + Float(1.5)) * filled].map { contiguous($0.asType(.bfloat16)) }
    }

    /// Candidate (MT, NT, SG) tiles for width `w` (padded to `p`) and output columns `n`.
    /// Lists the proven baseline tile first, then wider NT=64/32 tiles to race on the live GPU.
    static func tileCandidates(w: Int, p: Int, n: Int) -> [(Int, Int, Int)] {
        var out = [(Int, Int, Int)]()
        switch w {
        case 24, 32:
            if p % 32 == 0 {
                out.append((32, 16, 1))
                out.append((32, 32, 1))
                if n % 64 == 0 { out.append((32, 64, 2)) }
            }
        case 64:
            if p % 64 == 0 {
                out.append((32, 32, 1))
                out.append((64, 32, 2))
                if n % 64 == 0 { out.append((64, 64, 4)) }
            }
        case 96:
            if p % 32 == 0 {
                out.append((32, 32, 1))
                if n % 64 == 0 { out.append((32, 64, 2)) }
            }
        default:
            if p % 64 == 0 {
                out.append((64, 32, 2))
                if n % 64 == 0 { out.append((64, 64, 4)) }
            } else if p % 32 == 0 {
                out.append((32, 32, 1))
                if n % 64 == 0 { out.append((32, 64, 2)) }
            }
        }
        return out
    }

    /// Rows of the product. Pad 24 -> 32 (+8 unused rows) and 104 -> 128 (+24 unused rows) so both use
    /// efficient 32/64-row matrix-unit tiles. Nothing reads unused rows outside the product.
    static func rowsLaunched(_ w: Int) -> Int { w == 24 ? 32 : (w == 104 ? 128 : w) }

    static func makePlans(w: Int, k: Int, n: Int, qsa: Bool = false) -> [Plan] {
        let p = rowsLaunched(w)
        guard p >= w, n % 32 == 0, k % 2048 == 0 else { return [] }
        return tileCandidates(w: w, p: p, n: n).compactMap { (mt, nt, sg) in
            makePlan(w: w, k: k, n: n, mt: mt, nt: nt, sg: sg, qsa: qsa)
        }
    }

    static func makePlan(w: Int, k: Int, n: Int, mt: Int, nt: Int, sg: Int, qsa: Bool = false) -> Plan? {
        let p = rowsLaunched(w)
        guard p >= w, p % mt == 0, n % nt == 0, n % 32 == 0, k % 2048 == 0 else { return nil }
        guard let layout = probeLayout(mt: mt, nt: nt, sg: sg, k: k) else { return nil }
        let cap = layout.cap, gw = layout.gw
        let rowsLaunch = (three ? rowsThree : rowsMixed).prepare(
            template: [("W", p), ("K", k)], grid: (w * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[p, k], three ? [2, p, k] : [p, k], [p, k / 64, 2], [p, k / 32]],
            outputDTypes: [.int8, three ? .int8 : .bfloat16, .float32, .bfloat16])
        let prodKernel = (three ? (gw == 4 ? productThreeGW4 : productThreeGW2) : (gw == 4 ? productMixedGW4 : productMixedGW2))
        let prodLaunch = prodKernel.prepare(
            template: [("K", k), ("N", n), ("W", p), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", cap)],
            grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
            outputShapes: [[1, p, n], [p, n / gw]], outputDTypes: [.bfloat16, .uint8])
        let redoLaunch: Launch
        if qsa {
            guard k == 2048, n == 9344 else { return nil }
            let rk = gw == 4 ? redoQSAGW4 : redoQSAGW2
            redoLaunch = rk.prepare(
                template: [("K", k), ("N", n)],
                grid: (32 * w, n / 32, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, 8192], [1, w, 512], [1, w, 512], [1, w, 128]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
        } else {
            let rk = gw == 4 ? redoGW4 : redoGW2
            redoLaunch = rk.prepare(
                template: [("K", k), ("N", n)],
                grid: (32 * w, n / 32, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
        }
        return Plan(w: w, k: k, n: n, mt: mt, nt: nt, sg: sg, gw: gw, rows: rowsLaunch, product: prodLaunch, redo: redoLaunch)
    }

    private static func header(_ three: Bool, gw: Int = 4) -> String {
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
            + "using namespace mpp::tensor_ops;\n#define THREE \(three ? 1 : 0)\n#define GW \(gw)\n#define REST 252.0f\n"
    }
    private static func layoutProbeKernel(_ three: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_probe_\(three ? 3 : 2)", inputNames: ["dummy"], outputNames: ["caps", "coords"],
            source: layoutProbeSource, header: header(three), ensureRowContiguous: true)
    }
    private static func rowsKernel(_ three: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_rows_\(three ? 3 : 2)", inputNames: ["x"], outputNames: ["top", "rest", "grp", "lim"],
            source: rowsSource, header: header(three), ensureRowContiguous: true)
    }
    private static func productKernel(_ three: Bool, gw: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_product_\(three ? 3 : 2)_g\(gw)", inputNames: ["top", "rest", "grp", "lim", "w", "co", "cl"],
            outputNames: ["y", "mask"], source: productSource, header: header(three, gw: gw), ensureRowContiguous: true)
    }
    private static func redoKernel(gw: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_redo_s1_g\(gw)", inputNames: ["x", "w", "sc", "bi", "mask", "y1"], outputNames: ["y"],
            source: redoSource, header: "using namespace metal;\n#define GW \(gw)\n", ensureRowContiguous: true)
    }
    private static func redoQSAKernel(gw: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_redo_qsa_s1_g\(gw)", inputNames: ["x", "w", "sc", "bi", "mask", "y1"],
            outputNames: ["queries", "keys", "values", "index_keys"],
            source: redoQSASource, header: "using namespace metal;\n#define GW \(gw)\n", ensureRowContiguous: true)
    }

    private static let layoutProbeThree = layoutProbeKernel(true), layoutProbeMixed = layoutProbeKernel(false)
    private static let rowsThree = rowsKernel(true), rowsMixed = rowsKernel(false)
    private static let productThreeGW4 = productKernel(true, gw: 4), productThreeGW2 = productKernel(true, gw: 2)
    private static let productMixedGW4 = productKernel(false, gw: 4), productMixedGW2 = productKernel(false, gw: 2)
    private static let redoGW4 = redoKernel(gw: 4), redoGW2 = redoKernel(gw: 2)
    private static let redoQSAGW4 = redoQSAKernel(gw: 4), redoQSAGW2 = redoQSAKernel(gw: 2)

    private static let layoutProbeSource = """
        const uint tid = thread_position_in_threadgroup.x;
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>((const device int8_t*)dummy), dextents<int32_t, 2>(64, MT));
        #if THREE
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> L(const_cast<device int8_t*>((const device int8_t*)dummy), dextents<int32_t, 2>(64, MT));
        #else
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>((const device bfloat*)dummy), dextents<int32_t, 2>(64, MT));
        #endif
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>((const device int8_t*)dummy), dextents<int32_t, 2>(64, NT));
        constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<SG>> op;
        auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
        auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #if THREE
        auto il = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #else
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        #endif
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>((const device bfloat*)dummy), dextents<int32_t, 2>(K / 32, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>((const device bfloat*)dummy), dextents<int32_t, 2>(K / 32, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, K / 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<K / 32, MT>(0, 0); auto zs = Z.template slice<K / 32, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        const uint ch = uint(ih.get_capacity()), cl = uint(il.get_capacity()), cb = uint(ib.get_capacity());
        if (tid == 0u) { caps[0] = int(ch); caps[1] = int(cl); caps[2] = int(cb); }
        const uint limCap = min(uint(MAX_CAP), min(ch, min(cl, cb)));
        for (uint e = 0u; e < uint(MAX_CAP); ++e) {
          int outVal = -1;
          if (e < limCap) {
            const bool vh = ih.is_valid_element(uint16_t(e));
            const bool vl = il.is_valid_element(uint16_t(e));
            const bool vb = ib.is_valid_element(uint16_t(e));
            if (vh != vl || vh != vb) {
              outVal = -2;
            } else if (vh) {
              const auto ah = ih.get_multidimensional_index(uint16_t(e));
              const auto al = il.get_multidimensional_index(uint16_t(e));
              const auto ab = ib.get_multidimensional_index(uint16_t(e));
              if (ah[0] != al[0] || ah[1] != al[1] || ah[0] != ab[0] || ah[1] != ab[1]) {
                outVal = -2;
              } else {
                outVal = int(ah[1]) * NT + int(ah[0]);
              }
            }
          }
          coords[tid * uint(MAX_CAP) + e] = outVal;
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
    private static let rowsSource = """
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
        for (uint kk = 0; kk < uint(K / 2048); ++kk) {
          const uint col = (kk * 8u + sid) * 256u + lane * 8u;
          const uint4 raw = *(const device uint4*)(x + m * uint(K) + col);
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
        #if GW == 4
        float4 tot[C / 4]; ushort mi[C / 4], ni[C / 4]; bool on[C / 4];
        float4 run[C / 4];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 4; ++c) { const auto at = ih.get_multidimensional_index(uint16_t(4 * c)); tot[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); on[c] = ih.is_valid_element(uint16_t(4 * c));
          run[c] = 0;
        }
        #else
        float2 tot[C / 2]; ushort mi[C / 2], ni[C / 2]; bool on[C / 2];
        float2 run[C / 2];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 2; ++c) { const auto at = ih.get_multidimensional_index(uint16_t(2 * c)); tot[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); on[c] = ih.is_valid_element(uint16_t(2 * c));
          run[c] = 0;
        }
        #endif
        _Pragma("clang loop unroll(disable)")
        for (int g = 0; g < K / 64; ++g) {
          auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
          op.run(hs, ys, ih);
          op.run(ls, ys, il);
        #if THREE
          auto rs = R.template slice<64, MT>(g * 64, 0);
          op.run(rs, ys, ir);
        #endif
        #if GW == 4
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
            const float4 sv = float4(*(const device bfloat4*)(co + at)), bv = float4(*(const device bfloat4*)(co + at + 32u));
            const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
            const float4 bp = fma(sv, 128.0f, bv);
          #if THREE
            const int4 hl = (int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3]) << 8) + int4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]);
            const float4 dg = fma(float4(hl), gx.y, float4(int4(ir[4 * c], ir[4 * c + 1], ir[4 * c + 2], ir[4 * c + 3])) * (gx.y * 0x1p-8f));
          #else
            const float4 dg = fma(float4(int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3])), gx.y, float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]));
          #endif
            const float4 t = fma(dg, sv, gx.x * bp);
            tot[c] += t;
            run[c] += fma(abs(t), THREE ? 6.0f : 5.0f, abs(tot[c]));
          }
        #else
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 2; ++c) {
            const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
            const float2 sv = float2(*(const device bfloat2*)(co + at)), bv = float2(*(const device bfloat2*)(co + at + 32u));
            const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
            const float2 bp = fma(sv, 128.0f, bv);
          #if THREE
            const int2 hl = (int2(ih[2 * c], ih[2 * c + 1]) << 8) + int2(il[2 * c], il[2 * c + 1]);
            const float2 dg = fma(float2(hl), gx.y, float2(int2(ir[2 * c], ir[2 * c + 1])) * (gx.y * 0x1p-8f));
          #else
            const float2 dg = fma(float2(int2(ih[2 * c], ih[2 * c + 1])), gx.y, float2(il[2 * c], il[2 * c + 1]));
          #endif
            const float2 t = fma(dg, sv, gx.x * bp);
            tot[c] += t;
            run[c] += fma(abs(t), THREE ? 6.0f : 5.0f, abs(tot[c]));
          }
        #endif
        }
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(K / 32), dextents<int32_t, 2>(K / 32, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(K / 32), dextents<int32_t, 2>(K / 32, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, K / 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<K / 32, MT>(0, 0); auto zs = Z.template slice<K / 32, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        bop.run(ps, zs, ib);
        #if GW == 4
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 4; ++c) {
          if (!on[c]) continue;
          const uint m = m0 + mi[c], n = n0 + ni[c];
          const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]));
          const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d);
          *(device bfloat4*)(y + m * uint(N) + n) = a;
          const bool4 same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
          mask[m * uint(N / 4) + (n >> 2u)] = uchar((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u));
        }
        #else
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 2; ++c) {
          if (!on[c]) continue;
          const uint m = m0 + mi[c], n = n0 + ni[c];
          const float2 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float2(ib[2 * c], ib[2 * c + 1]));
          const bfloat2 a = bfloat2(tot[c] - d), b = bfloat2(tot[c] + d);
          *(device bfloat2*)(y + m * uint(N) + n) = a;
          const bool2 same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
          mask[m * uint(N / 2) + (n >> 1u)] = uchar((same.x ? 0u : 1u) | (same.y ? 0u : 2u));
        }
        #endif
        """

    /// High-parallelism 32-column (SPAN=1) exact redo in the fragment kernel's order with barrier-free clean exit.
    private static let redoSource = """
        const uint lane = thread_index_in_simdgroup, m = threadgroup_position_in_grid.x;
        const uint first = threadgroup_position_in_grid.y * 32u;
        y[m * uint(N) + first + lane] = y1[m * uint(N) + first + lane];
        #if GW == 4
        const uint own = lane < 8u ? (uint(mask[m * uint(N / 4) + (first >> 2u) + lane]) & 15u) << (lane * 4u) : 0u;
        #else
        const uint own = lane < 16u ? (uint(mask[m * uint(N / 2) + (first >> 1u) + lane]) & 3u) << (lane * 2u) : 0u;
        #endif
        uint bits = simd_or(own);
        if (bits == 0u) return;
        simdgroup_barrier(mem_flags::mem_device);
        const device bfloat* xr = x + m * uint(K) + lane * 8u;
        uint4 xw[K / 256]; float sm[K / 256];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < uint(K / 256); ++i) {
          xw[i] = *(const device uint4*)(xr + i * 256u);
          const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
          float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w; sm[i] = s;
        }
        while (bits != 0u) {
          const uint n = first + ctz(bits); bits &= bits - 1u;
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
          if (lane == 0u) y[m * uint(N) + n] = bfloat(sum);
        }
        """

    /// Joined QSA (N=9344): 32-column (SPAN=1) exact redo writing directly into 4 contiguous outputs with zero slice copies.
    private static let redoQSASource = """
        const uint lane = thread_index_in_simdgroup, m = threadgroup_position_in_grid.x;
        const uint first = threadgroup_position_in_grid.y * 32u;
        device bfloat* dst = queries; uint localN = 8192u, baseCol = 0u;
        if (first >= 9216u) { dst = index_keys; localN = 128u; baseCol = 9216u; }
        else if (first >= 8704u) { dst = values; localN = 512u; baseCol = 8704u; }
        else if (first >= 8192u) { dst = keys; localN = 512u; baseCol = 8192u; }
        dst[m * localN + (first - baseCol) + lane] = y1[m * uint(N) + first + lane];
        #if GW == 4
        const uint own = lane < 8u ? (uint(mask[m * uint(N / 4) + (first >> 2u) + lane]) & 15u) << (lane * 4u) : 0u;
        #else
        const uint own = lane < 16u ? (uint(mask[m * uint(N / 2) + (first >> 1u) + lane]) & 3u) << (lane * 2u) : 0u;
        #endif
        uint bits = simd_or(own);
        if (bits == 0u) return;
        simdgroup_barrier(mem_flags::mem_device);
        const device bfloat* xr = x + m * uint(K) + lane * 8u;
        uint4 xw[K / 256]; float sm[K / 256];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < uint(K / 256); ++i) {
          xw[i] = *(const device uint4*)(xr + i * 256u);
          const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
          float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w; sm[i] = s;
        }
        while (bits != 0u) {
          const uint n = first + ctz(bits); bits &= bits - 1u;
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
          if (lane == 0u) dst[m * localN + (n - baseCol)] = bfloat(sum);
        }
        """
}
