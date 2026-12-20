// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Grouped MoE tail for the wide verify windows (16..32 rows). The stock wide
// tail (`Qwen4ExpExpertTail.wideWindowsLaunch`) runs one threadgroup per
// token: every routed slot re-reads and re-decodes its expert's 4-bit down
// rows, and every token re-reads the 8-bit shared down bank. Here:
//  1. `route`: the 8 * rows slots are bucketed by expert and cut into packets
//     of at most four slots of one expert (no host readback).
//  2. `proj`: per packet and row group, each SIMD group loads and decodes the
//     weight words once and applies them to every slot of the packet; the
//     shared expert runs the same way over packets of four tokens. Each slot
//     writes `T(T(lane sum) * score)`, each token its shared `T(lane sum)`:
//     the values the stock kernel keeps in registers or threadgroup memory.
//  3. `reduce`: per (token, channel) the eight products in rank order, then
//     the gated shared value, with the stock types and operations.
// Every per-lane expression, the lane-sum butterfly (rank independent) and
// every cast point are the stock ones, so the output is bit-identical; it is
// bit-checked against the stock wide tail at load and falls back on any
// difference. Kill switch: `DARKBLOOM_QWEN4_WIDE_GROUPED_TAIL=0`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideGroupTail {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GROUPED_TAIL")
    static let altDot = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_ALTDOT")
    static let streamX = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_STREAM_X")
    static let strideMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_TAIL_STRIDE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "false", "off", "no"].contains(r ?? "") ? "off" : "race")
    }()
    static let reduceFuseMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_TAIL_REDUCE_FUSE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "false", "off", "no"].contains(r ?? "") ? "off" : "race")
    }()
    static let reduceFusedEnabled: Bool =
        enabled && reduceFuseMode != "off"
        && Qwen4ExpDecodeProfile.dumpDirectory == nil
        && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        && !Qwen4ExpDecodeProfile.evaluatingHooksArmed
        && Qwen4ExpStageRepeat.spec == nil
    @TaskLocal static var allowDeferredReduce = false

    final class PendingReduce {
        let yp: MLXArray
        let ys: MLXArray
        let gate: MLXArray
        let reduce: Launch
        init(yp: MLXArray, ys: MLXArray, gate: MLXArray, reduce: Launch) {
            self.yp = yp; self.ys = ys; self.gate = gate; self.reduce = reduce
        }
    }

    private static let pendingLock = NSLock()
    nonisolated(unsafe) private static let pendingTable =
        NSMapTable<MLXArray, PendingReduce>.weakToStrongObjects()
    nonisolated(unsafe) private static var pendingMaybeNonEmpty = false

    static var hasPending: Bool {
        pendingMaybeNonEmpty && pendingLock.withLock { pendingTable.count > 0 }
    }

    static func takePending(for token: MLXArray) -> PendingReduce? {
        guard pendingMaybeNonEmpty else { return nil }
        return pendingLock.withLock {
            guard let entry = pendingTable.object(forKey: token) else { return nil }
            pendingTable.removeObject(forKey: token)
            if pendingTable.count == 0 { pendingMaybeNonEmpty = false }
            return entry
        }
    }

    static func resolveIfPending(_ token: MLXArray) -> MLXArray {
        guard let entry = takePending(for: token) else { return token }
        return entry.reduce([entry.yp, entry.ys, entry.gate]).first?.reshaped(token.shape) ?? token
    }

    static func makeReduceLaunch(rows: Int) -> Launch? {
        if let existing = served(rows: rows)?.reduce { return existing }
        guard enabled, rows % 4 == 0, (16 ... 32).contains(rows) || rows == 64 || rows == 96 else { return nil }
        let reduce = MLXFast.metalKernel(
            name: "qwen4_wide_group_tail_reduce", inputNames: ["yp", "ys", "gate"],
            outputNames: ["y"], source: reduceSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader, ensureRowContiguous: true)
        return reduce.prepare(
            template: [("T", DType.bfloat16), ("N", 2048)],
            grid: (rows * 512, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
    }

    static let strideCap = 160
    static func maxPackets(rows: Int) -> Int { rows <= 32 ? 256 : (2 * rows + 192) }

    /// The three launches over `rows` rows. `form`: 0 dense routed scales and
    /// biases, 1 interleaved `(scale, bias)` words, 2 `SB20i` packets.
    struct Launches {
        let route: Launch
        let proj: Launch
        let reduce: Launch
        let form: Int
        let rows: Int
    }

    /// Row groups raced at load: rows per step `r`, SIMD groups per
    /// threadgroup `s`, steps per SIMD group `nr`.
    static let shapes: [(r: Int, s: Int, nr: Int)] = [(2, 2, 16), (4, 1, 8)]

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()

    /// The grouped launches serving `rows` rows, if selected at load.
    static func served(rows: Int) -> Launches? { lock.withLock { selected[rows] } }

    static func drop(rows: Int) -> Bool { lock.withLock { selected.removeValue(forKey: rows) != nil } }

    static func launches(rows: Int, form: Int, r: Int, s: Int, nr: Int, strided: Bool = false) -> Launches? {
        let wideRows = rows == 64 || rows == 96
        guard enabled, rows % 4 == 0, (16 ... 32).contains(rows) || wideRows, (0 ... 2).contains(form),
            (r == 1 && wideRows && strided) || r == 2 || r == 4, (1 ... 8).contains(s), nr >= 1, 2048 % (r * s * nr) == 0,
            let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: form == 2)
        else { return nil }
        let cap = wideRows ? 256 : strideCap
        let maxPkts = maxPackets(rows: rows)
        let header = base + "\n#define GT_FORM \(form)\n#define GT_ALTDOT \(altDot ? 1 : 0)\n#define GT_STREAM_X \(streamX ? 1 : 0)\n#define WIDE_SLOT16 \(wideRows ? 1 : 0)\n" + (strided ? "#define GT_STRIDE \(cap)u\n" : "") + groupHeader
        let routed: [String]
        switch form {
        case 0: routed = ["s_r", "b_r"]
        case 1: routed = ["sb_r"]
        default: routed = ["pk_r", "mt_r"]
        }
        let suffix = ["", "_sb", "_sb20i"][form] + (wideRows ? "_s16" : "")
        let route = MLXFast.metalKernel(
            name: wideRows ? "qwen4_wide_group_tail_route_s16" : "qwen4_wide_group_tail_route",
            inputNames: ["idx"], outputNames: ["jobs", "slots", "job_count"],
            source: wideRows ? routeWideSource : routeSource,
            header: "using namespace metal;\n", ensureRowContiguous: true)
        let proj = MLXFast.metalKernel(
            name: (r == 1 ? "qwen4_wide_group_tail_proj_r1_gs" : (strided ? "qwen4_wide_group_tail_proj_gs" : "qwen4_wide_group_tail_proj")) + suffix,
            inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "w_r"] + routed
                + ["scores", "jobs", "slots", "job_count"],
            outputNames: ["yp", "ys"],
            source: r == 1 ? projR1StrideSource : (strided ? projStrideSource : projSource),
            header: header, ensureRowContiguous: true)
        let reduce = MLXFast.metalKernel(
            name: "qwen4_wide_group_tail_reduce", inputNames: ["yp", "ys", "gate"],
            outputNames: ["y"], source: reduceSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader, ensureRowContiguous: true)
        let tiles = 2048 / (r * s * nr), sharedJobs = rows / 4
        return Launches(
            route: route.prepare(
                template: [("W", rows)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[maxPkts], [wideRows ? 2 * maxPkts : 256], [1]],
                outputDTypes: [.uint32, .uint32, .uint32]),
            proj: proj.prepare(
                template: [
                    ("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r), ("S", s), ("NR", nr),
                ],
                grid: (32, s, tiles * (strided ? cap : (sharedJobs + maxPkts))), threadGroup: (32, s, 1),
                outputShapes: [[8 * rows, 2048], [rows, 2048]],
                outputDTypes: [.bfloat16, .bfloat16]),
            reduce: reduce.prepare(
                template: [("T", DType.bfloat16), ("N", 2048)],
                grid: (rows * 512, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16]),
            form: form, rows: rows)
    }

    /// The stock wide tail's inputs, in its order:
    /// `xs, w_s, s_s, b_s, xr, idx, w_r, <routed scale form>, scores, gate`.
    static func run(_ l: Launches, _ a: [MLXArray]) -> MLXArray? {
        runPreRouted(l, a, packets: nil)
    }

    static func runPreRouted(_ l: Launches, _ a: [MLXArray], packets: [MLXArray]?) -> MLXArray? {
        let routedCount = l.form == 1 ? 1 : 2
        guard a.count == 9 + routedCount else { return nil }
        let r: [MLXArray]
        if let packets, packets.count == 3 {
            r = packets
        } else {
            let computed = l.route([a[5]])
            guard computed.count == 3 else { return nil }
            r = computed
        }
        let p = l.proj(
            [a[0], a[1], a[2], a[3], a[4], a[6]] + Array(a[7 ..< 7 + routedCount])
                + [a[7 + routedCount], r[0], r[1], r[2]])
        guard p.count == 2 else { return nil }
        return l.reduce([p[0], p[1], a[8 + routedCount]]).first
    }

    static func runPreRoutedParts(_ l: Launches, _ a: [MLXArray], packets: [MLXArray]?) -> [MLXArray]? {
        let routedCount = l.form == 1 ? 1 : 2
        guard a.count == 9 + routedCount else { return nil }
        let r: [MLXArray]
        if let packets, packets.count == 3 {
            r = packets
        } else {
            let computed = l.route([a[5]])
            guard computed.count == 3 else { return nil }
            r = computed
        }
        let p = l.proj(
            [a[0], a[1], a[2], a[3], a[4], a[6]] + Array(a[7 ..< 7 + routedCount])
                + [a[7 + routedCount], r[0], r[1], r[2]])
        guard p.count == 2 else { return nil }
        return [p[0], p[1], a[8 + routedCount]]
    }

    static func registerPending(
        yp: MLXArray, ys: MLXArray, gate: MLXArray, reduce: Launch, rows: Int
    ) -> MLXArray {
        let token = ys.reshaped(1, rows, 2048)
        let entry = PendingReduce(yp: yp, ys: ys, gate: gate, reduce: reduce)
        pendingLock.withLock {
            pendingTable.setObject(entry, forKey: token)
            pendingMaybeNonEmpty = true
        }
        return token
    }

    // MARK: - Load-time selection

    /// Bit-check each shape against the stock wide tail `stock` on three
    /// layers' real down banks (every output, edge routes included), then race
    /// the first exact shape against it on cold banks. Selects at most one.
    static func prepare(_ blocks: [Qwen35SparseMoeBlock], rows: Int, form: Int, stock: Launch) {
        _ = drop(rows: rows)
        guard enabled, blocks.count >= 3 else { return }
        let picks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
        let banks = picks.compactMap { bankInputs($0, form: form) }
        guard banks.count == 3 else {
            report(rows, "off: banks unavailable"); return
        }
        var notes = [String]()
        for shape in shapes {
            let label = "r\(shape.r)s\(shape.s)n\(shape.nr)"
            guard let l = launches(rows: rows, form: form, r: shape.r, s: shape.s, nr: shape.nr) else {
                notes.append("\(label) unavailable"); continue
            }
            let exact = (try? withError { _ in try matches(l, stock, banks, rows: rows) }) ?? false
            guard exact else { notes.append("\(label) MISMATCH"); continue }
            let cases = (0 ..< 3).map { i in tailInputs(banks[i], rows: rows, route: .copy, seed: 0x4754_0000 + i) }
            let wins = (try? withError { _ in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide grouped vs stock tail \(rows)", outputs: 1, timeGraphConstruction: false,
                    trials: 10, cutoff: 0.97
                ) { alt, i in
                    let y = alt ? run(l, cases[i]) : stock(cases[i]).first
                    return y.map { [$0] } ?? []
                }
            }) ?? false
            notes.append("\(label) bit-exact \(wins ? "selected" : "slower")")
            if wins {
                var picked = l
                if strideMode != "off",
                    let gs = launches(rows: rows, form: form, r: shape.r, s: shape.s, nr: shape.nr, strided: true)
                {
                    let gsExact = (try? withError { _ in try matches(gs, stock, banks, rows: rows) }) ?? false
                    if gsExact {
                        let gsWins = strideMode == "force" || ((try? withError { _ in
                            try Qwen4ExpKernelChoice.preferAlternative(
                                "wide grouped tail stride vs plain \(rows)", outputs: 1,
                                timeGraphConstruction: false, trials: 10, cutoff: 0.99
                            ) { alt, i in
                                let y = run(alt ? gs : l, cases[i])
                                return y.map { [$0] } ?? []
                            }
                        }) ?? false)
                        if gsWins { picked = gs }
                        notes.append("gs\(strideCap) \(gsWins ? "selected" : "slower")")
                    } else { notes.append("gs\(strideCap) MISMATCH") }
                }
                lock.withLock { selected[rows] = picked }; break
            }
        }
        report(rows, notes.joined(separator: ", "))
    }

    static func prepareExtended(_ blocks: [Qwen35SparseMoeBlock], rows: Int, form: Int) -> Bool {
        _ = drop(rows: rows)
        guard enabled, rows == 64 || rows == 96, blocks.count >= 3,
            let ref32 = served(rows: 32)
                ?? launches(rows: 32, form: form, r: 2, s: 2, nr: 16, strided: false)
        else { return false }
        let picks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
        let banks = picks.compactMap { bankInputs($0, form: form) }
        guard banks.count == 3 else { return false }
        let coldCount = min(12, blocks.count)
        let coldBanks = (0 ..< coldCount).compactMap { bankInputs(blocks[($0 * (blocks.count - 1)) / max(1, coldCount - 1)], form: form) }
        let slices = rows / 32
        let candidates: [(r: Int, s: Int, nr: Int, strided: Bool, label: String)] =
            [(2, 2, 16, true, "r2s2n16 gs256"), (1, 2, 32, true, "r1s2n32 gs256"),
             (1, 4, 16, true, "r1s4n16 gs256"), (4, 1, 8, true, "r4s1n8 gs256"),
             (2, 2, 16, false, "r2s2n16")]
        var exactCands = [(label: String, launch: Launches)]()
        for c in candidates {
            guard let l = launches(rows: rows, form: form, r: c.r, s: c.s, nr: c.nr, strided: c.strided) else { continue }
            let ok = (try? withError { _ in
                for (i, b) in banks.enumerated() {
                    for (j, route) in [Route.copy, .random, .same, .singles, .mixed].enumerated() {
                        let scale: Float = [1, 4, 0.05][(i + j) % 3]
                        let a = tailInputs(b, rows: rows, route: route, seed: 0x4754_9000 + 64 * i + 8 * j + rows, scale: scale)
                        guard let got = run(l, a) else { return false }
                        var wantParts = [MLXArray]()
                        let routedCount = form == 1 ? 1 : 2
                        for s in 0 ..< slices {
                            let r0 = s * 32, r1 = r0 + 32
                            let xs = contiguous(a[0][0..., r0 ..< r1, 0...])
                            let xr = contiguous(a[4][(r0 * 8) ..< (r1 * 8), 0...])
                            let id = contiguous(a[5][r0 ..< r1, 0...])
                            let sc = contiguous(a[7 + routedCount][r0 ..< r1, 0...])
                            let gt = contiguous(a[8 + routedCount][0..., r0 ..< r1, 0...])
                            let sa = [xs] + Array(a[1 ..< 4]) + [xr, id] + Array(a[6 ..< 7 + routedCount]) + [sc, gt]
                            guard let wp = run(ref32, sa) else { return false }
                            wantParts.append(wp)
                        }
                        guard try Qwen4ExpExpertFront.matches([concatenated(wantParts, axis: 0)], [got]) else { return false }
                    }
                }
                return true
            }) ?? false
            if ok {
                exactCands.append((c.label, l))
                if !c.strided { break }
            }
        }
        guard var best = exactCands.first else {
            report(rows, "off: MISMATCH")
            return false
        }
        var notes = ["\(best.label) exact"]
        if exactCands.count > 1 && coldBanks.count >= 3 {
            let cases = coldBanks.enumerated().map { i, b in
                tailInputs(b, rows: rows, route: .copy, seed: 0x4754_A000 + rows * 16 + i)
            }
            for cand in exactCands.dropFirst() {
                let won = (try? withError { _ in
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "wide grouped tail \(rows) \(cand.label) vs \(best.label)", outputs: 1,
                        timeGraphConstruction: false, trials: 12, cutoff: 0.985
                    ) { alt, i in
                        run(alt ? cand.launch : best.launch, cases[i % cases.count]).map { [$0] } ?? []
                    }
                }) ?? false
                notes.append("\(cand.label) \(won ? "won" : "lost")")
                if won { best = cand }
            }
        }
        lock.withLock { selected[rows] = best.launch }
        report(rows, "\(notes.joined(separator: ", ")) -> \(best.label) (maxPackets=\(maxPackets(rows: rows)))")
        return true
    }

    private static func report(_ rows: Int, _ text: String) {
        FileHandle.standardError.write(Data("[qwen4-wide-grouped-tail] \(rows) rows: \(text)\n".utf8))
    }

    /// The stock tail's weight inputs `w_s, s_s, b_s, w_r, <routed scale form>`.
    private static func bankInputs(_ block: Qwen35SparseMoeBlock, form: Int) -> [MLXArray]? {
        guard let shared = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.downProj, rows: 4),
            let routed = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32))?.down,
            shared.weight.shape == [2048, 128], routed.weight.shape == [256, 2048, 64]
        else { return nil }
        let head = [shared.weight, shared.scales, shared.biases, routed.weight]
        switch form {
        case 0: return head + [routed.scales, routed.biases]
        case 1: return Qwen4ExpExpertTail.downSB(for: routed).map { head + [$0] }
        default:
            return Qwen4ExpSB20Interleaved.bank(
                forWeight: routed.weight, scales: routed.scales, biases: routed.biases
            ).map { head + [$0.pkts, $0.meta] }
        }
    }

    enum Route { case copy, random, same, singles, mixed }

    /// Expert ids per row: `copy` keeps about five of the previous row's eight,
    /// `same` gives every row one set (packets of four), `singles` gives every
    /// slot its own expert, `mixed` gives expert loads 1...4 and more.
    private static func routeIDs(_ route: Route, rows: Int, seed: Int) -> [UInt32] {
        var state = UInt64(truncatingIfNeeded: seed) &* 0x9E37_79B9_7F4A_7C15 | 1
        func next(_ n: Int) -> Int {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return Int(state % UInt64(n))
        }
        func sample(_ pool: [Int], _ k: Int) -> [Int] {
            var p = pool
            for i in 0 ..< k { p.swapAt(i, i + next(p.count - i)) }
            return Array(p[0 ..< k])
        }
        var out = [Int]()
        switch route {
        case .random:
            for _ in 0 ..< rows { out += sample(Array(0 ..< 256), 8) }
        case .same:
            let set = sample(Array(0 ..< 256), 8)
            for _ in 0 ..< rows { out += sample(set, 8) }
        case .singles:
            if 8 * rows <= 256 {
                out = sample(Array(0 ..< 256), 8 * rows)
            } else {
                let perm = sample(Array(0 ..< 256), 256)
                out = perm + Array(repeating: perm[255], count: 8 * rows - 256)
                for i in 0 ..< out.count { out.swapAt(i, i + next(out.count - i)) }
            }
        case .mixed:
            let pool = sample(Array(0 ..< 256), 24)
            for t in 0 ..< rows { out += sample(Array(pool[(t % 3) ..< (t % 3) + 8 + t % 13]), 8) }
        case .copy:
            var cur = sample(Array(0 ..< 256), 8)
            for _ in 0 ..< rows {
                out += cur
                let keep = sample(cur, 5)
                cur = keep + sample((0 ..< 256).filter { !keep.contains($0) }, 3)
            }
        }
        return out.map { UInt32($0) }
    }

    /// Stock-order tail inputs over one layer's banks.
    private static func tailInputs(
        _ banks: [MLXArray], rows: Int, route: Route, seed: Int, scale: Float = 1
    ) -> [MLXArray] {
        let k = MLXRandom.split(key: MLXRandom.key(UInt64(seed)), into: 6)
        let xs = (MLXRandom.normal([1, rows, 512], key: k[0]) * scale).asType(.bfloat16)
        var xr = (MLXRandom.normal([rows * 8, 512], key: k[1]) * scale).asType(.bfloat16)
        if seed % 2 == 0 {
            // Exact zeros of both signs.
            let u = MLXRandom.uniform(low: Float(0), high: Float(1), [rows * 8, 512], key: k[2])
            xr = which(u .< Float(0.25), MLXArray(Float(-0.0)).asType(.bfloat16), xr)
        }
        let ids = MLXArray(routeIDs(route, rows: rows, seed: seed)).reshaped(rows, 8)
        var scores = (MLXRandom.uniform(low: Float(0), high: Float(0.3), [rows, 8], key: k[3])).asType(.bfloat16)
        if seed % 3 == 0 {
            let u = MLXRandom.uniform(low: Float(0), high: Float(1), [rows, 8], key: k[5])
            scores = which(u .< Float(0.2), MLXArray(Float(0)).asType(.bfloat16), scores)
        }
        let gate = (MLXRandom.normal([1, rows, 1], key: k[4]) * 2).asType(.bfloat16)
        return [xs] + Array(banks[0 ..< 3]) + [xr, ids] + Array(banks[3...]) + [scores, gate]
    }

    private static func matches(
        _ l: Launches, _ stock: Launch, _ banks: [[MLXArray]], rows: Int
    ) throws -> Bool {
        let routes: [Route] = [.copy, .random, .same, .singles, .mixed]
        for (i, b) in banks.enumerated() {
            for (j, route) in routes.enumerated() {
                for (m, scale) in [Float(1), 4, 0.05].enumerated() {
                    let a = tailInputs(b, rows: rows, route: route, seed: 0x4754_4300 + 64 * i + 8 * j + m, scale: scale)
                    guard let want = stock(a).first, let got = run(l, a),
                        try Qwen4ExpExpertFront.matches([want], [got])
                    else { return false }
                }
            }
        }
        return true
    }

    // MARK: - Kernels

    // `tail_qdot4` (magic decode) and `tail_qdot8` with the weight decode
    // hoisted out: the same decoded values, products and sums, in order.
    static let groupHeader = """
        // Exact integer nibbles n, 16n, 256n, 4096n of both 16-bit words of
        // one uint, in packed halves (every value and step is exact), then
        // widened: the floats `qwen4_magic_u(word & mask)` gives, in its order.
        inline void gt_decode4(const thread uint2& packed, thread float* wd) {
          _Pragma("clang loop unroll(full)")
          for (int h = 0; h < 2; ++h) {
            const uint w = packed[h];
            const half2 a = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            const half2 b = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
            const half2 c = as_type<half2>(((w >> 4) & 0x00F000F0u) | 0x74007400u) - half(16384);
            const half2 d = half2(as_type<ushort2>(w & 0xf000f000u));
            wd[8 * h] = float(a.x); wd[8 * h + 1] = float(b.x);
            wd[8 * h + 2] = float(c.x); wd[8 * h + 3] = float(d.x);
            wd[8 * h + 4] = float(a.y); wd[8 * h + 5] = float(b.y);
            wd[8 * h + 6] = float(c.y); wd[8 * h + 7] = float(d.y);
          }
        }
        template <typename U>
        inline float gt_load_bf4(const device U* x, thread vec<U, 4>* out) {
          float sum = 0.0f;
          const device packed_ushort4* xa = (const device packed_ushort4*)x;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 4; ++j) {
            const vec<U, 4> vx = as_type<vec<U, 4>>(ushort4(xa[j]));
            out[j] = vx;
            const U s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
            sum += float(s4);
          }
          return sum;
        }
        template <typename U>
        inline float gt_qdot4_bf(
            const thread float* wd, const thread vec<U, 4>* xt, float scale, float bias, float sum) {
          float accum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) {
            const vec<U, 4> vx = xt[i];
            accum +=
                (float(vx[0]) * wd[4 * i]
                 + (float(vx[1]) * 0x1p-4f) * wd[4 * i + 1]
                 + (float(vx[2]) * 0x1p-8f) * wd[4 * i + 2]
                 + (float(vx[3]) * 0x1p-12f) * wd[4 * i + 3]);
          }
          return scale * accum + sum * bias;
        }
        inline float gt_qdot4(
            const thread float* wd, const thread float* xt, float scale, float bias, float sum) {
          float accum = 0.0f;
          for (int i = 0; i < 4; ++i) {
            accum +=
                (xt[4 * i] * wd[4 * i]
                 + xt[4 * i + 1] * wd[4 * i + 1]
                 + xt[4 * i + 2] * wd[4 * i + 2]
                 + xt[4 * i + 3] * wd[4 * i + 3]);
          }
          return scale * accum + sum * bias;
        }
        inline void gt_decode8(const thread uint2& packed, thread float* wd) {
        #if GT_ALTDOT
          const half4 ev = as_type<half4>((packed & 0x00ff00ffu) | 0x64006400u) - half(1024);
          const half4 od = as_type<half4>(((packed >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
          wd[0] = float(ev.x); wd[1] = float(od.x); wd[2] = float(ev.y); wd[3] = float(od.y);
          wd[4] = float(ev.z); wd[5] = float(od.z); wd[6] = float(ev.w); wd[7] = float(od.w);
        #else
          const half4 lo = half4(as_type<uchar4>(packed.x));
          const half4 hi = half4(as_type<uchar4>(packed.y));
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) wd[i] = float(lo[i]);
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) wd[4 + i] = float(hi[i]);
        #endif
        }
        inline float gt_qdot8(
            const thread float* wd, const thread float* xt, float scale, float bias, float sum) {
          float accum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) accum += xt[i] * wd[i];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) accum += xt[4 + i] * wd[4 + i];
          return scale * accum + sum * bias;
        }
        template <typename U>
        inline float gt_dot4_inline(const uint2 pw, const device U* xr_p, float sc, float bi) {
          const device packed_ushort4* xa = (const device packed_ushort4*)xr_p;
          float sum = 0.0f, acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int h = 0; h < 2; ++h) {
            const uint w = pw[h];
            const half2 a = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            const half2 b = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
            const half2 c = as_type<half2>(((w >> 4) & 0x00F000F0u) | 0x74007400u) - half(16384);
            const half2 d = half2(as_type<ushort2>(w & 0xf000f000u));
            const vec<U, 4> v0 = as_type<vec<U, 4>>(ushort4(xa[2 * h]));
            const vec<U, 4> v1 = as_type<vec<U, 4>>(ushort4(xa[2 * h + 1]));
            const U s0 = ((v0[0] + v0[1]) + v0[2]) + v0[3]; sum += float(s0);
            const U s1 = ((v1[0] + v1[1]) + v1[2]) + v1[3]; sum += float(s1);
            acc += (float(v0[0]) * float(a.x) + (float(v0[1]) * 0x1p-4f) * float(b.x)
                  + (float(v0[2]) * 0x1p-8f) * float(c.x) + (float(v0[3]) * 0x1p-12f) * float(d.x));
            acc += (float(v1[0]) * float(a.y) + (float(v1[1]) * 0x1p-4f) * float(b.y)
                  + (float(v1[2]) * 0x1p-8f) * float(c.y) + (float(v1[3]) * 0x1p-12f) * float(d.y));
          }
          return sc * acc + sum * bi;
        }
        template <typename U>
        inline float gt_dot8_inline(const uint2 pw, const device U* xp, float sc, float bi) {
          const device packed_ushort4* xa = (const device packed_ushort4*)xp;
          float wd[8];
          gt_decode8(pw, wd);
          const vec<U, 4> a = as_type<vec<U, 4>>(ushort4(xa[0]));
          const vec<U, 4> b = as_type<vec<U, 4>>(ushort4(xa[1]));
          float sum = 0.0f, acc = 0.0f;
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) sum += float(a[i]);
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) sum += float(b[i]);
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) acc += float(a[i]) * wd[i];
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) acc += float(b[i]) * wd[4 + i];
          return sc * acc + sum * bi;
        }
        """

    // One threadgroup of 256 threads. Counting sort of the slots by expert
    // (the order inside a bucket is free: each slot is computed on its own),
    // then packets of at most four slots, written in expert order.
    static let routeSource = """
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        threadgroup atomic_uint counts[256];
        threadgroup uint ebase[256], sorted[256], sbase[8], jbase[8];
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool live = tid < uint(W) * 8u;
        uint expert = 0u, pos = 0u;
        if (live) {
          expert = idx[tid] & 255u;
          pos = atomic_fetch_add_explicit(&counts[expert], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
        const uint pk = (c + 3u) >> 2;
        const uint soff = simd_prefix_exclusive_sum(c), joff = simd_prefix_exclusive_sum(pk);
        if (lane == 31u) { sbase[sg] = soff + c; jbase[sg] = joff + pk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint a = lane < 8u ? sbase[lane] : 0u, b = lane < 8u ? jbase[lane] : 0u;
          const uint sa = simd_prefix_exclusive_sum(a), sb = simd_prefix_exclusive_sum(b);
          if (lane < 8u) { sbase[lane] = sa; jbase[lane] = sb; }
          if (lane == 8u) job_count[0] = sb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint s0 = sbase[sg] + soff;
        ebase[tid] = s0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) sorted[ebase[expert] + pos] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst = jbase[sg] + joff;
        for (uint p = 0; p < pk; ++p) {
          const uint n = min(4u, c - 4u * p);
          uint packed = 0u;
          for (uint j = 0; j < n; ++j) packed |= sorted[s0 + 4u * p + j] << (8u * j);
          jobs[dst] = (tid << 8) | n;
          slots[dst] = packed;
          ++dst;
        }
        """

    // Multi-slot route for W = 64 / 96 (512 / 768 slots, uint16 packed in uint2).
    static let routeWideSource = """
        constexpr uint N_ITER = uint(W) / 32u;
        static_assert(uint(W) % 32u == 0u && N_ITER >= 2u && N_ITER <= 4u, "wide route W");
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        threadgroup atomic_uint counts[256];
        threadgroup uint ebase[256], sbase[8], jbase[8];
        threadgroup ushort sorted[uint(W) * 8u];
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ex[N_ITER], po[N_ITER];
        _Pragma("clang loop unroll(full)")
        for (uint it = 0u; it < N_ITER; ++it) {
          const uint e = idx[tid + it * 256u] & 255u;
          ex[it] = e;
          po[it] = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
        const uint pk = (c + 3u) >> 2;
        const uint soff = simd_prefix_exclusive_sum(c), joff = simd_prefix_exclusive_sum(pk);
        if (lane == 31u) { sbase[sg] = soff + c; jbase[sg] = joff + pk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint a = lane < 8u ? sbase[lane] : 0u, b = lane < 8u ? jbase[lane] : 0u;
          const uint sa = simd_prefix_exclusive_sum(a), sb = simd_prefix_exclusive_sum(b);
          if (lane < 8u) { sbase[lane] = sa; jbase[lane] = sb; }
          if (lane == 8u) job_count[0] = sb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint s0 = sbase[sg] + soff;
        ebase[tid] = s0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint it = 0u; it < N_ITER; ++it) {
          sorted[ebase[ex[it]] + po[it]] = ushort(tid + it * 256u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst = jbase[sg] + joff;
        for (uint p = 0; p < pk; ++p) {
          const uint n = min(4u, c - 4u * p);
          uint lo = 0u, hi = 0u;
          for (uint j = 0; j < n; ++j) {
            const uint sv = uint(sorted[s0 + 4u * p + j]);
            if (j < 2u) lo |= sv << (16u * j);
            else hi |= sv << (16u * (j - 2u));
          }
          jobs[dst] = (tid << 8) | n;
          slots[2u * dst] = lo;
          slots[2u * dst + 1u] = hi;
          ++dst;
        }
        """

    // z < SHJ * TILES: shared packets of four tokens; then routed packets,
    // job-major. Each SIMD group keeps its packet's activations in registers
    // and walks `NR` steps of `R` rows; each weight word is decoded once.
    static let projSource = """
        constexpr uint TILES = uint(N) / uint(S * R * NR);
        constexpr uint SHJ = uint(W) / 4u;
        const uint z = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        if (z < SHJ * TILES) {
          const uint job = z / TILES, tile = z % TILES;
          const uint nb = (tile * uint(S) + sg) * uint(R * NR);
          float xv0[4][8], xv1[4][8], sum0[4], sum1[4];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) {
            const device T* x = xs + (job * 4u + j) * 512u + lane * 8u;
            sum0[j] = tail_load_vector<T, 8, 8>(x, xv0[j]);
            sum1[j] = tail_load_vector<T, 8, 8>(x + 256u, xv1[j]);
          }
          #pragma clang loop unroll(disable)
          for (uint i = 0; i < uint(NR); ++i) {
            const uint n0 = nb + i * uint(R);
            float acc[4][R];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(R); ++r) {
              const uint p0 = (n0 + r) * 128u + lane * 2u;
              const uint g0 = (n0 + r) * 4u + (lane >> 4);
              float wd0[8], wd1[8];
              gt_decode8(uint2(*(const device packed_uint2*)(w_s + p0)), wd0);
              gt_decode8(uint2(*(const device packed_uint2*)(w_s + p0 + 64u)), wd1);
              const float sc0 = float(s_s[g0]), bi0 = float(b_s[g0]);
              const float sc1 = float(s_s[g0 + 2u]), bi1 = float(b_s[g0 + 2u]);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < 4u; ++j) {
                acc[j][r] = 0.0f;
                acc[j][r] += gt_qdot8(wd0, xv0[j], sc0, bi0, sum0[j]);
                acc[j][r] += gt_qdot8(wd1, xv1[j], sc1, bi1, sum1[j]);
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              const T value = T(qwen4_lane_sum<R>(acc[j], lane));
              if (lane < uint(R)) ys[(job * 4u + j) * uint(N) + n0 + lane] = value;
            }
          }
          return;
        }
        const uint zr = z - SHJ * TILES;
        const uint job = zr / TILES, tile = zr % TILES;
        if (job >= job_count[0]) return;
        const uint info = jobs[job], cnt = info & 255u;
        #if WIDE_SLOT16
        const uint2 ps = uint2(slots[2u * job], slots[2u * job + 1u]);
        #else
        const uint packed_slots = slots[job];
        #endif
        const uint nb = (tile * uint(S) + sg) * uint(R * NR);
        const uint ebase = (info >> 8) * uint(N);
        float xt[4][16], xsum[4], sco[4];
        uint sl[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) {
        #if WIDE_SLOT16
          sl[j] = ((j < 2u ? ps.x : ps.y) >> (16u * (j & 1u))) & 0xffffu;
        #else
          sl[j] = (packed_slots >> (8u * j)) & 255u;
        #endif
          if (j < cnt) {
            xsum[j] = tail_load_vector<T, 16, 4>(xr + sl[j] * 512u + lane * 16u, xt[j]);
            sco[j] = float(scores[sl[j]]);
          }
        }
        #if GT_FORM == 2
        const uint lut = mt_r[lane];
        #endif
        #pragma clang loop unroll_count(4)
        for (uint i = 0; i < uint(NR); ++i) {
          const uint n0 = nb + i * uint(R), first = ebase + n0;
          #if GT_FORM == 2
          const uint pw0 = lane < uint(R * 5) ? pk_r[(first + lane / 5u) * 5u + (lane % 5u)] : 0u;
          #endif
          float acc[4][R];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < uint(R); ++r) {
            float wd[16];
            gt_decode4(uint2(*(const device packed_uint2*)(w_r + (first + r) * 64u + lane * 2u)), wd);
          #if GT_FORM == 0
            const uint g = (first + r) * 8u + (lane >> 2);
            const float sc = float(s_r[g]), bi = float(b_r[g]);
          #elif GT_FORM == 1
            const ushort2 pr = as_type<ushort2>(sb_r[(first + r) * 8u + (lane >> 2)]);
            const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
          #else
            const float2 v = sb20i_row(pw0, r, lane >> 2, lut, mt_r);
            const float sc = v.x, bi = v.y;
          #endif
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              if (j < cnt) {
                acc[j][r] = 0.0f;
                acc[j][r] += gt_qdot4(wd, xt[j], sc, bi, xsum[j]);
              }
            }
          }
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) {
            if (j < cnt) {
              const T value = T(qwen4_lane_sum<R>(acc[j], lane));
              if (lane < uint(R)) yp[sl[j] * uint(N) + n0 + lane] = T(float(value) * sco[j]);
            }
          }
        }
        """

    // Hold-W, inline-decode, stream-X R=1 strided tail (60 GPR, 0 B spill, 3.9 KB text).
    private static let projR1StrideSource = """
        constexpr uint TILES = uint(N) / uint(S * NR);
        constexpr uint SHJ = uint(W) / 4u;
        static_assert(SHJ <= GT_STRIDE, "shared jobs fit in stride");
        const uint z0 = threadgroup_position_in_grid.z;
        const uint firstJob = z0 / TILES, tile = z0 % TILES;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint nb = (tile * uint(S) + sg) * uint(NR);
        if (firstJob < SHJ) {
          #pragma clang loop unroll(disable)
          for (uint i = 0; i < uint(NR); ++i) {
            const uint row = nb + i;
            const uint p0 = row * 128u + lane * 2u, g0 = row * 4u + (lane >> 4);
            const uint2 pw0 = uint2(*(const device packed_uint2*)(w_s + p0));
            const uint2 pw1 = uint2(*(const device packed_uint2*)(w_s + p0 + 64u));
            const float sc0 = float(s_s[g0]), bi0 = float(b_s[g0]);
            const float sc1 = float(s_s[g0 + 2u]), bi1 = float(b_s[g0 + 2u]);
            float acc[4];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              const device T* xp = xs + (firstJob * 4u + j) * 512u + lane * 8u;
              acc[j] = gt_dot8_inline<T>(pw0, xp, sc0, bi0)
                     + gt_dot8_inline<T>(pw1, xp + 256u, sc1, bi1);
            }
            const float v = qwen4_lane_sum<4>(acc, lane);
            if (lane < 4u) ys[(firstJob * 4u + lane) * uint(N) + row] = T(v);
          }
        }
        const uint rStart = firstJob < SHJ ? (firstJob + GT_STRIDE - SHJ) : (firstJob - SHJ);
        const uint rCount = job_count[0];
        if (rStart >= rCount) return;
        #if GT_FORM == 2
        const uint lut = mt_r[lane];
        #endif
        #pragma clang loop unroll(disable)
        for (uint job = rStart; job < rCount; job += GT_STRIDE) {
          const uint info = jobs[job], cnt = info & 255u;
          const uint2 ps = uint2(slots[2u * job], slots[2u * job + 1u]);
          const uint ebase = (info >> 8) * uint(N);
          #pragma clang loop unroll(disable)
          for (uint i = 0; i < uint(NR); ++i) {
            const uint row = nb + i, first = ebase + row;
            #if GT_FORM == 2
            const uint pw0 = lane < 5u ? pk_r[first * 5u + lane] : 0u;
            const float2 sb = sb20i_row(pw0, 0u, lane >> 2, lut, mt_r);
            const float sc = sb.x, bi = sb.y;
            #elif GT_FORM == 1
            const ushort2 pr = as_type<ushort2>(sb_r[first * 8u + (lane >> 2)]);
            const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
            #else
            const uint g = first * 8u + (lane >> 2);
            const float sc = float(s_r[g]), bi = float(b_r[g]);
            #endif
            const uint2 w = uint2(*(const device packed_uint2*)(w_r + first * 64u + lane * 2u));
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint j = 0; j < cnt; ++j) {
              const uint sl = ((j < 2u ? ps.x : ps.y) >> (16u * (j & 1u))) & 0xffffu;
              const float d = gt_dot4_inline<T>(w, xr + sl * 512u + lane * 16u, sc, bi);
              if (j == 0u) a0 = d; else if (j == 1u) a1 = d; else if (j == 2u) a2 = d; else a3 = d;
            }
            float acc[4] = {a0, a1, a2, a3};
            const T value = T(qwen4_lane_sum<4>(acc, lane));
            if (lane < cnt) {
              const uint sl = ((lane < 2u ? ps.x : ps.y) >> (16u * (lane & 1u))) & 0xffffu;
              yp[sl * uint(N) + row] = T(float(value) * float(scores[sl]));
            }
          }
        }
        """

    private static let projStrideSource = """
        constexpr uint TILES = uint(N) / uint(S * R * NR);
        constexpr uint SHJ = uint(W) / 4u;
        static_assert(SHJ <= GT_STRIDE, "shared jobs fit in stride");
        const uint z0 = threadgroup_position_in_grid.z;
        const uint firstJob = z0 / TILES, tile = z0 % TILES;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint nb = (tile * uint(S) + sg) * uint(R * NR);
        if (firstJob < SHJ) {
          const uint job = firstJob;
        #if !(GT_STREAM_X && (R == 2 || R == 4))
          float xv0[4][8], xv1[4][8], sum0[4], sum1[4];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) {
            const device T* x = xs + (job * 4u + j) * 512u + lane * 8u;
            sum0[j] = tail_load_vector<T, 8, 8>(x, xv0[j]);
            sum1[j] = tail_load_vector<T, 8, 8>(x + 256u, xv1[j]);
          }
        #endif
          #pragma clang loop unroll(disable)
          for (uint i = 0; i < uint(NR); ++i) {
            const uint n0 = nb + i * uint(R);
            float acc[4][R];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(R); ++r) {
              const uint p0 = (n0 + r) * 128u + lane * 2u;
              const uint g0 = (n0 + r) * 4u + (lane >> 4);
              float wd0[8], wd1[8];
              gt_decode8(uint2(*(const device packed_uint2*)(w_s + p0)), wd0);
              gt_decode8(uint2(*(const device packed_uint2*)(w_s + p0 + 64u)), wd1);
              const float sc0 = float(s_s[g0]), bi0 = float(b_s[g0]);
              const float sc1 = float(s_s[g0 + 2u]), bi1 = float(b_s[g0 + 2u]);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < 4u; ++j) {
              #if GT_STREAM_X && (R == 2 || R == 4)
                const device T* x = xs + (job * 4u + j) * 512u + lane * 8u;
                float xv0j[8], xv1j[8];
                const float s0j = tail_load_vector<T, 8, 8>(x, xv0j);
                const float s1j = tail_load_vector<T, 8, 8>(x + 256u, xv1j);
                acc[j][r] = 0.0f;
                acc[j][r] += gt_qdot8(wd0, xv0j, sc0, bi0, s0j);
                acc[j][r] += gt_qdot8(wd1, xv1j, sc1, bi1, s1j);
              #else
                acc[j][r] = 0.0f;
                acc[j][r] += gt_qdot8(wd0, xv0[j], sc0, bi0, sum0[j]);
                acc[j][r] += gt_qdot8(wd1, xv1[j], sc1, bi1, sum1[j]);
              #endif
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              const T value = T(qwen4_lane_sum<R>(acc[j], lane));
              if (lane < uint(R)) ys[(job * 4u + j) * uint(N) + n0 + lane] = value;
            }
          }
        }
        const uint rStart = firstJob < SHJ ? (firstJob + GT_STRIDE - SHJ) : (firstJob - SHJ);
        const uint rCount = job_count[0];
        if (rStart >= rCount) return;
        #if GT_FORM == 2
        const uint lut = mt_r[lane];
        #endif
        #pragma clang loop unroll(disable)
        for (uint job = rStart; job < rCount; job += GT_STRIDE) {
          const uint info = jobs[job], cnt = info & 255u;
        #if WIDE_SLOT16
          const uint2 ps = uint2(slots[2u * job], slots[2u * job + 1u]);
        #else
          const uint packed_slots = slots[job];
        #endif
          const uint ebase = (info >> 8) * uint(N);
          uint sl[4];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) {
          #if WIDE_SLOT16
            sl[j] = ((j < 2u ? ps.x : ps.y) >> (16u * (j & 1u))) & 0xffffu;
          #else
            sl[j] = (packed_slots >> (8u * j)) & 255u;
          #endif
          }
        #if !(GT_STREAM_X && (R == 2 || R == 4))
          vec<T, 4> xt[4][4];
          float xsum[4], sco[4];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) {
            if (j < cnt) {
              xsum[j] = gt_load_bf4<T>(xr + sl[j] * 512u + lane * 16u, xt[j]);
              sco[j] = float(scores[sl[j]]);
            }
          }
        #endif
          #if R == 4
          #pragma clang loop unroll(disable)
          #else
          #pragma clang loop unroll_count(4)
          #endif
          for (uint i = 0; i < uint(NR); ++i) {
            const uint n0 = nb + i * uint(R), first = ebase + n0;
            #if GT_FORM == 2
            const uint pw0 = lane < uint(R * 5) ? pk_r[(first + lane / 5u) * 5u + (lane % 5u)] : 0u;
            #endif
            float acc[4][R];
            #if R == 4
            #pragma clang loop unroll(disable)
            #else
            _Pragma("clang loop unroll(full)")
            #endif
            for (uint r = 0; r < uint(R); ++r) {
              float wd[16];
              gt_decode4(uint2(*(const device packed_uint2*)(w_r + (first + r) * 64u + lane * 2u)), wd);
            #if GT_FORM == 0
              const uint g = (first + r) * 8u + (lane >> 2);
              const float sc = float(s_r[g]), bi = float(b_r[g]);
            #elif GT_FORM == 1
              const ushort2 pr = as_type<ushort2>(sb_r[(first + r) * 8u + (lane >> 2)]);
              const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
            #else
              const float2 v = sb20i_row(pw0, r, lane >> 2, lut, mt_r);
              const float sc = v.x, bi = v.y;
            #endif
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < 4u; ++j) {
                if (j < cnt) {
                #if GT_STREAM_X && (R == 2 || R == 4)
                  vec<T, 4> xj[4];
                  const float xsj = gt_load_bf4<T>(xr + sl[j] * 512u + lane * 16u, xj);
                  acc[j][r] = 0.0f;
                  acc[j][r] += gt_qdot4_bf<T>(wd, xj, sc, bi, xsj);
                #else
                  acc[j][r] = 0.0f;
                  acc[j][r] += gt_qdot4_bf<T>(wd, xt[j], sc, bi, xsum[j]);
                #endif
                }
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              if (j < cnt) {
                const T value = T(qwen4_lane_sum<R>(acc[j], lane));
              #if GT_STREAM_X && (R == 2 || R == 4)
                if (lane < uint(R)) yp[sl[j] * uint(N) + n0 + lane] = T(float(value) * float(scores[sl[j]]));
              #else
                if (lane < uint(R)) yp[sl[j] * uint(N) + n0 + lane] = T(float(value) * sco[j]);
              #endif
              }
            }
          }
        }
        """

    // The stock combine: eight BF16 additions in rank order, then the gated
    // shared value.
    static let reduceSource = """
        const uint i = thread_position_in_grid.x;
        const uint t = i / (uint(N) / 4u), c0 = (i % (uint(N) / 4u)) * 4u;
        const T s = DedupSharedSigmoid()(gate[t]);
        _Pragma("clang loop unroll(full)")
        for (uint c = 0; c < 4u; ++c) {
          const uint ch = c0 + c;
          T acc = T(0.0f);
          _Pragma("clang loop unroll(full)")
          for (uint k = 0; k < 8u; ++k) acc = T(float(acc) + float(yp[(t * 8u + k) * uint(N) + ch]));
          const T weighted = s * ys[t * uint(N) + ch];
          y[t * uint(N) + ch] = acc + weighted;
        }
        """
}
