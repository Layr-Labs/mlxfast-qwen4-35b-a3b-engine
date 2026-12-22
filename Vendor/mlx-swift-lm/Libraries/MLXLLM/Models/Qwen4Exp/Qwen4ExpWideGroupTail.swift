// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Grouped MoE tail for the wide verify windows (16..96 rows). The stock wide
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
    /// `DARKBLOOM_QWEN4_WIDE_GROUPED_TAIL_SPLIT=0` keeps the monolithic `r2s2n16` projection.
    static let splitEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GROUPED_TAIL_SPLIT")

    /// The launches over `rows` rows. `form`: 0 dense routed scales and
    /// biases, 1 interleaved `(scale, bias)` words, 2 `SB20i` packets.
    /// When `sharedProj != nil`, `sharedProj` produces `ys` and `proj` runs
    /// the packet-specialized routed projection (`yp`).
    struct Launches {
        let route: Launch
        let sharedProj: Launch?
        var matrix: MatrixFinish?
        // Optional replacement for sharedProj + reduce on a split winner.
        var sharedReduce: Launch? = nil
        var proj: Launch
        let reduce: Launch
        let form: Int
        let rows: Int
        var pairs: (projection: Launch, bank: DownPairs)?
        /// The plain row-pair launch for layers whose tile cannot take the fractional shift.
        var pairsUnshifted: Launch? = nil
        /// The routed projection with tiles on the matrix units; needs the front's cut.
        var accel: Qwen4ExpAccelTail.Plan? = nil
        /// The open outputs of both products decided in the sum over the slots; needs `accel` and the front's cut.
        var slotSum: Qwen4ExpSlotSum.Plan? = nil
    }

    // Store the same two output rows for a lane next to one another.
    // The layer owns the immutable arrays. Match their identities as in
    // downSB so a lookup is valid both outside and inside the MoE trace.
    struct DownPairs {
        private struct Tile {
            let weight: MLXArray
            let metadata: [MLXArray]
            let rows: MLXArray
            let scalesAndBiases: MLXArray
            let canShift: Bool
        }
        private let stream: StreamOrDevice
        private let entries: [ObjectIdentifier: Tile]
        var canShift: Bool { entries.values.allSatisfy { $0.canShift } }

        private func find(_ w: MLXArray, _ metadata: [MLXArray]) -> Tile? {
            guard stream == .default, let tile = entries[ObjectIdentifier(w)],
                tile.weight === w, tile.metadata.count == metadata.count,
                zip(tile.metadata, metadata).allSatisfy({ $0 === $1 })
            else { return nil }
            return tile
        }

        func lookup(_ w: MLXArray, _ metadata: [MLXArray]) -> [MLXArray]? {
            guard let tile = find(w, metadata) else { return nil }
            return [tile.rows, tile.scalesAndBiases]
        }

        /// Whether this layer's scales and biases allow the fractional 2^24 shift.
        func shiftable(_ w: MLXArray, _ metadata: [MLXArray]) -> Bool { find(w, metadata)?.canShift ?? false }

        static func pack(_ banks: [[MLXArray]], form: Int, reusing prior: DownPairs? = nil) throws -> DownPairs? {
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            let reserve = min(25 << 30, cap / 3)
            let size = 144 << 20
            guard !banks.isEmpty, banks.count <= 64, form == 0 || form == 1,
                Device.defaultDevice().deviceType == .gpu,
                Memory.activeMemory + banks.count * size + reserve < cap
            else { return nil }
            var entries = [ObjectIdentifier: Tile]()
            for a in banks {
                guard a.count == (form == 0 ? 6 : 5) else { return nil }
                let w = a[3], metadata = Array(a[4...])
                let id = ObjectIdentifier(w)
                guard w.dtype == .uint32, w.shape == [256, 2048, 64],
                    !entries.keys.contains(id) else { return nil }
                if let tile = prior?.find(w, metadata) {
                    entries[id] = tile
                    continue
                }
                guard Memory.activeMemory + size + reserve < cap else { return nil }
                let sb: MLXArray
                if form == 0 {
                    guard metadata.allSatisfy({ $0.dtype == .bfloat16 && $0.shape == [256, 2048, 8] })
                    else { return nil }
                    sb = stacked(metadata, axis: -1).contiguous().view(dtype: .uint32)
                } else {
                    guard a[4].dtype == .uint32, a[4].shape == [256, 2048, 8] else { return nil }
                    sb = a[4]
                }
                let rows = w.reshaped([256, 1024, 2, 32, 2]).transposed(0, 1, 3, 2, 4).contiguous()
                let pairs = sb.reshaped([256, 1024, 2, 8]).transposed(0, 1, 3, 2).contiguous()
                // A factor of 2^24 must stay within the normal FP32 range.
                let safe = all(MLX.abs(pairs.view(dtype: .bfloat16)) .< Float(0x1p100))
                try checkedEval([rows, pairs, safe])
                entries[id] = Tile(weight: w, metadata: metadata, rows: rows,
                    scalesAndBiases: pairs, canShift: safe.item(Bool.self))
            }
            return DownPairs(stream: .default, entries: entries)
        }
    }

    /// Monolithic row groups raced at load: rows per step `r`, SIMD groups per
    /// threadgroup `s`, steps per SIMD group `nr`.
    static let shapes: [(r: Int, s: Int, nr: Int)] = [(2, 2, 16), (4, 1, 8)]
    /// Split packet-specialized routed shapes raced against the monolithic winner.
    static let splitShapes: [(r: Int, s: Int, nr: Int)] = [(4, 2, 8), (4, 1, 8)]

    // Feed each threadgroup a strided sequence of packets on dense routes.
    static let loopPackets = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_LOOP")
    /// Long-band packet schedule (256 jobs per strip, band 128) for the rotated tiles below.
    /// `DARKBLOOM_QWEN4_GT_ORD_256`: rotated R4 / NR16 on ordinary weights (S4 at 104 rows, S2 at
    /// 128). Off unless set: in the full concurrent chain it lost at 104 rows. `1` HELD (the
    /// incumbent must be faster to stay), `race` a plain race, `force` after the bit check.
    static let ordinary256: String = variantMode("DARKBLOOM_QWEN4_GT_ORD_256", unset: "off")
    /// `DARKBLOOM_QWEN4_GT_DOWNFRAC_ROT`: row pairs R2 / S2 / NR16 on the same schedule,
    /// fractional where every bank allows the shift (plain pairs otherwise), rotated (unset or
    /// `1`, HELD), `unrot` (same tile without the lane rotation), `race`, `force` (also admits
    /// the 5.6 GiB pack below an 80 GiB memory cap), or `0` off.
    static let pairedRotated: String = variantMode("DARKBLOOM_QWEN4_GT_DOWNFRAC_ROT")
    private static func variantMode(_ name: String, unset: String = "held") -> String {
        let r = Qwen4ExpEnvironment.snapshot[name]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r.isEmpty { return unset }
        if ["0", "off", "false", "no"].contains(r) { return "off" }
        return ["race", "force", "unrot"].contains(r) ? r : "held"
    }
    /// The packed row-pair bank (40 x 144 MiB) only where the memory cap leaves room beside the
    /// other resident tables: at least 80 GiB, or forced.
    static var pairsRoom: Bool {
        min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)) >= 80 << 30
            || pairedRotated == "force"
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()

    /// The grouped launches serving `rows` rows, if selected at load.
    static func served(rows: Int) -> Launches? { lock.withLock { selected[rows] } }

    static func drop(rows: Int) -> Bool { lock.withLock { selected.removeValue(forKey: rows) != nil } }

    /// Back to the packets alone. True if that changed anything.
    static func dropAccel(rows: Int) -> Bool {
        lock.withLock {
            guard selected[rows]?.accel != nil else { return false }
            selected[rows]?.accel = nil
            selected[rows]?.slotSum = nil
            return true
        }
    }

    /// Back to products that form their open outputs themselves. True if that changed anything.
    static func dropSlotSum(rows: Int) -> Bool {
        lock.withLock {
            guard selected[rows]?.slotSum != nil else { return false }
            selected[rows]?.slotSum = nil
            return true
        }
    }

    static func launches(rows: Int, form: Int, r: Int, s: Int, nr: Int) -> Launches? {
        guard enabled, rows % 4 == 0, (16 ... 128).contains(rows), (0 ... 2).contains(form),
            r == 2 || r == 4, (1 ... 8).contains(s), nr >= 1, 2048 % (r * s * nr) == 0,
            let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: form == 2)
        else { return nil }
        let header = base + "\n#define GT_FORM \(form)\n" + groupHeader
        let routed: [String]
        switch form {
        case 0: routed = ["s_r", "b_r"]
        case 1: routed = ["sb_r"]
        default: routed = ["pk_r", "mt_r"]
        }
        let suffix = ["", "_sb", "_sb20i"][form]
        let tall = rows > 32
        let projText: String
        if tall {
            guard let text = tallSource(projSource, count: "TILES", z: "zr") else { return nil }
            projText = text
        } else {
            projText = projSource
        }
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_group_tail_proj" + suffix + (tall ? "_tall" : ""),
            inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "w_r"] + routed
                + ["scores", "jobs", "slots", "job_count"],
            outputNames: ["yp", "ys"], source: projText, header: header,
            ensureRowContiguous: true)
        let reduce = MLXFast.metalKernel(
            name: "qwen4_wide_group_tail_reduce", inputNames: ["yp", "ys", "gate"],
            outputNames: ["y"], source: reduceSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader, ensureRowContiguous: true)
        let tiles = 2048 / (r * s * nr), sharedJobs = rows / 4
        return Launches(
            route: routeLaunch(rows: rows, name: "qwen4_wide_group_tail_route"),
            sharedProj: nil,
            proj: proj.prepare(
                template: [
                    ("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r), ("S", s), ("NR", nr),
                ] + (tall ? [("JG", 2 * rows)] : []),
                grid: (32, s, tiles * (sharedJobs + (tall ? 2 * rows : 8 * rows))), threadGroup: (32, s, 1),
                outputShapes: [[8 * rows, 2048], [rows, 2048]],
                outputDTypes: [.bfloat16, .bfloat16]),
            reduce: reduce.prepare(
                template: [("T", DType.bfloat16), ("N", 2048)],
                grid: (rows * 512, 1, 1), threadGroup: (64, 1, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16]),
            form: form, rows: rows)
    }

    /// Split 0-spill wide-amortized shared down (`ST=4, R=2, NR=16`, `SG=8/12`) +
    /// packet-specialized routed down (`C=1/2/3/4`, compact BF16 `xraw`, `R=4, NR=8`).
    static func splitLaunches(
        rows: Int, form: Int, r: Int, s: Int, nr: Int, packetBand: Bool = false, rotated: Bool = false,
        rowPairs: Bool = false, fraction: Bool = false, schedule: (jobs: Int, band: Int)? = nil
    ) -> Launches? {
        guard !rotated || (rows >= 96 && form != 2 && packetBand && nr == 16
            && ((r == 4 && s == 2) || (r == 2 && s == 4)
                || (schedule != nil && (r == 2 || r == 4) && (s == 2 || s == 4)))),
            enabled, splitEnabled, rows % 4 == 0, (16 ... 128).contains(rows), (0 ... 2).contains(form),
            r == 2 || r == 4, (1 ... 8).contains(s), nr >= 1, 2048 % (r * s * nr) == 0,
            let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: form == 2)
        else { return nil }
        let header = base + "\n#define GT_FORM \(form)\n" + groupHeader
            + (rotated ? "\n#define GT_ROTATE 1\n" : "\n#define GT_ROTATE 0\n") + (rowPairs ? "#define GT_ROW_PAIRS 1\n" : "")
            + (fraction ? "#define GT_FRACTION 1\n" : "") + splitPacketHeader
        let routed: [String]
        switch form {
        case 0: routed = ["s_r", "b_r"]
        case 1: routed = ["sb_r"]
        default: routed = ["pk_r", "mt_r"]
        }
        let suffix = ["", "_sb", "_sb20i"][form]
        let tall = rows > 32
        let shSG = rows % 52 == 0 ? 13 : (rows % 48 == 0 ? 12 : (rows % 32 == 0 ? 8 : (rows % 24 == 0 ? 6 : 4)))
        guard rows % (4 * shSG) == 0 else { return nil }
        let shTiles = 2048 / 32, shGroups = rows / (4 * shSG)
        let sharedKernel = MLXFast.metalKernel(
            name: "qwen4_wide_group_tail_shared_s\(shSG)",
            inputNames: ["xs", "w_s", "s_s", "b_s"],
            outputNames: ["ys"], source: splitSharedSource, header: header,
            ensureRowContiguous: true)
        guard !fraction || rowPairs || (rotated && form == 1),
            !rowPairs || (form == 1 && r == 2 && (!rotated || schedule != nil))
        else { return nil }
        // MLX keys a custom kernel by name and template values, not by header: the rotated
        // row-pair tile needs its own name.
        let routedKernel = MLXFast.metalKernel(
            name: "qwen4_wide_group_tail_routed_pkt" + (fraction ? "_frac" : "")
                + (rowPairs ? (rotated ? "_pairs_rot" : "_pairs") : (rotated ? "_rot" : "")) + suffix + (tall ? "_tall" : ""),
            inputNames: ["xr", "w_r"] + routed + ["scores", "jobs", "slots", "job_count"],
            outputNames: ["yp"], source: splitRoutedSource, header: header,
            ensureRowContiguous: true)
        let reduce = MLXFast.metalKernel(
            name: "qwen4_wide_group_tail_reduce", inputNames: ["yp", "ys", "gate"],
            outputNames: ["y"], source: reduceSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader, ensureRowContiguous: true)
        let originalJobs = loopPackets && s >= 2 ? (s == 4 ? min(112, 3 * rows) : min(160, 2 * rows + 32)) : (tall ? (8 * rows + 768) / 4 : 256)
        // Visit a single down-projection tile over a contiguous band of
        // expert packets. Pad only the dispatch grid, never the data.
        // For long paired projections, double the output strip and visit
        // twice as many packets per strip. Grid size is unchanged.
        let jobsPerStrip = tall ? (rowPairs && nr == 32 ? 384 : 192) : 96
        // The rotated long-band shape (R2 / S4) keeps the packet-band grid (JG 192, band 64).
        let wideRotated = rotated && r == 4
        let maxJobs = schedule?.jobs
            ?? (wideRotated ? (rows == 128 ? 384 : 320) : (packetBand ? jobsPerStrip : originalJobs))
        let oldBand = maxJobs % 8 == 0 && s >= 2 && tall ? 8 : 1
        let band = schedule?.band
            ?? (wideRotated && rows == 128 ? 128 : (packetBand ? (tall ? 64 : 16) : oldBand))
        guard schedule.map({ tall && $0.jobs > 0 && $0.band > 0 }) ?? true else { return nil }
        guard maxJobs % band == 0 else { return nil }
        let tiles = 2048 / (r * s * nr)
        return Launches(
            route: routeLaunch(rows: rows, name: "qwen4_wide_group_tail_route"),
            sharedProj: sharedKernel.prepare(
                template: [("T", DType.bfloat16), ("SG", shSG)],
                grid: (32, shSG, shTiles * shGroups), threadGroup: (32, shSG, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16]),
            proj: routedKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("N", 2048), ("R", r), ("S", s), ("NR", nr),
                    ("TALL", tall ? 1 : 0), ("JG", maxJobs), ("BAND", band),
                ],
                grid: (32, s, tiles * maxJobs), threadGroup: (32, s, 1),
                outputShapes: [[8 * rows, 2048]], outputDTypes: [.bfloat16]),
            reduce: reduce.prepare(
                template: [("T", DType.bfloat16), ("N", 2048)],
                grid: (rows * 512, 1, 1), threadGroup: (64, 1, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16]),
            form: form, rows: rows)
    }

    /// The stock wide tail's inputs, in its order:
    /// `xs, w_s, s_s, b_s, xr, idx, w_r, <routed scale form>, scores, gate`.
    /// `packets`: the grouped front's, for the same ids; nil cuts them here.
    /// `routed`: the front's cut into tiles, which `accel` needs.
    static func run(
        _ l: Launches, _ a: [MLXArray], packets: [MLXArray]? = nil,
        routed: Qwen4ExpAccelFront.Routed? = nil,
        original: (MLXArray, MLXArray)? = nil, sink: Qwen4ExpSettledQ8.Sink? = nil
    ) -> MLXArray? {
        let routedCount = l.form == 1 ? 1 : 2
        guard a.count == 9 + routedCount else { return nil }
        let r = packets ?? l.route([a[5]])
        guard r.count == 3 else { return nil }
        if let sharedProj = l.sharedProj {
            let metadata: [MLXArray]
            if l.form == 0, a[7].dtype == .uint32 {
                guard let (scale, bias) = original, scale.dtype == .bfloat16,
                    bias.dtype == .bfloat16, scale.shape == [256, 2048, 8], bias.shape == scale.shape
                else { return nil }
                metadata = [scale, bias]
            } else {
                metadata = Array(a[7 ..< 7 + routedCount])
            }
            if let whole = l.slotSum, let accel = l.accel, let routed, routedCount == 1,
                let y = whole(a, accel, routed, sink: sink) { return y }
            if sink != nil { return nil }
            let ys = l.matrix == nil && l.sharedReduce == nil
                ? sharedProj([a[0], a[1], a[2], a[3]]) : nil
            let yp: [MLXArray]
            // The shared expert's activations are packed beside the front's last launch, not beside the packets.
            var ready: [MLXArray]?, xr = a[4]
            if l.accel != nil, routed != nil, routedCount == 1, let matrix = l.matrix, Qwen4ExpWideGroupFront.sharedPlace(rows: l.rows) != .graph {
                let packed = matrix.prep([depends(input: a[0], dependencies: [xr])])
                guard packed.count == 2 else { return nil }
                ready = packed
                xr = depends(input: xr, dependencies: [packed[0]])
            }
            if let accel = l.accel, let routed, routedCount == 1,
                let y = accel(xr, a[6], a[7], scores: a[8], routed)
            {
                yp = [y]
            } else if let pairs = l.pairs, let bank = pairs.bank.lookup(a[6], metadata) {
                let launch = l.pairsUnshifted.map { pairs.bank.shiftable(a[6], metadata) ? pairs.projection : $0 }
                    ?? pairs.projection
                yp = launch([a[4], bank[0], bank[1], a[7 + routedCount], r[0], r[1], r[2]])
            } else {
                yp = l.proj(
                    [a[4], a[6]] + metadata
                        + [a[7 + routedCount], r[0], r[1], r[2]])
            }
            guard yp.count == 1 else { return nil }
            if let matrix = l.matrix {
                return matrix.apply(a, yp[0], a[8 + routedCount], packed: ready)
            }
            if let finish = l.sharedReduce {
                return finish([a[0], a[1], a[2], a[3], yp[0], a[8 + routedCount]]).first
            }
            guard let ys, ys.count == 1 else { return nil }
            return l.reduce([yp[0], ys[0], a[8 + routedCount]]).first
        }
        let p = l.proj(
            [a[0], a[1], a[2], a[3], a[4], a[6]] + Array(a[7 ..< 7 + routedCount])
                + [a[7 + routedCount], r[0], r[1], r[2]])
        guard p.count == 2 else { return nil }
        return l.reduce([p[0], p[1], a[8 + routedCount]]).first
    }

    // MARK: - Load-time selection

    /// Bit-check each shape against the stock wide tail `stock` on three
    /// layers' real down banks (every output, edge routes included), then race
    /// the first exact shape against it on cold banks. Selects at most one.
    static func prepare(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, form: Int, stock: Launch,
        packedDown: inout DownPairs?,
        sharedBank: Qwen4ExpWideWindow.MatrixBank? = nil
    ) {
        _ = drop(rows: rows)
        guard enabled, blocks.count >= 3 else { return }
        let picks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
        let banks = picks.compactMap { bankInputs($0, form: form) }
        guard banks.count == 3 else {
            report(rows, "off: banks unavailable"); return
        }
        let cases = (0 ..< 3).map { i in tailInputs(banks[i], rows: rows, route: .copy, seed: 0x4754_0000 + i) }
        // The same inputs without the injected zeros, for timing only. A zero fails the fractional
        // tile's magnitude test, so a quarter of zeros sends every such packet to the fallback and
        // times a path real activations do not take. Bit checks keep `cases` and their zeros.
        let timingCases = (0 ..< 3).map { i in
            tailInputs(banks[i], rows: rows, route: .copy, seed: 0x4754_0000 + i, signedZeros: false)
        }
        var notes = [String]()
        var best: Launches? = nil
        for shape in shapes {
            let label = "r\(shape.r)s\(shape.s)n\(shape.nr)"
            guard let l = launches(rows: rows, form: form, r: shape.r, s: shape.s, nr: shape.nr) else {
                notes.append("\(label) unavailable"); continue
            }
            let exact = (try? withError { _ in try matches(l, stock, banks, rows: rows) }) ?? false
            guard exact else { notes.append("\(label) MISMATCH"); continue }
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
            if wins { best = l; break }
        }
        if splitEnabled {
            let packetShapes = splitShapes + (loopPackets ? [(r: 4, s: 4, nr: 8)] : [])
            var variants = packetShapes.map { (shape: $0, band: false) }
            if loopPackets, rows >= 24, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_PACKET_BAND") {
                variants.append(((r: 4, s: 2, nr: 8), true))
                if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_BAND_SHAPES") {
                    variants.append(((r: 4, s: 4, nr: 8), true))
                    variants.append(((r: 2, s: 4, nr: 8), true))
                }
                // Extra packet shapes from 41ba5fab. Apply the existing exactness and time checks.
                if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_BAND_LONG") {
                    if rows > 32 {
                        variants.append(((r: 2, s: 4, nr: 16), true))
                    } else {
                        variants.append(((r: 4, s: 8, nr: 8), true))
                    }
                }
            }
            for (shape, band) in variants {
                let kind = band ? "band" : "pkt"
                let label = "\(kind)_r\(shape.r)s\(shape.s)n\(shape.nr)"
                guard let l = splitLaunches(
                    rows: rows, form: form, r: shape.r, s: shape.s, nr: shape.nr, packetBand: band
                ) else {
                    notes.append("\(label) unavailable"); continue
                }
                let exact = (try? withError { _ in try matches(l, stock, banks, rows: rows) }) ?? false
                guard exact else { notes.append("\(label) MISMATCH"); continue }
                let incumbent = best
                let wins = (try? withError { _ in
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "wide grouped \(label) vs incumbent tail \(rows)", outputs: 1,
                        timeGraphConstruction: false, trials: 10, cutoff: 0.985
                    ) { alt, i in
                        let y: MLXArray? = alt
                            ? run(l, cases[i])
                            : (incumbent.flatMap { run($0, cases[i]) } ?? stock(cases[i]).first)
                        return y.map { [$0] } ?? []
                    }
                }) ?? false
                notes.append("\(label) bit-exact \(wins ? "selected" : "kept")")
                if wins { best = l }
            }
            // On wider groups the same physical lane always keeps the
            // first contribution of a row pair and exchanges the second.
            // Compare after all of the normal shapes have competed.
            if loopPackets, rows >= 96,
                Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_ROTATED"),
                let alt = splitLaunches(
                    rows: rows, form: form == 2 ? 0 : form,
                    r: 4, s: 2, nr: 16, packetBand: true, rotated: true)
            {
                // SB20i is still used by the stock path. For the rotated
                // tile read the same original affine values directly.
                let original = form == 2 ? picks.compactMap { bankInputs($0, form: 0) } : []
                let incumbent = best
                let won = (try? withError { fault -> Bool in
                    guard form != 2 || original.count == 3,
                        try matches(alt, stock, banks, rows: rows, original: original)
                    else { return false }
                    try fault.check()
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        "wide grouped rotated tail \(rows)", outputs: 1,
                        timeGraphConstruction: false, trials: 14, cutoff: 0.985
                    ) { useAlt, i in
                        if useAlt {
                            let dense = original.isEmpty ? nil : (original[i][4], original[i][5])
                            return run(alt, cases[i], original: dense).map { [$0] } ?? []
                        }
                        let y = incumbent.flatMap { run($0, cases[i]) } ?? stock(cases[i]).first
                        return y.map { [$0] } ?? []
                    }
                }) ?? false
                if won { best = alt }
                notes.append(won ? "rotated selected" : "rotated kept incumbent")
            }
            // The long-band shape (R2 / S4 / NR16) with the same lane rotation, after the rotated
            // R4 / S2 shape. `DARKBLOOM_QWEN4_WIDE_TAIL_LONG_ROTATE`: unset HELD (the GPU-confirmed
            // saving is under 1% of a host-timed tail call; the incumbent must be faster to stay);
            // `race` a plain race; `force` after the bit check; `0` off. A failed timing sample
            // keeps the incumbent.
            let longRotate = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_TAIL_LONG_ROTATE"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if loopPackets, rows >= 96, !["0", "off", "false", "no"].contains(longRotate ?? ""),
                let alt = splitLaunches(
                    rows: rows, form: form == 2 ? 0 : form,
                    r: 2, s: 4, nr: 16, packetBand: true, rotated: true)
            {
                let original = form == 2 ? picks.compactMap { bankInputs($0, form: 0) } : []
                let incumbent = best
                let won = (try? withError { fault -> Bool in
                    guard form != 2 || original.count == 3,
                        try matches(alt, stock, banks, rows: rows, original: original)
                    else { return false }
                    try fault.check()
                    if longRotate == "force" { return true }
                    // Held at W104 only: at W128 the R4 incumbent is the faster shape there and must
                    // not need to beat the held cutoff (a plain race keeps it).
                    let held = longRotate != "race" && rows == 104
                    var failed = false
                    let challengerWins = try Qwen4ExpKernelChoice.preferAlternative(
                        held ? "held: wide grouped long rotated tail \(rows)" : "wide grouped long rotated tail \(rows)",
                        outputs: 1, timeGraphConstruction: false, trials: 14, cutoff: 0.985
                    ) { pick, i in
                        let useAlt = held ? !pick : pick
                        let dense = original.isEmpty ? nil : (original[i][4], original[i][5])
                        // A rotated incumbent also reads the original pair.
                        let y = useAlt ? run(alt, cases[i], original: dense)
                            : (incumbent.flatMap { run($0, cases[i], original: $0.form == 0 ? dense : nil) }
                                ?? stock(cases[i]).first)
                        if y == nil { failed = true }
                        return y.map { [$0] } ?? []
                    }
                    if failed { return false }
                    return held ? !challengerWins : challengerWins
                }) ?? false
                if won { best = alt }
                notes.append(won ? "long rotated selected" : "long rotated kept incumbent")
            }
            // Rotated R4 / NR16 on ordinary weights with the long-band schedule (256 jobs, band
            // 128): S4 at 104 rows, S2 at 128. No packed copy. It races after the held long-rotation
            // stage, so that stage cannot replace it; held, a failed sample keeps the incumbent.
            if loopPackets, rows == 104 || rows == 128, ordinary256 != "off",
                let alt = splitLaunches(
                    rows: rows, form: form == 2 ? 0 : form, r: 4, s: rows == 104 ? 4 : 2, nr: 16,
                    packetBand: true, rotated: true, schedule: (jobs: 256, band: 128))
            {
                let original = form == 2 ? picks.compactMap { bankInputs($0, form: 0) } : []
                let incumbent = best
                let won = (try? withError { fault -> Bool in
                    guard form != 2 || original.count == 3,
                        try matches(alt, stock, banks, rows: rows, original: original)
                    else { return false }
                    try fault.check()
                    if ordinary256 == "force" { return true }
                    let held = ordinary256 != "race"
                    var failed = false
                    let challengerWins = try Qwen4ExpKernelChoice.preferAlternative(
                        held ? "held: wide grouped tuned rotated tail \(rows)" : "wide grouped tuned rotated tail \(rows)",
                        outputs: 1, timeGraphConstruction: false, trials: 14, cutoff: 0.985
                    ) { pick, i in
                        let useAlt = held ? !pick : pick
                        let dense = original.isEmpty ? nil : (original[i][4], original[i][5])
                        let y = useAlt ? run(alt, timingCases[i], original: dense)
                            : (incumbent.flatMap { run($0, timingCases[i], original: $0.form == 0 ? dense : nil) }
                                ?? stock(timingCases[i]).first)
                        if y == nil { failed = true }
                        return y.map { [$0] } ?? []
                    }
                    if failed { return false }
                    return held ? !challengerWins : challengerWins
                }) ?? false
                if won { best = alt }
                notes.append(won ? "tuned rotated selected" : "tuned rotated kept incumbent")
            }
        }
        // The shared projection can absorb the final reduction, but must then
        // wait for routed output. Compare the whole tail on the selected shape.
        let allowFolded = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_FOLDED_FINISH")
        for folded in allowFolded ? [false, true] : [false] {
            if let incumbent = best, incumbent.sharedProj != nil,
                (rows == 24 || rows >= 64), rows % 8 == 0,
                Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_SHARED_REDUCE")
            {
                let name = folded ? "folded finish" : "shared reduction"
                var fused = incumbent
                fused.sharedReduce = sharedReduceLaunch(rows: rows, folded: folded)
                // Carry the same original BF16 pair into both sides of this
                // comparison if the rotated projection replaced SB20i.
                let useOriginal = form == 2 && incumbent.form == 0
                let original = useOriginal ? picks.compactMap { bankInputs($0, form: 0) } : []
                let exact = (try? withError { _ in
                    guard !useOriginal || original.count == 3 else { return false }
                    return try matches(fused, stock, banks, rows: rows, original: original)
                }) ?? false
                if exact {
                    let wins = (try? withError { _ in
                        // The grouped front hands the tail its completed packets.
                        let packets = cases.map { incumbent.route([$0[5]]) }
                        try checkedEval(packets.flatMap { $0 })
                        return try Qwen4ExpKernelChoice.preferAlternative(
                            folded ? "folded shared finish \(rows)" : "shared projection and reduction \(rows)",
                            outputs: 1,
                            timeGraphConstruction: false, trials: 24, cutoff: 0.993
                        ) { alt, i in
                            let dense = original.isEmpty ? nil : (original[i][4], original[i][5])
                            return run(alt ? fused : incumbent, cases[i], packets: packets[i], original: dense)
                                .map { [$0] } ?? []
                        }
                    }) ?? false
                    notes.append("\(name) bit-exact \(wins ? "selected" : "kept")")
                    if wins { best = fused }
                } else {
                    notes.append("\(name) MISMATCH")
                }
            }
        }
        if let incumbent = best, incumbent.sharedProj != nil, let sharedBank,
            let matrix = sharedPlan(sharedBank, rows: rows)
        {
            var trial = incumbent
            trial.sharedReduce = nil
            trial.matrix = matrix
            let original = form == 2 && incumbent.form == 0 ? picks.compactMap { bankInputs($0, form: 0) } : []
            let wins = (try? withError { fault -> Bool in
                if form == 2 && incumbent.form == 0 && original.count != 3 { return false }
                guard try matches(trial, stock, banks, rows: rows, original: original) else { return false }
                let packets = cases.map { incumbent.route([$0[5]]) }
                try checkedEval(packets.flatMap { $0 })
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide grouped down fragments \(rows)", outputs: 1,
                    timeGraphConstruction: true, trials: 20, cutoff: 0.993
                ) { alt, i in
                    let dense = original.isEmpty ? nil : (original[i][4], original[i][5])
                    return run(alt ? trial : incumbent, cases[i], packets: packets[i], original: dense)
                        .map { [$0] } ?? []
                }
                try fault.check()
                return won
            }) ?? false
            if wins { best = trial }
        }
        let fractional = best.flatMap { uneven(blocks, $0, stock: stock, banks: banks, rows: rows, form: form) }
        if let fractional {
            best = fractional
            notes.append("rotated fractional codes selected")
        }
        // Row pairs on the long-band schedule (R2 / S2 / NR16, 256 jobs, band 128), raced on the
        // sampled banks directly against the incumbent: the packed round below is not a
        // prerequisite. Fractional (Y) where the sample allows the shift, plain (X) otherwise.
        // All banks are packed only after a win, under the same reserve checks; the shift is
        // checked again on every packed bank, and layers that cannot take it use the plain
        // launch. Lost or refused: the sample's buffers leave the cache.
        let room = pairsRoom
        var pairsServe = false
        if fractional == nil, rows == 104 || rows == 128, pairedRotated != "off", room, let incumbent = best,
            incumbent.sharedProj != nil, form != 2, incumbent.form == form,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_ROW_PAIRS"),
            let fracAlt = splitLaunches(
                rows: rows, form: 1, r: 2, s: 2, nr: 16, packetBand: true, rotated: pairedRotated != "unrot",
                rowPairs: true, fraction: true, schedule: (jobs: 256, band: 128)),
            let plainAlt = splitLaunches(
                rows: rows, form: 1, r: 2, s: 2, nr: 16, packetBand: true, rotated: pairedRotated != "unrot",
                rowPairs: true, schedule: (jobs: 256, band: 128))
        {
            let fractionOn = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_FRACTION")
            let winner = try? withError { fault -> (bank: DownPairs, fraction: Bool)? in
                guard let sample = try packedDown ?? DownPairs.pack(banks, form: form),
                    banks.allSatisfy({ sample.lookup($0[3], Array($0[4...])) != nil })
                else { return nil }
                let useFraction = fractionOn && sample.canShift
                var trial = incumbent
                trial.pairs = ((useFraction ? fracAlt : plainAlt).proj, sample)
                guard try matches(trial, stock, banks, rows: rows) else { return nil }
                try fault.check()
                if pairedRotated != "force" {
                    let packets = timingCases.map { incumbent.route([$0[5]]) }
                    try checkedEval(packets.flatMap { $0 })
                    let held = pairedRotated != "race"
                    var failed = false
                    let label = "wide grouped rotated pairs " + (useFraction ? "frac " : "") + "\(rows)"
                    let challengerWins = try Qwen4ExpKernelChoice.preferAlternative(
                        held ? "held: " + label : label,
                        outputs: 1, timeGraphConstruction: false, trials: 20, cutoff: 0.985
                    ) { pick, j in
                        let useAlt = held ? !pick : pick
                        let y = run(useAlt ? trial : incumbent, timingCases[j], packets: packets[j])
                        if y == nil { failed = true }
                        return y.map { [$0] } ?? []
                    }
                    try fault.check()
                    if failed || !(held ? !challengerWins : challengerWins) { return nil }
                }
                if let packedDown { return (packedDown, useFraction) }
                let all = blocks.compactMap { bankInputs($0, form: form) }
                guard all.count == blocks.count,
                    let result = try DownPairs.pack(all, form: form, reusing: sample)
                else { return nil }
                try fault.check()
                // Some packed layer cannot take the shift: its plain launch serves there, so it is
                // bit-checked too before anything is installed.
                if useFraction, !result.canShift {
                    var plainTrial = incumbent
                    plainTrial.pairs = (plainAlt.proj, result)
                    guard try matches(plainTrial, stock, banks, rows: rows) else { return nil }
                    try fault.check()
                }
                return (result, useFraction)
            }
            Memory.clearCache()
            if let winner {
                packedDown = winner.bank
                if winner.fraction {
                    best?.pairs = (fracAlt.proj, winner.bank)
                    best?.pairsUnshifted = winner.bank.canShift ? nil : plainAlt.proj
                } else {
                    best?.pairs = (plainAlt.proj, winner.bank)
                }
                pairsServe = true
                notes.append("rotated pairs " + (winner.fraction ? (winner.bank.canShift ? "frac" : "frac+plain layers") : "plain")
                    + (pairedRotated == "unrot" ? " (unrotated)" : "") + " selected")
            } else {
                notes.append("rotated pairs kept incumbent")
            }
        }
        // On uneven routes the paired rows are slower than the rotated packets: not raced once those are chosen.
        if fractional == nil, !pairsServe, room, (rows == 24 || rows == 104 || rows == 128), let incumbent = best,
            incumbent.sharedProj != nil,
            form != 2, incumbent.form == form, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_ROW_PAIRS"),
            let alt = splitLaunches(
                rows: rows, form: 1, r: 2, s: 4, nr: rows == 24 ? 16 : 32,
                packetBand: true, rowPairs: true)
        {
            let winner = try? withError { fault -> DownPairs? in
                guard let sample = try packedDown ?? DownPairs.pack(banks, form: form),
                    banks.allSatisfy({ sample.lookup($0[3], Array($0[4...])) != nil })
                else { return nil }
                var trial = incumbent
                trial.pairs = (alt.proj, sample)
                guard try matches(trial, stock, banks, rows: rows) else { return nil }
                let packets = cases.map { incumbent.route([$0[5]]) }
                try checkedEval(packets.flatMap { $0 })
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "paired routed down rows \(rows)", outputs: 1,
                    timeGraphConstruction: false, trials: 26, cutoff: 0.995
                ) { use, j in
                    run(use ? trial : incumbent, cases[j], packets: packets[j]).map { [$0] } ?? []
                }
                try fault.check()
                guard faster else { return nil }
                if let packedDown { return packedDown }
                let all = blocks.compactMap { bankInputs($0, form: form) }
                guard all.count == blocks.count else { return nil }
                let result = try DownPairs.pack(all, form: form, reusing: sample)
                try fault.check()
                return result
            }
            if let winner {
                packedDown = winner
                best?.pairs = (alt.proj, winner)
                notes.append("paired routed rows selected")
            }
        }
        if !pairsServe, (rows == 24 || rows == 104 || rows == 128),
            let current = best, let pair = current.pairs,
            pair.bank.canShift, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_FRACTION"),
            let alt = splitLaunches(rows: rows, form: 1, r: 2, s: 4,
                nr: rows == 24 ? 16 : 32,
                packetBand: true, rowPairs: true, fraction: true)
        {
            var trial = current
            trial.pairs = (alt.proj, pair.bank)
            let useFraction = (try? withError { fault -> Bool in
                // The comparison also checks conversion of half subnormals on
                // this GPU. Keep the regular packed projection on a mismatch.
                guard try matches(trial, stock, banks, rows: rows) else { return false }
                let packets = timingCases.map { current.route([$0[5]]) }
                try checkedEval(packets.flatMap { $0 })
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "routed down fractional codes \(rows)", outputs: 1,
                    timeGraphConstruction: false, trials: 28, cutoff: 0.993
                ) { use, j in
                    run(use ? trial : current, timingCases[j], packets: packets[j]).map { [$0] } ?? []
                }
                try fault.check()
                return faster
            }) ?? false
            if useFraction {
                best = trial
                notes.append("fractional codes selected")
            }
        }
        if let best { lock.withLock { selected[rows] = best } }
        report(rows, notes.joined(separator: ", "))
    }

    /// The rotated packets with fractional codes against the shape chosen so far, on routes as uneven as a real window's:
    /// there most packets hold four slots, and the time goes to their arithmetic instead of to reading weights.
    /// Compared bit for bit on every layer first. `DARKBLOOM_QWEN4_GT_ROTATED_FRACTION=0` keeps the shape chosen so far.
    private static func uneven(
        _ blocks: [Qwen35SparseMoeBlock], _ incumbent: Launches, stock: Launch, banks: [[MLXArray]], rows: Int, form: Int
    ) -> Launches? {
        guard [96, 104, 128].contains(rows), form == 1, incumbent.form == 1, incumbent.sharedProj != nil,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_ROTATED_FRACTION"),
            let alt = splitLaunches(
                rows: rows, form: 1, r: 4, s: 2, nr: 16, packetBand: true, rotated: true, fraction: true)
        else { return nil }
        var trial = incumbent
        trial.proj = alt.proj
        trial.pairs = nil
        return (try? withError { fault -> Launches? in
            let all = blocks.compactMap { bankInputs($0, form: 1) }
            guard all.count == blocks.count, try matches(trial, stock, banks, rows: rows) else { return nil }
            for (i, bank) in all.enumerated() {
                // A factor of 2^24 must stay within the normal FP32 range.
                let safe = MLX.all(MLX.abs(bank[4].view(dtype: .bfloat16)) .< Float(0x1p100))
                let a = tailInputs(bank, rows: rows, route: .uneven, seed: 0x4754_6000 + i, scale: i % 2 == 0 ? 1 : 0.05)
                guard let want = run(incumbent, a), let got = run(trial, a), try Qwen4ExpExpertFront.matches([want], [got]),
                    safe.item(Bool.self)
                else { return nil }
            }
            let cases = (0 ..< 8).map { i in
                tailInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4754_6801 + 2 * i, scale: 0.05)
            }
            let packets = cases.map { incumbent.route([$0[5]]) }
            try checkedEval(cases.flatMap { $0 } + packets.flatMap { $0 })
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "rotated fractional tail on uneven routes \(rows)", outputs: 1,
                timeGraphConstruction: false, trials: 20, cutoff: 0.99
            ) { use, j in
                run(use ? trial : incumbent, cases[j % cases.count], packets: packets[j % cases.count]).map { [$0] } ?? []
            }
            try fault.check()
            return faster ? trial : nil
        }) ?? nil
    }

    /// Load only, for `stepIsFused`. Experts with 1, 2, 3 and 4 rows (8 to 11) beside those with all: packets of every size.
    private static func probeIDs(_ rows: Int) -> [UInt32] {
        (0 ..< rows).flatMap { (t: Int) -> [UInt32] in [t == 0 ? 8 : t < 3 ? 9 : t < 6 ? 10 : t < 10 ? 11 : 0, 1, 2, 3, 4, 5, 6, 7] }
    }
    /// In every 16 columns four values of 1, four of 2^-20, then `rest`: 2^-60, or 2^-100 for the packets' other way to read the codes.
    private static func probeRow(_ k: Int, rest: Float) -> MLXArray {
        MLXArray((0 ..< k).map { (i: Int) -> Float in i % 16 < 4 ? 1 : i % 16 < 8 ? 0x1p-20 : rest })
    }
    /// With all codes 1 and s = -b = 129/128, each isolated slot gives 32 lanes of zero or less unless fused, then
    /// 2^-25 if every step is fma(s, q, b x).
    private static func stepIsFused(_ prior: Launches, _ bank: [MLXArray], rows: Int, cut: Launch) -> Bool {
        let least = prior.pairs != nil ? nil : (try? withError { fault -> Float? in
            var all = [MLXArray](), a = tailInputs(bank, rows: rows, route: .same, seed: 0x4754_6601)
            (a[0], a[5]) = (MLXArray.zeros(like: a[0]), MLXArray(probeIDs(rows), [rows, 8]))
            a[6] = contiguous(broadcast(MLXArray(UInt32(0x1111_1111)), to: [12, 2048, 64]))
            a[7] = contiguous(broadcast(MLXArray(UInt32(0xbf81_3f81)), to: [12, 2048, 8]))  // b, s
            guard let r = Qwen4ExpAccelFront.routed(cut, a[5]) else { return nil }
            for rest: Float in [0x1p-60, 0x1p-100] {
                a[4] = contiguous(broadcast(probeRow(512, rest: rest), to: [8 * rows, 512])).asType(.bfloat16)
                for slot in 0 ..< 8 {
                    a[8] = contiguous(broadcast(MLXArray((0 ..< 8).map { $0 == slot ? Float(1) : 0 }), to: [rows, 8])).asType(.bfloat16)
                    guard let y = run(prior, a, packets: r.all, routed: r) else { return nil }
                    all.append(y.asType(.float32).min())
                }
            }
            try checkedEval(all)
            try fault.check()
            return all.map { $0.item(Float.self) }.min()
        }) ?? nil
        report(rows, "the packets' step: least probe \(least.map { "\($0)" } ?? "failed")\((least ?? 0) > 0 ? ", fused" : "")")
        return (least ?? 0) > 0
    }

    /// The routed projection with the busy experts on the matrix units, over the front's own cut. Every layer is compared
    /// with the tail chosen so far, bit for bit; then the two are raced on routes as uneven as a real window's.
    static func accelerate(_ blocks: [Qwen35SparseMoeBlock], rows: Int, cut: Launch, tables: inout Qwen4ExpAccelTail.Tables?, atMost: Int = 2) {
        guard Qwen4ExpAccelTail.enabled, let prior = served(rows: rows), prior.sharedProj != nil, prior.form == 1 else { return }
        let all = blocks.compactMap { bankInputs($0, form: 1) }
        guard !all.isEmpty, all.count == blocks.count else { return report(rows, "matrix units: banks unavailable") }
        var count = min(atMost, Qwen4ExpAccelTail.count)
        if count == 2, !stepIsFused(prior, all[0], rows: rows, cut: cut) { count = 1 }
        var note = "error"
        var made: Launches?
        var raced = false
        do {
            made = try withError { fault -> Launches? in
                if tables == nil { tables = try Qwen4ExpAccelTail.Tables.make(all.map { [$0[3], $0[4]] }) }
                try fault.check()
                guard let tables, let plan = Qwen4ExpAccelTail.makePlan(rows: rows, tables: tables, count: count) else { note = "no table"; return nil }
                var candidate = prior
                candidate.accel = plan
                func pair(_ a: [MLXArray], _ r: Qwen4ExpAccelFront.Routed) -> (MLXArray?, MLXArray?) {
                    (run(prior, a, packets: r.all, routed: r), run(candidate, a, packets: r.all, routed: r))
                }
                // Seeds: even ones put zeros of both signs into the rows, multiples of three into the scores.
                let kinds: [(Route, Float)] = [
                    (.uneven, 0.25), (.uneven, 4), (.same, 1), (.mixed, 0.05), (.copy, 1), (.singles, 1),
                ]
                let hard = count > 0 ? Qwen4ExpAccelTail.Counted.hardRows(rows * 8) : nil
                for (i, bank) in all.enumerated() {
                    for (j, (route, scale)) in kinds.enumerated() {
                        let a = tailInputs(bank, rows: rows, route: route, seed: 0x4754_6000 + 7 * i + j, scale: scale)
                        guard let r = Qwen4ExpAccelFront.routed(cut, a[5]) else { note = "no cut"; return nil }
                        let (want, got) = pair(a, r)
                        guard let want, let got, try Qwen4ExpExpertFront.matches([want], [got])
                        else { note = "layer \(i) input \(j) differs"; return nil }
                    }
                    if let hard {
                        // One slot of a token and nothing from the shared expert, so a slot's value shows as it is. Activations made to round, then ordinary ones.
                        let one = MLXArray((0 ..< rows * 8).map { ($0 / 8 + i) % 8 == $0 % 8 ? Float(1) : 0 }, [rows, 8]).asType(.bfloat16)
                        for x in [hard, nil] {
                            var a = tailInputs(bank, rows: rows, route: .uneven, seed: 0x4754_6400 + 2 * i + (x == nil ? 1 : 0), scale: 0.25)
                            (a[0], a[4], a[8]) = (MLXArray.zeros(like: a[0]), x ?? a[4], one)
                            guard let r = Qwen4ExpAccelFront.routed(cut, a[5]), case let (want?, got?) = pair(a, r), try Qwen4ExpExpertFront.matches([want], [got])
                            else { note = "layer \(i) one slot differs"; return nil }
                        }
                    }
                    try fault.check()
                }
                let cases = try (0 ..< 8).compactMap { i -> ([MLXArray], Qwen4ExpAccelFront.Routed)? in
                    let a = tailInputs(
                        all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4754_6801 + 2 * i, scale: 0.25)
                    guard let r = Qwen4ExpAccelFront.routed(cut, a[5]) else { return nil }
                    try checkedEval(a + r.all + r.left + [r.tiles32, r.tiles16, r.count, r.place])
                    return (a, r)
                }
                guard cases.count == 8 else { note = "no cut"; return nil }
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "routed down on the matrix units \(rows)", outputs: 1, timeGraphConstruction: false, trials: 16, cutoff: 0.985
                ) { alt, i in
                    let (a, r) = cases[i % cases.count]
                    return run(alt ? candidate : prior, a, packets: r.all, routed: r).map { [$0] } ?? []
                }
                try fault.check()
                let shape = Qwen4ExpAccelFront.tailCut
                var chosen = candidate
                var orderNote = ""
                if won, Qwen4ExpAccelTail.tilesFirst,
                    let planTF = Qwen4ExpAccelTail.makePlan(rows: rows, tables: tables, tilesFirst: true, count: count)
                {
                    var candidateTF = chosen
                    candidateTF.accel = planTF
                    var exactTF = true
                    for idx in [0, cases.count - 1] {
                        let (a, r) = cases[idx]
                        guard let want = run(chosen, a, packets: r.all, routed: r),
                            let got = run(candidateTF, a, packets: r.all, routed: r),
                            try Qwen4ExpExpertFront.matches([want], [got])
                        else { exactTF = false; break }
                    }
                    try fault.check()
                    if exactTF {
                        let tfWon = try Qwen4ExpKernelChoice.preferAlternative(
                            "routed down tiles-first \(rows)", outputs: 1, timeGraphConstruction: false, trials: 16, cutoff: 0.992
                        ) { alt, i in
                            let (a, r) = cases[i % cases.count]
                            return run(alt ? candidateTF : chosen, a, packets: r.all, routed: r).map { [$0] } ?? []
                        }
                        try fault.check()
                        if tfWon {
                            chosen = candidateTF
                            orderNote = ", tiles-first selected"
                        }
                    }
                }
                let label = ["", "counted, ", "counted, fused step, "][count]
                note = "\(label)cut \(shape.least)/\(shape.split), bit-exact on \(all.count) layers, \(won ? "selected" : "slower")\(orderNote)"
                raced = true
                return won ? chosen : nil
            }
        } catch {
            note = "error: \(String(describing: error).prefix(300))"
        }
        if !raced, count > 0 {
            report(rows, "matrix units, count \(count): \(note); the one below instead")
            return accelerate(blocks, rows: rows, cut: cut, tables: &tables, atMost: count - 1)
        }
        if let made { lock.withLock { selected[rows] = made } }
        report(rows, "matrix units: \(note)")
    }

    /// Each busy expert has exactly 32 slots, each other expert at most four, for every
    /// supported least/split. Count the actual tiled places too, before checking the two plans.
    private static func checkSlotSum(
        _ all: [[MLXArray]], rows: Int, cut: Launch, accel: Qwen4ExpAccelTail.Plan, plan: Qwen4ExpSlotSum.Plan
    ) throws -> String? {
        guard let grid = Qwen4ExpAccelTail.makePlan(rows: rows, tables: accel.tables, tilesFirst: accel.tilesFirst),
            let reference = Qwen4ExpSlotSum.makePlan(rows: rows, tables: plan.tables, accel: grid)
        else { return "grid unavailable" }
        let slots = rows * 8, x = Qwen4ExpAccelTail.Counted.hardRows(slots, edges: true)
        for busy in [8, 0, 4] {
            let hot = rows * busy / 32
            let ids = (0 ..< slots).map { slot -> UInt32 in
                let row = slot / 8, rank = slot % 8
                if rank < busy { return UInt32((row * busy + rank) % hot) }
                return UInt32(hot + (row * (8 - busy) + rank - busy) % (256 - hot))
            }
            guard let r = Qwen4ExpAccelFront.routed(cut, MLXArray(ids, [rows, 8])) else { return "no cut" }
            let tiled = (r.place .>= MLXArray(UInt32(1) << 31)).asType(.int32).sum()
            try checkedEval(tiled)
            guard tiled.item(Int.self) == rows * busy else { return "unexpected cut for \(busy)" }
            for (i, bank) in all.enumerated() {
                var a = tailInputs(bank, rows: rows, route: .same, seed: 0x4754_7900 + 11 * i + busy)
                a[4] = x
                a[5] = MLXArray(ids, [rows, 8])
                guard try plan.matchesGrid(a, r, accel: accel, grid: grid, reference: reference)
                else { return "layer \(i), \(busy) tiled slots per row differs from grid" }
            }
        }
        return nil
    }

    /// The open outputs of both products decided in the slot sum. Every layer is compared with the tail chosen so far, bit for bit, also with zeros of
    /// both signs and with lists too short for the open values; every fifth layer with values that overflow, infinities and NaN. Then the two are raced.
    static func settleSlotSum(_ blocks: [Qwen35SparseMoeBlock], rows: Int, cut: Launch, tables: inout Qwen4ExpSlotSum.Tables?) {
        guard Qwen4ExpSlotSum.enabled, Qwen4ExpSlotSum.widths.contains(rows), let prior = served(rows: rows), let accel = prior.accel,
            let bank = prior.matrix?.bank, prior.form == 1, Qwen4ExpAccelQ8.nearest32
        else { return }
        let all = blocks.compactMap { bankInputs($0, form: 1) }
        func fallback(_ reason: String) {
            report(rows, "slot sum: " + reason)
            guard accel.count > 0, dropAccel(rows: rows) else { return }
            // No joins have been installed yet. Recheck and race the grid against the packet winner.
            var reuse: Qwen4ExpAccelTail.Tables? = accel.tables
            accelerate(blocks, rows: rows, cut: cut, tables: &reuse, atMost: 0)
            settleSlotSum(blocks, rows: rows, cut: cut, tables: &tables)
        }
        guard all.count == blocks.count else { return fallback("banks unavailable") }
        var raced = false
        var note = "error"
        var made: Launches?
        do {
            made = try withError { fault -> Launches? in
                if tables == nil { tables = try Qwen4ExpSlotSum.Tables.make(all.map { Array($0[0 ..< 3]) }, bank) }
                try fault.check()
                guard let tables, let plan = Qwen4ExpSlotSum.makePlan(rows: rows, tables: tables, accel: accel),
                    let tight = Qwen4ExpSlotSum.makePlan(rows: rows, tables: tables, accel: accel, places: (4, 2))
                else { note = "no plan"; return nil }
                if accel.count > 0, let problem = try checkSlotSum(all, rows: rows, cut: cut, accel: accel, plan: plan) {
                    note = problem
                    return nil
                }
                var candidate = prior, short = prior
                candidate.slotSum = plan
                short.slotSum = tight
                func input(_ i: Int, _ j: Int, _ route: Route, _ scale: Float) -> [MLXArray] {
                    tailInputs(all[i], rows: rows, route: route, seed: 0x4754_7000 + 7 * i + j, scale: scale)
                }
                // Every 97th activation of a slot and every 61st of the shared expert replaced, in some rows only.
                func with(_ value: Float, _ a: [MLXArray]) -> [MLXArray] {
                    func put(_ x: MLXArray, _ step: Int32) -> MLXArray {
                        let at: MLXArray = MLXArray(Int32(0) ..< Int32(x.size)).reshaped(x.shape)
                        let row: MLXArray = floorDivide(at, Int32(512))
                        let hit: MLXArray = (at % step) .== Int32(5), some: MLXArray = (row % Int32(3)) .== Int32(1)
                        return which(hit .&& some, MLXArray(value).asType(.bfloat16), x)
                    }
                    var b = a
                    b[0] = put(a[0], 61)
                    b[4] = put(a[4], 97)
                    return b
                }
                func agree(_ a: [MLXArray], _ others: [Launches]) throws -> Bool {
                    guard let r = Qwen4ExpAccelFront.routed(cut, a[5]), let want = run(prior, a, packets: r.all, routed: r) else { return false }
                    for l in others {
                        // Not `run`, which would fall back to the present launches.
                        guard let whole = l.slotSum, let got = whole(a, accel, r), try Qwen4ExpExpertFront.matches([want], [got.reshaped(want.shape)])
                        else { return false }
                    }
                    return true
                }
                // Seeds as in `accelerate`: even ones put zeros of both signs into the rows, multiples of three into the scores.
                let kinds: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 4), (.same, 1), (.mixed, 0.05), (.copy, 1), (.singles, 1)]
                for i in all.indices {
                    for (j, (route, scale)) in kinds.enumerated() {
                        guard try agree(input(i, j, route, scale), j < 2 ? [candidate, short] : [candidate]) else { note = "layer \(i) input \(j) differs"; return nil }
                    }
                    if i % 5 == 0 {
                        for (j, value) in [Float.infinity, -Float.infinity, Float.nan, 3e38, -1e30, 1e-38].enumerated() {
                            guard try agree(with(value, input(i, j, .uneven, 0.25)), [candidate, short]) else { note = "layer \(i) with \(value) differs"; return nil }
                        }
                    }
                    try fault.check()
                }
                let cases = try (0 ..< 8).compactMap { i -> ([MLXArray], Qwen4ExpAccelFront.Routed)? in
                    let a = tailInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4754_7801 + 2 * i, scale: 0.25)
                    guard let r = Qwen4ExpAccelFront.routed(cut, a[5]) else { return nil }
                    try checkedEval(a + r.all + r.left + [r.tiles32, r.tiles16, r.count, r.place])
                    return (a, r)
                }
                guard cases.count == 8 else { note = "no cut"; return nil }
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "open outputs in the slot sum \(rows)", outputs: 1, timeGraphConstruction: false, trials: 16, cutoff: 0.99
                ) { alt, i in
                    let (a, r) = cases[i % cases.count]
                    return run(alt ? candidate : prior, a, packets: r.all, routed: r).map { [$0] } ?? []
                }
                try fault.check()
                var tileTag = ""
                if won, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SLOT_SUM_MULTI_TILE"), rows == 104 || rows == 128 {
                    for st in (rows == 128 ? [4, 8] : [4, 7]) {
                        guard let altPlan = Qwen4ExpSlotSum.makePlan(rows: rows, tables: tables, accel: accel, sharedTiles: st) else { continue }
                        var altCand = candidate
                        altCand.slotSum = altPlan
                        var ok = true
                        for i in all.prefix(4).indices {
                            guard try agree(input(i, 0, .uneven, 0.25), [altCand]) else { ok = false; break }
                        }
                        if ok {
                            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                                "slot sum shared t\(st) \(rows)", outputs: 1, timeGraphConstruction: false, trials: 12, cutoff: 0.985
                            ) { alt, i in
                                let (a, r) = cases[i % cases.count]
                                return run(alt ? altCand : candidate, a, packets: r.all, routed: r).map { [$0] } ?? []
                            }
                            try fault.check()
                            if faster {
                                var fullOk = true
                                for i in all.indices {
                                    guard try agree(input(i, 0, .uneven, 0.25), [altCand]) else { fullOk = false; break }
                                }
                                if fullOk { candidate = altCand; tileTag = ", shared_t\(st)" }
                            }
                        }
                    }
                }
                note = "bit-exact on \(all.count) layers, \(won ? "selected" + tileTag : "slower")"
                raced = true
                return won ? candidate : nil
            }
        } catch {
            note = "error: \(String(describing: error).prefix(300))"
        }
        if !raced { return fallback(note) }
        if let made { lock.withLock { selected[rows] = made } }
        report(rows, "slot sum: \(note)")
    }

    /// Optional last step after SlotSum has won. Never race this variant or change the incumbent on failure.
    static func prepareDown(_ blocks: [Qwen35SparseMoeBlock], rows: Int, cut: Launch) {
        guard Qwen4ExpSlotSum.absorbEnabled, MatrixFinish.apart, Qwen4ExpWideGroupFront.sharedPlace(rows: rows) != .graph,
            let prior = served(rows: rows), prior.form == 1, prior.sharedProj != nil, let matrix = prior.matrix,
            let accel = prior.accel, var plan = prior.slotSum, Device.defaultDevice().deviceType == .gpu
        else { return }
        let banks = blocks.compactMap { bankInputs($0, form: 1) }
        guard !banks.isEmpty, banks.count == blocks.count else { return report(rows, "down absorption off, missing banks") }
        do {
            let problem = try withError { fault -> String? in
                guard let sum = Qwen4ExpSlotSum.absorbingSum(plan) else { return "no kernel" }
                plan.absorbedSum = sum
                let wrong = try checkDown(plan, accel, matrix, banks, cut: cut)
                try fault.check()
                return wrong
            }
            if let problem { return report(rows, "down absorption off, " + problem) }
            lock.withLock { selected[rows]?.slotSum = plan }
        } catch {
            report(rows, "down absorption off, launch failed")
        }
    }

    static func absorbs(_ rows: Int) -> Bool { served(rows: rows)?.slotSum?.downChecked == true }

    static func finishDown(rows: Int, passed: Bool) {
        lock.withLock {
            selected[rows]?.slotSum?.downChecked = passed
            if !passed { selected[rows]?.slotSum?.absorbedSum = nil }
        }
        report(rows, passed ? "down absorption selected, all layers bit-exact" : "down absorption off, compiled check failed")
    }

    /// Probe a half-ulp addition at every power-of-two branch magnitude. The other streams
    /// straddle the tie and reverse its direction. Keep the residual away from binade edges.
    static func nearTies(_ branch: MLXArray) -> Qwen4ExpSettledQ8.Sink {
        let exponent = bitwiseAnd(branch.view(dtype: .uint16), MLXArray(UInt16(0x7f80))).view(dtype: .bfloat16)
        let h = (exponent.asType(.float32) * Float(384)).asType(.bfloat16)
        let gates: [Float] = [1, 0.9921875, 1.0078125, -1]
        let g = MLXArray(gates, [1, 1, 4]).asType(.bfloat16)
        return .init(hyper: contiguous(concatenated([h, h, h, h], axis: 2)),
                     injection: contiguous(repeated(g, count: branch.dim(1), axis: 1)))
    }

    /// Strict comparison, including the sign of zero and the payload of NaNs.
    static func sameResidual(_ want: MLXArray, _ got: MLXArray, _ sink: Qwen4ExpSettledQ8.Sink, both: Bool = false) -> MLXArray? {
        guard let a = Qwen4ExpHCFused.wideInjected(hyper: sink.hyper, branch: want, injection: sink.injection),
            let b = Qwen4ExpHCFused.wideInjected(hyper: sink.hyper, branch: got, injection: sink.injection)
        else { return nil }
        func bits(_ x: MLXArray, _ y: MLXArray) -> MLXArray {
            guard x.shape == sink.hyper.shape, y.shape == x.shape, x.dtype == .bfloat16, y.dtype == .bfloat16 else { return MLXArray(false) }
            return (x.view(dtype: .uint16) .== y.view(dtype: .uint16)).all()
        }
        let equal = bits(a, b)
        guard both else { return equal }
        let p = Qwen4ExpFusions.hyperInjection(branch: want, hyper: sink.hyper, injection: sink.injection)
        let q = Qwen4ExpFusions.hyperInjection(branch: got, hyper: sink.hyper, injection: sink.injection)
        return equal .&& bits(p, q)
    }

    /// The six shared enclosure probes and thirteen residual probes from item 56,
    /// plus column-wise ties. Call SlotSum directly so a fallback cannot pass the check.
    private static func checkDown(
        _ plan: Qwen4ExpSlotSum.Plan, _ accel: Qwen4ExpAccelTail.Plan, _ matrix: MatrixFinish, _ banks: [[MLXArray]], cut: Launch
    ) throws -> String? {
        let rows = plan.rows
        let routes: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 4), (.same, 1), (.mixed, 0.05), (.copy, 1), (.singles, 1)]
        let kinds = Qwen4ExpSettledQ8.probes(w: rows, Qwen4ExpSlotSum.shape).map(\.x)
        let sign: MLXArray = abs(MLXRandom.normal([1, rows, 512], key: MLXRandom.key(0x4754_77FF)) * Float(0.25))
        let probes = kinds + [contiguous(sign.asType(.bfloat16))]
        try checkedEval(probes)
        var moved = false
        for (i, bank) in banks.enumerated() {
            guard try plan.checkShared(bank, matrix, probes: kinds) else { return "layer \(i) shared bounds" }
            var checks = [MLXArray]()
            var changed: MLXArray?
            for j in 0 ..< routes.count + probes.count {
                let (route, scale) = j < routes.count ? routes[j] : (.uneven, 0.25)
                var a = tailInputs(bank, rows: rows, route: route, seed: 0x4754_7000 + 16 * i + j, scale: scale)
                if j >= routes.count { a[0] = probes[j - routes.count] }
                guard let r = Qwen4ExpAccelFront.routed(cut, a[5]), let y = plan(a, accel, r) else { return "no exact sum" }
                let want = contiguous(y.reshaped(1, rows, 2048))
                let key = MLXRandom.key(UInt64(0x4754_7800 + i * 16 + j))
                let spread: MLXArray = exp(MLXRandom.normal([1, rows, 1], key: key) * Float(2))
                let size = j % 3 == 2 ? MLXArray(Float(181)) : spread
                let sink = Qwen4ExpSettledQ8.sink(for: want, size: size, one: j % 2 == 1, 0x800 + i * 16 + j)
                try checkedEval([want, sink.hyper, sink.injection])
                guard let z = plan(a, accel, r, sink: sink),
                    let equal = sameResidual(want, z.reshaped(want.shape), sink, both: j == 0) else { return "no residual" }
                checks.append(equal)
                if j == 0 {
                    changed = (y.view(dtype: .uint16) .!= z.view(dtype: .uint16)).any()
                    let ties = nearTies(want)
                    guard let trial = plan(a, accel, r, sink: ties),
                        let same = sameResidual(want, trial.reshaped(want.shape), ties) else { return "no tie residual" }
                    checks.append(same)
                }
            }
            guard let changed else { return "no plain probe" }
            try checkedEval(checks + [changed])
            guard checks.allSatisfy({ $0.item(Bool.self) }) else { return "layer \(i) residual differs" }
            moved = moved || changed.item(Bool.self)
        }
        return moved ? nil : "nothing absorbed"
    }

    // Retain each slot in top-k order, rounding the running sum at
    // every step and the scaled shared term before the last addition.
    struct MatrixFinish {
        typealias Bank = Qwen4ExpWideWindow.MatrixBank
        let bank: Bank
        let rows: Int
        let prep: Launch, finish: Launch
        /// `finish` in two launches: the shared expert's product, which needs none of the routed experts and runs beside theirs, then
        /// the sum over the slots.
        let down: Launch, sum: Launch
        var bound: [MLXArray]?
        /// `DARKBLOOM_QWEN4_WIDE_SHARED_DOWN_APART=0`: one launch behind the routed experts.
        static let apart = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_SHARED_DOWN_APART")

        func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> [MLXArray]? {
            guard bank.stream == .default, let id = Bank.key(w, s, b) else { return nil }
            return bank.entries[id]
        }

        func apply(_ a: [MLXArray], _ routed: MLXArray, _ gate: MLXArray, packed ready: [MLXArray]? = nil) -> MLXArray? {
            guard bank.stream == .default, a[0].dtype == .bfloat16, a[0].size == rows * 512,
                routed.dtype == .bfloat16, routed.size == rows * 8 * 2048,
                gate.dtype == .bfloat16, gate.size == rows,
                let table = bound ?? lookup(a[1], a[2], a[3]), table.count == 2
            else { return nil }
            let packed = ready ?? prep([a[0]])
            guard packed.count == 2 else { return nil }
            if ready != nil, Self.apart {
                let late = depends(inputs: packed, dependencies: [routed])
                guard let shared = down([late[0], table[0], table[1], late[1]]).first else { return nil }
                return sum([routed, gate, shared]).first
            }
            return finish([packed[0], table[0], table[1], packed[1], routed, gate]).first
        }
    }

    static func sharedPlan(_ bank: Qwen4ExpWideWindow.MatrixBank, rows: Int) -> MatrixFinish? {
        guard bank.k == 512, bank.n == 2048, rows % 8 == 0, (24 ... 128).contains(rows) else { return nil }
        let p = rows % 16 == 0 ? 2 : 1
        let groups = rows == 104 ? 4 : 8
        let header = "#include <metal_simdgroup_matrix>\n#define Q8_ORDERED_MIX 1\n"
            + (groups == 4 ? "#define Q8_FOUR_GROUPS 1\n" : "")
            + Qwen4ExpMoEFrontDedup.frontDedupHeader
        let kernel = MLXFast.metalKernel(
            name: "qwen4_ordered_shared_fragments_\(groups)",
            inputNames: ["x", "w", "params", "sums", "yp", "gate"],
            outputNames: ["y"], source: MatrixFinish.Bank.dotSource, header: header, ensureRowContiguous: true)
        let prep = MatrixFinish.Bank.activationPack.prepare(
            template: [("K", 512)], grid: (rows * 64, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[rows * 256], [rows * 64]], outputDTypes: [.uint32, .float32])
        let finish = kernel.prepare(
            template: [("K", 512), ("N", 2048), ("W", rows), ("P", p), ("Q", 2)],
            grid: (32, groups, (rows / (8 * p)) * 128), threadGroup: (32, groups, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        let down = (groups == 4 ? MatrixFinish.Bank.fourDot : MatrixFinish.Bank.dot).prepare(
            template: [("K", 512), ("N", 2048), ("W", rows), ("P", p), ("Q", 2)],
            grid: (32, groups, (rows / (8 * p)) * 128), threadGroup: (32, groups, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        // The same sums as in `Q8_ORDERED_MIX`: the slots in top-k order, rounded at every step, then the scaled shared term.
        let sum = MLXFast.metalKernel(
            name: "qwen4_ordered_slot_sum", inputNames: ["yp", "gate", "shared"], outputNames: ["y"],
            source: """
                const uint row = thread_position_in_grid.y, col = thread_position_in_grid.x * 4u;
                const bfloat scale = DedupSharedSigmoid()(gate[row]);
                const bfloat4 weighted = bfloat4(scale) * *(const device bfloat4*)(shared + row * 2048u + col);
                bfloat4 mixed = bfloat4(bfloat(0.0f));
                for (uint slot = 0; slot < 8u; ++slot)
                  mixed = bfloat4(float4(mixed) + float4(*(const device bfloat4*)(yp + (row * 8u + slot) * 2048u + col)));
                *(device bfloat4*)(y + row * 2048u + col) = mixed + weighted;
                """,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader, ensureRowContiguous: true
        ).prepare(
            template: [], grid: (512, rows, 1), threadGroup: (64, 4, 1), outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        return MatrixFinish(bank: bank, rows: rows, prep: prep, finish: finish, down: down, sum: sum)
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

    enum Route { case copy, random, same, singles, mixed, uneven }

    /// Expert ids per row: `copy` keeps about five of the previous row's eight,
    /// `same` gives every row one set (packets of four), `singles` gives every
    /// slot its own expert, `mixed` gives expert loads 1...4 and more, `uneven`
    /// loads as in real windows (`Qwen4ExpWideGroupFront.routeIDs`).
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
        case .uneven: return Qwen4ExpWideGroupFront.routeIDs(.uneven, rows: rows, seed: seed)
        case .random:
            for _ in 0 ..< rows { out += sample(Array(0 ..< 256), 8) }
        case .same:
            let set = sample(Array(0 ..< 256), 8)
            for _ in 0 ..< rows { out += sample(set, 8) }
        case .singles:
            // Distinct experts in each block of 32 rows.
            for _ in 0 ..< (rows + 31) / 32 { out += sample(Array(0 ..< 256), 256) }
            out = Array(out[0 ..< 8 * rows])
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
        _ banks: [MLXArray], rows: Int, route: Route, seed: Int, scale: Float = 1, signedZeros: Bool = true
    ) -> [MLXArray] {
        let k = MLXRandom.split(key: MLXRandom.key(UInt64(seed)), into: 6)
        let xs = (MLXRandom.normal([1, rows, 512], key: k[0]) * scale).asType(.bfloat16)
        var xr = (MLXRandom.normal([rows * 8, 512], key: k[1]) * scale).asType(.bfloat16)
        if signedZeros, seed % 2 == 0 {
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
        _ l: Launches, _ stock: Launch, _ banks: [[MLXArray]], rows: Int, original: [[MLXArray]] = []
    ) throws -> Bool {
        let routes: [Route] = [.copy, .random, .same, .singles, .mixed]
        for (i, b) in banks.enumerated() {
            for (j, route) in routes.enumerated() {
                for (m, scale) in [Float(1), 4, 0.05].enumerated() {
                    let a = tailInputs(b, rows: rows, route: route, seed: 0x4754_4300 + 64 * i + 8 * j + m, scale: scale)
                    let dense = original.isEmpty ? nil : (original[i][4], original[i][5])
                    guard let want = stock(a).first, let got = run(l, a, original: dense),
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
            const half2 c = as_type<half2>(((w >> 4) & 0x00F000F0u) | 0x74007400u) - half2(16384.0h);
            const half2 d = half2(as_type<ushort2>(w & 0xf000f000u));
            wd[8 * h] = float(a.x); wd[8 * h + 1] = float(b.x);
            wd[8 * h + 2] = float(c.x); wd[8 * h + 3] = float(d.x);
            wd[8 * h + 4] = float(a.y); wd[8 * h + 5] = float(b.y);
            wd[8 * h + 6] = float(c.y); wd[8 * h + 7] = float(d.y);
          }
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
          const half4 ev = as_type<half4>((packed & 0x00ff00ffu) | 0x64006400u) - half(1024);
          const half4 od = as_type<half4>(((packed >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
          wd[0] = float(ev.x); wd[1] = float(od.x); wd[2] = float(ev.y); wd[3] = float(od.y);
          wd[4] = float(ev.z); wd[5] = float(od.z); wd[6] = float(ev.w); wd[7] = float(od.w);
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

    // The packet layout is shared by the grouped front and down projection.
    // Order within an expert is free. Each original token/rank owns its result.
    private static let packetOffsets = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PACKET_OFFSETS")
    private static let packetRouteSource = """
        constexpr uint SLOTS = uint(W) * 8u, PASSES = (SLOTS + 255u) / 256u;
        constexpr uint ROOM = SLOTS + 3u * 256u;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        threadgroup atomic_uint counts[256];
        threadgroup uint base[256], totals[8];
        // Each expert can leave at most three padding slots. Clear
        // those slots too, including the last packet of a short bucket.
        threadgroup ushort4 packet[ROOM / 4u];
        for (uint k = tid; k < ROOM / 4u; k += 256u) packet[k] = ushort4(0);
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint expert[PASSES], pos[PASSES];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0; q < PASSES; ++q) {
          const uint at = tid + 256u * q;
          if (at < SLOTS) {
            const uint e = idx[at] & 255u;
            expert[q] = e;
            pos[q] = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Count only whole packets. The dense slot offset is four times
        // the packet offset, so we need only one prefix scan.
        const uint count = atomic_load_explicit(&counts[tid], memory_order_relaxed);
        const uint jobsHere = (count + 3u) / 4u;
        const uint offset = simd_prefix_exclusive_sum(jobsHere);
        if (lane == 31u) totals[sg] = offset + jobsHere;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each SIMD group scans the eight totals without a second
        // write to shared memory. Group zero publishes the final count.
        const uint before = simd_prefix_exclusive_sum(lane < 8u ? totals[lane] : 0u);
        const uint first = simd_broadcast(before, ushort(sg)) + offset;
        if (tid == 8u) job_count[0] = before;
        base[tid] = first * 4u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0; q < PASSES; ++q) {
          const uint at = tid + 256u * q;
          if (at < SLOTS) {
            // Atomic ticket positions are unique within an expert.
            const uint dest = base[expert[q]] + pos[q];
            ((threadgroup ushort*)packet)[dest] = ushort(at);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < jobsHere; ++q) {
          const uint n = min(4u, count - 4u * q);
          const uint dst = first + q;
          jobs[dst] = (tid << 8) | n;
          const ushort4 group = packet[dst];
          if constexpr (W <= 32) {
            slots[dst] = as_type<uint>(uchar4(group));
          } else {
            ((device uint2*)slots)[dst] = as_type<uint2>(group);
          }
        }
        """

    /// Expert packets over `rows` rows: `routeSource` up to 32 rows, else
    /// `tallRouteSource`, whose slot ids take 16 bits (two words per packet).
    static func routeLaunch(rows: Int, name: String) -> Launch {
        let tall = rows > 32
        let kernel = MLXFast.metalKernel(
            name: name + (packetOffsets ? "_packet_offsets" : (tall ? "_tall" : "")), inputNames: ["idx"],
            outputNames: ["jobs", "slots", "job_count"],
            source: packetOffsets ? packetRouteSource : (tall ? tallRouteSource : routeSource),
            header: "using namespace metal;\n", ensureRowContiguous: true)
        // At most 256 experts hold 8 * rows slots, so ceil(c / 4) sums to at
        // most (8 * rows + 3 * 256) / 4.
        let jobs = tall ? (8 * rows + 768) / 4 : 256
        return kernel.prepare(
            template: [("W", rows)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: [[jobs], [tall ? 2 * jobs : jobs], [1]],
            outputDTypes: [.uint32, .uint32, .uint32])
    }

    /// A packet kernel for more than 32 rows: 16-bit slot ids, and `JG`
    /// packets per pass of the grid. 8 * W slots make at least 2 * W = JG
    /// packets, so no threadgroup is empty; packet j + JG follows packet j in
    /// its threadgroup. The arithmetic is the source's own.
    static func tallSource(_ source: String, count: String, z: String, shortSlots: Bool = false) -> String? {
        let head = """
            const uint job = \(z) / \(count), tile = \(z) % \(count);
            if (job >= job_count[0]) return;
            const uint info = jobs[job], cnt = info & 255u, packed_slots = slots[job];
            """
        let slot = "(packed_slots >> (8u * j)) & 255u"
        guard source.components(separatedBy: head).count == 2,
            source.components(separatedBy: slot).count == 2
        else { return nil }
        let read = shortSlots ? "const uint packed_slots = slots[job];"
            : "const uint2 packed_slots = uint2(slots[2u * job], slots[2u * job + 1u]);"
        return source
            .replacingOccurrences(
                of: head,
                with: """
                    const uint tile = \(z) % \(count);
                    for (uint job = \(z) / \(count); job < job_count[0]; job += uint(JG)) {
                    const uint info = jobs[job], cnt = info & 255u;
                    \(read)
                    """)
            .replacingOccurrences(of: slot, with: shortSlots ? slot : "(packed_slots[j >> 1] >> (16u * (j & 1u))) & 65535u")
            + "\n}\n"
    }

    /// `routeSource` for up to 128 rows: each of the 256 threads files
    /// `PASSES` slots, then emits its expert's packets.
    static let tallRouteSource = """
        constexpr uint SLOTS = uint(W) * 8u, PASSES = (SLOTS + 255u) / 256u;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        threadgroup atomic_uint counts[256];
        threadgroup ushort sorted[SLOTS];
        threadgroup uint ebase[256], sbase[8], jbase[8];
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint expert[PASSES], pos[PASSES];
        for (uint q = 0; q < PASSES; ++q) {
          const uint s = tid + 256u * q;
          expert[q] = 0u; pos[q] = 0u;
          if (s < SLOTS) {
            expert[q] = idx[s] & 255u;
            pos[q] = atomic_fetch_add_explicit(&counts[expert[q]], 1u, memory_order_relaxed);
          }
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
        for (uint q = 0; q < PASSES; ++q) {
          const uint s = tid + 256u * q;
          if (s < SLOTS) sorted[ebase[expert[q]] + pos[q]] = ushort(s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst = jbase[sg] + joff;
        for (uint p = 0; p < pk; ++p) {
          const uint n = min(4u, c - 4u * p);
          uint2 packed = uint2(0u);
          for (uint j = 0; j < n; ++j) packed[j >> 1] |= uint(sorted[s0 + 4u * p + j]) << (16u * (j & 1u));
          jobs[dst] = (tid << 8) | n;
          slots[2u * dst] = packed.x;
          slots[2u * dst + 1u] = packed.y;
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
        const uint info = jobs[job], cnt = info & 255u, packed_slots = slots[job];
        const uint nb = (tile * uint(S) + sg) * uint(R * NR);
        const uint ebase = (info >> 8) * uint(N);
        float xt[4][16], xsum[4], sco[4];
        uint sl[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) {
          sl[j] = (packed_slots >> (8u * j)) & 255u;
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

    // Split 0-spill shared down + packet-specialized routed down (C=1/2/3/4, compact BF16 xraw).
    // Bit-identical to `tail_load_vector` + `gt_decode4/8` + `gt_qdot4/8` across all GT_FORM modes.
    static let splitPacketHeader = """
        #ifndef GT_STORED
        #define GT_STORED(v) (v)
        #endif
        template <typename T>
        __attribute__((always_inline)) inline float gt_load_bf16(
            const device T* x, thread ushort4* xraw) {
          float sum = 0.0f;
          const device packed_ushort4* xa = (const device packed_ushort4*)x;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 4; ++j) {
            const ushort4 raw = ushort4(xa[j]);
            xraw[j] = raw;
            const vec<T, 4> vx = as_type<vec<T, 4>>(raw);
            const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
            sum += float(s4);
          }
          return sum;
        }

        template <typename T, int C, int R, int NR, bool FRACTION>
        __attribute__((always_inline)) inline void gt_routed_packet(
            const device T* xr, const device uint* w_r,
        #if GT_FORM == 0
            const device T* s_r, const device T* b_r,
        #elif GT_FORM == 1
            const device uint* sb_r,
        #else
            const device uint* pk_r, const device uint* mt_r,
        #endif
            const device T* scores, const thread uint* sl, uint cnt,
            uint ebase, uint nb, uint lane, device T* yp) {
          // Relabel local items, never the output slots. For a full
          // power-of-two packet the lane bits above the row select
          // the activation. Three live slots retain their padded zero.
          constexpr bool rotateSlots = GT_ROTATE && (C == 2 || C == 4);
          const uint slotMask = rotateSlots ? (lane / uint(R)) & uint(C - 1) : 0u;
          const uint rowMask = GT_ROTATE ? lane & uint(R - 1) : 0u;
          ushort4 xraw[C][4];
          float4 xfloat[C][4];
          float xsum[C];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < uint(C); ++j) {
            xsum[j] = gt_load_bf16<T>(xr + sl[j ^ slotMask] * 512u + lane * 16u, xraw[j]);
          }
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < uint(C); ++j) {
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 4; ++h) xfloat[j][h] = float4(as_type<vec<T,4>>(xraw[j][h]));
          }
        #if GT_FORM == 2
          const uint lut = mt_r[lane];
        #endif
          // Each call has C live slots. Read the output gate once, before
          // the row loop. The extra lanes only supply the reduction.
          const uint owner = min(lane / uint(R), uint(C-1));
          const uint slot = sl[owner];
          const float gate = float(scores[slot]);
          #pragma clang loop unroll(disable)
          for (uint i = 0; i < uint(NR); ++i) {
            const uint n0 = nb + i * uint(R), first = ebase + n0;
        #if GT_FORM == 2
            const uint pw0 = lane < uint(R * 5) ? pk_r[(first + lane / 5u) * 5u + (lane % 5u)] : 0u;
        #endif
            #if defined(GT_ROW_PAIRS)
            const uint ix = (first / 2u * 32u + lane) * 4u;
            const uint4 weights = *(const device uint4*)(w_r + ix);
            const uint2 meta = *(const device uint2*)(sb_r + first * 8u + 2u * (lane >> 2));
            #endif
            // The three-slot case needs a power-of-two butterfly.
            // Its fourth row group participates with zero accumulators.
            float acc[(C == 3 ? 4 : C) * R] = {};
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(R); ++r) {
              #if defined(GT_ROW_PAIRS)
              const uint2 pw = (r ^ rowMask) == 0u ? weights.xy : weights.zw;
              #else
              const uint2 pw = uint2(*(const device packed_uint2*)(w_r + (first + (r ^ rowMask)) * 64u + lane * 2u));
              #endif
        #if GT_FORM == 0
              const uint g = (first + (r ^ rowMask)) * 8u + (lane >> 2);
              const float sc = float(s_r[g]), bi = float(b_r[g]);
        #elif GT_FORM == 1
              #if defined(GT_ROW_PAIRS)
              const ushort2 pr = as_type<ushort2>(meta[r ^ rowMask]);
              #else
              const ushort2 pr = as_type<ushort2>(sb_r[(first + (r ^ rowMask)) * 8u + (lane >> 2)]);
              #endif
              const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
        #else
              const float2 v = sb20i_row(pw0, r, lane >> 2, lut, mt_r);
              const float sc = v.x, bi = v.y;
        #endif
              float q[C] = {};
              _Pragma("clang loop unroll(full)")
              for (uint widx = 0u; widx < 2u; ++widx) {
                const uint w = pw[widx];
                // A nibble in the low bits of a half represents code * 2^-24.
                // Restore its exponent once per scale, keeping dot order intact.
                const half2 da = FRACTION ? as_type<half2>(w & 0x000F000Fu)
                    : as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 db = FRACTION ? as_type<half2>((w >> 4u) & 0x000F000Fu)
                    : as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 dc = FRACTION ? as_type<half2>((w >> 8u) & 0x000F000Fu)
                    : as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 dd = FRACTION ? as_type<half2>((w >> 12u) & 0x000F000Fu)
                    : as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const float4 wd0(float(da.x), float(db.x), float(dc.x), float(dd.x));
                const float4 wd1(float(da.y), float(db.y), float(dc.y), float(dd.y));
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < uint(C); ++j) {
                  const float4 vx0 = xfloat[j][2u * widx];
                  const float4 vx1 = xfloat[j][2u * widx + 1u];
                  q[j] += (float(vx0[0]) * wd0.x + float(vx0[1]) * wd0.y + float(vx0[2]) * wd0.z + float(vx0[3]) * wd0.w);
                  q[j] += (float(vx1[0]) * wd1.x + float(vx1[1]) * wd1.y + float(vx1[2]) * wd1.z + float(vx1[3]) * wd1.w);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j) acc[j * R + r] = (FRACTION ? sc * 0x1p24f : sc) * q[j] + xsum[j] * bi;
            }
            // One butterfly per packet. Lane j*R+r writes row r of slot j.
            // Re-read the selected scalar to avoid an array indexed by lane.
            // The local permutation has already selected these bits.
            // XOR partners and the sequence of floating additions stay fixed.
            const uint reduceLane = lane ^ (slotMask * uint(R) + rowMask);
            const T value = T(qwen4_lane_sum<(C == 3 ? 4 : C) * R>(acc, reduceLane));
            if (lane < uint(C * R)) {
              yp[slot * 2048u + n0 + lane % uint(R)] = GT_STORED(T(float(value) * gate));
            }
          }
        }
        """

    static func sharedReduceLaunch(rows: Int, folded: Bool = false) -> Launch {
        let extra = folded ? "#define QWEN4_GT_FOLDED_FINISH 1\n" : ""
        let kernel = MLXFast.metalKernel(
            name: folded ? "qwen4_wide_group_tail_folded_finish" : "qwen4_wide_group_tail_shared_reduce",
            inputNames: ["xs", "w_s", "s_s", "b_s", "yp", "gate"],
            outputNames: ["y"], source: splitSharedSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + Qwen4ExpLaneSums.header
                + "\n#define QWEN4_GT_SHARED_REDUCE 1\n" + extra, ensureRowContiguous: true)
        let sg = folded ? 8 : 2
        let tiles = folded ? 32 : 64
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("SG", sg), ("W", rows)],
            grid: (32, sg, rows / 4 * tiles / sg), threadGroup: (32, sg, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
    }

    // Dedicated 0-spill wide-amortized 8-bit shared down (ST=4, R=2, NR=16; SG=8/12 SGs share L1).
    // Paired-half4 0x64006400u byte unpack + pre-converted float4 activations (bit-identical, -10..15%).
    static let splitSharedSource = """
        #if defined(QWEN4_GT_FOLDED_FINISH)
        constexpr uint ST = 4u, R = 4u, NR = 16u, TILES = 2048u / (R * NR);
        const uint z = threadgroup_position_in_grid.z * uint(SG) + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = z / (uint(W) / ST), t0 = z % (uint(W) / ST) * ST;
        #else
        #ifdef QWEN4_GT_SHARED_REDUCE
        constexpr uint ST = 4u, R = 4u, NR = 8u, TILES = 2048u / (R * NR);
        #else
        constexpr uint ST = 4u, R = 2u, NR = 16u, TILES = 2048u / (R * NR);
        #endif
        const uint z = threadgroup_position_in_grid.z;
        const uint grp = z / TILES, tile = z % TILES;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint t0 = (grp * uint(SG) + sg) * ST;
        #endif
        const uint nb = tile * (R * NR);
        #if !defined(QWEN4_GT_SHARED_REDUCE) && \(Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_SHARED_MAGIC") ? 1 : 0)
        float4 x0a[ST], x0b[ST], x1a[ST], x1b[ST];
        float sum0[ST], sum1[ST];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < ST; ++j) {
          const device packed_ushort4* p0 = (const device packed_ushort4*)(xs + (t0 + j) * 512u + lane * 8u);
          const device packed_ushort4* p1 = (const device packed_ushort4*)(xs + (t0 + j) * 512u + 256u + lane * 8u);
          x0a[j] = float4(as_type<vec<T, 4>>(ushort4(p0[0])));
          x0b[j] = float4(as_type<vec<T, 4>>(ushort4(p0[1])));
          x1a[j] = float4(as_type<vec<T, 4>>(ushort4(p1[0])));
          x1b[j] = float4(as_type<vec<T, 4>>(ushort4(p1[1])));
          float s0 = 0.0f, s1 = 0.0f;
          s0 += x0a[j][0]; s0 += x0a[j][1]; s0 += x0a[j][2]; s0 += x0a[j][3];
          s0 += x0b[j][0]; s0 += x0b[j][1]; s0 += x0b[j][2]; s0 += x0b[j][3];
          s1 += x1a[j][0]; s1 += x1a[j][1]; s1 += x1a[j][2]; s1 += x1a[j][3];
          s1 += x1b[j][0]; s1 += x1b[j][1]; s1 += x1b[j][2]; s1 += x1b[j][3];
          sum0[j] = s0; sum1[j] = s1;
        }
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < NR; ++i) {
          const uint n0 = nb + i * R;
          float acc[ST * R];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < R; ++r) {
            const uint p0 = (n0 + r) * 128u + lane * 2u;
            const uint g0 = (n0 + r) * 4u + (lane >> 4);
            const uint2 pw0 = uint2(*(const device packed_uint2*)(w_s + p0));
            const uint2 pw1 = uint2(*(const device packed_uint2*)(w_s + p0 + 64u));
            const float sc0 = float(s_s[g0]), bi0 = float(b_s[g0]);
            const float sc1 = float(s_s[g0 + 2u]), bi1 = float(b_s[g0 + 2u]);
            const half4 ev0 = as_type<half4>((pw0 & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const half4 od0 = as_type<half4>(((pw0 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const float4 lo0f(float(ev0.x), float(od0.x), float(ev0.y), float(od0.y));
            const float4 hi0f(float(ev0.z), float(od0.z), float(ev0.w), float(od0.w));
            const half4 ev1 = as_type<half4>((pw1 & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const half4 od1 = as_type<half4>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const float4 lo1f(float(ev1.x), float(od1.x), float(ev1.y), float(od1.y));
            const float4 hi1f(float(ev1.z), float(od1.z), float(ev1.w), float(od1.w));
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < ST; ++j) {
              float q0 = 0.0f;
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q0 += x0a[j][k] * lo0f[k];
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q0 += x0b[j][k] * hi0f[k];
              float q1 = 0.0f;
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q1 += x1a[j][k] * lo1f[k];
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q1 += x1b[j][k] * hi1f[k];
              float v = 0.0f;
              v += sc0 * q0 + sum0[j] * bi0;
              v += sc1 * q1 + sum1[j] * bi1;
              acc[j * R + r] = v;
            }
          }
        #else
        ushort4 x0[ST][2], x1[ST][2];
        float sum0[ST], sum1[ST];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < ST; ++j) {
          const device packed_ushort4* p0 = (const device packed_ushort4*)(xs + (t0 + j) * 512u + lane * 8u);
          const device packed_ushort4* p1 = (const device packed_ushort4*)(xs + (t0 + j) * 512u + 256u + lane * 8u);
          float s0 = 0.0f, s1 = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int h = 0; h < 2; ++h) {
            x0[j][h] = ushort4(p0[h]);
            const float4 f0 = float4(as_type<vec<T, 4>>(x0[j][h]));
            s0 += f0[0]; s0 += f0[1]; s0 += f0[2]; s0 += f0[3];
            x1[j][h] = ushort4(p1[h]);
            const float4 f1 = float4(as_type<vec<T, 4>>(x1[j][h]));
            s1 += f1[0]; s1 += f1[1]; s1 += f1[2]; s1 += f1[3];
          }
          sum0[j] = s0; sum1[j] = s1;
        }
        #ifdef QWEN4_GT_SHARED_REDUCE
        const uint token = t0 + min(lane / R, ST - 1u);
        const T scale = DedupSharedSigmoid()(gate[token]);
        #endif
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < NR; ++i) {
          const uint n0 = nb + i * R;
          float acc[ST * R];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < R; ++r) {
            #ifdef QWEN4_GT_FOLDED_FINISH
            // Permute the four weights at the load. Lane bits zero and
            // one have already chosen the owner when the sums are halved.
            const uint row = n0 + (r ^ (lane & 3u));
            #else
            const uint row = n0 + r;
            #endif
            const uint p0 = row * 128u + lane * 2u;
            const uint g0 = row * 4u + (lane >> 4);
            const uint2 pw0 = uint2(*(const device packed_uint2*)(w_s + p0));
            const uint2 pw1 = uint2(*(const device packed_uint2*)(w_s + p0 + 64u));
            const float sc0 = float(s_s[g0]), bi0 = float(b_s[g0]);
            const float sc1 = float(s_s[g0 + 2u]), bi1 = float(b_s[g0 + 2u]);
            #ifdef QWEN4_GT_FOLDED_FINISH
            const half4 ev0 = as_type<half4>((pw0 & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const half4 od0 = as_type<half4>(((pw0 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const float4 lo0f(float(ev0.x), float(od0.x), float(ev0.y), float(od0.y));
            const float4 hi0f(float(ev0.z), float(od0.z), float(ev0.w), float(od0.w));
            const half4 ev1 = as_type<half4>((pw1 & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const half4 od1 = as_type<half4>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const float4 lo1f(float(ev1.x), float(od1.x), float(ev1.y), float(od1.y));
            const float4 hi1f(float(ev1.z), float(od1.z), float(ev1.w), float(od1.w));
            #else
            const float4 lo0f = float4(half4(as_type<uchar4>(pw0.x))), hi0f = float4(half4(as_type<uchar4>(pw0.y)));
            const float4 lo1f = float4(half4(as_type<uchar4>(pw1.x))), hi1f = float4(half4(as_type<uchar4>(pw1.y)));
            #endif
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < ST; ++j) {
              const float4 a0 = float4(as_type<vec<T, 4>>(x0[j][0]));
              const float4 b0 = float4(as_type<vec<T, 4>>(x0[j][1]));
              const float4 a1 = float4(as_type<vec<T, 4>>(x1[j][0]));
              const float4 b1 = float4(as_type<vec<T, 4>>(x1[j][1]));
              float q0 = 0.0f;
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q0 += a0[k] * lo0f[k];
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q0 += b0[k] * hi0f[k];
              float q1 = 0.0f;
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q1 += a1[k] * lo1f[k];
              _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q1 += b1[k] * hi1f[k];
              float v = 0.0f;
              v += sc0 * q0 + sum0[j] * bi0;
              v += sc1 * q1 + sum1[j] * bi1;
              acc[j * R + r] = v;
            }
          }
        #endif
        #ifdef QWEN4_GT_SHARED_REDUCE
          // Lane 4j+r owns token j, channel r. Keep the intermediate BF16
          // product rounded before adding it to the eight rank-ordered terms.
          #ifdef QWEN4_GT_FOLDED_FINISH
          const T value = T(qwen4_lane_sum<ST * R>(acc, lane & ~3u));
          #else
          const T value = T(qwen4_lane_sum<ST * R>(acc, lane));
          #endif
          if (lane < ST * R) {
            const uint c = n0 + lane % R;
            T out = T(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 8u; ++h) {
              out = T(float(out) + float(yp[(token * 8u + h) * 2048u + c]));
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const T weighted = scale * value;
              y[token * 2048u + c] = out + weighted;
            }
          }
        #else
          // Lanes 2j and 2j+1 own both output rows of token j. The same
          // butterfly folds all eight values together while dropping replicas.
        #if \(Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GT_FOLD8") ? 1 : 0)
          const T value = T(qwen4_lane_sum<ST * R>(acc, lane));
          if (lane < ST * R) ys[(t0 + lane / R) * 2048u + n0 + lane % R] = value;
        #else
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < ST; ++j) {
            const T value = T(qwen4_lane_sum<R>(acc + j * R, lane));
            if (lane < R) ys[(t0 + j) * 2048u + n0 + lane] = value;
          }
        #endif
        #endif
        }
        """

    // Dedicated packet-specialized routed down (grid.z = JG * TILES, C=1/2/3/4).
    static let splitRoutedSource = """
        constexpr uint TILES = uint(N) / uint(S * R * NR);
        // BAND divides the job stride. The last pass may end inside a band.
        constexpr uint B = uint(BAND);
        const uint z = threadgroup_position_in_grid.z;
        const uint tile = (z / B) % TILES;
        const uint firstJob = (z / (B * TILES)) * B + z % B;
        for (uint job = firstJob; job < job_count[0]; job += uint(JG)) {
        const uint info = jobs[job], cnt = info & 255u;
        uint sl[4];
        if constexpr (TALL != 0) {
          const uint2 ps = uint2(slots[2u * job], slots[2u * job + 1u]);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) sl[j] = (ps[j >> 1] >> (16u * (j & 1u))) & 65535u;
        } else {
          const uint ps = slots[job];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) sl[j] = (ps >> (8u * j)) & 255u;
        }
        const uint ebase = (info >> 8) * uint(N);
        const uint nb = (tile * uint(S) + simdgroup_index_in_threadgroup) * uint(R * NR);
        const uint lane = thread_index_in_simdgroup;
        #if GT_FORM == 0
        #define GT_R_ARGS xr, w_r, s_r, b_r, scores, sl, cnt, ebase, nb, lane, yp
        #elif GT_FORM == 1
        #define GT_R_ARGS xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp
        #else
        #define GT_R_ARGS xr, w_r, pk_r, mt_r, scores, sl, cnt, ebase, nb, lane, yp
        #endif
        #if defined(GT_FRACTION)
        // For BF16 exponents in [-93,108], every nonzero partial sum
        // stays on a grid of at least 2^-100 before shifting. The original
        // sums cannot overflow and the shifted sums cannot underflow.
        // Fall back for the entire SIMD group if any input is out of range.
        ushort4 largest = ushort4(0);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4; ++j) {
          if (j < cnt) {
            const device ushort4* p = (const device ushort4*)(xr + sl[j] * 512u + lane * 16u);
            _Pragma("clang loop unroll(full)")
            for (uint k = 0; k < 4; ++k) {
              const ushort4 value = p[k] & ushort4(0x7fff);
              largest = max(largest, ushort4(value - ushort4(34u << 7)));
            }
          }
        }
        if (!simd_any(any(largest >= ushort4(202u << 7)))) {
          if (cnt == 4u) {
            gt_routed_packet<T, 4, R, NR, true>(GT_R_ARGS);
          } else if (cnt == 3u) {
            gt_routed_packet<T, 3, R, NR, true>(GT_R_ARGS);
          } else if (cnt == 2u) {
            gt_routed_packet<T, 2, R, NR, true>(GT_R_ARGS);
          } else {
            gt_routed_packet<T, 1, R, NR, true>(GT_R_ARGS);
          }
          continue;
        }
        #endif
        if (cnt == 4u) {
          gt_routed_packet<T, 4, R, NR, false>(GT_R_ARGS);
        } else if (cnt == 3u) {
          gt_routed_packet<T, 3, R, NR, false>(GT_R_ARGS);
        } else if (cnt == 2u) {
          gt_routed_packet<T, 2, R, NR, false>(GT_R_ARGS);
        } else {
          gt_routed_packet<T, 1, R, NR, false>(GT_R_ARGS);
        }
        #undef GT_R_ARGS
        }
        """

    // The stock combine: eight BF16 additions in rank order, then the gated
    // shared value.
    static let reduceSource = """
        // Four adjacent channels per lane. Round to BF16 after each
        // addition, in the original top-k order, including the first.
        const uint i = thread_position_in_grid.x;
        const uint stride = uint(N) / 4u, t = i / stride;
        const uint base = t * 8u * stride + (i % stride);
        const T s = DedupSharedSigmoid()(gate[t]);
        bfloat4 acc = bfloat4(bfloat(0.0f));
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < 8u; ++k) {
          const bfloat4 v = as_type<bfloat4>(((const device uint2*)yp)[base + k * stride]);
          acc = bfloat4(float4(acc) + float4(v));
        }
        const bfloat4 shared = as_type<bfloat4>(((const device uint2*)ys)[i]);
        const bfloat4 weighted = bfloat4(s) * shared;
        ((device uint2*)y)[i] = as_type<uint2>(acc + weighted);
        """
}
