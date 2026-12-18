// Copyright © 2026 Eigen Labs / Darkbloom.
//
// A3B short windows. Both schedules use the original slots from any front.
// DARKBLOOM_QWEN4_MOE_PACKED_TAIL=0 keeps tryMoETail at every width.

import Foundation
import MLX
import MLXLMCommon

struct Qwen4ExpExpertTail {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    private typealias Launch = MLXFast.MLXFastKernel.Launch
    private typealias Run = ([MLXArray]) -> [MLXArray]

    let shared: Packed
    let routed: Packed
    let rows: Int

    private enum Method: String {
        case parallel, split, parallelR2, splitR2, dedup4, dedup2, balanced4
    }

    private struct Plan {
        let method: Method
        let compact: Launch?
        let launch: Launch
        let stream: StreamOrDevice
        /// The routed down bank is read from the packed copy.
        var packed = false
    }

    private struct SingleDedupTailPlan {
        let routed: Launch
        let combine: Launch
        let stream: StreamOrDevice
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Plan]()
    nonisolated(unsafe) private static var singleDedupTailPlans = [Int: SingleDedupTailPlan]()
    private static let enabled =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_PACKED_TAIL")
        && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE")
        && Qwen4ExpAffineQMV.tailParallelEnabled

    /// Streaming 4-at-a-time vectorized `packed_ushort4` activation loads and
    /// `half4` 8-bit shared decode in `tail_down_lane` (no dual K-half hoist,
    /// lowering `parallelR2` to 34 GPRs and `balanced4` to 39 GPRs on
    /// `applegpu_g17s`). Bit-checked against `tryMoETail` at load.
    /// Kill: `DARKBLOOM_QWEN4_TAIL_VEC=0`.
    private static let tailVecEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_VEC")

    /// Deduplicated 8-row paired MoE tail (2-launch, zero-compact, consuming
    /// `(u_info, u_ranks, u_count)` from `pairedDedupRoute`): reads each unique
    /// routed `down_proj` ONCE and shared `down_proj` ONCE across all 8 tokens.
    /// Bit-checked against `balanced4` and raced at load.
    /// `DARKBLOOM_QWEN4_MTP_PAIR_DEDUP_TAIL=0` disables; `=force` skips race.
    static let pairDedupTailMode: (enabled: Bool, force: Bool) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_DEDUP_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return (true, true) }
        return (!["0", "false", "off", "no"].contains(raw ?? ""), false)
    }()
    static var pairDedupTailEnabled: Bool { pairDedupTailMode.enabled }

    /// `DARKBLOOM_QWEN4_TAIL_PICK=splitR2` or `dedup4:4` (one width only).
    private static func pick(rows: Int) -> Method? {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_TAIL_PICK"] else { return nil }
        let parts = raw.split(separator: ":").map(String.init)
        guard let name = parts.first, parts.count < 2 || parts[1] == String(rows) else { return nil }
        return Method(rawValue: name)
    }

    private static var allowed: Bool {
        enabled && Qwen4ExpAffineQMV.isEnabled() && Qwen4ExpAffineQMV.tailParallelOverride == nil
            && Qwen4ExpAffineQMV.tailLaneCombineOverride == nil
    }

    private var validBanks: Bool {
        shared.bits == 8 && shared.groupSize == 128 && routed.bits == 4 && routed.groupSize == 64
            && shared.weight.dtype == .uint32 && shared.weight.shape == [2048, 128]
            && shared.scales.dtype == .bfloat16 && shared.biases.dtype == .bfloat16
            && shared.scales.shape == [2048, 4] && shared.biases.shape == shared.scales.shape
            && routed.weight.dtype == .uint32 && routed.weight.shape == [256, 2048, 64]
            && routed.scales.dtype == .bfloat16 && routed.biases.dtype == .bfloat16
            && routed.scales.shape == [256, 2048, 8] && routed.biases.shape == routed.scales.shape
    }

    func apply(_ xs: MLXArray, front: Qwen4ExpExpertFront.Output) -> MLXArray? {
        guard (2 ... 4).contains(rows), Self.allowed, validBanks,
            xs.dtype == .bfloat16, xs.shape == [1, rows, 512],
            front.routed.dtype == .bfloat16, front.routed.shape == [rows * 8, 512],
            front.ids.dtype == .uint32, front.ids.shape == [rows, 8],
            front.scores.dtype == .bfloat16, front.scores.shape == [rows, 8],
            front.gateLogit.dtype == .bfloat16, front.gateLogit.shape == [1, rows, 1]
        else { return nil }
        if let dedupPlan = Self.lock.withLock({ Self.singleDedupTailPlans[rows] }),
            dedupPlan.stream == .default,
            let meta = Qwen4ExpExpertFront.lookupSingleDedupMeta(for: front.ids),
            let y = runDedup(
                dedupPlan, xs, front.routed, front.scores, front.gateLogit,
                meta.uInfo, meta.uRanks, meta.uCount)
        {
            return y
        }
        guard let plan = Self.lock.withLock({ Self.selected[rows] }), plan.stream == .default
        else { return nil }
        return run(plan, xs, front.routed, front.ids, front.scores, front.gateLogit)
    }

    private func runDedup(
        _ plan: SingleDedupTailPlan, _ xs: MLXArray, _ xr: MLXArray,
        _ scores: MLXArray, _ gate: MLXArray,
        _ uInfo: MLXArray, _ uRanks: MLXArray, _ uCount: MLXArray
    ) -> MLXArray? {
        guard
            let yr = plan.routed([
                xr, routed.weight, routed.scales, routed.biases, scores, uInfo, uRanks, uCount,
            ]).first
        else { return nil }
        return plan.combine([
            xs, shared.weight, shared.scales, shared.biases, yr, gate,
        ]).first
    }

    private func run(
        _ plan: Plan, _ xs: MLXArray, _ xr: MLXArray, _ ids: MLXArray,
        _ scores: MLXArray, _ gate: MLXArray
    ) -> MLXArray? {
        if plan.packed {
            guard let copy = Qwen4ExpPackedScales.bank(for: routed.weight) else { return nil }
            return plan.launch([
                xs, shared.weight, shared.scales, shared.biases, xr, ids,
                routed.weight, copy.p, copy.nibbles, copy.table, copy.params, scores, gate,
            ]).first
        }
        if plan.method == .dedup4 || plan.method == .dedup2 {
            guard let compact = plan.compact else { return nil }
            let c = compact([ids])
            guard c.count == 3 else { return nil }
            let down = plan.launch([
                xs, shared.weight, shared.scales, shared.biases, xr,
                c[0], c[1], c[2], routed.weight, routed.scales, routed.biases,
            ])
            guard down.count == 2 else { return nil }
            return Qwen4ExpMoEDecodeFolds.combine(
                routed: down[1], scores: scores, sharedGate: gate, shared: down[0],
                outputShape: [rows, 2048])
        }
        var inputs = [
            xs, shared.weight, shared.scales, shared.biases, xr, ids,
            routed.weight, routed.scales, routed.biases,
        ]
        if plan.method == .parallel || plan.method == .parallelR2 || plan.method == .balanced4 {
            inputs.append(contentsOf: [scores, gate])
            return plan.launch(inputs).first
        }
        let down = plan.launch(inputs)
        guard down.count == 2 else { return nil }
        return Qwen4ExpMoEDecodeFolds.combine(
            routed: down[1], scores: scores, sharedGate: gate, shared: down[0],
            outputShape: [rows, 2048])
    }

    // MARK: - Preparation

    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        lock.withLock {
            selected.removeAll()
            singleDedupTailPlans.removeAll()
        }
        Qwen4ExpExpertFront.clearSingleDedupPlans()
        guard allowed, layers.count >= 3, Device.defaultDevice().deviceType == .gpu,
            Folds.isEnabled, Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routerFoldOverride ?? Folds.routerFoldEnabled,
            Folds.routedOverride ?? Folds.routedEnabled, Folds.moeRowsAdjacent(multirow: false),
            Qwen4ExpFusedRouter.isEnabled
        else { return }
        let blocks = [layers[0].mlp, layers[layers.count / 2].mlp, layers[layers.count - 1].mlp]
        for rows in 2 ... 4 {
            let plan = try? withError { _ in try select(blocks, rows: rows) }
            lock.withLock { selected[rows] = plan }
            let name = plan?.method.rawValue ?? "stock"
            let message = "[qwen4-expert-tail] rows=\(rows) selected \(name)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
        prepareSingleDedupMoE(blocks)
    }

    /// Realistic single-window overlap logits matching real text's cross-token
    /// duplication rate (~19 % for W=2, ~28 % for W=3, ~31 % for W=4).
    private static func realisticSingleLogits(rows: Int, layerOffset: Int) -> MLXArray {
        var scores = [Float](repeating: 0, count: rows * 256)
        func eid(_ idx: Int) -> Int { (idx * 37 + layerOffset * 7) & 255 }
        func set(_ tok: Int, _ slot: Int, _ idx: Int) {
            scores[tok * 256 + eid(idx)] = 8.0 - Float(slot) * 0.5 + Float(tok) * 0.01
        }
        var next = 0
        switch rows {
        case 2:
            // 3 experts x 2 tokens + 10 experts x 1 token = 13 unique / 16 slots (19% dupes)
            for s in 0 ..< 3 {
                set(0, s, next); set(1, s, next); next += 1
            }
            for s in 3 ..< 8 {
                for t in 0 ..< 2 { set(t, s, next); next += 1 }
            }
        case 3:
            // 2 experts x 3 + 3 experts x 2 + 12 experts x 1 = 17 unique / 24 slots (29% dupes)
            for s in 0 ..< 2 {
                for t in 0 ..< 3 { set(t, s, next) }; next += 1
            }
            set(0, 2, next); set(1, 2, next); next += 1
            set(1, 3, next); set(2, 2, next); next += 1
            set(0, 3, next); set(2, 3, next); next += 1
            for s in 4 ..< 8 {
                for t in 0 ..< 3 { set(t, s, next); next += 1 }
            }
        default:
            // W=4: 1x4 + 2x3 + 4x2 + 14x1 = 21 unique / 32 slots (34% dupes)
            for t in 0 ..< 4 { set(t, 0, next) }; next += 1
            for t in 0 ..< 3 { set(t, 1, next) }; next += 1
            set(3, 1, next); set(0, 2, next); set(1, 2, next); next += 1
            set(2, 2, next); set(3, 2, next); next += 1
            set(0, 3, next); set(1, 3, next); next += 1
            set(2, 3, next); set(3, 3, next); next += 1
            set(0, 4, next); set(2, 4, next); next += 1
            set(1, 4, next); next += 1
            set(3, 4, next); next += 1
            for s in 5 ..< 8 {
                for t in 0 ..< 4 { set(t, s, next); next += 1 }
            }
        }
        return MLXArray(scores).reshaped(rows, 256).asType(.bfloat16)
    }

    /// Bit-check and race single-window deduplicated MoE (route + front + 2-launch
    /// tail sharing `(u_info, u_ranks, u_count)`) against incumbent `oneGroup` +
    /// `parallelR2` for `W = 2, 3, 4`.
    private static func prepareSingleDedupMoE(_ blocks: [Qwen35SparseMoeBlock]) {
        defer { Qwen4ExpExpertFront.clearSingleDedupMeta() }
        typealias Folds = Qwen4ExpMoEDecodeFolds
        guard Qwen4ExpExpertFront.singleDedupEnabled, Qwen4ExpExpertFront.lanesEnabled,
            Qwen4ExpExpertFront.bandFolded, Qwen4ExpExpertFront.oneGroup,
            Qwen4ExpLaneSums.on("front"), Qwen4ExpLaneSums.on("tail"), blocks.count == 3
        else { return }
        for rows in 2 ... 4 {
            guard pick(rows: rows) == nil,
                Qwen4ExpSmallRows.frontShape(rows: rows) == nil,
                Qwen4ExpSmallRows.tailShape(rows: rows) == nil,
                let incumbentTail = lock.withLock({ selected[rows] }), !incumbentTail.packed,
                let routeLaunch = Qwen4ExpExpertFront.singleDedupRouteLaunch(rows: rows),
                let frontLaunch = Qwen4ExpExpertFront.singleDedupFrontLaunch(rows: rows),
                let tailLaunches = singleDedupTailLaunches(rows: rows)
            else { continue }
            let tailPlan = SingleDedupTailPlan(
                routed: tailLaunches.routed, combine: tailLaunches.combine, stream: .default)
            let won: Bool = (try? withError { error -> Bool in
                struct LayerCase {
                    let g: Packed; let u: Packed; let l: Packed
                    let rGateUp: Packed; let tail: Qwen4ExpExpertTail
                    let x: MLXArray; let overlapLogits: MLXArray
                }
                var cases = [LayerCase]()
                func runDedupBlock(_ c: LayerCase, _ x: MLXArray, _ logits: MLXArray)
                    -> (front: [MLXArray], y: MLXArray)?
                {
                    let picked = routeLaunch([logits.reshaped(rows, 256)])
                    guard picked.count == 5 else { return nil }
                    let f = frontLaunch([
                        x, c.g.weight, c.g.scales, c.g.biases, c.u.weight, c.u.scales, c.u.biases,
                        c.l.weight, c.l.scales, c.l.biases,
                        c.rGateUp.weight, c.rGateUp.scales, c.rGateUp.biases,
                        picked[2], picked[3], picked[4],
                    ])
                    guard f.count == 3,
                        let y = c.tail.runDedup(
                            tailPlan, f[0], f[2], picked[1], f[1],
                            picked[2], picked[3], picked[4])
                    else { return nil }
                    return ([f[0], f[1], f[2], picked[0], picked[1]], y)
                }
                func runIncumbentBlock(_ c: LayerCase, _ x: MLXArray, _ logits: MLXArray)
                    -> (front: [MLXArray], y: MLXArray)?
                {
                    let f = Qwen4ExpExpertFront.runSingleFrontIncumbent(
                        x, c.g, c.u, c.l, c.rGateUp, logits: logits)
                    guard f.count == 5,
                        let y = c.tail.run(incumbentTail, f[0], f[2], f[3], f[4], f[1])
                    else { return nil }
                    return (f, y)
                }

                for (i, block) in blocks.enumerated() {
                    guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                        let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: rows),
                        let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: rows),
                        let l = Folds.qmvPacking(block.sharedExpertGate, rows: rows),
                        let down = Folds.qmvPacking(block.sharedExpert.downProj, rows: rows),
                        let banks = block.switchMLP.qwen4DecodeBanks(
                            MLXArray.zeros([rows, 8], dtype: .uint32)),
                        g.bits == 8, g.groupSize == 128, g.weight.shape == [512, 512],
                        u.bits == 8, u.groupSize == 128, u.weight.shape == [512, 512],
                        l.bits == 8, l.groupSize == 64, l.weight.shape == [1, 512],
                        banks.gateUp.bits == 4, banks.gateUp.groupSize == 64,
                        banks.gateUp.weight.shape == [256, 1024, 256]
                    else { return false }
                    let tailProb = Self(shared: down, routed: banks.down, rows: rows)
                    guard tailProb.validBanks else { return false }
                    let overlapLogits = realisticSingleLogits(rows: rows, layerOffset: i)
                    for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                        let key = MLXRandom.key(UInt64(0x5344_0000 + rows * 64 + i * 8 + j))
                        let x = (MLXRandom.normal([1, rows, 2048], key: key) * factor)
                            .asType(.bfloat16)
                        guard let projected = Qwen4ExpRouterGEMV.apply(block.gate, x) else {
                            return false
                        }
                        let c = LayerCase(
                            g: g, u: u, l: l, rGateUp: banks.gateUp, tail: tailProb,
                            x: x, overlapLogits: overlapLogits)
                        var routeCases = [projected.reshaped(rows, 256)]
                        if j == 0 {
                            routeCases.append(overlapLogits)
                            cases.append(c)
                        }
                        if i == 0, j == 0 {
                            // Ties (all tokens pick identical experts) + mixed shared/disjoint.
                            var ties = [Float](repeating: 0, count: rows * 256)
                            ties[0] = 0.001
                            routeCases.append(MLXArray(ties).reshaped(rows, 256).asType(.bfloat16))
                            var shared = [Float](repeating: 0, count: rows * 256)
                            for t in 0 ..< rows {
                                for s in 0 ..< 8 {
                                    let id = s < 4 ? [0, 255, 1, 254][s] : 8 * t + s
                                    shared[t * 256 + id] = 4 + Float((s + 3 * t) % 8) * 0.5
                                }
                            }
                            routeCases.append(MLXArray(shared).reshaped(rows, 256).asType(.bfloat16))
                        }
                        for logits in routeCases {
                            guard let want = runIncumbentBlock(c, x, logits),
                                let got = runDedupBlock(c, x, logits)
                            else { return false }
                            try error.check()
                            guard try Qwen4ExpExpertFront.matches(
                                want.front + [want.y], got.front + [got.y])
                            else { return false }
                        }
                    }
                }
                guard cases.count == 3 else { return false }
                // Isolate each routed slot k=0..7 and shared-only on layer 0 tail.
                let c0 = cases[0]
                let picked0 = routeLaunch([c0.overlapLogits])
                guard picked0.count == 5 else { return false }
                let syn = inputs(rows: rows, common: 8)
                for k in 0 ... 8 {
                    var weights = [Float](repeating: 0, count: rows * 8)
                    var xs = syn[0]
                    var gate = syn[4]
                    if k < 8 {
                        for t in 0 ..< rows { weights[t * 8 + k] = 1 }
                        xs = MLXArray.zeros([1, rows, 512], dtype: .bfloat16)
                    } else {
                        gate = MLXArray([Float](repeating: 32, count: rows))
                            .reshaped(1, rows, 1).asType(.bfloat16)
                    }
                    let sc = MLXArray(weights).reshaped(rows, 8).asType(.bfloat16)
                    guard let wantY = c0.tail.run(incumbentTail, xs, syn[1], picked0[0], sc, gate),
                        let gotY = c0.tail.runDedup(
                            tailPlan, xs, syn[1], sc, gate, picked0[2], picked0[3], picked0[4])
                    else { return false }
                    try error.check()
                    guard try Qwen4ExpExpertFront.matches([wantY], [gotY]) else { return false }
                }
                guard try Qwen4ExpExpertFront.singleDedupContractionMatches(
                    rows: rows, frontLaunch, routeLaunch)
                else { return false }

                // Compiled trace replay bit-check (2 calls -> second replays cached graph).
                func makeCompiled(_ dedup: Bool, _ c: LayerCase) -> Run {
                    let body: Run = { a in
                        let res = dedup
                            ? runDedupBlock(c, a[0], a[1])
                            : runIncumbentBlock(c, a[0], a[1])
                        return res.map { [$0.y] } ?? []
                    }
                    return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], body) : body
                }
                let incRuns = cases.map { makeCompiled(false, $0) }
                let dedRuns = cases.map { makeCompiled(true, $0) }
                for (idx, c) in cases.enumerated() {
                    for _ in 0 ..< 2 {
                        let a = incRuns[idx]([c.x, c.overlapLogits])
                        let b = dedRuns[idx]([c.x, c.overlapLogits])
                        try error.check()
                        guard try Qwen4ExpExpertFront.matches(a, b) else { return false }
                    }
                }
                if Qwen4ExpExpertFront.singleDedupMode.force { return true }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "single dedup moe vs incumbent rows=\(rows)", outputs: 1,
                    timeGraphConstruction: false, trials: 12, cutoff: 0.99
                ) { alternative, i in
                    var out: MLXArray?
                    for step in 0 ..< 3 {
                        let idx = (i + step) % cases.count
                        let c = cases[idx]
                        let inX = out.map { c.x + ($0.reshaped(1, rows, 2048) - $0.reshaped(1, rows, 2048)) } ?? c.x
                        let y = (alternative ? dedRuns[idx] : incRuns[idx])([inX, c.overlapLogits])
                        guard let first = y.first else { return [] }
                        out = first
                    }
                    return out.map { [$0] } ?? []
                }
            }) ?? false
            if won {
                Qwen4ExpExpertFront.setSingleDedupPlan(rows: rows, route: routeLaunch, front: frontLaunch)
                lock.withLock { singleDedupTailPlans[rows] = tailPlan }
            }
            let message = "[qwen4-single-dedup-moe] rows=\(rows) \(won ? "selected" : "kept incumbent")\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
    }

    // The MoE normally replays a compiled graph. Time warmed traces on both
    // sides so the cost of constructing the stock launch cannot skew selection.
    private func runner(_ plan: Plan?) -> Run {
        let run: Run = { a in
            let y: MLXArray?
            if let plan {
                y = self.run(plan, a[0], a[1], a[2], a[3], a[4])
            } else {
                y = Qwen4ExpAffineQMV.tryMoETail(
                    sharedX: a[0], shared: shared, routedX: a[1], indices: a[2], routed: routed,
                    scores: a[3], gate: a[4], rows: rows, topK: 8, rowsAdjacent: true)
            }
            guard let y else { return [] }
            return [y]
        }
        return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
    }

    private static func select(_ blocks: [Qwen35SparseMoeBlock], rows: Int) throws -> Plan? {
        var problems = [Self]()
        var best = [Run]()
        var probes = [(bank: Int, args: [MLXArray], reference: MLXArray)]()
        for (i, block) in blocks.enumerated() {
            let args = inputs(rows: rows, common: [0, 2, 4][i])
            guard
                let shared = Qwen4ExpMoEDecodeFolds.qmvPacking(
                    block.sharedExpert.downProj, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(args[2])
            else { return nil }
            let problem = Self(shared: shared, routed: banks.down, rows: rows)
            guard problem.validBanks else { return nil }
            let run = problem.runner(nil)
            guard let reference = run(args).first else { return nil }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(reference)
            problems.append(problem)
            best.append(run)
            probes.append((i, args, reference))
        }

        // Check full overlap with rotated ranks and isolate each projection.
        // A rounding error on a lightly weighted slot can disappear in a mix.
        let overlap = inputs(rows: rows, common: 8)
        for k in -1 ... 8 {
            var args = overlap
            if k >= 0 {
                var weights = [Float](repeating: 0, count: rows * 8)
                if k < 8 {
                    for t in 0 ..< rows { weights[t * 8 + k] = 1 }
                    args[0] = MLXArray.zeros([1, rows, 512], dtype: .bfloat16)
                } else {
                    args[4] = MLXArray([Float](repeating: 32, count: rows))
                        .reshaped(1, rows, 1).asType(.bfloat16)
                }
                args[3] = MLXArray(weights).reshaped(rows, 8).asType(.bfloat16)
            }
            guard let reference = best[0](args).first else { return nil }
            try checkedEval(reference)
            probes.append((0, args, reference))
        }

        let forced = pick(rows: rows)
        let candidates: [Method] = forced.map { [$0] } ?? [.parallel, .split, .parallelR2, .balanced4]
        var winner: Plan?
        for method in candidates {
            let trial = try? withError { error -> (Plan, [Run])? in
                let plan = makePlan(method, rows: rows)
                try error.check()
                let runs = problems.map { $0.runner(plan) }
                for p in probes {
                    guard let result = runs[p.bank](p.args).first else { return nil }
                    try error.check()
                    try checkedEval(result)
                    guard Qwen4ExpPrefillMoE.sameBits(result, p.reference) else { return nil }
                }
                try error.check()
                let name = winner?.method.rawValue ?? "stock"
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert tail \(method.rawValue) vs \(name) rows=\(rows)", outputs: 1
                ) { useCandidate, i in
                    (useCandidate ? runs[i] : best[i])(probes[i].args)
                }
                try error.check()
                return faster || forced != nil ? (plan, runs) : nil
            }
            if let trial { (winner, best) = trial }
        }
        // Packed scales and biases (a switch, off by default): the schedule that
        // won, over the packed copy, taken on a bit match on every probe. No timing.
        if Qwen4ExpPackedScales.decodeEnabled, let won = winner,
            problems.allSatisfy({ Qwen4ExpPackedScales.bank(for: $0.routed.weight) != nil }),
            let plan = try? withError({ error -> Plan? in
                guard let made = makePackedPlan(won.method, rows: rows) else { return nil }
                try error.check()
                let runs = problems.map { $0.runner(made) }
                for p in probes {
                    for _ in 0 ..< 2 {
                        guard let result = runs[p.bank](p.args).first else { return nil }
                        try error.check()
                        try checkedEval(result)
                        guard Qwen4ExpPrefillMoE.sameBits(result, p.reference) else { return nil }
                    }
                }
                return made
            })
        {
            return plan
        }
        // An opt-in shape for two or three rows (`Qwen4ExpSmallRows`): every probe
        // above, bit for bit, and no trial.
        if forced == nil, let shape = Qwen4ExpSmallRows.tailShape(rows: rows) {
            var other: Plan?
            if let launch = smallLaunch(rows: rows, shape: shape) {
                let plan = Plan(method: .parallelR2, compact: nil, launch: launch, stream: .default)
                let same = Qwen4ExpSmallRows.passes {
                    let runs = problems.map { $0.runner(plan) }
                    for p in probes {
                        guard let y = runs[p.bank](p.args).first,
                            try Qwen4ExpSmallRows.same([y], [p.reference])
                        else { return false }
                    }
                    return true
                }
                if same { other = plan }
            }
            Qwen4ExpSmallRows.report(
                "expert tail rows=\(rows) \(shape.rows)x\(shape.tokens)", other != nil)
            if let other { return other }
        }
        return winner
    }

    /// `.parallelR2` with R output rows a threadgroup, for one row of the window or
    /// for all of them side by side: nine SIMD groups a row, each row its own
    /// products. The inputs and the output of `.parallelR2`.
    private static func smallLaunch(rows: Int, shape: (rows: Int, tokens: Int))
        -> MLXFast.MLXFastKernel.Launch?
    {
        guard Qwen4ExpLaneSums.on("tail") else { return nil }
        let tokens = shape.tokens
        var source = parallelLaneSource
        let edits = [
            (
                "const uint t = threadgroup_position_in_grid.y;",
                "const uint t = threadgroup_position_in_grid.y * \(tokens) + simdgroup_index_in_threadgroup / 9;"
            ),
            (
                "const uint sg = simdgroup_index_in_threadgroup;",
                "const uint sg = simdgroup_index_in_threadgroup % 9;"
            ),
            (
                "threadgroup T products[8 * R];",
                """
                threadgroup T all_products[\(tokens) * 8 * R];
                  threadgroup T* products = all_products + (t % \(tokens)) * 8 * R;
                """
            ),
        ]
        for (old, new) in edits {
            guard source.components(separatedBy: old).count == 2 else { return nil }
            source = source.replacingOccurrences(of: old, with: new)
        }
        return MLXFast.metalKernel(
            name: "qwen4_tail_small_r\(shape.rows)_t\(tokens)",
            inputNames: names + ["scores", "gate"], outputNames: ["y"], source: source,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + Qwen4ExpLaneSums.header + "\n"
                + downLaneHeader,
            ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("R", shape.rows)],
            grid: (32, 9 * rows, 2048 / shape.rows), threadGroup: (32, 9 * tokens, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
    }

    // Synthetic rows, real banks. Cover disjoint and overlapping expert sets
    // at varying ranks, including the first and last expert. No router work.
    private static func inputs(rows: Int, common: Int) -> [MLXArray] {
        let seed = UInt64(0x5441_494C + 64 * rows + common)
        var ids = [UInt32]()
        var scores = [Float]()
        for t in 0 ..< rows {
            for k in 0 ..< 8 {
                let rank = (k + t * 3) % 8
                let expert = rank < common ? 255 - rank : ((t * 8 + rank) * 37) % 241
                ids.append(UInt32(expert))
                scores.append(Float(k + 1) / 36)
            }
        }
        return [
            MLXRandom.normal([1, rows, 512], key: MLXRandom.key(seed)).asType(.bfloat16),
            MLXRandom.normal([rows * 8, 512], key: MLXRandom.key(seed + 1)).asType(.bfloat16),
            MLXArray(ids).reshaped(rows, 8), MLXArray(scores).reshaped(rows, 8).asType(.bfloat16),
            MLXRandom.normal([1, rows, 1], key: MLXRandom.key(seed + 2)).asType(.bfloat16),
        ]
    }

    // MARK: - Kernels

    private static let names = ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r"]
    private static let dedupNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "u_expert", "u_slot_mask", "u_count",
        "w_r", "s_r", "b_r",
    ]
    private static let balanced: MLXFast.MLXFastKernel = {
        let laneSum = Qwen4ExpLaneSums.on("tail")
        if laneSum { Qwen4ExpLaneSums.report("qwen4_tail_balanced_packed_parallel", applied: true) }
        return MLXFast.metalKernel(
            name: "qwen4_tail_balanced_packed_parallel", inputNames: names + ["scores", "gate"],
            outputNames: ["y"],
            source: laneSum ? balancedLaneSource : balancedSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader
                + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader),
            ensureRowContiguous: true)
    }()
    private static let parallel: MLXFast.MLXFastKernel = {
        let laneSum = Qwen4ExpLaneSums.on("tail")
        if laneSum { Qwen4ExpLaneSums.report("qwen4_tail_packed_parallel", applied: true) }
        return MLXFast.metalKernel(
            name: "qwen4_tail_packed_parallel", inputNames: names + ["scores", "gate"],
            outputNames: ["y"],
            source: laneSum ? parallelLaneSource : parallelSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader
                + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader),
            ensureRowContiguous: true)
    }()
    private static let packedNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "p_r", "n_r", "t_r", "q_r", "scores", "gate",
    ]

    /// `src` with the routed down call reading `p_r`, `n_r`, `t_r`, `q_r` in place of
    /// `s_r`, `b_r`; nil unless exactly one routed call is found.
    private static func packedTailSource(_ src: String) -> String? {
        let calls = [
            (
                "tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);",
                "tail_down_sb20<T, R>(xr + slot * 512, w_r, p_r, n_r, t_r, q_r, first, lane, &quad);"
            ),
            (
                "tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);",
                "tail_down_lane_sb20<T, R>(xr + slot * 512, w_r, p_r, n_r, t_r, q_r, first, lane);"
            ),
        ]
        for (old, new) in calls where src.components(separatedBy: old).count == 2 {
            return src.replacingOccurrences(of: old, with: new)
        }
        return nil
    }

    private static func packedHeader(laneSum: Bool) -> String {
        Qwen4ExpMoEFrontDedup.frontDedupHeader
            + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader)
            + "\n" + Qwen4ExpPackedScales.header + "\n"
            + (laneSum ? Qwen4ExpPackedScales.tailLaneHeader : Qwen4ExpPackedScales.tailHeader)
    }

    private static func packedKernel(source: String, name: String, outputs: [String])
        -> MLXFast.MLXFastKernel?
    {
        guard let text = packedTailSource(source) else { return nil }
        return MLXFast.metalKernel(
            name: name, inputNames: packedNames, outputNames: outputs, source: text,
            header: packedHeader(laneSum: Qwen4ExpLaneSums.on("tail")), ensureRowContiguous: true)
    }
    private static let packedParallel = packedKernel(
        source: Qwen4ExpLaneSums.on("tail") ? parallelLaneSource : parallelSource,
        name: "qwen4_tail_packed_parallel_sb20", outputs: ["y"])
    private static let packedBalanced = packedKernel(
        source: Qwen4ExpLaneSums.on("tail") ? balancedLaneSource : balancedSource,
        name: "qwen4_tail_balanced_packed_parallel_sb20", outputs: ["y"])

    private static let split = MLXFast.metalKernel(
        name: "qwen4_tail_packed_split", inputNames: names,
        outputNames: ["ys", "yr"], source: splitSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)
    private static let compactKernel = MLXFast.metalKernel(
        name: "qwen4_moe_tail_compact", inputNames: ["idx"],
        outputNames: ["u_expert", "u_slot_mask", "u_count"], source: compactSource,
        header: "using namespace metal;\n", ensureRowContiguous: true)
    private static let dedupKernel = MLXFast.metalKernel(
        name: "qwen4_moe_tail_dedup", inputNames: dedupNames,
        outputNames: ["ys", "yr"], source: dedupSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)

    /// spariev (dd7e51a1): the tail of two windows takes the `.balanced4` schedule whatever won for
    /// one window: on an M5 Max it was 1 % faster on copied text for eight rows
    /// and slower for four. `DARKBLOOM_QWEN4_MTP_PAIR_TAIL_BALANCED=0` follows
    /// the four-row choice.
    private static let pairBalanced =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_TAIL_BALANCED")

    /// `.parallelR2` or `.balanced4` over the eight rows of two windows, one output a window.
    /// `packed`: the routed down bank from the packed copy
    /// (`DARKBLOOM_QWEN4_PACKED_SCALES_JOINT`), the same schedule.
    static func pairedWindowsLaunch(packed: Bool = false) -> MLXFast.MLXFastKernel.Launch? {
        guard allowed, let method = lock.withLock({ selected[4]?.method }),
            method == .parallelR2 || method == .balanced4
        else { return nil }
        let laneSum = Qwen4ExpLaneSums.on("tail")
        let balancedForm = method == .balanced4 || pairBalanced
        let store = balancedForm ? "y[t * N + n + channel] = " : "y[t * N + n + lane] = "
        var src =
            balancedForm
            ? (laneSum ? balancedLaneSource : balancedSource)
            : (laneSum ? parallelLaneSource : parallelSource)
        var inputs = names + ["scores", "gate"]
        var hdr = Qwen4ExpMoEFrontDedup.frontDedupHeader
            + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader)
        if packed {
            guard let rewritten = packedTailSource(src) else { return nil }
            src = rewritten
            inputs = packedNames
            hdr = packedHeader(laneSum: laneSum)
        }
        guard src.components(separatedBy: store).count == 2 else { return nil }
        let kernel = MLXFast.metalKernel(
            name: (balancedForm ? "qwen4_tail_paired_balanced4" : "qwen4_tail_paired_windows")
                + (packed ? "_sb20" : ""),
            inputNames: inputs, outputNames: ["y", "y2"],
            source: src.replacingOccurrences(
                of: store,
                with: balancedForm
                    ? "(t < 4u ? y : y2)[(t % 4u) * N + n + channel] = "
                    : "(t < 4u ? y : y2)[(t % 4u) * N + n + lane] = "),
            header: hdr, ensureRowContiguous: true)
        if balancedForm {
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4)],
                grid: (32, 10 * 8, 512), threadGroup: (32, 10, 1),
                outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
        }
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("R", 2)],
            grid: (32, 9 * 8, 1024), threadGroup: (32, 9, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
    }

    /// 2-launch, zero-compact deduplicated 8-row paired tail consuming
    /// `(u_info, u_ranks, u_count)` from `pairedDedupRoute`:
    /// - Launch 1 (`qwen4_tail_dedup_routed`, R=4, 4 SGs/TG): loads each unique
    ///   routed `down_proj` ONCE across all active tokens, writes L2-resident
    ///   score-weighted `yr [64, 2048]` BF16 (256 KB).
    /// - Launch 2 (`qwen4_tail_paired_shared_combine`, R=2, 4 SGs/TG): loads
    ///   shared `down_proj` ONCE across all 8 tokens, sums L2-resident `yr` in
    ///   exact `k=0..7` BF16 order + `sigmoid(gate) * shared` -> `(y, y2)`.
    static func pairedDedupTailLaunches()
        -> (routed: MLXFast.MLXFastKernel.Launch, combine: MLXFast.MLXFastKernel.Launch)?
    {
        guard allowed, pairDedupTailEnabled, Qwen4ExpLaneSums.on("tail") else { return nil }
        let routed = dedupTailRoutedKernel.prepare(
            template: [("T", DType.bfloat16), ("R", 4)],
            grid: (32, 4 * 128, 64), threadGroup: (32, 4, 1),
            outputShapes: [[64, 2048]], outputDTypes: [.bfloat16])
        let combine = pairedDedupSharedCombineKernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 4, 256), threadGroup: (32, 4, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
        return (routed, combine)
    }

    /// 2-launch, zero-compact deduplicated single-window tail (`W = 2, 3, 4`).
    private static func singleDedupTailLaunches(rows: Int) -> (routed: Launch, combine: Launch)? {
        guard (2 ... 4).contains(rows), allowed, Qwen4ExpLaneSums.on("tail") else { return nil }
        let maxUnique = rows * 8
        let routed = dedupTailRoutedKernel.prepare(
            template: [("T", DType.bfloat16), ("R", 4)],
            grid: (32, 4 * 128, maxUnique), threadGroup: (32, 4, 1),
            outputShapes: [[maxUnique, 2048]], outputDTypes: [.bfloat16])
        let combine = singleDedupSharedCombineKernel.prepare(
            template: [("T", DType.bfloat16), ("W", rows)],
            grid: (32, 4, 256), threadGroup: (32, 4, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        return (routed, combine)
    }

    private static let tailVecHelpers = """
        template <typename T>
        inline float tail_load8(const device T* x, thread float* xt) {
          float sum = 0.0f;
          const device packed_ushort4* xa = (const device packed_ushort4*)x;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 2; ++j) {
            const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[j])));
            sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
            xt[4 * j] = vx[0]; xt[4 * j + 1] = vx[1]; xt[4 * j + 2] = vx[2]; xt[4 * j + 3] = vx[3];
          }
          return sum;
        }

        inline float tail_qdot8(
            const thread uint2& packed, const thread float* xt, float scale, float bias, float sum) {
          const half4 lo = half4(as_type<uchar4>(packed.x));
          const half4 hi = half4(as_type<uchar4>(packed.y));
          float accum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) accum += xt[i] * float(lo[i]);
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) accum += xt[4 + i] * float(hi[i]);
          return scale * accum + sum * bias;
        }
        """

    private static let dedupTailHeader: String =
        Qwen4ExpMagicDecode.define + "\n"
        + Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n"
        + Qwen4ExpLaneSums.header + "\n"
        + "static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2, \"align\");\n"
        + tailVecHelpers

    private static let dedupTailRoutedKernel = MLXFast.metalKernel(
        name: "qwen4_tail_dedup_routed",
        inputNames: ["xr", "w_r", "s_r", "b_r", "scores", "u_info", "u_ranks", "u_count"],
        outputNames: ["yr"], source: dedupTailRoutedSource, header: dedupTailHeader,
        ensureRowContiguous: true)

    private static let pairedDedupSharedCombineKernel = MLXFast.metalKernel(
        name: "qwen4_tail_paired_shared_combine",
        inputNames: ["xs", "w_s", "s_s", "b_s", "yr", "gate"],
        outputNames: ["y", "y2"], source: dedupSharedCombineSource(paired: true),
        header: dedupTailHeader, ensureRowContiguous: true)

    private static let singleDedupSharedCombineKernel = MLXFast.metalKernel(
        name: "qwen4_tail_single_dedup_shared_combine",
        inputNames: ["xs", "w_s", "s_s", "b_s", "yr", "gate"],
        outputNames: ["y"], source: dedupSharedCombineSource(paired: false),
        header: dedupTailHeader, ensureRowContiguous: true)

    private static let dedupTailRoutedSource = """
        const uint u = threadgroup_position_in_grid.z;
        if (u >= u_count[0]) { return; }
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint n = (threadgroup_position_in_grid.y * 4u + sg) * uint(R);
        const uint info = u_info[u], first = (info & 0xFFu) * 2048u + n, ranks = u_ranks[u];
        uint mask = (info >> 8u) & 0xFFu;
        uint2 words[R]; T sc[R], bs[R];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < uint(R); ++r) {
          const uint p = (first + r) * 64u + lane * 2u, g = (first + r) * 8u + (lane >> 2);
          words[r] = uint2(*(const device packed_uint2*)(w_r + p));
          sc[r] = s_r[g]; bs[r] = b_r[g];
        }
        while (mask != 0u) {
          const uint t = ctz(mask); mask &= mask - 1u;
          const uint slot = t * 8u + ((ranks >> (4u * t)) & 0xFu);
          const device packed_ushort4* xa = (const device packed_ushort4*)(xr + slot * 512u + lane * 16u);
          float sum = 0.0f, accum[R] = {};
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 4; ++j) {
            const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[j]));
            const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
            sum += float(s4);
            const float x0 = float(vx[0]), x1 = float(vx[1]) / 16.0f, x2 = float(vx[2]) / 256.0f, x3 = float(vx[3]) / 4096.0f;
            const uint sh = uint(j & 1) * 16u;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(R); ++r) {
              const uint wj = ((j < 2) ? words[r].x : words[r].y) >> sh;
        #if QWEN4_MAGIC_DECODE
              accum[r] += (x0 * qwen4_magic_u(wj & 0x000fu) + x1 * qwen4_magic_u(wj & 0x00f0u)
                         + x2 * qwen4_magic_u(wj & 0x0f00u) + x3 * qwen4_magic_u(wj & 0xf000u));
        #else
              accum[r] += (x0 * (wj & 0x000fu) + x1 * (wj & 0x00f0u) + x2 * (wj & 0x0f00u) + x3 * (wj & 0xf000u));
        #endif
            }
          }
          float acc[R];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < uint(R); ++r) { acc[r] = float(sc[r]) * accum[r] + sum * float(bs[r]); }
          const T val = T(qwen4_lane_sum<R>(acc, lane));
          if (lane < uint(R)) { yr[slot * 2048u + n + lane] = T(float(val) * float(scores[slot])); }
        }
        """

    private static func dedupSharedCombineSource(paired: Bool) -> String {
        let rowsExpr = paired ? "8" : "W"
        let lsExpr = paired ? "16" : "(W <= 2) ? 4 : 8"
        let unrollT = paired ? "#pragma clang loop unroll(disable)" : "_Pragma(\"clang loop unroll(full)\")"
        let store = paired ? "(t < 4u ? y : y2)[(t & 3u) * 2048u + col_n]" : "y[t * 2048u + col_n]"
        return """
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint n = (threadgroup_position_in_grid.z * 4u + sg) * 2u;
        float acc[\(rowsExpr)][2] = {};
        #pragma clang loop unroll(disable)
        for (uint col = 0; col < 512u; col += 256u) {
          uint2 pw[2]; T sc[2], bs[2];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < 2u; ++r) {
            const uint p = (n + r) * 128u + (col >> 2) + lane * 2u;
            const uint g = (n + r) * 4u + ((col + lane * 8u) >> 7);
            pw[r] = uint2(*(const device packed_uint2*)(w_s + p));
            sc[r] = s_s[g]; bs[r] = b_s[g];
          }
          \(unrollT)
          for (uint t = 0; t < uint(\(rowsExpr)); ++t) {
            float xv[8];
            const float sum = tail_load8<T>(xs + t * 512u + col + lane * 8u, xv);
            acc[t][0] += tail_qdot8(pw[0], xv, float(sc[0]), float(bs[0]), sum);
            acc[t][1] += tail_qdot8(pw[1], xv, float(sc[1]), float(bs[1]), sum);
          }
        }
        constexpr int LS = \(lsExpr);
        float flat[LS] = {};
        _Pragma("clang loop unroll(full)")
        for (uint t = 0; t < uint(\(rowsExpr)); ++t) { flat[t * 2u] = acc[t][0]; flat[t * 2u + 1u] = acc[t][1]; }
        const T sv = T(qwen4_lane_sum<LS>(flat, lane));
        if (lane < uint(\(rowsExpr) * 2)) {
          const uint t = lane >> 1, col_n = n + (lane & 1u);
          T racc = T(0.0f);
          _Pragma("clang loop unroll(full)")
          for (uint k = 0; k < 8u; ++k) { racc = T(float(racc) + float(yr[(t * 8u + k) * 2048u + col_n])); }
          \(store) = racc + DedupSharedSigmoid()(gate[t]) * sv;
        }
        """
    }

    private static func makePackedPlan(_ method: Method, rows: Int) -> Plan? {
        let launch: Launch
        switch method {
        case .balanced4:
            guard let kernel = packedBalanced else { return nil }
            launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallel, .parallelR2:
            guard let kernel = packedParallel else { return nil }
            let r = method == .parallelR2 ? 2 : 4
            launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", r)],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        default:
            return nil
        }
        return Plan(method: method, compact: nil, launch: launch, stream: .default, packed: true)
    }

    private static func makePlan(_ method: Method, rows: Int) -> Plan {
        var compact: Launch?
        let launch: Launch
        switch method {
        case .balanced4:
            launch = balanced.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallel, .parallelR2:
            let r = method == .parallelR2 ? 2 : 4
            launch = parallel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", r)],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .split, .splitR2:
            let r = method == .splitR2 ? 2 : 4
            launch = split.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r)],
                grid: (32, 2 * (1 + 8 * rows), 2048 / (2 * r)), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 2048], [rows, 8, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        case .dedup4, .dedup2:
            let r = method == .dedup2 ? 2 : 4
            compact = compactKernel.prepare(
                template: [("W", rows)],
                grid: (32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows * 8], [rows * 8], [1]],
                outputDTypes: [.uint32, .uint32, .uint32])
            launch = dedupKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r)],
                grid: (32, 2 * (1 + 8 * rows), 2048 / (2 * r)), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 2048], [rows, 8, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        }
        return Plan(method: method, compact: compact, launch: launch, stream: .default)
    }

    // Two packed words per lane. Reuse dec6306d's exact QMV helpers for both
    // projections. In particular the 4-bit down path keeps four-term BF16
    // sums before widening, unlike the routed gate/up projection.
    private static let downHeader = Qwen4ExpMagicDecode.define + """
        static_assert(alignof(packed_uint2) == 4, "packed weights need scalar alignment");

        #if QWEN4_MAGIC_DECODE
        // `dedup_qmv_qdot_bytes<16, 4>`: the same four 16-bit words (little endian, as
        // the byte form built them), masks, products and sums; the decode is exact
        // (`qwen4_magic_u`) and the words are not rebuilt from bytes.
        inline float tail_qdot4(
            const thread uint2& packed, const thread float* xt, float scale, float bias,
            float sum) {
          const ushort4 ws = as_type<ushort4>(packed);
          float accum = 0.0f;
          for (int i = 0; i < 4; ++i) {
            accum +=
                (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                 + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                 + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                 + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
          }
          return scale * accum + sum * bias;
        }
        #endif

        template <typename T, int BITS, int ROWS, int R>
        inline void tail_down(
            const device T* x, const device uint* w, const device T* scales,
            const device T* biases, uint first, uint lane, thread vec<T, R>* out) {
          constexpr int VPT = 64 / BITS;
          constexpr int GS = BITS == 4 ? 64 : 128;
          float acc[ROWS][R] = {};
          #pragma unroll
          for (uint col = 0; col < 512; col += 32 * VPT) {
            uint2 words[R];
            float s[R], b[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
              const uint p = (first + r) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
              const uint g = (first + r) * (512 / GS) + (col + lane * VPT) / GS;
              words[r] = uint2(*(const device packed_uint2*)(w + p));
              s[r] = float(scales[g]);
              b[r] = float(biases[g]);
            }
            #pragma unroll
            for (uint t = 0; t < ROWS; ++t) {
              float xv[VPT];
              const float sum = dedup_qmv_load_vector<T, VPT, BITS>(
                  x + t * 512 + col + lane * VPT, xv);
              #pragma unroll
              for (uint r = 0; r < R; ++r) {
        #if QWEN4_MAGIC_DECODE
                if constexpr (BITS == 4) {
                  acc[t][r] += tail_qdot4(words[r], xv, s[r], b[r], sum);
                } else {
                  acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                      (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
                }
        #else
                acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                    (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
        #endif
              }
            }
          }
          #pragma unroll
          for (uint t = 0; t < ROWS; ++t) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) out[t][r] = T(simd_sum(acc[t][r]));
          }
        }
        """

    private static let downLaneHeader: String = {
        let base = Qwen4ExpMagicDecode.define + """
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                          "packed loads need scalar alignment");

            #if QWEN4_MAGIC_DECODE
            // `dedup_qmv_qdot_bytes<16, 4>`: the same four 16-bit words (little endian, as
            // the byte form built them), masks, products and sums; the decode is exact
            // (`qwen4_magic_u`) and the words are not rebuilt from bytes.
            inline float tail_qdot4(
                const thread uint2& packed, const thread float* xt, float scale, float bias,
                float sum) {
              const ushort4 ws = as_type<ushort4>(packed);
              float accum = 0.0f;
              for (int i = 0; i < 4; ++i) {
                accum +=
                    (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                     + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                     + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                     + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
              }
              return scale * accum + sum * bias;
            }
            #endif

            """
        guard tailVecEnabled else {
            return base + """
                template <typename T, int BITS, int R>
                inline T tail_down_lane(
                    const device T* x, const device uint* w, const device T* scales,
                    const device T* biases, uint first, uint lane) {
                  constexpr int VPT = 64 / BITS;
                  constexpr int GS = BITS == 4 ? 64 : 128;
                  float acc[R] = {};
                  #pragma unroll
                  for (uint col = 0; col < 512; col += 32 * VPT) {
                    uint2 words[R];
                    float s[R], b[R];
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                      const uint p = (first + r) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
                      const uint g = (first + r) * (512 / GS) + (col + lane * VPT) / GS;
                      words[r] = uint2(*(const device packed_uint2*)(w + p));
                      s[r] = float(scales[g]);
                      b[r] = float(biases[g]);
                    }
                    float xv[VPT];
                    const float sum = dedup_qmv_load_vector<T, VPT, BITS>(
                        x + col + lane * VPT, xv);
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                #if QWEN4_MAGIC_DECODE
                      if constexpr (BITS == 4) {
                        acc[r] += tail_qdot4(words[r], xv, s[r], b[r], sum);
                      } else {
                        acc[r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                            (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
                      }
                #else
                      acc[r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                          (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
                #endif
                    }
                  }
                  return T(qwen4_lane_sum<R>(acc, lane));
                }
                """
        }
        return base + tailVecHelpers + "\n" + """
            template <typename T, int BITS, int R>
            inline T tail_down_lane(
                const device T* x, const device uint* w, const device T* scales,
                const device T* biases, uint first, uint lane) {
              float acc[R] = {};
              if constexpr (BITS == 8) {
                #pragma clang loop unroll(disable)
                for (uint col = 0; col < 512u; col += 256u) {
                  uint2 words[R];
                  T s[R], b[R];
                  _Pragma("clang loop unroll(full)")
                  for (uint r = 0; r < uint(R); ++r) {
                    const uint p = (first + r) * 128u + (col >> 2) + lane * 2u;
                    const uint g = (first + r) * 4u + ((col + lane * 8u) >> 7);
                    words[r] = uint2(*(const device packed_uint2*)(w + p));
                    s[r] = scales[g];
                    b[r] = biases[g];
                  }
                  float xv[8];
                  const float sum = tail_load8<T>(x + col + lane * 8u, xv);
                  _Pragma("clang loop unroll(full)")
                  for (uint r = 0; r < uint(R); ++r) {
                    acc[r] += tail_qdot8(words[r], xv, float(s[r]), float(b[r]), sum);
                  }
                }
              } else {
                uint2 words[R];
                T s[R], b[R];
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < uint(R); ++r) {
                  const uint p = (first + r) * 64u + lane * 2u;
                  const uint g = (first + r) * 8u + (lane >> 2);
                  words[r] = uint2(*(const device packed_uint2*)(w + p));
                  s[r] = scales[g];
                  b[r] = biases[g];
                }
                const device packed_ushort4* xa = (const device packed_ushort4*)(x + lane * 16u);
                float sum = 0.0f;
                float accum[R] = {};
                #pragma clang loop unroll(disable)
                for (int j = 0; j < 4; ++j) {
                  const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[j]));
                  const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
                  sum += float(s4);
                  const float x0 = float(vx[0]);
                  const float x1 = float(vx[1]) / 16.0f;
                  const float x2 = float(vx[2]) / 256.0f;
                  const float x3 = float(vx[3]) / 4096.0f;
                  const uint sh = uint(j & 1) * 16u;
                  _Pragma("clang loop unroll(full)")
                  for (uint r = 0; r < uint(R); ++r) {
                    const uint wj = ((j < 2) ? words[r].x : words[r].y) >> sh;
            #if QWEN4_MAGIC_DECODE
                    accum[r] += (x0 * qwen4_magic_u(wj & 0x000fu)
                               + x1 * qwen4_magic_u(wj & 0x00f0u)
                               + x2 * qwen4_magic_u(wj & 0x0f00u)
                               + x3 * qwen4_magic_u(wj & 0xf000u));
            #else
                    accum[r] += (x0 * (wj & 0x000fu)
                               + x1 * (wj & 0x00f0u)
                               + x2 * (wj & 0x0f00u)
                               + x3 * (wj & 0xf000u));
            #endif
                  }
                }
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < uint(R); ++r) {
                  acc[r] = float(s[r]) * accum[r] + sum * float(b[r]);
                }
              }
              return T(qwen4_lane_sum<R>(acc, lane));
            }
            """
    }()

    private static let parallelLaneSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        T value;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          value = tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);
          if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
        } else {
          value = tail_down_lane<T, 8, R>(xs + t * 512, w_s, s_s, b_s, n, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < R) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * value;
          y[t * N + n + lane] = acc + weighted;
        }
        """

    private static let balancedLaneSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        T value;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          value = tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);
          if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
        } else {
          value = tail_down_lane<T, 8, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 8 && lane < 2) {
          const uint channel = 2 * (sg - 8) + lane;
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * value;
          y[t * N + n + channel] = acc + weighted;
        }
        """

    private static let balancedSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        vec<T, R> quad;
        vec<T, 2> sharedPair;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane < R) products[sg * R + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down<T, 8, 1, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane, &sharedPair);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 8 && lane < 2) {
          const uint channel = 2 * (sg - 8) + lane;
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * sharedPair[lane];
          y[t * N + n + channel] = acc + weighted;
        }
        """

    // Round and weight each routed result in its producing SIMD group. Only
    // those products cross the barrier. The shared group keeps its projection
    // in registers and performs the eight sequential BF16 additions.
    private static let parallelSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        vec<T, R> quad;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane < R) products[sg * R + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down<T, 8, 1, R>(xs + t * 512, w_s, s_s, b_s, n, lane, &quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < R) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * quad[lane];
          y[t * N + n + lane] = acc + weighted;
        }
        """

    // One shared task for all rows, then one independent task per routed
    // slot. Adjacent groups visit the same channel tile across the window.
    private static let splitSource = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * (2 * R)
            + simdgroup_index_in_threadgroup * R;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, R> shared[W];
          tail_down<T, 8, W, R>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, R>*)(ys + t * N + n) = shared[t];
          }
        } else {
          const uint slot = job - 1;
          const uint first = idx[slot] * N + n;
          vec<T, R> quad;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = quad;
        }
        """

    // Single-SIMD-group compaction of `idx [W, 8]` into unique experts + slot bitmasks.
    private static let compactSource = """
        constexpr uint total = W * 8;
        static_assert(total <= 32, "one lane per slot");
        const uint lane = thread_index_in_simdgroup;
        const uint e = lane < total ? idx[lane] : 0xFFFFFFFFu;
        uint mask = 0u;
        bool first = lane < total;
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < total; ++j) {
          const bool match = simd_shuffle(e, j) == e;
          first = first && !(match && uint(j) < lane);
          mask |= match ? (1u << uint(j)) : 0u;
        }
        const uint index = simd_prefix_exclusive_sum(uint(first));
        if (first) {
          u_expert[index] = e;
          u_slot_mask[index] = mask;
        }
        if (lane == 31u) {
          u_count[0] = index + uint(first);
        }
        """

    // Stream each unique routed expert's 4-bit w2 weights ONCE across all slots
    // in `u_slot_mask[u]` (K=512 fits in a single 32*16 lane tile).
    private static let dedupSource = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * (2 * R)
            + simdgroup_index_in_threadgroup * R;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, R> shared[W];
          tail_down<T, 8, W, R>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, R>*)(ys + t * N + n) = shared[t];
          }
          return;
        }
        const uint u = job - 1;
        if (u >= u_count[0]) return;
        const uint first = u_expert[u] * N + n;
        uint2 words[R];
        float s[R], b[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint p = (first + r) * 64 + lane * 2;
          const uint g = (first + r) * 8 + lane / 4;
          words[r] = uint2(*(const device packed_uint2*)(w_r + p));
          s[r] = float(s_r[g]);
          b[r] = float(b_r[g]);
        }
        uint mask = u_slot_mask[u];
        while (mask != 0u) {
          const uint slot = ctz(mask);
          mask &= mask - 1u;
          float xv[16];
          const float sum = dedup_qmv_load_vector<T, 16, 4>(
              xr + slot * 512 + lane * 16, xv);
          vec<T, R> out;
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            float acc = 0.0f;
        #if QWEN4_MAGIC_DECODE
            acc += tail_qdot4(words[r], xv, s[r], b[r], sum);
        #else
            acc += dedup_qmv_qdot_bytes<16, 4>(
                (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
        #endif
            out[r] = T(simd_sum(acc));
          }
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = out;
        }
        """
}
