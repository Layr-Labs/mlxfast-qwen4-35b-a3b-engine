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
        case parallel, split, parallelR2, splitR2, dedup4, dedup2, balanced4, tgpDedupR4, tgpDedupR2
    }

    private struct Plan {
        let method: Method
        let compact: Launch?
        let launch: Launch
        let stream: StreamOrDevice
        /// The routed down bank is read from the packed copy.
        var packed = false
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Plan]()
    private static let enabled =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_PACKED_TAIL")
        && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE")
        && Qwen4ExpAffineQMV.tailParallelEnabled

    /// Vectorized `packed_ushort4` activation loads, `half4` 8-bit shared decode
    /// and hoisted 2-block shared-expert loads in `tail_down_lane`. Bit-checked
    /// against `tryMoETail` at load. Kill: `DARKBLOOM_QWEN4_TAIL_VEC=0`.
    private static let tailVecEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_VEC")

    /// Single-launch TGP-combined deduplicated 8-row paired MoE tail (reads
    /// shared `down_proj` 1x and each unique routed expert `down_proj` 1x with
    /// zero intermediate DRAM buffer and zero 2nd launch).
    /// `DARKBLOOM_QWEN4_MTP_PAIR_TAIL_TGP=0` disables; `=force` forces after bit-check.
    static let pairTailTgpMode: (enabled: Bool, force: Bool) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_TAIL_TGP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return (true, true) }
        return (!["0", "false", "off", "no"].contains(raw ?? ""), false)
    }()

    /// Single-launch in-TG-compacted TGP-combined deduplicated tail for Pair 1
    /// (`W = 2, 3, 4`): compacts `idx [W, 8]` in 1 SG, reads shared `down_proj`
    /// 1x and each unique routed expert 1x, combines in TGP SRAM.
    /// `DARKBLOOM_QWEN4_SINGLE_TAIL_TGP=0` disables; `=force` forces after bit-check.
    private static let singleTailTgpMode: (enabled: Bool, force: Bool) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SINGLE_TAIL_TGP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return (true, true) }
        return (!["0", "false", "off", "no"].contains(raw ?? ""), false)
    }()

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
        guard (2 ... 4).contains(rows), let plan = Self.lock.withLock({ Self.selected[rows] }),
            Self.allowed, plan.stream == .default,
            validBanks, xs.dtype == .bfloat16, xs.shape == [1, rows, 512],
            front.routed.dtype == .bfloat16, front.routed.shape == [rows * 8, 512],
            front.ids.dtype == .uint32, front.ids.shape == [rows, 8],
            front.scores.dtype == .bfloat16, front.scores.shape == [rows, 8],
            front.gateLogit.dtype == .bfloat16, front.gateLogit.shape == [1, rows, 1]
        else { return nil }
        return run(plan, xs, front.routed, front.ids, front.scores, front.gateLogit)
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
        if plan.method == .parallel || plan.method == .parallelR2 || plan.method == .balanced4
            || plan.method == .tgpDedupR4 || plan.method == .tgpDedupR2
        {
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
        lock.withLock { selected.removeAll() }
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
        // Single-launch in-TG-compacted TGP-combined dedup tail for W = 2..4:
        // bit-checked on all 13 probes (common=0,2,4,8 + isolated k=0..7 + shared)
        // and load-raced against the winning incumbent (`parallelR2`).
        if forced == nil, singleTailTgpMode.enabled, Qwen4ExpLaneSums.on("tail") {
            for method in [Method.tgpDedupR4, .tgpDedupR2] {
                if singleTailTgpMode.force, winner?.method == .tgpDedupR4 { break }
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
                    if singleTailTgpMode.force { return (plan, runs) }
                    let name = winner?.method.rawValue ?? "stock"
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "expert tail \(method.rawValue) vs \(name) rows=\(rows)", outputs: 1,
                        timeGraphConstruction: false, trials: 16, cutoff: 0.99
                    ) { useCandidate, i in
                        (useCandidate ? runs[i] : best[i])(probes[i].args)
                    }
                    try error.check()
                    return faster ? (plan, runs) : nil
                }
                if let trial { (winner, best) = trial }
            }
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
                || method == .tgpDedupR4 || method == .tgpDedupR2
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

    /// Single-launch TGP-combined deduplicated 8-row paired tail:
    /// - `rowsPerSG == 4`: 10 SGs/TG (`sg=0..7` zigzag routed + `sg=8..9` shared 2 rows each),
    ///   512 TGs, 576 B TGP (3,172 B if `fromIds`), 51/47 GPR, 0 B spill on `applegpu_g17s`.
    /// - `rowsPerSG == 2`: 9 SGs/TG (`sg=0..7` zigzag routed + `sg=8` shared 2 rows),
    ///   1,024 TGs, 288 B TGP, 43 GPR, 0 B spill on `applegpu_g17s`.
    /// When `fromIds == false`, consumes `(u_info, u_ranks, u_count)` directly from
    /// `pairedDedupRoute` (zero extra launches, zero intermediate DRAM).
    static func pairedTgpDedupLaunch(
        rowsPerSG: Int, fromIds: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard allowed, pairTailTgpMode.enabled, Qwen4ExpLaneSums.on("tail"),
            rowsPerSG == 4 || rowsPerSG == 2, !(fromIds && rowsPerSG != 4)
        else { return nil }
        let sgCount = rowsPerSG == 4 ? 10 : 9
        let kernel = fromIds ? pairedTgpDedupFromIdsKernel : pairedTgpDedupKernel
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("R", rowsPerSG)],
            grid: (32, sgCount, 2048 / rowsPerSG), threadGroup: (32, sgCount, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
    }

    /// Zero-cross-SG-barrier independent-SG 8-row paired TGP-combined dedup tail
    /// (2 SGs/TG, R=2 rows/SG, 512 TGs = 1,024 SGs, 576 B TGP, 45 GPR, 0 B spill).
    /// All cores stream each unique expert `u` contiguously in lockstep.
    static func pairedTgpDedupIndLaunch() -> MLXFast.MLXFastKernel.Launch? {
        guard allowed, pairTailTgpMode.enabled, Qwen4ExpLaneSums.on("tail") else { return nil }
        return pairedTgpDedupIndKernel.prepare(
            template: [("T", DType.bfloat16), ("N", 2048)],
            grid: (32, 2, 512), threadGroup: (32, 2, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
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
        case .tgpDedupR4, .tgpDedupR2:
            let r = method == .tgpDedupR4 ? 4 : 2
            let sgCount = r == 4 ? 10 : 9
            launch = singleTgpDedupKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r)],
                grid: (32, sgCount, 2048 / r), threadGroup: (32, sgCount, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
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
        return base + """
            template <typename T, int VPT, int BITS>
            inline float tail_load_vector(const device T* x, thread float* xt) {
              float sum = 0.0f;
              const device packed_ushort4* xa = (const device packed_ushort4*)x;
              if constexpr (BITS == 4) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < VPT / 4; ++j) {
                  const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[j]));
                  const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
                  sum += float(s4);
                  xt[4 * j] = float(vx[0]);
                  xt[4 * j + 1] = float(vx[1]) / 16.0f;
                  xt[4 * j + 2] = float(vx[2]) / 256.0f;
                  xt[4 * j + 3] = float(vx[3]) / 4096.0f;
                }
              } else {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < VPT / 4; ++j) {
                  const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[j])));
                  sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
                  xt[4 * j] = vx[0];
                  xt[4 * j + 1] = vx[1];
                  xt[4 * j + 2] = vx[2];
                  xt[4 * j + 3] = vx[3];
                }
              }
              return sum;
            }

            inline float tail_qdot8(
                const thread uint2& packed, const thread float* xt, float scale, float bias,
                float sum) {
              const half4 lo = half4(as_type<uchar4>(packed.x));
              const half4 hi = half4(as_type<uchar4>(packed.y));
              float accum = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) accum += xt[i] * float(lo[i]);
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) accum += xt[4 + i] * float(hi[i]);
              return scale * accum + sum * bias;
            }

            template <typename T, int BITS, int R>
            inline T tail_down_lane(
                const device T* x, const device uint* w, const device T* scales,
                const device T* biases, uint first, uint lane) {
              constexpr int VPT = 64 / BITS;
              constexpr int GS = BITS == 4 ? 64 : 128;
              float acc[R] = {};
              if constexpr (BITS == 8) {
                uint2 w0[R], w1[R];
                T s0[R], b0[R], s1[R], b1[R];
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < R; ++r) {
                  const uint p0 = (first + r) * 128u + lane * 2u;
                  const uint g0 = (first + r) * 4u + (lane >> 4);
                  w0[r] = uint2(*(const device packed_uint2*)(w + p0));
                  s0[r] = scales[g0];
                  b0[r] = biases[g0];
                  w1[r] = uint2(*(const device packed_uint2*)(w + p0 + 64u));
                  s1[r] = scales[g0 + 2u];
                  b1[r] = biases[g0 + 2u];
                }
                float xv0[8], xv1[8];
                const float sum0 = tail_load_vector<T, 8, 8>(x + lane * 8u, xv0);
                const float sum1 = tail_load_vector<T, 8, 8>(x + 256u + lane * 8u, xv1);
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < R; ++r) {
                  acc[r] += tail_qdot8(w0[r], xv0, float(s0[r]), float(b0[r]), sum0);
                  acc[r] += tail_qdot8(w1[r], xv1, float(s1[r]), float(b1[r]), sum1);
                }
              } else {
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
                  const float sum = tail_load_vector<T, VPT, BITS>(
                      x + col + lane * VPT, xv);
                  #pragma unroll
                  for (uint r = 0; r < R; ++r) {
            #if QWEN4_MAGIC_DECODE
                    acc[r] += tail_qdot4(words[r], xv, s[r], b[r], sum);
            #else
                    acc[r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                        (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
            #endif
                  }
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

    // MARK: - Single-Launch TGP-Combined Deduplicated Tails (Pair 1 W=2..4 & Pair 2/3 W=8)

    private static let tgpDedupHeader: String =
        Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + Qwen4ExpLaneSums.header + "\n"
        + Qwen4ExpMagicDecode.define + """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need scalar alignment");

        // 0-ULP streaming 4-bit down_proj dot across R output rows without
        // materializing float xv[16]: preserves 4-term BF16 lane sums and +0.0f sign.
        template <typename T, int R>
        inline T tail_routed4_stream(
            const device T* xp, const thread uint2* words, const thread T* sc, const thread T* bs,
            uint lane) {
          const device packed_ushort4* xa = (const device packed_ushort4*)xp;
          float sum = 0.0f;
          float ag[R] = {};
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
            for (int r = 0; r < R; ++r) {
              const uint wr = ((j < 2) ? words[r].x : words[r].y) >> sh;
        #if QWEN4_MAGIC_DECODE
              ag[r] += (x0 * qwen4_magic_u(wr & 0x000fu)
                      + x1 * qwen4_magic_u(wr & 0x00f0u)
                      + x2 * qwen4_magic_u(wr & 0x0f00u)
                      + x3 * qwen4_magic_u(wr & 0xf000u));
        #else
              ag[r] += (x0 * (wr & 0x000fu)
                      + x1 * (wr & 0x00f0u)
                      + x2 * (wr & 0x0f00u)
                      + x3 * (wr & 0xf000u));
        #endif
            }
          }
          float acc[R] = {};
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < R; ++r) {
            acc[r] += float(sc[r]) * ag[r] + sum * float(bs[r]);
          }
          return T(qwen4_lane_sum<R>(acc, lane));
        }

        // 0-ULP 8-bit shared down_proj over 2 output rows and W tokens with 1x weight read.
        template <typename T>
        inline void tail_shared8_2rows(
            const device T* xs, const device uint* w_s, const device T* s_s, const device T* b_s,
            uint row0, uint lane, uint W, threadgroup T* shared_val, uint row_stride,
            uint col_off) {
          uint2 w0[2], w1[2];
          T s0[2], b0[2], s1[2], b1[2];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0u; r < 2u; ++r) {
            const uint row = row0 + r;
            const uint p0 = row * 128u + lane * 2u;
            const uint g0 = row * 4u + (lane >> 4);
            w0[r] = uint2(*(const device packed_uint2*)(w_s + p0));
            s0[r] = s_s[g0]; b0[r] = b_s[g0];
            w1[r] = uint2(*(const device packed_uint2*)(w_s + p0 + 64u));
            s1[r] = s_s[g0 + 2u]; b1[r] = b_s[g0 + 2u];
          }
          #pragma clang loop unroll(disable)
          for (uint t = 0u; t < W; ++t) {
            float a0 = 0.0f, a1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint blk = 0u; blk < 2u; ++blk) {
              const device packed_ushort4* xa =
                  (const device packed_ushort4*)(xs + t * 512u + blk * 256u + lane * 8u);
              const float4 v0 = float4(as_type<vec<T, 4>>(ushort4(xa[0])));
              const float4 v1 = float4(as_type<vec<T, 4>>(ushort4(xa[1])));
              float sum = 0.0f;
              sum += v0[0]; sum += v0[1]; sum += v0[2]; sum += v0[3];
              sum += v1[0]; sum += v1[1]; sum += v1[2]; sum += v1[3];
              const uint2 p_0 = blk == 0u ? w0[0] : w1[0];
              const uint2 p_1 = blk == 0u ? w0[1] : w1[1];
              const half4 lo0 = half4(as_type<uchar4>(p_0.x));
              const half4 hi0 = half4(as_type<uchar4>(p_0.y));
              const half4 lo1 = half4(as_type<uchar4>(p_1.x));
              const half4 hi1 = half4(as_type<uchar4>(p_1.y));
              float d0 = 0.0f, d1 = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) {
                d0 += v0[i] * float(lo0[i]);
                d1 += v0[i] * float(lo1[i]);
              }
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) {
                d0 += v1[i] * float(hi0[i]);
                d1 += v1[i] * float(hi1[i]);
              }
              a0 += float(blk == 0u ? s0[0] : s1[0]) * d0
                  + sum * float(blk == 0u ? b0[0] : b1[0]);
              a1 += float(blk == 0u ? s0[1] : s1[1]) * d1
                  + sum * float(blk == 0u ? b0[1] : b1[1]);
            }
            float acc2[2] = {a0, a1};
            const T sval = T(qwen4_lane_sum<2>(acc2, lane));
            if (lane < 2u) { shared_val[t * row_stride + col_off + lane] = sval; }
          }
        }
        """

    private static let pairedTgpDedupNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "u_info", "u_ranks", "u_count",
        "w_r", "s_r", "b_r", "scores", "gate",
    ]

    private static let pairedTgpDedupKernel = MLXFast.metalKernel(
        name: "qwen4_tail_paired_tgp_dedup",
        inputNames: pairedTgpDedupNames,
        outputNames: ["y", "y2"],
        source: """
            const uint n = threadgroup_position_in_grid.z * uint(R);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup T slot_val[64 * R];
            threadgroup T shared_val[8 * R];

            if (sg < 8u) {
              const uint uc = u_count[0];
              uint base_u = 0u, phase = 0u;
              #pragma clang loop unroll(disable)
              while (base_u < uc) {
                const uint u = base_u + ((phase & 1u) == 0u ? sg : (7u - sg));
                base_u += 8u; phase += 1u;
                if (u >= uc) { break; }
                const uint info = u_info[u];
                const uint eid = info & 0xFFu;
                uint rem = (info >> 8u) & 0xFFu;
                const uint ranks = u_ranks[u];
                const uint first = eid * N + n;
                uint2 words[R];
                T sc[R], bs[R];
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < uint(R); ++r) {
                  const uint p = (first + r) * 64u + lane * 2u;
                  const uint g = (first + r) * 8u + (lane >> 2);
                  words[r] = uint2(*(const device packed_uint2*)(w_r + p));
                  sc[r] = s_r[g]; bs[r] = b_r[g];
                }
                while (rem != 0u) {
                  const uint t = ctz(rem); rem &= rem - 1u;
                  const uint rank = (ranks >> (4u * t)) & 7u;
                  const uint slot = t * 8u + rank;
                  const T val = tail_routed4_stream<T, R>(
                      xr + slot * 512u + lane * 16u, words, sc, bs, lane);
                  if (lane < uint(R)) {
                    slot_val[slot * uint(R) + lane] = T(float(val) * float(scores[slot]));
                  }
                }
              }
            } else {
              const uint h = sg - 8u;
              tail_shared8_2rows<T>(
                  xs, w_s, s_s, b_s, n + h * 2u, lane, 8u, shared_val, uint(R), h * 2u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= 8u && lane < 16u) {
              const uint h = sg - 8u;
              const uint t = lane >> 1;
              const uint r = h * 2u + (lane & 1u);
              T acc = T(0.0f);
              _Pragma("clang loop unroll(full)")
              for (uint k = 0u; k < 8u; ++k) {
                acc = T(float(acc) + float(slot_val[(t * 8u + k) * uint(R) + r]));
              }
              const T gsig = DedupSharedSigmoid()(gate[t]);
              const T weighted = gsig * shared_val[t * uint(R) + r];
              (t < 4u ? y : y2)[(t & 3u) * N + n + r] = acc + weighted;
            }
            """,
        header: tgpDedupHeader, ensureRowContiguous: true)

    private static let pairedTgpDedupFromIdsKernel = MLXFast.metalKernel(
        name: "qwen4_tail_paired_tgp_dedup_ids",
        inputNames: names + ["scores", "gate"],
        outputNames: ["y", "y2"],
        source: """
            const uint n = threadgroup_position_in_grid.z * uint(R);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup atomic_uint tg_mask[256];
            threadgroup atomic_uint tg_ranks[256];
            threadgroup uint sg_totals[8];
            threadgroup uint u_info[64];
            threadgroup uint u_ranks[64];
            threadgroup uint u_cnt;
            threadgroup T slot_val[64 * R];
            threadgroup T shared_val[8 * R];

            if (sg < 8u) {
              const uint tid = sg * 32u + lane;
              atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
              atomic_store_explicit(&tg_ranks[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 2u) {
              const uint tid = sg * 32u + lane;
              const uint tok = tid >> 3;
              const uint rnk = tid & 7u;
              const uint eid = idx[tid];
              atomic_fetch_or_explicit(&tg_mask[eid], 1u << tok, memory_order_relaxed);
              atomic_fetch_or_explicit(&tg_ranks[eid], rnk << (4u * tok), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint m = 0u, hit = 0u, loff = 0u;
            if (sg < 8u) {
              const uint tid = sg * 32u + lane;
              m = atomic_load_explicit(&tg_mask[tid], memory_order_relaxed);
              hit = m != 0u ? 1u : 0u;
              loff = simd_prefix_exclusive_sum(hit);
              if (lane == 31u) { sg_totals[sg] = loff + hit; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
              const uint c = lane < 8u ? sg_totals[lane] : 0u;
              const uint b = simd_prefix_exclusive_sum(c);
              if (lane < 8u) { sg_totals[lane] = b; }
              if (lane == 7u) { u_cnt = b + c; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 8u && hit != 0u) {
              const uint tid = sg * 32u + lane;
              const uint o = sg_totals[sg] + loff;
              u_info[o] = tid | (m << 8u);
              u_ranks[o] = atomic_load_explicit(&tg_ranks[tid], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 8u) {
              const uint uc = u_cnt;
              #pragma clang loop unroll(disable)
              for (uint u = sg; u < uc; u += 8u) {
                const uint info = u_info[u];
                const uint eid = info & 0xFFu;
                uint rem = (info >> 8u) & 0xFFu;
                const uint ranks = u_ranks[u];
                const uint first = eid * N + n;
                uint2 words[R];
                T sc[R], bs[R];
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < uint(R); ++r) {
                  const uint p = (first + r) * 64u + lane * 2u;
                  const uint g = (first + r) * 8u + (lane >> 2);
                  words[r] = uint2(*(const device packed_uint2*)(w_r + p));
                  sc[r] = s_r[g]; bs[r] = b_r[g];
                }
                while (rem != 0u) {
                  const uint t = ctz(rem); rem &= rem - 1u;
                  const uint rank = (ranks >> (4u * t)) & 7u;
                  const uint slot = t * 8u + rank;
                  const T val = tail_routed4_stream<T, R>(
                      xr + slot * 512u + lane * 16u, words, sc, bs, lane);
                  if (lane < uint(R)) {
                    slot_val[slot * uint(R) + lane] = T(float(val) * float(scores[slot]));
                  }
                }
              }
            } else {
              const uint h = sg - 8u;
              tail_shared8_2rows<T>(
                  xs, w_s, s_s, b_s, n + h * 2u, lane, 8u, shared_val, uint(R), h * 2u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= 8u && lane < 16u) {
              const uint h = sg - 8u;
              const uint t = lane >> 1;
              const uint r = h * 2u + (lane & 1u);
              T acc = T(0.0f);
              _Pragma("clang loop unroll(full)")
              for (uint k = 0u; k < 8u; ++k) {
                acc = T(float(acc) + float(slot_val[(t * 8u + k) * uint(R) + r]));
              }
              const T gsig = DedupSharedSigmoid()(gate[t]);
              const T weighted = gsig * shared_val[t * uint(R) + r];
              (t < 4u ? y : y2)[(t & 3u) * N + n + r] = acc + weighted;
            }
            """,
        header: tgpDedupHeader, ensureRowContiguous: true)

    private static let pairedTgpDedupIndKernel = MLXFast.metalKernel(
        name: "qwen4_tail_paired_tgp_dedup_ind_r2",
        inputNames: pairedTgpDedupNames,
        outputNames: ["y", "y2"],
        source: """
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint n = (threadgroup_position_in_grid.z * 2u + sg) * 2u;
            threadgroup T slot_val[2 * 64 * 2];
            threadgroup T shared_val[2 * 8 * 2];
            threadgroup T* my_slot = slot_val + sg * 128u;
            threadgroup T* my_shared = shared_val + sg * 16u;

            const uint uc = u_count[0];
            #pragma clang loop unroll(disable)
            for (uint u = 0u; u < uc; ++u) {
              const uint info = u_info[u];
              const uint eid = info & 0xFFu;
              uint rem = (info >> 8u) & 0xFFu;
              const uint ranks = u_ranks[u];
              const uint first = eid * N + n;
              uint2 words[2];
              T sc[2], bs[2];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 2u; ++r) {
                const uint p = (first + r) * 64u + lane * 2u;
                const uint g = (first + r) * 8u + (lane >> 2);
                words[r] = uint2(*(const device packed_uint2*)(w_r + p));
                sc[r] = s_r[g]; bs[r] = b_r[g];
              }
              while (rem != 0u) {
                const uint t = ctz(rem); rem &= rem - 1u;
                const uint rank = (ranks >> (4u * t)) & 7u;
                const uint slot = t * 8u + rank;
                const T val = tail_routed4_stream<T, 2>(
                    xr + slot * 512u + lane * 16u, words, sc, bs, lane);
                if (lane < 2u) {
                  my_slot[slot * 2u + lane] = T(float(val) * float(scores[slot]));
                }
              }
            }
            tail_shared8_2rows<T>(xs, w_s, s_s, b_s, n, lane, 8u, my_shared, 2u, 0u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 16u) {
              const uint t = lane >> 1;
              const uint r = lane & 1u;
              T acc = T(0.0f);
              _Pragma("clang loop unroll(full)")
              for (uint k = 0u; k < 8u; ++k) {
                acc = T(float(acc) + float(my_slot[(t * 8u + k) * 2u + r]));
              }
              const T gsig = DedupSharedSigmoid()(gate[t]);
              const T weighted = gsig * my_shared[t * 2u + r];
              (t < 4u ? y : y2)[(t & 3u) * N + n + r] = acc + weighted;
            }
            """,
        header: tgpDedupHeader, ensureRowContiguous: true)

    private static let singleTgpDedupKernel = MLXFast.metalKernel(
        name: "qwen4_tail_tgp_dedup",
        inputNames: names + ["scores", "gate"],
        outputNames: ["y"],
        source: """
            constexpr uint TOTAL = uint(W) * 8u;
            static_assert(TOTAL <= 32u, "one SIMD group compacts W*8 slots");
            const uint n = threadgroup_position_in_grid.z * uint(R);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup uint u_exp[32];
            threadgroup uint u_mask[32];
            threadgroup uint u_cnt;
            threadgroup T slot_val[W * 8 * R];
            threadgroup T shared_val[W * R];

            if (sg == 0u) {
              const uint e = lane < TOTAL ? idx[lane] : 0xFFFFFFFFu;
              uint mask = 0u;
              bool first = lane < TOTAL;
              _Pragma("clang loop unroll(full)")
              for (ushort j = 0; j < TOTAL; ++j) {
                const bool match = simd_shuffle(e, j) == e;
                first = first && !(match && uint(j) < lane);
                mask |= match ? (1u << uint(j)) : 0u;
              }
              const uint out_i = simd_prefix_exclusive_sum(uint(first));
              if (first) { u_exp[out_i] = e; u_mask[out_i] = mask; }
              if (lane == 31u) { u_cnt = out_i + uint(first); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 8u) {
              const uint uc = u_cnt;
              uint base_u = 0u, phase = 0u;
              #pragma clang loop unroll(disable)
              while (base_u < uc) {
                const uint u = base_u + ((phase & 1u) == 0u ? sg : (7u - sg));
                base_u += 8u; phase += 1u;
                if (u >= uc) { break; }
                const uint first = u_exp[u] * N + n;
                uint2 words[R];
                T sc[R], bs[R];
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < uint(R); ++r) {
                  const uint p = (first + r) * 64u + lane * 2u;
                  const uint g = (first + r) * 8u + (lane >> 2);
                  words[r] = uint2(*(const device packed_uint2*)(w_r + p));
                  sc[r] = s_r[g]; bs[r] = b_r[g];
                }
                uint rem = u_mask[u];
                while (rem != 0u) {
                  const uint slot = ctz(rem); rem &= rem - 1u;
                  const T val = tail_routed4_stream<T, R>(
                      xr + slot * 512u + lane * 16u, words, sc, bs, lane);
                  if (lane < uint(R)) {
                    slot_val[slot * uint(R) + lane] = T(float(val) * float(scores[slot]));
                  }
                }
              }
            } else {
              const uint h = sg - 8u;
              tail_shared8_2rows<T>(
                  xs, w_s, s_s, b_s, n + h * 2u, lane, uint(W), shared_val, uint(R), h * 2u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= 8u && lane < uint(W * 2)) {
              const uint h = sg - 8u;
              const uint t = lane >> 1;
              const uint r = h * 2u + (lane & 1u);
              T acc = T(0.0f);
              _Pragma("clang loop unroll(full)")
              for (uint k = 0u; k < 8u; ++k) {
                acc = T(float(acc) + float(slot_val[(t * 8u + k) * uint(R) + r]));
              }
              const T gsig = DedupSharedSigmoid()(gate[t]);
              const T weighted = gsig * shared_val[t * uint(R) + r];
              y[t * N + n + r] = acc + weighted;
            }
            """,
        header: tgpDedupHeader, ensureRowContiguous: true)
}
