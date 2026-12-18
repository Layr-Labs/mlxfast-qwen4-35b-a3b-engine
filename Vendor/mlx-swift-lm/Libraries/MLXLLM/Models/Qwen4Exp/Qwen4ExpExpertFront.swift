// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// A route and the gate/up products for a short window or one assistant row.
/// The plan stores no weights, activations, routing decisions or tokens.
struct Qwen4ExpExpertFront {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    typealias Output = (
        swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray, ids: MLXArray, scores: MLXArray
    )
    enum Method: String {
        case folded, separate, deduplicated, words, shuffled
        case foldedLanes = "folded-lanes"
        case separateLanes = "separate-lanes"
        case foldedLanesSums = "folded-lanes-sums"
        case foldedLanesPrepX = "folded-lanes-prep-x"
        /// The one-group front over the packed routed scales and biases.
        case foldedLanesPacked = "folded-lanes-packed"
        /// Zero-spill deduplicated single-window front (`1 row/SG`, `4 SGs/TG`).
        case singleDedup = "single-dedup"
    }

    let gate: Packed
    let up: Packed
    let gateLogit: Packed
    let routed: Packed
    let logits: MLXArray
    let adjacent: Bool

    private typealias Probe = (problem: Self, x: MLXArray, reference: [MLXArray])
    private struct Choices {
        let stream = StreamOrDevice.default
        var methods = [Int: Method]()

        subscript(width: Int) -> Method? {
            stream == .default ? methods[width] : nil
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = Choices()

    private func eligible(_ x: MLXArray) -> Bool {
        guard x.ndim == 3, x.dim(0) == 1,
            x.dim(1) == 1 || (adjacent && (2 ... 4).contains(x.dim(1))),
            x.dim(2) == 2048, x.dtype == .bfloat16,
            logits.shape == [1, x.dim(1), 256], logits.dtype == .bfloat16,
            gate.bits == 8, gate.groupSize == 128, gate.weight.shape == [512, 512],
            up.bits == 8, up.groupSize == 128, up.weight.shape == [512, 512],
            gateLogit.bits == 8, gateLogit.groupSize == 64, gateLogit.weight.shape == [1, 512],
            routed.bits == 4, routed.groupSize == 64, routed.weight.shape == [256, 1024, 256]
        else { return false }
        return true
    }

    private static var standardFront: Bool {
        Qwen4ExpAffineQMV.frontPairedOverride == nil
            && Qwen4ExpAffineQMV.frontSplitOverride == nil
            && Qwen4ExpAffineQMV.frontEarlyRanksOverride == nil
            && Qwen4ExpAffineQMV.expertOrderOverride == nil
    }

    func method(for x: MLXArray) -> Method {
        guard eligible(x), Self.standardFront else { return .folded }
        let width = x.dim(1)
        if width == 1 {
            guard let plan = Self.lock.withLock({ Self.assistant }),
                plan.bank === routed.weight, plan.stream == .default, Self.standardAssistant
            else { return .folded }
            return .separate
        }
        return Self.lock.withLock { Self.selected[width] ?? .folded }
    }

    func run(_ method: Method, _ input: MLXArray) -> Output? {
        switch method {
        case .folded:
            return Qwen4ExpAffineQMV.tryMoEFrontRouted(
                x: input, gate: gate, up: up, gateLogit: gateLogit,
                routedGateUp: routed, routerLogits: logits.reshaped(-1, 256),
                rowsAdjacent: adjacent)
        case .separate:
            guard let route = Qwen4ExpRouteOnce.apply(logits),
                let out = Qwen4ExpAffineQMV.tryMoEFront(
                    x: input, gate: gate, up: up, gateLogit: gateLogit, routedGateUp: routed,
                    indices: route.ids, topK: 8, rowsAdjacent: adjacent)
            else { return nil }
            return (out.swiglu, out.gateLogit, out.routed, route.ids, route.scores)
        case .words, .shuffled:
            guard eligible(input) else { return nil }
            return wordProducts(input, shuffle: method == .shuffled)
        case .foldedLanes, .separateLanes:
            guard eligible(input) else { return nil }
            return laneProducts(input, routeOnce: method == .separateLanes)
        case .foldedLanesSums:
            guard eligible(input) else { return nil }
            return laneProducts(input, routeOnce: false, activationPrep: .sums)
        case .foldedLanesPrepX:
            guard eligible(input) else { return nil }
            return laneProducts(input, routeOnce: false, activationPrep: .prepared)
        case .foldedLanesPacked:
            guard eligible(input) else { return nil }
            return laneProducts(input, routeOnce: false, packedScales: true)
        case .deduplicated:
            return Qwen4ExpMoEFrontDedup.project(
                x: input, gate: gate, up: up, gateLogit: gateLogit, routedGateUp: routed,
                routerLogits: logits)
        case .singleDedup:
            guard eligible(input) else { return nil }
            return singleDedupProducts(input)
        }
    }

    private func outputs(_ method: Method, _ input: MLXArray) -> [MLXArray] {
        guard let y = run(method, input) else { return [] }
        return [y.swiglu, y.gateLogit, y.routed, y.ids, y.scores]
    }

    /// The folded kernel uses one launch. The alternatives use two. Measure
    /// the two together, including the cost of the new dependency. Use three
    /// different layer banks to avoid timing repeated reads of a single bank.
    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        // Publish the complete set together, including an empty set on early exit.
        var choices = Choices()
        defer { lock.withLock { selected = choices } }
        guard layers.count >= 3, Device.defaultDevice().deviceType == .gpu,
            Folds.isEnabled, Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routerFoldEnabled, Folds.routedEnabled, Folds.moeRowsAdjacent(multirow: false),
            Qwen4ExpAffineQMV.frontSplitEnabled, !Qwen4ExpAffineQMV.frontPairedEnabled,
            !Qwen4ExpAffineQMV.multirowExpertOrder, Qwen4ExpFusedRouter.isEnabled,
            Qwen4ExpRouteOnce.enabled || Qwen4ExpMoEFrontDedup.enabledByEnvironment
        else { return }
        let banks = [layers[0].mlp, layers[layers.count / 2].mlp, layers[layers.count - 1].mlp]
        for rows in 2 ... 4 {
            let best = (try? withError { _ in try select(banks, rows: rows) }) ?? .folded
            choices.methods[rows] = best
            let message = "[qwen4-expert-front] rows=\(rows) selected \(best.rawValue)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
        let lanes = (2 ... 4).filter {
            switch choices.methods[$0] {
            case .foldedLanes, .separateLanes, .foldedLanesSums, .foldedLanesPrepX,
                .foldedLanesPacked: true
            default: false
            }
        }
        FileHandle.standardError.write(
            Data("[qwen4-expert-front-lanes] rows \(lanes) \(lanesEnabled ? "checked" : "off")\n".utf8))
    }

    // Keep the one-row choice local to the checked assistant. A target layer
    // has the same geometry, but a different bank. Hold no model parameters.
    private struct AssistantChoice {
        weak var bank: MLXArray?
        let stream: StreamOrDevice
    }
    nonisolated(unsafe) private static var assistant: AssistantChoice?

    // Avoid tuning or applying a choice under temporary layout overrides.
    private static var standardAssistant: Bool {
        Qwen4ExpAffineQMV.tailParallelOverride == nil
            && Qwen4ExpAffineQMV.tailLaneCombineOverride == nil
            && Qwen4ExpRouterGEMV.enabledOverride == nil
            && Qwen4ExpRouterGEMV.multiTokenOverride == nil
            && Qwen4ExpCompiledMoE.enabledOverride == nil
            && SwitchGLUSortScope.minimumAssignments == nil
            && !CBv2ForwardShapeObservation.isActive
    }

    static func prepareAssistant(_ layers: [Qwen4ExpDecoderLayer]) {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        lock.withLock { assistant = nil }
        guard layers.count == 1, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_ROUTE_ONCE"),
            Qwen4ExpRouteOnce.enabled, Qwen4ExpFusions.isEnabled,
            standardFront, standardAssistant, Qwen4ExpAffineQMV.isEnabled(),
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_SHARED_GATE"] != "0",
            Qwen4ExpRowOwnedRouter.enabled(), Qwen4ExpFusedRouter.isEnabled,
            Folds.isEnabled, Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routerFoldOverride ?? Folds.routerFoldEnabled,
            Folds.routedOverride ?? Folds.routedEnabled,
            !Qwen4ExpAffineQMV.multirowExpertOrder
        else { return }
        let plan = try? withError { _ in try selectAssistant(layers[0].mlp) }
        lock.withLock { assistant = plan }
        let result = plan == nil ? "folded" : "separate"
        let message = "[qwen4-expert-front] assistant rows=1 selected \(result)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    private static func selectAssistant(_ block: Qwen35SparseMoeBlock) throws -> AssistantChoice? {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        typealias Run = ([MLXArray]) -> [MLXArray]
        guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
            let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: 1),
            let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: 1),
            let l = Folds.qmvPacking(block.sharedExpertGate, rows: 1),
            let shared = Folds.qmvPacking(block.sharedExpert.downProj, rows: 1),
            shared.bits == 8, shared.groupSize == 128, shared.weight.shape == [2048, 128],
            let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([1, 8], dtype: .uint32)),
            banks.down.weight.shape == [256, 2048, 64]
        else { return nil }

        let inputs = (0 ..< 3).map { i in
            MLXRandom.normal([1, 1, 2048], key: MLXRandom.key(UInt64(0x4D54_5000 + i)))
                .asType(.bfloat16)
        }
        func problem(_ logits: MLXArray) -> Self {
            Self(gate: g, up: u, gateLogit: l, routed: banks.gateUp, logits: logits, adjacent: false)
        }
        // An error in a lightly weighted slot can disappear in the tail.
        // Check all five values on real projections and exact/rounded ties.
        func frontMatches(_ x: MLXArray, _ p: Self) throws -> Bool {
            let a = p.outputs(.folded, x)
            let b = p.outputs(.separate, x)
            guard a.count == 5, b.count == 5 else { return false }
            try checkedEval(a + b)
            return zip(a, b).allSatisfy { Qwen4ExpPrefillMoE.sameBits($0, $1) }
        }
        for (i, x) in inputs.enumerated() {
            guard let logits = Qwen4ExpRouterGEMV.apply(block.gate, x) else { return nil }
            let p = problem(logits)
            guard p.eligible(x) else { return nil }
            if i == 0 { Qwen4ExpRouteOnce.preCheck(logits: logits) }
            guard try frontMatches(x, p) else { return nil }
        }
        for first: Float in [0, 0.001] {
            var ties = [Float](repeating: 0, count: 256)
            ties[0] = first
            let p = problem(MLXArray(ties).reshaped(1, 1, 256).asType(.bfloat16))
            guard try frontMatches(inputs[0], p) else { return nil }
        }

        // Include both dependencies in the trial. Warm the same kind of
        // compiled graph as normal decode so Swift setup cannot win the test.
        func runner(_ method: Method) -> Run {
            let run: Run = { args in
                guard let projected = Qwen4ExpRouterGEMV.apply(block.gate, args[0]),
                    let f = problem(projected).run(method, args[0]),
                    let y = Qwen4ExpAffineQMV.tryMoETail(
                        sharedX: f.swiglu, shared: shared, routedX: f.routed, indices: f.ids,
                        routed: banks.down, scores: f.scores, gate: f.gateLogit, rows: 1, topK: 8)
                else { return [] }
                return [y]
            }
            return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
        }
        let folded = runner(.folded)
        let separate = runner(.separate)
        for x in inputs {
            let a = folded([x])
            let b = separate([x])
            guard a.count == 1, b.count == 1 else { return nil }
            try checkedEval(a + b)
            guard Qwen4ExpPrefillMoE.sameBits(a[0], b[0]) else { return nil }
        }
        let wins = try Qwen4ExpKernelChoice.preferAlternative(
            "assistant MoE separate vs folded rows=1", outputs: 1
        ) { useCandidate, i in
            (useCandidate ? separate : folded)([inputs[i]])
        }
        return wins ? AssistantChoice(bank: banks.gateUp.weight, stream: .default) : nil
    }

    private static func select(_ blocks: [Qwen35SparseMoeBlock], rows: Int) throws -> Method {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        var probes = [Probe]()
        for (i, block) in blocks.enumerated() {
            let seed = UInt64(0x4652_4F4E + 8 * rows + i)
            let x = MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(seed)).asType(.bfloat16)
            guard let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: rows),
                let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: rows),
                let l = Folds.qmvPacking(block.sharedExpertGate, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(
                    MLXArray.zeros([rows, 8], dtype: .uint32)),
                let projected = Qwen4ExpRouterGEMV.apply(block.gate, x)
            else { return .folded }
            let logits = projected.reshaped(1, rows, 256)
            let problem = Self(
                gate: g, up: u, gateLogit: l, routed: banks.gateUp, logits: logits, adjacent: true)
            guard problem.eligible(x) else { return .folded }
            let reference = problem.outputs(.folded, x)
            guard reference.count == 5 else { return .folded }
            try checkedEval(reference)
            probes.append((problem, x, reference))
        }
        guard let first = probes.first, probes.count == 3 else { return .folded }
        if Qwen4ExpRouteOnce.enabled { Qwen4ExpRouteOnce.preCheck(logits: first.problem.logits) }

        // Include rank ties and experts shared by *all* rows, in addition to
        // real router logits. This input is only checked, never used for time.
        var ties = [Float](repeating: 0, count: rows * 256)
        ties[0] = 0.001
        let tie = Self(
            gate: first.problem.gate, up: first.problem.up, gateLogit: first.problem.gateLogit,
            routed: first.problem.routed,
            logits: MLXArray(ties).reshaped(1, rows, 256).asType(.bfloat16), adjacent: true)
        let tieReference = tie.outputs(.folded, first.x)
        guard tieReference.count == 5 else { return .folded }
        try checkedEval(tieReference)
        probes.append((tie, first.x, tieReference))

        var best = Method.folded
        for method in [Method.separate, .deduplicated] {
            if method == .separate && !Qwen4ExpRouteOnce.enabled { continue }
            if method == .deduplicated && !Qwen4ExpMoEFrontDedup.enabledByEnvironment { continue }
            let wins = try? withError { error -> Bool in
                for (problem, x, reference) in probes {
                    let result = problem.outputs(method, x)
                    try error.check()
                    guard try matches(reference, result) else { return false }
                }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert front \(method.rawValue) vs \(best.rawValue) rows=\(rows)", outputs: 5,
                    timeGraphConstruction: !Qwen4ExpCompiledMoE.isEnabled
                ) { useCandidate, i in
                    let p = probes[i]
                    return p.problem.outputs(useCandidate ? method : best, p.x)
                }
                try error.check()
                return faster
            }
            if wins == true { best = method }
        }
        // The extra overlap case and compiled replay also check the
        // earlier winner. Never publish a choice that failed either check.
        let winner =
            wordsEnabled
            ? (try? withError { _ in try selectWords(probes, rows: rows, incumbent: best) })
                ?? .folded : best
        let dense =
            (try? withError { _ in
                try selectLanes(probes, blocks: blocks, rows: rows, incumbent: winner)
            }) ?? winner
        if dense == .foldedLanes, singleDedupMode.enabled,
            (try? withError { _ in
                try selectSingleDedup(probes, blocks: blocks, rows: rows, incumbent: dense)
            }) == true
        {
            return .singleDedup
        }
        // Packed scales and biases (a switch, off by default): the one-group lanes
        // form over the packed copy, taken when its five outputs match on every
        // probe and on the compiled replay. No timing.
        if Qwen4ExpPackedScales.decodeEnabled,
            [Method.foldedLanes, .foldedLanesSums, .foldedLanesPrepX].contains(dense),
            let packed = try? withError({ _ in
                try selectPackedLanes(probes, blocks: blocks, rows: rows)
            })
        {
            return packed
        }
        return dense
    }

    /// The winner's form with the SwiGLU over lanes (including `oneGroup`),
    /// where all five outputs match the folded front on the real banks, rank
    /// ties, experts shared between rows and the contraction case. When
    /// `foldedLanes` is active, also bit-checks and 24-pair-times
    /// `EXPERT_FRONT_LANE_SUMS` (2 KiB FP32) and `EXPERT_FRONT_PREP_X` (34 KiB
    /// FP32) directly against the active `oneGroup` / `foldedLanes` incumbent
    /// over the full compiled `routerGEMV + front` chain.
    private static func selectLanes(
        _ original: [Probe], blocks: [Qwen35SparseMoeBlock], rows: Int, incumbent: Method
    ) throws -> Method {
        let method: Method
        if bandFolded {
            method = .foldedLanes
        } else {
            switch incumbent {
            case .folded: method = .foldedLanes
            case .separate: method = .separateLanes
            default: return incumbent
            }
        }
        guard lanesEnabled else { return incumbent }
        let probes = original + [try overlapProbe(original[0], rows: rows)]
        for p in probes {
            guard p.reference.count == 5 else { return incumbent }
            // The second call replays the compiled trace.
            let run = p.problem.runner(method)
            for _ in 0 ..< 2 {
                guard try matches(p.reference, run([p.x, p.problem.logits])) else {
                    return incumbent
                }
            }
        }
        guard try lanesContractionMatches(rows: rows, routeOnce: method == .separateLanes) else {
            return incumbent
        }
        var best = method
        // An opt-in shape for two or three rows (`Qwen4ExpSmallRows`): compared with
        // the folded front on every probe, never timed. It replaces the trials below.
        smallShapes.remove(rows)
        if best == .foldedLanes, oneGroup, let shape = Qwen4ExpSmallRows.frontShape(rows: rows) {
            smallShapes.insert(rows)
            let same = Qwen4ExpSmallRows.passes {
                guard offersSmallShape(rows: rows) else { return false }
                for p in probes {
                    let run = p.problem.runner(.foldedLanes)
                    for _ in 0 ..< 2 {
                        guard try matches(p.reference, run([p.x, p.problem.logits])) else {
                            return false
                        }
                    }
                }
                return try lanesContractionMatches(rows: rows, routeOnce: false)
            }
            Qwen4ExpSmallRows.report(
                "expert front rows=\(rows) \(shape.rows)x\(shape.groups)", same)
            if same { return best }
            smallShapes.remove(rows)
        }
        guard best == .foldedLanes, laneSumsEnabled || lanePrepXEnabled else { return best }

        func routedRunner(_ candidate: Method, index: Int) -> Run {
            let block = blocks[index]
            let p = original[index].problem
            let run: Run = { args in
                guard let projected = Qwen4ExpRouterGEMV.apply(block.gate, args[0]) else {
                    return []
                }
                return p.withLogits(projected.reshaped(1, rows, 256)).outputs(candidate, args[0])
            }
            return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
        }
        var bestRunners = (0 ..< 3).map { routedRunner(best, index: $0) }
        for (candidate, prep, enabled) in [
            (Method.foldedLanesSums, ActivationPrep.sums, laneSumsEnabled),
            (Method.foldedLanesPrepX, ActivationPrep.prepared, lanePrepXEnabled),
        ] where enabled {
            let trial = try? withError { error -> [Run]? in
                for p in probes {
                    let run = p.problem.runner(candidate)
                    for _ in 0 ..< 2 {
                        let out = run([p.x, p.problem.logits])
                        try error.check()
                        guard try matches(p.reference, out) else { return nil }
                    }
                }
                guard
                    try lanesContractionMatches(
                        rows: rows, routeOnce: false, activationPrep: prep)
                else { return nil }
                let candRunners = (0 ..< 3).map { routedRunner(candidate, index: $0) }
                for i in 0 ..< 3 {
                    let out = candRunners[i]([original[i].x])
                    try error.check()
                    guard try matches(original[i].reference, out) else { return nil }
                }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert front \(candidate.rawValue) vs \(best.rawValue) rows=\(rows)",
                    outputs: 5, timeGraphConstruction: !Qwen4ExpCompiledMoE.isEnabled,
                    trials: 24, cutoff: 0.985
                ) { useCandidate, i in
                    (useCandidate ? candRunners[i] : bestRunners[i])([original[i].x])
                }
                try error.check()
                return faster ? candRunners : nil
            }
            if let winners = trial {
                best = candidate
                bestRunners = winners
            }
        }
        return best
    }

    /// Realistic single-window overlap logits matching real text locality
    /// (`W=4`: 22/32 unique [31%], `W=3`: 17/24 unique [29%], `W=2`: 13/16 unique [19%]).
    private static func realisticSingleOverlapLogits(rows: Int, layerOffset: Int) -> MLXArray {
        var scores = [Float](repeating: 0, count: rows * 256)
        func eid(_ idx: Int) -> Int { (idx * 37 + layerOffset * 7) & 255 }
        func set(_ tok: Int, _ slot: Int, _ idx: Int) {
            scores[tok * 256 + eid(idx)] = 8.0 - Float(slot) * 0.5 + Float(tok) * 0.01
        }
        var next = 0
        if rows == 4 {
            // 1 expert x 4 tokens (4 slots), 2 experts x 3 (6 slots), 3 experts x 2 (6 slots),
            // 16 experts x 1 (16 slots) -> 22 unique / 32 slots (31.25% overlap).
            for t in 0 ..< 4 { set(t, 0, next) }; next += 1
            for t in 0 ..< 3 { set(t, 1, next) }; next += 1
            set(3, 1, next); set(0, 2, next); set(1, 2, next); next += 1
            set(2, 2, next); set(3, 2, next); next += 1
            set(0, 3, next); set(1, 3, next); next += 1
            set(2, 3, next); set(3, 3, next); next += 1
            for slot in 4 ..< 8 {
                for t in 0 ..< 4 { set(t, slot, next); next += 1 }
            }
        } else if rows == 3 {
            // 2 experts x 3 (6 slots), 3 experts x 2 (6 slots), 12 experts x 1 (12 slots) -> 17/24.
            for slot in 0 ..< 2 {
                for t in 0 ..< 3 { set(t, slot, next) }; next += 1
            }
            set(0, 2, next); set(1, 2, next); next += 1
            set(2, 2, next); set(0, 3, next); next += 1
            set(1, 3, next); set(2, 3, next); next += 1
            for slot in 4 ..< 8 {
                for t in 0 ..< 3 { set(t, slot, next); next += 1 }
            }
        } else {
            // rows == 2: 3 shared experts (6 slots) + 10 unique (10 slots) -> 13/16 (18.75% overlap).
            for slot in 0 ..< 3 {
                set(0, slot, next); set(1, slot, next); next += 1
            }
            for slot in 3 ..< 8 {
                set(0, slot, next); next += 1
                set(1, slot, next); next += 1
            }
        }
        return MLXArray(scores).reshaped(1, rows, 256).asType(.bfloat16)
    }

    /// Bit-check zero-spill deduplicated single-window front on all real banks,
    /// ties, overlap, contraction and compiled replay; race on realistic overlap
    /// chaining 3 distinct layer banks sequentially so warm-cache artifacts cannot
    /// skew selection.
    private static func selectSingleDedup(
        _ original: [Probe], blocks: [Qwen35SparseMoeBlock], rows: Int, incumbent: Method
    ) throws -> Bool {
        guard singleDedupMode.enabled, lanesEnabled, bandFolded, oneGroup,
            Qwen4ExpLaneSums.on("front"), original.count >= 4, blocks.count >= 3
        else { return false }
        let probes = original + [try overlapProbe(original[0], rows: rows)]
        for p in probes {
            let run = p.problem.runner(.singleDedup)
            for _ in 0 ..< 2 {
                guard try matches(p.reference, run([p.x, p.problem.logits])) else { return false }
            }
        }
        guard try singleDedupContractionMatches(rows: rows) else { return false }
        if singleDedupMode.force { return true }
        let overlapCases: [(x: MLXArray, logits: MLXArray, inc: Run, cand: Run)] = (0 ..< 3).map { i in
            let p = original[i].problem
            let ol = realisticSingleOverlapLogits(rows: rows, layerOffset: i)
            return (original[i].x, ol, p.runner(incumbent), p.runner(.singleDedup))
        }
        for c in overlapCases {
            guard try matches(c.inc([c.x, c.logits]), c.cand([c.x, c.logits])) else { return false }
        }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "expert front single-dedup vs \(incumbent.rawValue) rows=\(rows)", outputs: 5,
            timeGraphConstruction: false, trials: 16, cutoff: 0.99
        ) { useCandidate, i in
            var lastOut: [MLXArray] = []
            for step in 0 ..< 3 {
                let c = overlapCases[(i + step) % overlapCases.count]
                let xIn: MLXArray
                if let prev = lastOut.first {
                    let dep = prev[0..., 0..., 0 ..< 1]
                    xIn = c.x + (dep - dep)
                } else {
                    xIn = c.x
                }
                lastOut = (useCandidate ? c.cand : c.inc)([xIn, c.logits])
            }
            return lastOut
        }
    }

    /// `.foldedLanesPacked` when every routed bank of the probes has a checked
    /// packed copy and the kernel's five outputs equal the reference bit for
    /// bit (real banks, rank ties, experts shared between rows, trace replay).
    private static func selectPackedLanes(
        _ original: [Probe], blocks: [Qwen35SparseMoeBlock], rows: Int
    ) throws -> Method? {
        guard lanesEnabled, oneGroup, original.count == 4 else { return nil }
        for p in original {
            guard Qwen4ExpPackedScales.bank(for: p.problem.routed.weight) != nil else { return nil }
        }
        let probes = original + [try overlapProbe(original[0], rows: rows)]
        for p in probes {
            guard p.reference.count == 5 else { return nil }
            let run = p.problem.runner(.foldedLanesPacked)
            for _ in 0 ..< 2 {
                guard try matches(p.reference, run([p.x, p.problem.logits])) else { return nil }
            }
        }
        for i in 0 ..< min(3, blocks.count) {
            let block = blocks[i]
            let problem = original[i].problem
            let run: Run = { args in
                guard let projected = Qwen4ExpRouterGEMV.apply(block.gate, args[0]) else { return [] }
                return problem.withLogits(projected.reshaped(1, rows, 256))
                    .outputs(.foldedLanesPacked, args[0])
            }
            let replay = Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
            guard try matches(original[i].reference, replay([original[i].x])) else { return nil }
        }
        FileHandle.standardError.write(
            Data("[qwen4-expert-front] rows=\(rows) packed scales checked\n".utf8))
        return .foldedLanesPacked
    }

    // Evaluate the bit differences together. A failed MLX operation can
    // return an empty array, which cannot safely be read with item().
    static func matches(_ reference: [MLXArray], _ result: [MLXArray]) throws -> Bool {
        guard !reference.isEmpty, reference.count == result.count else { return false }
        var counts = [MLXArray]()
        for (a, b) in zip(reference, result) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let x = a.dtype == .bfloat16 ? a.view(dtype: .uint16) : a
            let y = b.dtype == .bfloat16 ? b.view(dtype: .uint16) : b
            let count = notEqual(x, y).asType(.int32).sum()
            guard count.size == 1 else { return false }
            counts.append(count)
        }
        try checkedEval(counts)
        return counts.allSatisfy { $0.item(Int.self) == 0 }
    }

    private typealias Run = ([MLXArray]) -> [MLXArray]

    private func withLogits(_ values: MLXArray) -> Self {
        Self(
            gate: gate, up: up, gateLogit: gateLogit, routed: routed, logits: values,
            adjacent: adjacent)
    }

    // Replay the actual winner and the challenger on equal terms, including
    // routing. The two varying inputs stay explicit on compiled traces.
    private func runner(_ method: Method) -> Run {
        let run: Run = { args in self.withLogits(args[1]).outputs(method, args[0]) }
        return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
    }

    // Four shared experts (including both bank boundaries) at changing
    // ranks, and four disjoint experts. Check only, never time this case.
    private static func overlapProbe(_ first: Probe, rows: Int) throws -> Probe {
        var values = [Float](repeating: 0, count: rows * 256)
        for t in 0 ..< rows {
            for k in 0 ..< 8 {
                let id = k < 4 ? [0, 255, 1, 254][k] : 8 * t + k
                values[t * 256 + id] = 4 + Float((k + 3 * t) % 8) * 0.5
            }
        }
        let logits = MLXArray(values).reshaped(1, rows, 256).asType(.bfloat16)
        let mixed = first.problem.withLogits(logits)
        let reference = mixed.outputs(.folded, first.x)
        try checkedEval(reference)
        return (mixed, first.x, reference)
    }

    private static func selectWords(_ original: [Probe], rows: Int, incumbent: Method) throws
        -> Method
    {
        let overlap = try overlapProbe(original[0], rows: rows)
        guard overlap.reference.count == 5 else { return .folded }
        var probes = original
        probes.append(overlap)

        func checked(_ method: Method) throws -> [Run]? {
            let runs = probes.prefix(3).map { $0.problem.runner(method) }
            for (i, p) in probes.enumerated() {
                let result = runs[i < 3 ? i : 0]([p.x, p.problem.logits])
                guard try matches(p.reference, result) else { return nil }
            }
            return runs
        }

        guard var current = try checked(incumbent) else { return .folded }
        var best = incumbent
        for method in [Method.words, .shuffled] {
            let trial = try? withError { error -> [Run]? in
                guard let runs = try checked(method),
                    try contractionMatches(rows: rows, shuffle: method == .shuffled)
                else { return nil }
                try error.check()
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert front \(method.rawValue) vs \(best.rawValue) rows=\(rows)", outputs: 5
                ) { useCandidate, i in
                    let p = probes[i]
                    return (useCandidate ? runs[i] : current[i])([p.x, p.problem.logits])
                }
                try error.check()
                return faster ? runs : nil
            }
            if let trial { (best, current) = (method, trial) }
        }
        return best
    }
}
