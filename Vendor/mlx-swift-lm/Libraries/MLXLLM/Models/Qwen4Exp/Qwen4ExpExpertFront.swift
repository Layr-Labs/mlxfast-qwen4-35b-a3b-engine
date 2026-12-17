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
        case rows1R2 = "rows1-r2"
        case rows1R4 = "rows1-r4"
        case foldedLanes = "folded-lanes"
        case separateLanes = "separate-lanes"
        case foldedLanesSums = "folded-lanes-sums"
        case foldedLanesPrepX = "folded-lanes-prep-x"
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
        var singles = [ObjectIdentifier: SingleChoice]()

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
            guard Self.standardAssistant else { return .folded }
            let plan = Self.lock.withLock { () -> SingleChoice? in
                if let draft = Self.assistant, draft.bank === routed.weight { return draft }
                return Self.selected.singles[ObjectIdentifier(routed.weight)]
            }
            guard let plan, plan.bank === routed.weight, plan.stream == .default else {
                return .folded
            }
            if plan.method != .separate {
                guard Self.rows1Enabled, Qwen4ExpMoEDecodeFolds.windowRowsAdjacentOverride == nil,
                    Qwen4ExpMoEDecodeFolds.routerFoldOverride == nil,
                    Qwen4ExpMoEDecodeFolds.routedOverride == nil
                else { return .folded }
            }
            return plan.method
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
        case .rows1R2, .rows1R4:
            guard eligible(input), input.dim(1) == 1 else { return nil }
            return rows1Products(input, tall: method == .rows1R4)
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
        case .deduplicated:
            return Qwen4ExpMoEFrontDedup.project(
                x: input, gate: gate, up: up, gateLogit: gateLogit, routedGateUp: routed,
                routerLogits: logits)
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
            case .foldedLanes, .separateLanes, .foldedLanesSums, .foldedLanesPrepX: true
            default: false
            }
        }
        FileHandle.standardError.write(
            Data("[qwen4-expert-front-lanes] rows \(lanes) \(lanesEnabled ? "checked" : "off")\n".utf8))

        if rows1Enabled {
            let one = raceRows1(banks, incumbent: .folded, scope: "target")
            if one != .folded {
                choices.singles = singleChoices(layers, method: one)
            }
            let name = choices.singles.isEmpty ? "folded" : one.rawValue
            let message = "[qwen4-expert-front] target rows=1 selected \(name)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
    }

    // One-row plans are stream- and model-local. Never lend the target race
    // to the assistant or retain a checkpoint's weights after unload.
    private struct SingleChoice {
        weak var bank: MLXArray?
        let stream: StreamOrDevice
        var method: Method = .separate
    }
    nonisolated(unsafe) private static var assistant: SingleChoice?

    private static func singleChoices(_ layers: [Qwen4ExpDecoderLayer], method: Method)
        -> [ObjectIdentifier: SingleChoice]
    {
        (try? withError { error -> [ObjectIdentifier: SingleChoice] in
            var result = [ObjectIdentifier: SingleChoice]()
            let ids = MLXArray.zeros([1, 8], dtype: .uint32)
            for layer in layers {
                guard let bank = layer.mlp.switchMLP.qwen4DecodeBanks(ids)?.gateUp.weight
                else { continue }
                result[ObjectIdentifier(bank)] = SingleChoice(
                    bank: bank, stream: .default, method: method)
            }
            try error.check()
            return result
        }) ?? [:]
    }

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
        let block = layers[0].mlp
        var plan = try? withError { _ in try selectAssistant(block) }
        if rows1Enabled {
            let incumbent: Method = plan?.method ?? .folded
            let one = raceRows1([block, block, block], incumbent: incumbent, scope: "assistant")
            if one != incumbent, let winner = singleChoices(layers, method: one).values.first {
                plan = winner
            }
        }
        lock.withLock { assistant = plan }
        let result = plan?.method.rawValue ?? "folded"
        let message = "[qwen4-expert-front] assistant rows=1 selected \(result)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    private static func selectAssistant(_ block: Qwen35SparseMoeBlock) throws -> SingleChoice? {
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
        return wins ? SingleChoice(bank: banks.gateUp.weight, stream: .default) : nil
    }

    // Only the one-row path. The target samples three banks. The assistant
    // samples its own bank with three different inputs and its own incumbent.
    private static func raceRows1(
        _ blocks: [Qwen35SparseMoeBlock], incumbent: Method, scope: String
    ) -> Method {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        guard rows1Enabled, blocks.count == 3, standardFront, standardAssistant,
            Qwen4ExpAffineQMV.isEnabled(), Qwen4ExpAffineQMV.frontSplitEnabled,
            !Qwen4ExpAffineQMV.frontPairedEnabled,
            Folds.windowRowsAdjacentOverride == nil, Folds.routerFoldOverride == nil,
            Folds.routedOverride == nil
        else { return incumbent }

        // matches checks shape and dtype, views BF16 as uint16 and compares
        // the complete uint32 ids. Check before the tail can hide a difference.
        func bitEqual(_ reference: [MLXArray], _ result: [MLXArray]) throws -> Bool {
            guard reference.count == 5, result.count == 5 else { return false }
            return try matches(reference, result)
        }
        let winner = try? withError { error -> Method in
            var probes = [Probe]()
            for (i, block) in blocks.enumerated() {
                let x = MLXRandom.normal(
                    [1, 1, 2048], key: MLXRandom.key(UInt64(0x4652_3100 + i))
                ).asType(.bfloat16)
                guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                    let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: 1),
                    let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: 1),
                    let l = Folds.qmvPacking(block.sharedExpertGate, rows: 1),
                    let banks = block.switchMLP.qwen4DecodeBanks(
                        MLXArray.zeros([1, 8], dtype: .uint32)),
                    let logits = Qwen4ExpRouterGEMV.apply(block.gate, x)
                else { return incumbent }
                let p = Self(
                    gate: g, up: u, gateLogit: l, routed: banks.gateUp, logits: logits,
                    adjacent: Folds.moeRowsAdjacent(multirow: false))
                guard p.eligible(x) else { return incumbent }
                let ref = p.outputs(.folded, x)
                try error.check()
                guard ref.count == 5 else { return incumbent }
                try checkedEval(ref)
                probes.append((p, x, ref))
            }
            // Exact and BF16-rounded ties, then ranks spanning experts 0 and 255.
            let first = probes[0]
            for bump: Float in [0, 0.001] {
                var tie = [Float](repeating: 0, count: 256)
                tie[0] = bump
                let p = first.problem.withLogits(MLXArray(tie).reshaped(1, 1, 256).asType(.bfloat16))
                probes.append((p, first.x, p.outputs(.folded, first.x)))
            }
            probes.append(try overlapProbe(first, rows: 1))
            try error.check()

            func checked(_ method: Method) throws -> [Run]? {
                // Check raw launches as well as warmed router + front traces.
                for p in probes {
                    let result = p.problem.outputs(method, p.x)
                    try error.check()
                    guard try bitEqual(p.reference, result) else { return nil }
                }
                var runners = [Run]()
                for i in 0 ..< 3 {
                    let p = probes[i]
                    let block = blocks[i]
                    let problem = p.problem
                    let body: Run = { args in
                        guard let logits = Qwen4ExpRouterGEMV.apply(block.gate, args[0])
                        else { return [] }
                        return problem.withLogits(logits).outputs(method, args[0])
                    }
                    let run: Run = Qwen4ExpCompiledMoE.isEnabled
                        ? compile(inputs: [], outputs: [], body) : body
                    for _ in 0 ..< 2 {
                        let out = run([p.x])
                        try error.check()
                        guard try bitEqual(p.reference, out) else { return nil }
                    }
                    runners.append(run)
                }
                return runners
            }

            guard let baseline = try checked(incumbent),
                let two = try checked(.rows1R2), let four = try checked(.rows1R4)
            else { return incumbent }
            func faster(_ name: String, _ a: [Run], _ b: [Run]) throws -> Bool {
                let win = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert front \(scope) \(name) rows=1", outputs: 5,
                    timeGraphConstruction: !Qwen4ExpCompiledMoE.isEnabled,
                    trials: 24, cutoff: 0.985
                ) { useCandidate, i in
                    (useCandidate ? a[i] : b[i])([probes[i].x])
                }
                try error.check()
                return win
            }
            let tall = try faster("R4 vs R2", four, two)
            let candidate: Method = tall ? .rows1R4 : .rows1R2
            let name = "\(candidate.rawValue) vs \(incumbent.rawValue)"
            return try faster(name, tall ? four : two, baseline) ? candidate : incumbent
        }
        return winner ?? incumbent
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
        return (try? withError { _ in
            try selectLanes(probes, blocks: blocks, rows: rows, incumbent: winner)
        }) ?? winner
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
