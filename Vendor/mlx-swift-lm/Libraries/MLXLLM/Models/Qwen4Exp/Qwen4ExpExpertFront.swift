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
        case cold32, cold64
        case foldedQuad = "folded-quad"
        case foldedLanes = "folded-lanes"
        case separateLanes = "separate-lanes"
    }

    let gate: Packed
    let up: Packed
    let gateLogit: Packed
    let routed: Packed
    let logits: MLXArray
    let adjacent: Bool

    private typealias Probe = (problem: Self, x: MLXArray, reference: [MLXArray])
    private struct Bank {
        weak var weight: MLXArray?
    }

    private struct Choices {
        var cold = [Int: Method]()
        var quadWidths = Set<Int>()
        var banks = [ObjectIdentifier: Bank]()
        let generation = UUID()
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
        return Self.lock.withLock {
            guard let incumbent = Self.selected[width] else { return .folded }
            if let winner = Self.selected.cold[width], Self.coldAllowed,
                Self.selected.banks[ObjectIdentifier(routed.weight)]?.weight === routed.weight
            {
                return winner
            }
            if Self.selected.quadWidths.contains(width), Self.quadAllowed,
                Self.selected.banks[ObjectIdentifier(routed.weight)]?.weight === routed.weight
            {
                return .foldedQuad
            }
            return incumbent
        }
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
        case .cold32, .cold64:
            guard Self.coldAllowed, eligible(input) else { return nil }
            return wordProducts(input, shuffle: false, coldGroups: method == .cold32 ? 1 : 2)
        case .foldedQuad:
            guard Self.quadAllowed, eligible(input) else { return nil }
            return laneProducts(input, routeOnce: false, quad: true)
        case .foldedLanes, .separateLanes:
            guard eligible(input) else { return nil }
            return laneProducts(input, routeOnce: method == .separateLanes)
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
            choices.methods[$0] == .foldedLanes || choices.methods[$0] == .separateLanes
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

    private static func realProbes(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, seedBase: UInt64
    ) throws -> [Probe] {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        var probes = [Probe]()
        for (i, block) in blocks.enumerated() {
            let seed = seedBase + UInt64(8 * rows + i)
            let x = MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(seed)).asType(.bfloat16)
            guard let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: rows),
                let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: rows),
                let l = Folds.qmvPacking(block.sharedExpertGate, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(
                    MLXArray.zeros([rows, 8], dtype: .uint32)),
                let projected = Qwen4ExpRouterGEMV.apply(block.gate, x)
            else { return [] }
            let logits = projected.reshaped(1, rows, 256)
            let problem = Self(
                gate: g, up: u, gateLogit: l, routed: banks.gateUp, logits: logits, adjacent: true)
            guard problem.eligible(x) else { return [] }
            let reference = problem.outputs(.folded, x)
            guard reference.count == 5 else { return [] }
            try checkedEval(reference)
            probes.append((problem, x, reference))
        }
        return probes
    }

    private static func select(_ blocks: [Qwen35SparseMoeBlock], rows: Int) throws -> Method {
        var probes = try realProbes(blocks, rows: rows, seedBase: 0x4652_4F4E)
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
        return (try? withError { _ in try selectLanes(probes, rows: rows, incumbent: winner) })
            ?? winner
    }

    /// The winner's form with the SwiGLU over lanes, where all five outputs
    /// match the folded front on the real banks, rank ties, experts shared
    /// between rows and the contraction case. No timing decides it.
    private static func selectLanes(_ original: [Probe], rows: Int, incumbent: Method) throws
        -> Method
    {
        let method: Method
        switch incumbent {
        case .folded: method = .foldedLanes
        case .separate: method = .separateLanes
        default: return incumbent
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
        return try lanesContractionMatches(rows: rows, routeOnce: method == .separateLanes)
            ? method : incumbent
    }

    // Evaluate the bit differences together. A failed MLX operation can
    // return an empty array, which cannot safely be read with item().
    static func matches(_ reference: [MLXArray], _ result: [MLXArray]) throws -> Bool {
        guard !reference.isEmpty, reference.count == result.count else { return false }
        var counts = [MLXArray]()
        for (a, b) in zip(reference, result) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let raw: DType = a.dtype == .float32 ? .uint32 : .uint16
            let bits = a.dtype == .bfloat16 || a.dtype == .float32
            let x = bits ? a.view(dtype: raw) : a
            let y = bits ? b.view(dtype: raw) : b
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

    // Run after both incumbent plans have been published, before serving traces.
    private static var quadAllowed: Bool {
        return Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_FOLDED_QUAD")
            && lanesEnabled && standardLayout
    }

    private static let coldEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_COLD_FRONT")
    private static var coldAllowed: Bool { coldEnabled && standardLayout }

    private static var standardLayout: Bool {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        return standardFront && standardAssistant
            && Folds.enabledOverride == nil && Folds.routedOverride == nil
            && Folds.routerFoldOverride == nil && Folds.windowRowsAdjacentOverride == nil
            && Qwen4ExpFusedRouter.enabledOverride == nil
    }

    static func prepareQuad(_ layers: [Qwen4ExpDecoderLayer]) {
        var plan = lock.withLock { selected }
        // Keep the legacy plan as the control and as fallback for other banks.
        let cold = coldAllowed && layers.count >= 16
        guard cold || quadAllowed, layers.count >= 3, !plan.methods.isEmpty,
            plan.stream == .default, Device.defaultDevice().deviceType == .gpu
        else { return }
        let blocks = cold
            ? (0 ..< 16).map { layers[$0 * (layers.count - 1) / 15].mlp }
            : [layers[0].mlp, layers[layers.count / 2].mlp, layers[layers.count - 1].mlp]
        guard let ids = try? withError({ MLXArray.zeros([4, 8], dtype: .uint32) }) else { return }
        for layer in layers {
            if let bank = layer.mlp.switchMLP.qwen4DecodeBanks(ids) {
                let weight = bank.gateUp.weight
                plan.banks[ObjectIdentifier(weight)] = Bank(weight: weight)
            }
        }
        for rows in 2 ... 4 {
            guard let incumbent = plan[rows], cold || incumbent != .deduplicated else { continue }
            let start = DispatchTime.now().uptimeNanoseconds
            let choice = try? withError { fault -> Method? in
                let result = try checkWindow(blocks, rows: rows, incumbent: incumbent, cold: cold)
                try fault.check()
                return result
            }
            if cold {
                plan.cold[rows] = choice ?? .folded
            } else if choice == .foldedQuad {
                plan.quadWidths.insert(rows)
            }
            let elapsed = DispatchTime.now().uptimeNanoseconds - start
            let chosen = choice ?? (cold ? Method.folded : incumbent)
            let tag = cold ? "cold-front" : "quad"
            let log = "[qwen4-\(tag)] rows=\(rows) selected \(chosen.rawValue) load_ns=\(elapsed)\n"
            FileHandle.standardError.write(Data(log.utf8))
        }
        lock.withLock {
            if selected.generation == plan.generation { selected = plan }
        }
    }

    private static func checkWindow(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, incumbent: Method, cold: Bool
    ) throws -> Method? {
        let real = try realProbes(blocks, rows: rows, seedBase: 0x4652_4F4E)
        let held = try realProbes(blocks, rows: rows, seedBase: 0x5155_4144)
        guard real.count == blocks.count, held.count == blocks.count else { return nil }
        var tails = [Qwen4ExpExpertTail]()
        for (i, block) in blocks.enumerated() {
            guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                let shared = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.downProj, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(real[i].reference[3])
            else { return nil }
            tails.append(Qwen4ExpExpertTail(shared: shared, routed: banks.down, rows: rows))
        }

        // First row has a rounded tie, remaining rows tie exactly. Then
        // disjoint sets including both boundary IDs, then partial overlap.
        var checks = real + held
        for disjoint in [false, true] {
            var v = [Float](repeating: 0, count: rows * 256)
            if disjoint {
                for t in 0 ..< rows {
                    for k in 0 ..< 8 {
                        let id = t == 0 && k == 7 ? 255 : 8 * t + k
                        v[256 * t + id] = 4 + Float(k) * 0.5
                    }
                }
            } else {
                v[0] = 0.001
            }
            let p = real[0].problem.withLogits(MLXArray(v).reshaped(1, rows, 256).asType(.bfloat16))
            checks.append((p, real[0].x, p.outputs(.folded, real[0].x)))
        }
        checks.append(try overlapProbe(real[0], rows: rows))
        for p in checks {
            guard p.reference.count == 5 else { return nil }
            try checkedEval([p.x, p.problem.logits] + p.reference)
        }

        func complete(_ a: [MLXArray], _ tail: Qwen4ExpExpertTail) -> [MLXArray] {
            guard a.count == 5 else { return [] }
            let front: Output = (a[0], a[1], a[2], a[3], a[4])
            guard let y = tail.apply(a[0], front: front)
                ?? Qwen4ExpAffineQMV.tryMoETail(
                    sharedX: a[0], shared: tail.shared, routedX: a[2], indices: a[3],
                    routed: tail.routed, scores: a[4], gate: a[1], rows: rows, topK: 8,
                    rowsAdjacent: true), y.size == rows * 2048
            else { return [] }
            return a + [y]
        }

        if cold {
            guard Set(real.map { ObjectIdentifier($0.problem.routed.weight) }).count == 16
            else { return nil }
            // Full geometry lets every method use its production eligibility guards.
            let c = contractionProblem(rows: rows, experts: 256)
            let reference = c.front.outputs(.folded, c.x)
            guard reference.count == 5 else { return nil }
            // Cross-check the folded discriminator against the original
            // indexed products. All 256 synthetic experts are identical.
            guard let indexed = Qwen4ExpAffineQMV.tryMoEFront(
                x: c.x, gate: c.front.gate, up: c.front.up, gateLogit: c.front.gateLogit,
                routedGateUp: c.front.routed, indices: MLXArray.zeros([rows, 8], dtype: .uint32),
                topK: 8, rowsAdjacent: true),
                try matches([indexed.swiglu, indexed.gateLogit, indexed.routed],
                    Array(reference.prefix(3)))
            else { return nil }
            checks.append((c.front, c.x, reference))
            return try selectCold(
                real, held, checks, tails, rows, incumbent, complete)
        }

        guard try lanesContractionMatches(
            rows: rows, routeOnce: false, quadTail: { complete($0, tails[0]) })
        else { return nil }
        let candidate = real.map { $0.problem.runner(.foldedQuad) }
        let full: [Run] = real.enumerated().map { i, p in
            let tail = tails[i]
            let run: Run = { args in
                complete(p.problem.withLogits(args[1]).outputs(.foldedQuad, args[0]), tail)
            }
            return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
        }
        for (j, p) in checks.enumerated() {
            let i = j < 6 ? j % 3 : 0
            let args = [p.x, p.problem.logits]
            let ref = complete(p.reference, tails[i])
            let eager = p.problem.outputs(.foldedQuad, p.x)
            guard ref.count == 6, try matches(p.reference, eager),
                try matches(ref, complete(eager, tails[i])),
                try matches(p.reference, candidate[i](args)), try matches(ref, full[i](args))
            else { return nil }
        }

        var methods = [incumbent, .folded, .foldedLanes]
        if Qwen4ExpRouteOnce.enabled { methods += [.separate, .separateLanes] }
        if wordsEnabled { methods += [.words, .shuffled] }
        var fastest = Double.infinity
        var repeatRuns = [Run]()
        var seen = Set<Method>()
        for method in methods where seen.insert(method).inserted {
            let runs = real.map { $0.problem.runner(method) }
            var valid = true
            for (j, p) in checks.enumerated() {
                let i = j < 6 ? j % 3 : 0
                let result = runs[i]([p.x, p.problem.logits])
                if try !matches(p.reference, result) {
                    valid = false
                    break
                }
            }
            if valid {
                switch method {
                case .words, .shuffled:
                    valid = try contractionMatches(rows: rows, shuffle: method == .shuffled)
                case .foldedLanes, .separateLanes:
                    valid = try lanesContractionMatches(rows: rows, routeOnce: method == .separateLanes)
                default: break
                }
            }
            guard valid else {
                if method == incumbent { return nil }
                continue
            }
            guard let time = try raceFront(real, candidate, runs, method, rows) else { return nil }
            if time < fastest {
                fastest = time
                repeatRuns = runs
            }
        }
        guard repeatRuns.count == 3 else { return nil }
        return try raceFront(held, candidate, repeatRuns, nil, rows) != nil ? .foldedQuad : nil
    }

    private static func selectCold(
        _ real: [Probe], _ held: [Probe], _ checks: [Probe], _ tails: [Qwen4ExpExpertTail],
        _ rows: Int, _ incumbent: Method,
        _ complete: @escaping ([MLXArray], Qwen4ExpExpertTail) -> [MLXArray]
    ) throws -> Method? {
        let count = real.count
        // Real and held traces share banks. Stress cases use bank zero except
        // for the last (synthetic) bank, which uses the first real down bank.
        let banks = real + [checks[checks.count - 1]]
        var references = [[MLXArray]]()
        for (j, p) in checks.enumerated() {
            let i = j < 2 * count ? j % count : 0
            let ref = complete(p.reference, tails[i])
            guard ref.count == 6 else { return nil }
            try checkedEval(ref)
            references.append(ref)
        }
        func qualify(_ method: Method) throws -> [Run]? {
            let runs = banks.map { $0.problem.runner(method) }
            let full: [Run] = banks.enumerated().map { i, p in
                let tail = tails[i % count]
                let run: Run = { args in
                    complete(p.problem.withLogits(args[1]).outputs(method, args[0]), tail)
                }
                return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
            }
            for (j, p) in checks.enumerated() {
                let i = j < 2 * count ? j % count : (j == checks.count - 1 ? count : 0)
                let args = [p.x, p.problem.logits]
                let eager = p.problem.outputs(method, p.x)
                guard try matches(p.reference, eager),
                    try matches(p.reference, runs[i](args)),
                    try matches(references[j], complete(eager, tails[i % count])),
                    try matches(references[j], full[i](args))
                else { return nil }
            }
            return Array(runs.prefix(count))
        }

        var methods: [Method] = [.folded]
        if Qwen4ExpRouteOnce.enabled { methods.append(.separate) }
        if lanesEnabled {
            methods.append(.foldedLanes)
            if Qwen4ExpRouteOnce.enabled { methods.append(.separateLanes) }
        }
        if quadAllowed { methods.append(.foldedQuad) }
        if Qwen4ExpMoEFrontDedup.enabledByEnvironment { methods.append(.deduplicated) }
        if wordsEnabled { methods += [.words, .shuffled, .cold32, .cold64] }

        // A pin can supply a control, never a timing result. Require a
        // second win against the original control on fresh router logits.
        let control = try? withError { _ in try qualify(incumbent) }
        let base = control == nil ? Method.folded : incumbent
        guard let baseline = try control ?? qualify(.folded) else { return nil }
        var best = base
        var current = baseline
        for method in methods where method != base {
            let trial = try? withError { fault -> [Run]? in
                guard let runs = try qualify(method) else {
                    let log = "[qwen4-cold-front] rows=\(rows) rejected \(method.rawValue)\n"
                    FileHandle.standardError.write(Data(log.utf8))
                    return nil
                }
                try fault.check()
                guard try raceFront(real, runs, current, best, rows, challenger: method) != nil
                else { return nil }
                try fault.check()
                return runs
            }
            if let trial { (best, current) = (method, trial) }
        }
        guard best != base else { return base }
        return try raceFront(held, current, baseline, base, rows, challenger: best, held: true) != nil
            ? best : base
    }

    // No KernelChoice pins. Each runner takes logits, never precomputed IDs.
    private static func raceFront(
        _ probes: [Probe], _ candidate: [Run], _ baseline: [Run], _ method: Method?, _ rows: Int,
        challenger: Method? = nil, held: Bool = false
    ) throws -> Double? {
        let compiled = Qwen4ExpCompiledMoE.isEnabled
        var offset = 0
        func sample(_ runs: [Run]) throws -> Double? {
            var outputs = [MLXArray]()
            outputs.reserveCapacity(5 * probes.count)
            let before = compiled ? nil : DispatchTime.now().uptimeNanoseconds
            for step in probes.indices {
                let i = challenger == nil ? step : (offset + step) % probes.count
                let p = probes[i]
                let result = runs[i]([p.x, p.problem.logits])
                guard result.count == 5 else { return nil }
                outputs.append(contentsOf: result)
            }
            let start = before ?? DispatchTime.now().uptimeNanoseconds
            try checkedEval(outputs)
            let ns = DispatchTime.now().uptimeNanoseconds - start
            return ns > 0 ? Double(ns) : nil
        }
        for _ in 0 ..< 3 {
            guard try sample(baseline) != nil, try sample(candidate) != nil else { return nil }
        }
        var ratios = [Double]()
        var times = [Double]()
        for pair in 0 ..< 12 {
            if challenger != nil { offset = pair % probes.count }
            let reverse = pair % 2 == 1
            guard let a = try sample(reverse ? candidate : baseline),
                let b = try sample(reverse ? baseline : candidate)
            else { return nil }
            ratios.append(reverse ? a / b : b / a)
            times.append(reverse ? b : a)
        }
        let ratio = ratios.sorted()[6]
        let name = method?.rawValue ?? "held-out fastest"
        let tag = challenger.map { "cold-front \($0.rawValue) held=\(held)" } ?? "quad"
        let log = "[qwen4-\(tag)] rows=\(rows) vs \(name) ratio=\(ratio)\n"
        FileHandle.standardError.write(Data(log.utf8))
        return ratio < 0.98 ? times.sorted()[6] : nil
    }
}
