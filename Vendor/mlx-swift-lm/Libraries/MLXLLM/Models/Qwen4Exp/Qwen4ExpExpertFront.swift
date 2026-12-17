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
        case folded, separate, deduplicated, words, shuffled, loop2, loop4, loop8
        case loop2Lanes = "loop2-lanes"
        case loop4Lanes = "loop4-lanes"
        case loop8Lanes = "loop8-lanes"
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
        case .loop2, .loop4, .loop8, .loop2Lanes, .loop4Lanes, .loop8Lanes:
            guard eligible(input) else { return nil }
            let tileGroup =
                (method == .loop2 || method == .loop2Lanes) ? 2
                : ((method == .loop4 || method == .loop4Lanes) ? 4 : 8)
            let lanes =
                method == .loop2Lanes || method == .loop4Lanes || method == .loop8Lanes
            return Qwen4ExpRoutedFrontLoop.project(
                input, gate: gate, up: up, gateLogit: gateLogit,
                routedGateUp: routed, routerLogits: logits,
                tileGroup: tileGroup, rowsAdjacent: adjacent, lanes: lanes)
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
        // Lanes must be selected before the word/loop sweep, otherwise a Loop
        // winner enters selectLanes and falls through `default: return incumbent`,
        // so the champion lane form is never timed.
        let laneWinner =
            (try? withError { _ in
                try selectLanes(probes, rows: rows, incumbent: best)
            }) ?? best
        guard wordsEnabled else { return laneWinner }
        return
            (try? withError { _ in
                try selectWords(probes, rows: rows, incumbent: laneWinner)
            }) ?? laneWinner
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
        for method in [
            Method.words, .shuffled,
            .loop2, .loop2Lanes, .loop4, .loop4Lanes, .loop8, .loop8Lanes,
        ] {
            let trial = try? withError { error -> [Run]? in
                guard let runs = try checked(method) else { return nil }
                if method == .words || method == .shuffled {
                    guard try contractionMatches(rows: rows, shuffle: method == .shuffled)
                    else { return nil }
                }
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

// Amortize exact routing over several adjacent four-row outputs per expert.
private enum Qwen4ExpRoutedFrontLoop {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    typealias Output = Qwen4ExpExpertFront.Output

    static let isAvailable = true
    static let tileGroups = [2, 4, 8]

    private static let kernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_moe_front_routed_loop",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r", "logits",
        ],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: qwen4RoutedFrontLoopSource,
        header: aluCopyAffineQMVHeader
            + qwen4RoutedLoopSharedHeader
            + qwen4RoutedLoopStockHeader,
        ensureRowContiguous: true)

    private static let loopLanesKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_moe_front_routed_loop_lanes",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r", "logits",
        ],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: qwen4RoutedFrontLoopLanesSource,
        header: aluCopyAffineQMVHeader
            + qwen4RoutedLoopSharedHeader
            + qwen4RoutedLoopStockHeader,
        ensureRowContiguous: true)

    static func project(
        _ x: MLXArray,
        gate: Packed,
        up: Packed,
        gateLogit: Packed,
        routedGateUp: Packed,
        routerLogits: MLXArray,
        tileGroup: Int,
        rowsAdjacent: Bool = true,
        lanes: Bool = false
    ) -> Output? {
        guard isAvailable, rowsAdjacent, Device.defaultDevice().deviceType == .gpu,
            let chosenKernel = lanes ? loopLanesKernel : kernel,
            tileGroups.contains(tileGroup),
            Qwen4ExpAffineQMV.isEnabled(),
            x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1,
            (2 ... 4).contains(x.dim(1)), x.dim(2) == 2048,
            routerLogits.dtype == .bfloat16,
            routerLogits.size == x.dim(1) * 256,
            gate.bits == 8, gate.groupSize == 128,
            gate.weight.shape == [512, 512],
            up.bits == 8, up.groupSize == 128,
            up.weight.shape == [512, 512],
            gateLogit.bits == 8, gateLogit.groupSize == 64,
            gateLogit.weight.shape == [1, 512],
            routedGateUp.bits == 4, routedGateUp.groupSize == 64,
            routedGateUp.weight.shape == [256, 1024, 256],
            gate.weight.dtype == .uint32, up.weight.dtype == .uint32,
            gateLogit.weight.dtype == .uint32,
            routedGateUp.weight.dtype == .uint32,
            [
                gate.scales, gate.biases, up.scales, up.biases,
                gateLogit.scales, gateLogit.biases,
                routedGateUp.scales, routedGateUp.biases,
            ].allSatisfy { $0.dtype == .bfloat16 },
            gate.scales.shape == [512, 16], gate.biases.shape == [512, 16],
            up.scales.shape == [512, 16], up.biases.shape == [512, 16],
            gateLogit.scales.shape == [1, 32],
            gateLogit.biases.shape == [1, 32],
            routedGateUp.scales.shape == [256, 1024, 32],
            routedGateUp.biases.shape == [256, 1024, 32]
        else { return nil }

        let rows = x.dim(1)
        let sharedN = 512
        let logitN = 1
        let intermediate = 512
        let topK = 8
        let sharedTiles = (sharedN + 3) / 4
        let routedTiles = intermediate / 4
        guard routedTiles % tileGroup == 0 else { return nil }
        let groupsPerSlot = routedTiles / tileGroup
        let totalTiles = sharedTiles + 1 + topK * groupsPerSlot
        let leading = [1, rows]
        let flatLogits =
            routerLogits.ndim == 2 && routerLogits.dim(1) == 256
            ? routerLogits : routerLogits.reshaped(rows, 256)
        let packs = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: 2048, outputDim: sharedN, bits: 8)
        let packsLogit = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: 2048, outputDim: 1, bits: 8)

        let outputs = chosenKernel(
            [
                x, gate.weight, gate.scales, gate.biases,
                up.weight, up.scales, up.biases,
                gateLogit.weight, gateLogit.scales, gateLogit.biases,
                routedGateUp.weight, routedGateUp.scales, routedGateUp.biases,
                flatLogits,
            ],
            template: [
                ("T", DType.bfloat16),
                ("BITS", 8), ("GS", 128),
                ("K_SIZE", 2048), ("N_SIZE", sharedN),
                ("PACKS_PER_THREAD", packs),
                ("BITS2", 8), ("GS2", 64), ("N2_SIZE", logitN),
                ("PACKS_PER_THREAD2", packsLogit),
                ("N_TILES", sharedTiles),
                ("BITS_R", 4), ("GS_R", 64),
                ("I_SIZE", intermediate), ("TOPK", topK),
                ("TILE_GROUP", tileGroup),
            ],
            grid: (32, 2 * rows, totalTiles),
            threadGroup: (32, 2, 1),
            outputShapes: [
                leading + [sharedN],
                leading + [logitN],
                [rows * topK, intermediate],
                [rows, topK],
                [rows, topK],
            ],
            outputDTypes: [
                .bfloat16, .bfloat16, .bfloat16, .uint32, .bfloat16,
            ])
        guard outputs.count == 5 else { return nil }
        return (
            swiglu: outputs[0],
            gateLogit: outputs[1],
            routed: outputs[2],
            ids: outputs[3],
            scores: outputs[4]
        )
    }
}

private let qwen4RoutedLoopSharedHeader = """

    struct Qwen4SharedSigmoid {
      template <typename U>
      U operator()(U x) thread {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
      }
    };

    template <typename T, int BITS, int GS, int PPT, int K, int N>
    inline void qwen4_qmv_rows(
        const device T* x_row, const device uint32_t* w, const device T* scales,
        const device T* biases, int out_row, uint lane, thread float* result) {
      constexpr int PF = qmv_pack_factor<BITS>();
      constexpr int BP = qmv_bytes_per_pack<BITS>();
      constexpr int VPT = PF * PPT;
      constexpr int BLOCK = VPT * 32;
      constexpr int SCALE_STEP = GS / VPT;
      int in_vec_size_w = K * BP / PF;
      int in_vec_size_g = K / GS;
      const device uint8_t* ws = (const device uint8_t*)w
          + out_row * in_vec_size_w + int(lane) * PPT * BP;
      auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* xp = x_row + int(lane) * VPT;
      float xv[VPT];
      int k = 0;
      for (; k + BLOCK <= K; k += BLOCK) {
        float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
        for (int row = 0; row < 4; ++row) {
          if (out_row + row >= N) break;
          result[row] += qmv_qdot<VPT, BITS>(
              ws + row * in_vec_size_w, xv,
              float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
        }
        ws += BLOCK * BP / PF;
        sc += BLOCK / GS;
        bs += BLOCK / GS;
        xp += BLOCK;
      }
      if (k < K) {
        const int col = k + int(lane) * VPT;
        if (col < K) {
          float sum = qmv_load_vector_bounded<T, VPT, BITS>(x_row, col, K, xv);
          for (int row = 0; row < 4; ++row) {
            if (out_row + row >= N) break;
            result[row] += qmv_qdot<VPT, BITS>(
                ws + row * in_vec_size_w, xv,
                float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
          }
        }
      }
    }
    """

private let qwen4RoutedLoopStockHeader = """

    template <typename T, int N, int bits>
    inline float stock_load_vector(const device T* x, thread float* xt) {
      float sum = 0.0f;
      if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
          sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
          xt[i] = x[i];
          xt[i + 1] = x[i + 1] / 16.0f;
          xt[i + 2] = x[i + 2] / 256.0f;
          xt[i + 3] = x[i + 3] / 4096.0f;
        }
      } else if (bits == 8) {
        for (int i = 0; i < N; i++) {
          sum += x[i];
          xt[i] = x[i];
        }
      }
      return sum;
    }

    template <typename T, int BITS, int GS, int K, int N>
    inline void stock_qmv_fast_rows(
        const device T* x_row, const device uint32_t* w, const device T* scales,
        const device T* biases, int out_row, uint lane, thread float* result) {
      constexpr int PPT = 2;
      constexpr int PF = qmv_pack_factor<BITS>();
      constexpr int BP = qmv_bytes_per_pack<BITS>();
      constexpr int VPT = PF * PPT;
      constexpr int BLOCK = VPT * 32;
      constexpr int SCALE_STEP = GS / VPT;
      const int in_vec_size_w = K * BP / PF;
      const int in_vec_size_g = K / GS;
      const device uint8_t* ws = (const device uint8_t*)w
          + out_row * in_vec_size_w + int(lane) * PPT * BP;
      const device T* sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* xp = x_row + int(lane) * VPT;
      float xv[VPT];
      for (int k = 0; k < K; k += BLOCK) {
        float sum = stock_load_vector<T, VPT, BITS>(xp, xv);
        for (int row = 0; row < 4; row++) {
          const device uint8_t* wl = ws + row * in_vec_size_w;
          float s = sc[row * in_vec_size_g];
          float b = bs[row * in_vec_size_g];
          result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
        }
        ws += BLOCK * BP / PF;
        sc += BLOCK / GS;
        bs += BLOCK / GS;
        xp += BLOCK;
      }
    }
    """

private let qwen4RoutedLoopPrefix = """
    constexpr int BN = 4;
    constexpr int TG = TILE_GROUP;
    constexpr int R_TILES = I_SIZE / BN;
    constexpr int GROUPS_PER_SLOT = R_TILES / TG;
    static_assert(R_TILES % TG == 0, "tile group must divide routed tiles");
    threadgroup T split_up[4 * TG];
    threadgroup T split_gate[4 * TG];
    threadgroup uint route_expert;
    uint n_tile = threadgroup_position_in_grid.z;
    uint b_idx = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const device T* x_row = x + int(b_idx) * K_SIZE;

    if (int(n_tile) < N_TILES) {
      // Shared expert gate/up, split across the two SIMD groups.
      int out_row = int(n_tile) * BN;
      if (out_row >= N_SIZE) {
        return;
      }
      float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (sg == 0) {
        qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
            x_row, w_g, s_g, b_g, out_row, lane, gate);
      }
      if (sg == 1) {
        qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
            x_row, w_u, s_u, b_u, out_row, lane, up);
        for (int row = 0; row < 4; ++row) {
          T u = T(simd_sum(up[row]));
          if (lane == 0) {
            split_up[row] = u;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 1) {
        return;
      }
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        T g = T(simd_sum(gate[row]));
        T u = split_up[row];
        if (lane == 0 && n < N_SIZE) {
          const T s = Qwen4SharedSigmoid()(g);
          const T a = g * s;
          y[int(b_idx) * N_SIZE + n] = a * u;
        }
      }
      return;
    }

    if (int(n_tile) == N_TILES) {
      // Shared expert gate logit.
      int out_row = int(sg) * 4;
      if (out_row >= N2_SIZE) {
        return;
      }
      float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS2, GS2, PACKS_PER_THREAD2, K_SIZE, N2_SIZE>(
          x_row, w_l, s_l, b_l, out_row, lane, logit);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        float r = simd_sum(logit[row]);
        if (lane == 0 && n < N2_SIZE) {
          yl[int(b_idx) * N2_SIZE + n] = T(r);
        }
      }
      return;
    }

    // Routed experts: one threadgroup handles TILE_GROUP output tiles of one
    // (row, slot k), computing the route once.
    const int t = int(n_tile) - N_TILES - 1;
    const int k = t / GROUPS_PER_SLOT;
    const int tile_group = t - k * GROUPS_PER_SLOT;
    const int tile0 = tile_group * TG;
    const int slot = int(b_idx) * TOPK + k;

    if (sg == 0) {
      float v0[4];
      float v1[4];
      const device T* in = logits + size_t(b_idx) * 256;
      for (int i = 0; i < 4; i++) {
        v0[i] = float(in[int(lane) * 4 + i]);
        v1[i] = float(in[(32 + int(lane)) * 4 + i]);
      }
      float m0 = -metal::numeric_limits<float>::max();
      float m1 = -metal::numeric_limits<float>::max();
      for (int i = 0; i < 4; i++) {
        m0 = (m0 < v0[i]) ? v0[i] : m0;
        m1 = (m1 < v1[i]) ? v1[i] : m1;
      }
      m0 = simd_max(m0);
      m1 = simd_max(m1);
      const float maxval = simd_max(
          lane == 0 ? m0
                    : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
      float n0 = 0.0f;
      float n1 = 0.0f;
      for (int i = 0; i < 4; i++) {
        float e0 = metal::fast::exp(v0[i] - maxval);
        v0[i] = e0;
        n0 += e0;
        float e1 = metal::fast::exp(v1[i] - maxval);
        v1[i] = e1;
        n1 += e1;
      }
      n0 = simd_sum(n0);
      n1 = simd_sum(n1);
      const float normalizer = 1 / simd_sum(
          lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));

      uint keys[8];
      for (int i = 0; i < 4; i++) {
        const float p0 = float(bfloat(v0[i] * normalizer));
        const float p1 = float(bfloat(v1[i] * normalizer));
        keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
        keys[4 + i] =
            (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
      }

      const bool writeRoutes = (k == 0 && tile_group == 0);
      uint route_id = 0u;

      if (writeRoutes) {
        // Exact incumbent score-writing path for the first tile group of slot 0.
        float merged_probabilities[8];
        int merged_indices[8];
        for (int rank = 0; rank < 8; ++rank) {
          uint best = 0u;
          for (int j = 0; j < 8; ++j) {
            best = keys[j] > best ? keys[j] : best;
          }
          const uint winner = simd_max(best);
          const uint w = winner - 1u;
          merged_probabilities[rank] = as_type<float>(w & 0xFFFF0000u);
          merged_indices[rank] = int(w & 0xFFFFu);
          for (int j = 0; j < 8; ++j) {
            if (keys[j] == winner) {
              keys[j] = 0u;
            }
          }
        }
        bfloat rounded_denominator = bfloat(0.0f);
        for (int output = 0; output < 8; ++output) {
          rounded_denominator = bfloat(
              float(rounded_denominator)
              + merged_probabilities[8 - 1 - output]);
        }
        if (lane < 8) {
          const int output = int(lane);
          const int source = 7 - output;
          ids_out[int(b_idx) * 8 + output] = uint(merged_indices[source]);
          scores_out[int(b_idx) * 8 + output] = bfloat(
              merged_probabilities[source] / float(rounded_denominator));
        }
        route_id = uint(merged_indices[7]);
      } else {
        // Only the requested slot rank is needed.
        const int ranks = 8 - k;
        uint winner = 0u;
        if (ranks <= 4) {
          for (int rank = 0; rank < ranks; ++rank) {
            uint best = 0u;
            for (int j = 0; j < 8; ++j) {
              best = keys[j] > best ? keys[j] : best;
            }
            winner = simd_max(best);
            for (int j = 0; j < 8; ++j) {
              if (keys[j] == winner) {
                keys[j] = 0u;
              }
            }
          }
        } else {
          // Exact 19-comparator odd-even merge network, descending keys.
          #define Q_ROUTED_LOOP_CS(a, b) \
            do { \
              uint _qa = keys[a]; \
              uint _qb = keys[b]; \
              keys[a] = _qa > _qb ? _qa : _qb; \
              keys[b] = _qa > _qb ? _qb : _qa; \
            } while (0)
          Q_ROUTED_LOOP_CS(0, 1);
          Q_ROUTED_LOOP_CS(2, 3);
          Q_ROUTED_LOOP_CS(4, 5);
          Q_ROUTED_LOOP_CS(6, 7);
          Q_ROUTED_LOOP_CS(0, 2);
          Q_ROUTED_LOOP_CS(1, 3);
          Q_ROUTED_LOOP_CS(4, 6);
          Q_ROUTED_LOOP_CS(5, 7);
          Q_ROUTED_LOOP_CS(1, 2);
          Q_ROUTED_LOOP_CS(5, 6);
          Q_ROUTED_LOOP_CS(0, 4);
          Q_ROUTED_LOOP_CS(1, 5);
          Q_ROUTED_LOOP_CS(2, 6);
          Q_ROUTED_LOOP_CS(3, 7);
          Q_ROUTED_LOOP_CS(2, 4);
          Q_ROUTED_LOOP_CS(3, 5);
          Q_ROUTED_LOOP_CS(1, 2);
          Q_ROUTED_LOOP_CS(3, 4);
          Q_ROUTED_LOOP_CS(5, 6);
          #undef Q_ROUTED_LOOP_CS

          // Each lane keeps a sorted local queue. One simd_max per rank;
          // only the lane holding the global winner advances its head.
          for (int rank = 0; rank < ranks; ++rank) {
            winner = simd_max(keys[0]);
            if (keys[0] == winner) {
              for (int j = 0; j < 7; ++j) {
                keys[j] = keys[j + 1];
              }
              keys[7] = 0u;
            }
          }
        }
        route_id = (winner - 1u) & 0xFFFFu;
      }

      if (lane == 0) {
        route_expert = route_id;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint expert = route_expert;

    """

private let qwen4RoutedFrontLoopSource = qwen4RoutedLoopPrefix + """

    constexpr int PF_R = qmv_pack_factor<BITS_R>();
    constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
    const size_t row_w = size_t(K_SIZE * BP_R / PF_R);
    const size_t row_g = size_t(K_SIZE / GS_R);
    const size_t expert_rows = size_t(2 * I_SIZE);
    const device uint32_t* we = (const device uint32_t*)(
        (const device uint8_t*)w_r + size_t(expert) * expert_rows * row_w);
    const device T* se = s_r + size_t(expert) * expert_rows * row_g;
    const device T* be = b_r + size_t(expert) * expert_rows * row_g;

    for (int gt = 0; gt < TG; ++gt) {
      const int out_row = (tile0 + gt) * BN;
      float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (sg == 0) {
        stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
            x_row, we, se, be, out_row, lane, gate);
      }
      if (sg == 1) {
        stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
            x_row,
            (const device uint32_t*)(
                (const device uint8_t*)we + size_t(I_SIZE) * row_w),
            se + size_t(I_SIZE) * row_g,
            be + size_t(I_SIZE) * row_g,
            out_row, lane, up);
        for (int row = 0; row < 4; ++row) {
          T u = T(simd_sum(up[row]));
          if (lane == 0) {
            split_up[gt * 4 + row] = u;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        for (int row = 0; row < 4; ++row) {
          T g = T(simd_sum(gate[row]));
          T u = split_up[gt * 4 + row];
          if (lane == 0) {
            const T s = Qwen4SharedSigmoid()(g);
            const T a = g * s;
            yr[size_t(slot) * I_SIZE + out_row + row] = a * u;
          }
        }
      }
    }
    """

private let qwen4RoutedFrontLoopLanesSource = qwen4RoutedLoopPrefix + """

    constexpr int PF_R = qmv_pack_factor<BITS_R>();
    constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
    constexpr int PPT_R = 2;
    constexpr int VPT_R = PF_R * PPT_R;
    constexpr int BLOCK_R = VPT_R * 32;
    constexpr int SCALE_STEP_R = GS_R / VPT_R;
    static_assert(K_SIZE % BLOCK_R == 0, "whole routed blocks");
    const size_t row_w = size_t(K_SIZE * BP_R / PF_R);
    const size_t row_g = size_t(K_SIZE / GS_R);
    const size_t expert_rows = size_t(2 * I_SIZE);
    const device uint8_t* we = (const device uint8_t*)w_r
        + size_t(expert) * expert_rows * row_w;
    const device T* se = s_r + size_t(expert) * expert_rows * row_g;
    const device T* be = b_r + size_t(expert) * expert_rows * row_g;

    // K outer, tile group inner: one x load is reused by all TG output tiles.
    const device uint8_t* bank_w =
        we + (sg == 0 ? 0 : size_t(I_SIZE) * row_w);
    const device T* bank_s =
        se + (sg == 0 ? 0 : size_t(I_SIZE) * row_g);
    const device T* bank_b =
        be + (sg == 0 ? 0 : size_t(I_SIZE) * row_g);

    float result[TG][4];
    #pragma clang loop unroll(full)
    for (int gt = 0; gt < TG; ++gt) {
      #pragma clang loop unroll(full)
      for (int row = 0; row < 4; ++row) {
        result[gt][row] = 0.0f;
      }
    }

    const device T* xp_base = x_row + int(lane) * VPT_R;
    for (int kk = 0; kk < K_SIZE; kk += BLOCK_R) {
      float xv[VPT_R];
      const float sum = stock_load_vector<T, VPT_R, BITS_R>(xp_base + kk, xv);
      const size_t block_bytes = size_t(kk) * BP_R / PF_R;
      const size_t block_groups = size_t(kk) / GS_R;
      #pragma clang loop unroll(full)
      for (int gt = 0; gt < TG; ++gt) {
        const int out_row = (tile0 + gt) * BN;
        #pragma clang loop unroll(full)
        for (int row = 0; row < 4; ++row) {
          const int nrow = out_row + row;
          const device uint8_t* wptr =
              bank_w + size_t(nrow) * row_w
              + size_t(lane) * (PPT_R * BP_R) + block_bytes;
          const device T* sptr =
              bank_s + size_t(nrow) * row_g
              + size_t(lane / SCALE_STEP_R) + block_groups;
          const device T* bptr =
              bank_b + size_t(nrow) * row_g
              + size_t(lane / SCALE_STEP_R) + block_groups;
          result[gt][row] += qmv_qdot<VPT_R, BITS_R>(
              wptr, xv, float(*sptr), float(*bptr), sum);
        }
      }
    }

    #pragma clang loop unroll(full)
    for (int gt = 0; gt < TG; ++gt) {
      #pragma clang loop unroll(full)
      for (int row = 0; row < 4; ++row) {
        const T value = T(simd_sum(result[gt][row]));
        if (lane == 0) {
          if (sg == 0) {
            split_gate[gt * 4 + row] = value;
          } else {
            split_up[gt * 4 + row] = value;
          }
        }
      }
    }

    // One barrier for every tile in TILE_GROUP, then one lane per row.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && int(lane) < 4 * TG) {
      const int at = int(lane);
      const int gt = at / 4;
      const int row = at % 4;
      const T g = split_gate[at];
      const T u = split_up[at];
      const T s = Qwen4SharedSigmoid()(g);
      const T a = g * s;
      yr[size_t(slot) * I_SIZE + (tile0 + gt) * BN + row] = a * u;
    }
    """
