// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// A route and the gate/up products for one short verification window.
/// The plan stores no weights, activations, routing decisions or tokens.
struct Qwen4ExpExpertFront {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    typealias Output = (
        swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray, ids: MLXArray, scores: MLXArray
    )
    enum Method: String {
        case folded, separate, deduplicated
    }

    let gate: Packed
    let up: Packed
    let gateLogit: Packed
    let routed: Packed
    let logits: MLXArray
    let adjacent: Bool

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Method]()

    private func eligible(_ x: MLXArray) -> Bool {
        guard adjacent, x.ndim == 3, x.dim(0) == 1, (2 ... 4).contains(x.dim(1)),
            x.dim(2) == 2048, x.dtype == .bfloat16,
            logits.shape == [1, x.dim(1), 256], logits.dtype == .bfloat16,
            gate.bits == 8, gate.groupSize == 128, gate.weight.shape == [512, 512],
            up.bits == 8, up.groupSize == 128, up.weight.shape == [512, 512],
            gateLogit.bits == 8, gateLogit.groupSize == 64, gateLogit.weight.shape == [1, 512],
            routed.bits == 4, routed.groupSize == 64, routed.weight.shape == [256, 1024, 256]
        else { return false }
        return true
    }

    func method(for x: MLXArray) -> Method {
        guard eligible(x), Qwen4ExpAffineQMV.frontPairedOverride == nil,
            Qwen4ExpAffineQMV.frontSplitOverride == nil,
            Qwen4ExpAffineQMV.frontEarlyRanksOverride == nil,
            Qwen4ExpAffineQMV.expertOrderOverride == nil
        else { return .folded }
        let width = x.dim(1)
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

    /// The folded kernel uses one launch. Both alternatives use two. Measure
    /// the two together, including the cost of the new dependency. Use three
    /// different layer banks to avoid timing repeated reads of a single bank.
    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        typealias Folds = Qwen4ExpMoEDecodeFolds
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
            lock.withLock { selected[rows] = best }
            let message = "[qwen4-expert-front] rows=\(rows) selected \(best.rawValue)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
    }

    private static func select(_ blocks: [Qwen35SparseMoeBlock], rows: Int) throws -> Method {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        var probes = [(problem: Self, x: MLXArray, reference: [MLXArray])]()
        for (i, block) in blocks.enumerated() {
            let seed = UInt64(0x4652_4F4E + 8 * rows + i)
            let x = MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(seed)).asType(.bfloat16)
            guard let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: rows),
                let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: rows),
                let l = Folds.qmvPacking(block.sharedExpertGate, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([rows, 8], dtype: .uint32)),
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
            let wins = (try? withError { error -> Bool in
                for (problem, x, reference) in probes {
                    let result = problem.outputs(method, x)
                    try error.check()
                    guard result.count == 5 else { return false }
                    try checkedEval(result)
                    for (a, b) in zip(reference, result) {
                        guard Qwen4ExpPrefillMoE.sameBits(a, b) else { return false }
                    }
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
            }) ?? false
            if wins { best = method }
        }
        return best
    }
}
