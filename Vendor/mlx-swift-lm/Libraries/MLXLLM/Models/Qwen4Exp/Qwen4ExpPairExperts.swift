// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The sparse block of two adjacent verify windows in one front and one tail.
//
// In gunjoh001's pair of copied windows (27e16b69) the DeltaNet inputs of both
// are one launch of eight rows, the experts two launches of four. Here the
// kernels the four-row windows use take the eight rows of both: their bands put
// the readers of one expert beside each other whatever their window. No expert
// is de-duplicated and nothing is sorted: each row keeps its own products,
// roundings and order of additions. Nothing but the launches changes: the pair
// loop, both windows' states and what the second window may not do stay as they
// are.
//
// The launches are compared at load with two four-row launches of the routes in
// use, every output, on real banks; a difference or an error keeps two
// launches. `DARKBLOOM_QWEN4_MTP_PAIR_EXPERTS=0` keeps them too.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPairExperts {
    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_EXPERTS")
    /// What serving takes now, always within what passed at load. A lab process
    /// may change it between requests.
    nonisolated(unsafe) static var live = enabled
    /// Joint blocks built (the lab's proof that the switch acts).
    nonisolated(unsafe) static var served = 0

    /// One window's input of its sparse block, handed out by
    /// `Qwen4ExpDecoderLayer.cbv2ForwardDeferred` instead of the block's result.
    final class Held {
        var rows: MLXArray?
    }

    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed

    /// Split-route paired front: route the 8 token rows once instead of
    /// 8,192 / 16,384 times across every routed SIMD group. Load-time
    /// bit-checked and timed against the single fused front over the complete
    /// paired block. Kill: `DARKBLOOM_QWEN4_MTP_PAIR_SPLIT_ROUTE=0`.
    static let splitRouteEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_SPLIT_ROUTE")

    private enum FrontPlan {
        case fused(Launch)
        case splitSharedRoute(sharedRoute: Launch, routed: Launch, qr: Int)
        case splitRouteFirst(route: Launch, indexed: Launch, qr: Int)

        var label: String {
            switch self {
            case .fused: "fused"
            case .splitSharedRoute(_, _, let qr): "split-shared-route-r\(qr)"
            case .splitRouteFirst(_, _, let qr): "split-route-first-r\(qr)"
            }
        }

        var isIncumbent: Bool {
            if case .fused = self { return true }
            return false
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected:
        (stream: StreamOrDevice, front: FrontPlan, tail: Launch)?

    private static func current() -> (front: FrontPlan, tail: Launch)? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return (found.front, found.tail)
    }
    static var isServed: Bool { current() != nil }

    /// Both windows' router scores from one launch
    /// (`Qwen4ExpRouterGEMV.applyPair`): the router bank is read once a layer
    /// for the pair. Taken only where `routerPairWins` held at load.
    /// `DARKBLOOM_QWEN4_MTP_PAIR_ROUTER=0` keeps one router launch a window.
    static let routerEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_ROUTER")
    nonisolated(unsafe) private static var routerJoint = false

    private static func scores(_ gate: Linear, _ first: MLXArray, _ second: MLXArray)
        -> (MLXArray, MLXArray)?
    {
        if lock.withLock({ routerJoint }),
            let pair = Qwen4ExpRouterGEMV.applyPair(gate, first, second)
        {
            return pair
        }
        guard let a = Qwen4ExpRouterGEMV.apply(gate, first),
            let b = Qwen4ExpRouterGEMV.apply(gate, second)
        else { return nil }
        return (a, b)
    }

    private struct ExpertBanks {
        let gate: Packed
        let up: Packed
        let gateLogit: Packed
        let down: Packed
        let routed: (gateUp: Packed, down: Packed)

        init?(_ block: Qwen35SparseMoeBlock) {
            typealias Folds = Qwen4ExpMoEDecodeFolds
            guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                let gate = Folds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
                let up = Folds.qmvPacking(block.sharedExpert.upProj, rows: 4),
                let gateLogit = Folds.qmvPacking(block.sharedExpertGate, rows: 4),
                let down = Folds.qmvPacking(block.sharedExpert.downProj, rows: 4),
                let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32))
            else { return nil }
            let shapes: Bool =
                gate.weight.shape == [512, 512] && up.weight.shape == [512, 512]
                && gateLogit.weight.shape == [1, 512] && down.weight.shape == [2048, 128]
            let groups: Bool =
                gate.groupSize == 128 && up.groupSize == 128 && gateLogit.groupSize == 64
                && down.groupSize == 128
            let bits: Bool =
                gate.bits == 8 && up.bits == 8 && gateLogit.bits == 8 && down.bits == 8
            let routed: Bool =
                banks.gateUp.bits == 4 && banks.gateUp.groupSize == 64
                && banks.gateUp.weight.shape == [256, 1024, 256]
                && banks.down.bits == 4 && banks.down.groupSize == 64
                && banks.down.weight.shape == [256, 2048, 64]
            guard shapes, groups, bits, routed else { return nil }
            self.gate = gate
            self.up = up
            self.gateLogit = gateLogit
            self.down = down
            self.routed = (banks.gateUp, banks.down)
        }
    }

    private static func front(
        _ plan: FrontPlan, _ banks: ExpertBanks, _ first: MLXArray, _ second: MLXArray,
        _ logits: (MLXArray, MLXArray)
    ) -> [MLXArray]? {
        guard first.shape == [1, 4, 2048], second.shape == [1, 4, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            logits.0.size == 4 * 256, logits.1.size == 4 * 256,
            logits.0.dtype == .bfloat16, logits.1.dtype == .bfloat16
        else { return nil }
        let l0 = logits.0.reshaped(4, 256)
        let l1 = logits.1.reshaped(4, 256)
        switch plan {
        case .fused(let launch):
            let weights = [banks.gate, banks.up, banks.gateLogit, banks.routed.gateUp]
            var inputs = [first, second]
            for q in weights { inputs += [q.weight, q.scales, q.biases] }
            inputs += [l0, l1]
            let out = launch(inputs)
            return out.count == 5 ? out : nil
        case .splitSharedRoute(let sharedRoute, let routed, _):
            let sharedWeights = [banks.gate, banks.up, banks.gateLogit]
            var srInputs = [first, second]
            for q in sharedWeights { srInputs += [q.weight, q.scales, q.biases] }
            srInputs += [l0, l1]
            let sr = sharedRoute(srInputs)
            guard sr.count == 4 else { return nil }
            let r = banks.routed.gateUp
            let yr = routed([first, second, r.weight, r.scales, r.biases, sr[2]])
            guard yr.count == 1 else { return nil }
            return [sr[0], sr[1], yr[0], sr[2], sr[3]]
        case .splitRouteFirst(let route, let indexed, _):
            let rt = route([l0, l1])
            guard rt.count == 2 else { return nil }
            let weights = [banks.gate, banks.up, banks.gateLogit, banks.routed.gateUp]
            var fInputs = [first, second]
            for q in weights { fInputs += [q.weight, q.scales, q.biases] }
            fInputs.append(rt[0])
            let fr = indexed(fInputs)
            guard fr.count == 3 else { return nil }
            return [fr[0], fr[1], fr[2], rt[0], rt[1]]
        }
    }

    private static func tail(
        _ launch: Launch, _ banks: ExpertBanks, _ front: [MLXArray]
    ) -> (MLXArray, MLXArray)? {
        let out = launch([
            front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2], front[3],
            banks.routed.down.weight, banks.routed.down.scales, banks.routed.down.biases,
            front[4], front[1],
        ])
        return out.count == 2 ? (out[0], out[1]) : nil
    }

    /// The router (one launch for both windows where checked, else one a
    /// window), then one front and one tail over eight rows. Nil: the block
    /// runs once a window.
    static func experts(
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard let found = current(), let banks = ExpertBanks(block),
            let logits = scores(block.gate, first, second),
            let products = front(found.front, banks, first, second, logits)
        else { return nil }
        return tail(found.tail, banks, products)
    }

    // MARK: - Load-time comparison

    /// Real banks of the first, a middle and the last layer, three input
    /// scales, all five front outputs and the block's result, tied router
    /// scores, experts shared by all eight rows and the contraction case; then
    /// the compiled trace the layers replay against the block alone.
    static func prepare(_ model: Qwen4ExpTextModelInner) {
        lock.withLock {
            selected = nil
            routerJoint = false
        }
        guard Qwen4ExpCopyPrefix.adjacentLayers > 0, enabled,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMV.isEnabled()
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let layers = spread(model.layers)
        if let pair = attempt({ try expertLaunches(layers.map(\.mlp)) }) {
            let fusedPlan: FrontPlan = .fused(pair.front)
            lock.withLock { selected = (.default, fusedPlan, pair.tail) }
            // Decided before the traces below are built: a trace keeps the
            // router and front plan it was built with.
            let wins: Bool? =
                routerEnabled
                ? attempt { try routerPairWins(layers.map(\.mlp), pair.front) ? true : nil } : nil
            if wins == true { lock.withLock { routerJoint = true } }
            let chosenFront: FrontPlan =
                splitRouteEnabled
                ? (attempt { try chooseSplitFront(layers.map(\.mlp), fused: pair.front, tailLaunch: pair.tail) }
                    ?? fusedPlan)
                : fusedPlan
            lock.withLock { selected = (.default, chosenFront, pair.tail) }
            var same: Bool? = attempt { try replayMatches(layers) ? true : nil }
            if same != true, !chosenFront.isIncumbent {
                lock.withLock { selected = (.default, fusedPlan, pair.tail) }
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, wins == true {
                // Back to one router launch a window, as before this choice.
                lock.withLock { routerJoint = false }
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true {
                lock.withLock { selected = nil }
                for layer in layers { layer.pairedExperts.reset() }
            }
            // The other layers' traces would be built in the first paired round.
            if same == true { _ = attempt { try warmTraces(model.layers) ? true : nil } }
        }
        served = 0
        let chosen = lock.withLock { selected }
        let ok = chosen != nil
        let routerOn = ok && lock.withLock { routerJoint }
        let frontMode = chosen?.front.label ?? "off"
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-pair-experts] load-time self-check: "
            + "\(ok ? "bit-exact" : "kept two launches"), \(String(format: "%.0f", ms)) ms\n"
            + "[qwen4-pair-router] \(routerOn ? "on" : "off")\n"
            + "[qwen4-pair-front] \(frontMode)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    private static func attempt<T>(_ body: () throws -> T?) -> T? {
        let result = try? withError { error -> T? in
            let value = try body()
            try error.check()
            return value
        }
        return result ?? nil
    }

    private static func spread<T>(_ items: [T]) -> [T] {
        guard items.count > 2 else { return items }
        return [items[0], items[items.count / 2], items[items.count - 1]]
    }

    private static func half(_ x: MLXArray, _ window: Int) -> MLXArray {
        contiguous(x[0..., (window * 4) ..< (window * 4 + 4), 0...])
    }

    private static func expertLaunches(_ blocks: [Qwen35SparseMoeBlock]) throws
        -> (front: Launch, tail: Launch)?
    {
        guard blocks.count == 3, let frontLaunch = Qwen4ExpExpertFront.pairedWindowsLaunch(),
            let tailLaunch = Qwen4ExpExpertTail.pairedWindowsLaunch()
        else { return nil }
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return nil }
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_4500 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                else { return nil }
                var routes = [(la, lb)]
                if i == 0, j == 0 { routes += syntheticLogits() }
                for logits in routes {
                    guard try matches(frontLaunch, tailLaunch, banks, a, b, logits) else { return nil }
                }
            }
        }
        guard try Qwen4ExpExpertFront.pairedContractionMatches(frontLaunch) else { return nil }
        return (frontLaunch, tailLaunch)
    }

    /// The two-input router against one launch a window on the probe layers:
    /// every score, and the front's five outputs when fed its two halves; then
    /// both timed, sixteen pairs of windows a sample. False keeps two launches.
    private static func routerPairWins(_ blocks: [Qwen35SparseMoeBlock], _ frontLaunch: Launch)
        throws -> Bool
    {
        var cases = [(gate: Linear, a: MLXArray, b: MLXArray)]()
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return false }
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_5300 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b),
                    let joint = Qwen4ExpRouterGEMV.applyPair(block.gate, a, b),
                    let want = front(.fused(frontLaunch), banks, a, b, (la, lb)),
                    let got = front(.fused(frontLaunch), banks, a, b, joint)
                else { return false }
                guard try Qwen4ExpExpertFront.matches([la, lb], [joint.0, joint.1]),
                    try Qwen4ExpExpertFront.matches(want, got)
                else { return false }
                cases.append((block.gate, a, b))
            }
        }
        guard !cases.isEmpty else { return false }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "pair router two inputs", outputs: 32, timeGraphConstruction: false
        ) { alternative, i in
            var out = [MLXArray]()
            for n in 0 ..< 16 {
                let c = cases[(i * 16 + n) % cases.count]
                if alternative {
                    guard let p = Qwen4ExpRouterGEMV.applyPair(c.gate, c.a, c.b) else { return [] }
                    out += [p.0, p.1]
                } else {
                    guard let p = Qwen4ExpRouterGEMV.apply(c.gate, c.a),
                        let q = Qwen4ExpRouterGEMV.apply(c.gate, c.b)
                    else { return [] }
                    out += [p, q]
                }
            }
            return out
        }
    }

    /// Bit-check and time split-route paired fronts (`routeFirst_R4`,
    /// `sharedRoute_R4`, `routeFirst_R2`) against the incumbent fused front
    /// over the complete paired block (`scores -> front -> tail`) sequentially
    /// across the spread layers. Any bit mismatch or non-winning median keeps
    /// the incumbent.
    private static func chooseSplitFront(
        _ blocks: [Qwen35SparseMoeBlock], fused: Launch, tailLaunch: Launch
    ) throws -> FrontPlan {
        let fusedPlan: FrontPlan = .fused(fused)
        var candidates = [(label: String, plan: FrontPlan)]()
        if let ri4 = Qwen4ExpExpertFront.pairedRouteIndexedLaunches(qr: 4) {
            candidates.append(
                ("pair front route+indexed r4 vs fused",
                 .splitRouteFirst(route: ri4.route, indexed: ri4.indexed, qr: 4)))
        }
        if let sr4 = Qwen4ExpExpertFront.pairedSplitLaunches(qr: 4) {
            candidates.append(
                ("pair front shared+route r4 vs current",
                 .splitSharedRoute(sharedRoute: sr4.sharedRoute, routed: sr4.routed, qr: 4)))
        }
        if let ri2 = Qwen4ExpExpertFront.pairedRouteIndexedLaunches(qr: 2) {
            candidates.append(
                ("pair front route+indexed r2 vs current",
                 .splitRouteFirst(route: ri2.route, indexed: ri2.indexed, qr: 2)))
        }
        guard !candidates.isEmpty else { return fusedPlan }
        struct ProbeCase {
            let gate: Linear
            let banks: ExpertBanks
            let a: MLXArray
            let b: MLXArray
            let routes: [(MLXArray, MLXArray)]
        }
        var cases = [ProbeCase]()
        var layerCases = [ProbeCase]()
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return fusedPlan }
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_6100 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let logits = scores(block.gate, a, b) else { return fusedPlan }
                var routes = [logits]
                if i == 0, j == 0 { routes += syntheticLogits() }
                let probe = ProbeCase(gate: block.gate, banks: banks, a: a, b: b, routes: routes)
                cases.append(probe)
                if j == 0 { layerCases.append(probe) }
            }
        }
        guard !layerCases.isEmpty else { return fusedPlan }
        var winner = fusedPlan
        for candidate in candidates {
            guard try planContractionMatches(candidate.plan) else { continue }
            var exact = true
            for probe in cases {
                for logits in probe.routes {
                    guard let want = front(fusedPlan, probe.banks, probe.a, probe.b, logits),
                        let got = front(candidate.plan, probe.banks, probe.a, probe.b, logits),
                        let wantTail = tail(tailLaunch, probe.banks, want),
                        let gotTail = tail(tailLaunch, probe.banks, got),
                        try Qwen4ExpExpertFront.matches(
                            want + [wantTail.0, wantTail.1], got + [gotTail.0, gotTail.1])
                    else {
                        exact = false
                        break
                    }
                }
                if !exact { break }
            }
            guard exact else { continue }
            let wins = try Qwen4ExpKernelChoice.preferAlternative(
                candidate.label, outputs: 2, timeGraphConstruction: false,
                trials: 12, cutoff: winner.isIncumbent ? 0.985 : 0.992
            ) { alternative, i in
                let plan = alternative ? candidate.plan : winner
                var outA: MLXArray?
                var outB: MLXArray?
                for step in 0 ..< layerCases.count {
                    let c = layerCases[(i + step) % layerCases.count]
                    let inA: MLXArray
                    let inB: MLXArray
                    if let prevA = outA, let prevB = outB {
                        inA = c.a + (prevA - prevA)
                        inB = c.b + (prevB - prevB)
                    } else {
                        inA = c.a
                        inB = c.b
                    }
                    guard let logits = scores(c.gate, inA, inB),
                        let products = front(plan, c.banks, inA, inB, logits),
                        let y = tail(tailLaunch, c.banks, products)
                    else { return [] }
                    outA = y.0
                    outB = y.1
                }
                guard let outA, let outB else { return [] }
                return [outA, outB]
            }
            if wins { winner = candidate.plan }
        }
        return winner
    }

    private static func planContractionMatches(_ plan: FrontPlan) throws -> Bool {
        try Qwen4ExpExpertFront.pairedContractionMatches { first, second, g, u, l, r, l0, l1 in
            switch plan {
            case .fused(let launch):
                var inputs = [first, second]
                for q in [g, u, l, r] { inputs += [q.weight, q.scales, q.biases] }
                inputs += [l0, l1]
                return launch(inputs)
            case .splitSharedRoute(let sharedRoute, let routed, _):
                var srInputs = [first, second]
                for q in [g, u, l] { srInputs += [q.weight, q.scales, q.biases] }
                srInputs += [l0, l1]
                let sr = sharedRoute(srInputs)
                guard sr.count == 4 else { return [] }
                let yr = routed([first, second, r.weight, r.scales, r.biases, sr[2]])
                guard yr.count == 1 else { return [] }
                return [sr[0], sr[1], yr[0], sr[2], sr[3]]
            case .splitRouteFirst(let route, let indexed, _):
                let rt = route([l0, l1])
                guard rt.count == 2 else { return [] }
                var fInputs = [first, second]
                for q in [g, u, l, r] { fInputs += [q.weight, q.scales, q.biases] }
                fInputs.append(rt[0])
                let fr = indexed(fInputs)
                guard fr.count == 3 else { return [] }
                return [fr[0], fr[1], fr[2], rt[0], rt[1]]
            }
        }
    }

    /// Scores of eight rows: tied, and four experts shared by every row at
    /// changing ranks beside four of its own.
    private static func syntheticLogits() -> [(MLXArray, MLXArray)] {
        var ties = [Float](repeating: 0, count: 4 * 256)
        ties[0] = 0.001
        var shared = [Float](repeating: 0, count: 8 * 256)
        for t in 0 ..< 8 {
            for slot in 0 ..< 8 {
                let expert = slot < 4 ? [0, 255, 1, 254][slot] : 8 * t + slot
                shared[t * 256 + expert] = 4 + Float((slot + 3 * t) % 8) * 0.5
            }
        }
        let tie = MLXArray(ties).reshaped(1, 4, 256).asType(.bfloat16)
        let both = MLXArray(shared).reshaped(1, 8, 256).asType(.bfloat16)
        return [(tie, tie), (half(both, 0), half(both, 1))]
    }

    /// One case against the four-row front and tail in use, every output.
    private static func matches(
        _ frontLaunch: Launch, _ tailLaunch: Launch, _ banks: ExpertBanks,
        _ a: MLXArray, _ b: MLXArray, _ logits: (MLXArray, MLXArray)
    ) throws -> Bool {
        guard let joint = front(.fused(frontLaunch), banks, a, b, logits),
            let combined = tail(tailLaunch, banks, joint)
        else { return false }
        var fronts = [Qwen4ExpExpertFront.Output]()
        var tails = [MLXArray]()
        for (x, scores) in [(a, logits.0), (b, logits.1)] {
            let problem = Qwen4ExpExpertFront(
                gate: banks.gate, up: banks.up, gateLogit: banks.gateLogit,
                routed: banks.routed.gateUp, logits: scores.reshaped(1, 4, 256), adjacent: true)
            guard let one = problem.run(problem.method(for: x), x) else { return false }
            let alone = Qwen4ExpExpertTail(shared: banks.down, routed: banks.routed.down, rows: 4)
            guard
                let y = alone.apply(one.swiglu, front: one)
                    ?? Qwen4ExpAffineQMV.tryMoETail(
                        sharedX: one.swiglu, shared: banks.down, routedX: one.routed,
                        indices: one.ids, routed: banks.routed.down, scores: one.scores,
                        gate: one.gateLogit, rows: 4, topK: 8, rowsAdjacent: true)
            else { return false }
            fronts.append(one)
            tails.append(y.reshaped(1, 4, 2048))
        }
        let (p, q) = (fronts[0], fronts[1])
        let reference = [
            concatenated([p.swiglu, q.swiglu], axis: 1),
            concatenated([p.gateLogit, q.gateLogit], axis: 1),
            concatenated([p.routed, q.routed], axis: 0),
            concatenated([p.ids, q.ids], axis: 0),
            concatenated([p.scores, q.scores], axis: 0),
        ]
        return try Qwen4ExpExpertFront.matches(
            reference + tails, joint + [combined.0, combined.1])
    }

    /// Build and replay every layer's compiled trace once, so that no trace is
    /// first built inside a timed paired round. Results are not compared here.
    private static func warmTraces(_ layers: [Qwen4ExpDecoderLayer]) throws -> Bool {
        for (i, layer) in layers.enumerated() {
            for j in 0 ..< 2 {
                let key = MLXRandom.key(UInt64(0x5041_5700 + 8 * i + j))
                let x = MLXRandom.normal([1, 8, 2048], key: key).asType(.bfloat16)
                guard let joint = layer.pairedExperts.run(layer.mlp, half(x, 0), half(x, 1))
                else { continue }
                try checkedEval([joint.0, joint.1])
            }
        }
        return true
    }

    private static func replayMatches(_ layers: [Qwen4ExpDecoderLayer]) throws -> Bool {
        for (i, layer) in layers.enumerated() {
            for j in 0 ..< 2 {  // the second call replays the trace
                let key = MLXRandom.key(UInt64(0x5041_5200 + 8 * i + j))
                let x = MLXRandom.normal([1, 8, 2048], key: key).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let joint = layer.pairedExperts.run(layer.mlp, a, b),
                    try Qwen4ExpExpertFront.matches(
                        [layer.mlp(a), layer.mlp(b)], [joint.0, joint.1])
                else { return false }
            }
        }
        return true
    }
}

/// A layer's sparse block over two windows, replayed as one compiled trace
/// like the one-window block (`Qwen35SparseMoeBlock.qwen4CompiledDecode`), with
/// that trace's conditions. The trace holds the checkpoint banks as constants.
final class Qwen4ExpPairedBlock: @unchecked Sendable {
    private let lock = NSLock()
    private var compiled: (@Sendable ([MLXArray]) -> [MLXArray])?

    /// Nil where the joint launches are not selected or decline.
    func run(
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard Qwen4ExpPairExperts.isServed, Qwen4ExpCompiledMoE.isEnabled,
            Qwen4ExpFusions.isEnabled, SwitchGLUSortScope.minimumAssignments == nil,
            !CBv2ForwardShapeObservation.isActive, first.shape == [1, 4, 2048],
            second.shape == first.shape, first.dtype == .bfloat16, second.dtype == .bfloat16
        else { return nil }
        let out = trace(block)([first, second])
        guard out.count == 2 else { return nil }
        Qwen4ExpPairExperts.served += 1
        return (out[0], out[1])
    }

    /// Forget the trace (load-time only: a trace keeps the router it was built with).
    func reset() {
        lock.withLock { compiled = nil }
    }

    private func trace(_ block: Qwen35SparseMoeBlock) -> @Sendable ([MLXArray]) -> [MLXArray] {
        lock.withLock {
            if let compiled { return compiled }
            // The layer owns both the block and this trace.
            nonisolated(unsafe) let body = compile(inputs: [], outputs: []) {
                [unowned block] (args: [MLXArray]) -> [MLXArray] in
                Qwen4ExpPairExperts.experts(block, args[0], args[1]).map { [$0.0, $0.1] } ?? []
            }
            let run: @Sendable ([MLXArray]) -> [MLXArray] = { body($0) }
            compiled = run
            return run
        }
    }
}
