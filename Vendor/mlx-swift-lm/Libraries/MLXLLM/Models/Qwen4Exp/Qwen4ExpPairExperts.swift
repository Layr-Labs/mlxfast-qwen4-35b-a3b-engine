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

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected:
        (
            stream: StreamOrDevice, front: Launch, tail: Launch, packed: Bool, route: Launch?,
            dedup: Qwen4ExpPairDedup8.Plan?
        )?

    private static func current() -> (
        front: Launch, tail: Launch, packed: Bool, route: Launch?, dedup: Qwen4ExpPairDedup8.Plan?
    )? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return (found.front, found.tail, found.packed, found.route, found.dedup)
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
        _ launch: Launch, _ banks: ExpertBanks, _ first: MLXArray, _ second: MLXArray,
        _ logits: (MLXArray, MLXArray), packed: Bool = false, route: Launch? = nil
    ) -> [MLXArray]? {
        guard first.shape == [1, 4, 2048], second.shape == [1, 4, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            logits.0.size == 4 * 256, logits.1.size == 4 * 256,
            logits.0.dtype == .bfloat16, logits.1.dtype == .bfloat16
        else { return nil }
        var inputs = [first, second]
        for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
        let routed = banks.routed.gateUp
        if packed {
            guard let copy = Qwen4ExpPackedScales.bank(for: routed.weight) else { return nil }
            inputs += [routed.weight, copy.p, copy.nibbles, copy.table, copy.params]
        } else {
            inputs += [routed.weight, routed.scales, routed.biases]
        }
        let l0 = logits.0.reshaped(4, 256)
        let l1 = logits.1.reshaped(4, 256)
        if let route {
            // Split route: ids and scores once, then the front reads the ids.
            let picked = route([l0, l1])
            guard picked.count == 2 else { return nil }
            let out = launch(inputs + [picked[0]])
            return out.count == 3 ? [out[0], out[1], out[2], picked[0], picked[1]] : nil
        }
        inputs += [l0, l1]
        let out = launch(inputs)
        return out.count == 5 ? out : nil
    }

    private static func tail(
        _ launch: Launch, _ banks: ExpertBanks, _ front: [MLXArray], packed: Bool = false
    ) -> (MLXArray, MLXArray)? {
        var inputs = [
            front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2], front[3],
            banks.routed.down.weight,
        ]
        if packed {
            guard let copy = Qwen4ExpPackedScales.bank(for: banks.routed.down.weight) else {
                return nil
            }
            inputs += [copy.p, copy.nibbles, copy.table, copy.params]
        } else {
            inputs += [banks.routed.down.scales, banks.routed.down.biases]
        }
        inputs += [front[4], front[1]]
        let out = launch(inputs)
        return out.count == 2 ? (out[0], out[1]) : nil
    }

    private static func runDedup(
        _ dedup: Qwen4ExpPairDedup8.Plan, stockFront: Launch, stockTail: Launch,
        _ banks: ExpertBanks, _ first: MLXArray, _ second: MLXArray,
        _ logits: (MLXArray, MLXArray)
    ) -> (front: [MLXArray], tail: (MLXArray, MLXArray))? {
        guard first.shape == [1, 4, 2048], second.shape == [1, 4, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            logits.0.size == 4 * 256, logits.1.size == 4 * 256,
            logits.0.dtype == .bfloat16, logits.1.dtype == .bfloat16
        else { return nil }
        let l0 = logits.0.reshaped(4, 256)
        let l1 = logits.1.reshaped(4, 256)
        let products: [MLXArray]
        let compactArrays: [MLXArray]?
        if let dedupFront = dedup.front, let rcLaunch = dedup.routeCompact {
            let rc = rcLaunch([l0, l1])
            guard rc.count == 6 else { return nil }
            var finputs = [first, second]
            for q in [banks.gate, banks.up, banks.gateLogit, banks.routed.gateUp] {
                finputs += [q.weight, q.scales, q.biases]
            }
            finputs += [rc[2], rc[3], rc[4], rc[5]]
            let fout = dedupFront(finputs)
            guard fout.count == 3 else { return nil }
            products = [fout[0], fout[1], fout[2], rc[0], rc[1]]
            compactArrays = [rc[2], rc[3], rc[4], rc[5]]
        } else {
            guard let p = front(stockFront, banks, first, second, logits) else { return nil }
            products = p
            compactArrays = nil
        }
        if let dedupTail = dedup.tail, let combine = dedup.combine {
            let comp: [MLXArray]
            if let existing = compactArrays {
                comp = existing
            } else {
                guard let compLaunch = dedup.compactOnly else { return nil }
                let c = compLaunch([products[3]])
                guard c.count == 4 else { return nil }
                comp = c
            }
            let tinputs: [MLXArray] = [
                products[0], banks.down.weight, banks.down.scales, banks.down.biases,
                products[2], comp[0], comp[1], comp[2], comp[3],
                banks.routed.down.weight, banks.routed.down.scales, banks.routed.down.biases,
                products[4], products[1],
            ]
            let tout = dedupTail(tinputs)
            guard tout.count == 2 else { return nil }
            let cout = combine([tout[0], tout[1]])
            guard cout.count == 2 else { return nil }
            return (products, (cout[0], cout[1]))
        }
        guard let t = tail(stockTail, banks, products) else { return nil }
        return (products, t)
    }

    /// The router (one launch for both windows where checked, else one a
    /// window), then one front and one tail over eight rows. Nil: the block
    /// runs once a window.
    static func experts(
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard let found = current(), let banks = ExpertBanks(block),
            let logits = scores(block.gate, first, second)
        else { return nil }
        if let dedup = found.dedup {
            return runDedup(
                dedup, stockFront: found.front, stockTail: found.tail,
                banks, first, second, logits)?.tail
        }
        guard
            let products = front(
                found.front, banks, first, second, logits, packed: found.packed, route: found.route)
        else { return nil }
        return tail(found.tail, banks, products, packed: found.packed)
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
        // With DARKBLOOM_QWEN4_PACKED_SCALES_JOINT=1 the launches over the packed
        // routed banks come first; any difference keeps the dense launches below.
        for packed in Qwen4ExpPackedScales.jointEnabled ? [true, false] : [false] {
            guard let pair = attempt({ try expertLaunches(layers.map(\.mlp), packed: packed) })
            else { continue }
            lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil) }
            // Split route (off unless asked for): taken only if bit-equal and faster.
            var splitRoute: Launch?
            if Qwen4ExpExpertFront.pairSplitRouteEnabled,
                let route = Qwen4ExpExpertFront.pairedRouteLaunch(),
                let split = Qwen4ExpExpertFront.pairedWindowsLaunch(packed: packed, routeFirst: true),
                attempt({
                    try splitRouteWins(
                        layers.map(\.mlp), pair, split, route, packed: packed) ? true : nil
                }) == true
            {
                lock.withLock { selected = (.default, split, pair.tail, packed, route, nil) }
                splitRoute = route
            }
            // Exact 8-token paired MoE dedup (pinned when bit-exact; zero timing race).
            var dedupPlan: Qwen4ExpPairDedup8.Plan?
            if !packed, splitRoute == nil,
                Qwen4ExpPairDedup8.frontEnabled || Qwen4ExpPairDedup8.tailEnabled,
                let checked = attempt({ try prepareDedup(layers.map(\.mlp), stock: pair) })
            {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, checked) }
                dedupPlan = checked
            }
            // Decided before the traces below are built: a trace keeps the
            // router it was built with.
            let wins: Bool? =
                routerEnabled
                ? attempt {
                    try routerPairWins(layers.map(\.mlp), pair.front, packed: packed) ? true : nil
                } : nil
            if wins == true { lock.withLock { routerJoint = true } }
            var same: Bool? = attempt { try replayMatches(layers) ? true : nil }
            if same != true, dedupPlan != nil {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil) }
                for layer in layers { layer.pairedExperts.reset() }
                dedupPlan = nil
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, splitRoute != nil {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil) }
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
                continue
            }
            // The other layers' traces would be built in the first paired round.
            _ = attempt { try warmTraces(model.layers) ? true : nil }
            break
        }
        served = 0
        let ok = lock.withLock { selected != nil }
        let routerOn = ok && lock.withLock { routerJoint }
        let splitOn = ok && lock.withLock { selected?.route.map { _ in true } ?? false }
        let dedupFrontOn = ok && lock.withLock { selected?.dedup?.front != nil }
        let dedupTailOn = ok && lock.withLock { selected?.dedup?.tail != nil }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-pair-experts] load-time self-check: "
            + "\(ok ? "bit-exact" : "kept two launches"), \(String(format: "%.0f", ms)) ms\n"
            + "[qwen4-pair-router] \(routerOn ? "on" : "off")\n"
            + "[qwen4-pair-split-route] \(splitOn ? "on" : "off")\n"
            + "[qwen4-pair-dedup8] front=\(dedupFrontOn ? "on" : "off") tail=\(dedupTailOn ? "on" : "off")\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    private static func prepareDedup(
        _ blocks: [Qwen35SparseMoeBlock], stock: (front: Launch, tail: Launch)
    ) throws -> Qwen4ExpPairDedup8.Plan? {
        let wantFront = Qwen4ExpPairDedup8.frontEnabled
        let wantTail = Qwen4ExpPairDedup8.tailEnabled
        guard wantFront || wantTail else { return nil }
        let frontLaunch = wantFront ? Qwen4ExpPairDedup8.dedupFrontLaunch() : nil
        let tailLaunch = wantTail ? Qwen4ExpPairDedup8.dedupTailLaunch() : nil
        let candidates: [(Launch?, Launch?)] = {
            var list = [(Launch?, Launch?)]()
            if frontLaunch != nil && tailLaunch != nil {
                list.append((frontLaunch, tailLaunch))
            }
            if frontLaunch != nil { list.append((frontLaunch, nil)) }
            if tailLaunch != nil { list.append((nil, tailLaunch)) }
            return list
        }()
        for (candFront, candTail) in candidates {
            let plan = Qwen4ExpPairDedup8.Plan(
                routeCompact: candFront != nil ? Qwen4ExpPairDedup8.routeCompactLaunch() : nil,
                compactOnly: (candFront == nil && candTail != nil)
                    ? Qwen4ExpPairDedup8.compactOnlyLaunch() : nil,
                front: candFront,
                tail: candTail,
                combine: candTail != nil ? Qwen4ExpPairDedup8.combineLaunch() : nil)
            var ok: Bool?
            do {
                ok = try withError { error -> Bool? in
                    let result: Bool? = try { () throws -> Bool? in
                        for (i, block) in blocks.enumerated() {
                            guard let banks = ExpertBanks(block) else { return nil }
                            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                                let key = MLXRandom.key(UInt64(0x5041_4D00 + 8 * i + j))
                                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                                let (a, b) = (half(x, 0), half(x, 1))
                                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                                else { return nil }
                                var routes = [(la, lb)]
                                if i == 0, j == 0 { routes += syntheticLogits() }
                                for (ri, logits) in routes.enumerated() {
                                    guard
                                        let wantFrontOut = front(stock.front, banks, a, b, logits),
                                        let wantTailOut = tail(stock.tail, banks, wantFrontOut),
                                        let got = runDedup(
                                            plan, stockFront: stock.front, stockTail: stock.tail,
                                            banks, a, b, logits)
                                    else {
                                        FileHandle.standardError.write(
                                            Data("[qwen4-pair-dedup8] nil output f=\(candFront != nil) t=\(candTail != nil) i=\(i) j=\(j) ri=\(ri)\n".utf8))
                                        return nil
                                    }
                                    if try !Qwen4ExpExpertFront.matches(wantFrontOut, got.front) {
                                        FileHandle.standardError.write(
                                            Data("[qwen4-pair-dedup8] front mismatch f=\(candFront != nil) t=\(candTail != nil) i=\(i) j=\(j) ri=\(ri)\n".utf8))
                                        return nil
                                    }
                                    if try !Qwen4ExpExpertFront.matches(
                                        [wantTailOut.0, wantTailOut.1], [got.tail.0, got.tail.1])
                                    {
                                        FileHandle.standardError.write(
                                            Data("[qwen4-pair-dedup8] tail mismatch f=\(candFront != nil) t=\(candTail != nil) i=\(i) j=\(j) ri=\(ri)\n".utf8))
                                        return nil
                                    }
                                }
                            }
                        }
                        if let df = plan.front, let rc = plan.routeCompact {
                            guard
                                try Qwen4ExpPairDedup8.contractionMatches(
                                    routeCompact: rc, dedupFront: df, stockFront: stock.front)
                            else {
                                FileHandle.standardError.write(
                                    Data("[qwen4-pair-dedup8] contraction mismatch\n".utf8))
                                return nil
                            }
                        }
                        return true
                    }()
                    try error.check()
                    return result
                }
            } catch {
                FileHandle.standardError.write(
                    Data("[qwen4-pair-dedup8] error f=\(candFront != nil) t=\(candTail != nil): \(error)\n".utf8))
                ok = nil
            }
            if ok == true { return plan }
        }
        return nil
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

    private static func expertLaunches(_ blocks: [Qwen35SparseMoeBlock], packed: Bool) throws
        -> (front: Launch, tail: Launch)?
    {
        guard blocks.count == 3,
            let frontLaunch = Qwen4ExpExpertFront.pairedWindowsLaunch(packed: packed),
            let tailLaunch = Qwen4ExpExpertTail.pairedWindowsLaunch(packed: packed)
        else { return nil }
        if packed {
            for block in blocks {
                guard let banks = ExpertBanks(block),
                    Qwen4ExpPackedScales.bank(for: banks.routed.gateUp.weight) != nil,
                    Qwen4ExpPackedScales.bank(for: banks.routed.down.weight) != nil
                else { return nil }
            }
        }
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
                    guard try matches(frontLaunch, tailLaunch, banks, a, b, logits, packed: packed)
                    else { return nil }
                }
            }
        }
        guard try Qwen4ExpExpertFront.pairedContractionMatches(frontLaunch, packed: packed)
        else { return nil }
        return (frontLaunch, tailLaunch)
    }

    /// The split-route front against the fused one on the probe layers: all five
    /// outputs (and the contraction case), then the chain front, tail timed over
    /// the three layers. False keeps the fused front.
    private static func splitRouteWins(
        _ blocks: [Qwen35SparseMoeBlock], _ fused: (front: Launch, tail: Launch), _ split: Launch,
        _ route: Launch, packed: Bool
    ) throws -> Bool {
        var cases = [(banks: ExpertBanks, a: MLXArray, b: MLXArray, logits: (MLXArray, MLXArray))]()
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return false }
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_5800 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                else { return false }
                var routes = [(la, lb)]
                if i == 0, j == 0 { routes += syntheticLogits() }
                for logits in routes {
                    guard
                        let want = front(fused.front, banks, a, b, logits, packed: packed),
                        let got = front(split, banks, a, b, logits, packed: packed, route: route),
                        try Qwen4ExpExpertFront.matches(want, got)
                    else { return false }
                }
                cases.append((banks, a, b, (la, lb)))
            }
        }
        guard !cases.isEmpty else { return false }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "pair split route vs fused front", outputs: 2, timeGraphConstruction: false,
            trials: 12, cutoff: 0.985
        ) { alternative, i in
            var outA: MLXArray?
            var outB: MLXArray?
            for step in 0 ..< 3 {
                let c = cases[(i * 3 + step * 3) % cases.count]
                let inA = outA.map { c.a + ($0 - $0) } ?? c.a
                let inB = outB.map { c.b + ($0 - $0) } ?? c.b
                guard
                    let products = front(
                        alternative ? split : fused.front, c.banks, inA, inB, c.logits,
                        packed: packed, route: alternative ? route : nil),
                    let y = tail(fused.tail, c.banks, products, packed: packed)
                else { return [] }
                outA = y.0
                outB = y.1
            }
            guard let outA, let outB else { return [] }
            return [outA, outB]
        }
    }

    /// The two-input router against one launch a window on the probe layers:
    /// every score, and the front's five outputs when fed its two halves; then
    /// both timed, sixteen pairs of windows a sample. False keeps two launches.
    private static func routerPairWins(
        _ blocks: [Qwen35SparseMoeBlock], _ frontLaunch: Launch, packed: Bool = false
    ) throws -> Bool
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
                    let want = front(frontLaunch, banks, a, b, (la, lb), packed: packed),
                    let got = front(frontLaunch, banks, a, b, joint, packed: packed)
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
        _ a: MLXArray, _ b: MLXArray, _ logits: (MLXArray, MLXArray), packed: Bool = false
    ) throws -> Bool {
        guard let joint = front(frontLaunch, banks, a, b, logits, packed: packed),
            let combined = tail(tailLaunch, banks, joint, packed: packed)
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
