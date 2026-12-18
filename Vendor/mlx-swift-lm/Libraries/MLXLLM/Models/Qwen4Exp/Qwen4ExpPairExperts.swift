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

    private enum TailMode {
        case standard
        case tgpDedup
        case tgpDedupIds
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected:
        (
            stream: StreamOrDevice, front: Launch, tail: Launch, packed: Bool, route: Launch?,
            dedupRoute: Launch?, tailMode: TailMode
        )?

    private static func current() -> (
        front: Launch, tail: Launch, packed: Bool, route: Launch?, dedupRoute: Launch?,
        tailMode: TailMode
    )? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return (
            found.front, found.tail, found.packed, found.route, found.dedupRoute, found.tailMode
        )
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

    private static func frontWithDedup(
        _ launch: Launch, _ banks: ExpertBanks, _ first: MLXArray, _ second: MLXArray,
        _ logits: (MLXArray, MLXArray), packed: Bool = false, route: Launch? = nil,
        dedupRoute: Launch? = nil
    ) -> (outputs: [MLXArray], dedup: [MLXArray]?)? {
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
        if let dedupRoute {
            let picked = dedupRoute([l0, l1])
            guard picked.count == 5 else { return nil }
            let out = launch(inputs + [picked[2], picked[3], picked[4]])
            guard out.count == 3 else { return nil }
            return (
                [out[0], out[1], out[2], picked[0], picked[1]],
                [picked[2], picked[3], picked[4]]
            )
        }
        if let route {
            // Split route: ids and scores once, then the front reads the ids.
            let picked = route([l0, l1])
            guard picked.count == 2 else { return nil }
            let out = launch(inputs + [picked[0]])
            return out.count == 3 ? ([out[0], out[1], out[2], picked[0], picked[1]], nil) : nil
        }
        inputs += [l0, l1]
        let out = launch(inputs)
        return out.count == 5 ? (out, nil) : nil
    }

    private static func front(
        _ launch: Launch, _ banks: ExpertBanks, _ first: MLXArray, _ second: MLXArray,
        _ logits: (MLXArray, MLXArray), packed: Bool = false, route: Launch? = nil,
        dedupRoute: Launch? = nil
    ) -> [MLXArray]? {
        frontWithDedup(
            launch, banks, first, second, logits, packed: packed, route: route,
            dedupRoute: dedupRoute)?.outputs
    }

    private static func tail(
        _ launch: Launch, _ banks: ExpertBanks, _ front: [MLXArray], packed: Bool = false,
        dedup: [MLXArray]? = nil, tailMode: TailMode = .standard
    ) -> (MLXArray, MLXArray)? {
        if tailMode == .tgpDedup {
            guard !packed, let dedup, dedup.count == 3 else { return nil }
            let inputs = [
                front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2],
                dedup[0], dedup[1], dedup[2],
                banks.routed.down.weight, banks.routed.down.scales, banks.routed.down.biases,
                front[4], front[1],
            ]
            let out = launch(inputs)
            return out.count == 2 ? (out[0], out[1]) : nil
        }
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

    /// The router (one launch for both windows where checked, else one a
    /// window), then one front and one tail over eight rows. Nil: the block
    /// runs once a window.
    static func experts(
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard let found = current(), let banks = ExpertBanks(block),
            let logits = scores(block.gate, first, second),
            let built = frontWithDedup(
                found.front, banks, first, second, logits, packed: found.packed,
                route: found.route, dedupRoute: found.dedupRoute)
        else { return nil }
        return tail(
            found.tail, banks, built.outputs, packed: found.packed,
            dedup: built.dedup, tailMode: found.tailMode)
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
        Qwen4ExpRouterGEMV.setPairCompactSelected(false)
        // Single-window QR=4 check before any compiled MoE trace is created.
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let layers = spread(model.layers)
        Qwen4ExpExpertFront.prepareOneGroupR4(layers)
        guard Qwen4ExpCopyPrefix.adjacentLayers > 0, enabled,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMV.isEnabled()
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var dedup1PassSelected = false
        var tgpTailSelected: String?
        // With DARKBLOOM_QWEN4_PACKED_SCALES_JOINT=1 the launches over the packed
        // routed banks come first; any difference keeps the dense launches below.
        for packed in Qwen4ExpPackedScales.jointEnabled ? [true, false] : [false] {
            guard let pair = attempt({ try expertLaunches(layers.map(\.mlp), packed: packed) })
            else { continue }
            lock.withLock {
                selected = (.default, pair.front, pair.tail, packed, nil, nil, .standard)
            }
            // Deduplicated 8-row front: 1-TG route+compact (heavy-first) + 8x shared
            // reuse + unique-expert routed reuse. Bit-checked on all probes +
            // contraction, raced on realistic 38/64-unique overlapping routes.
            var dedupOn = false
            var dedup1PassOn = false
            var baseDedupFront: Launch?
            var baseDedupRoute: Launch?
            if !packed, Qwen4ExpExpertFront.pairDedupEnabled,
                let dedupRoute = Qwen4ExpExpertFront.pairedDedupRouteLaunch(),
                let dedupFront = Qwen4ExpExpertFront.pairedDedupFrontLaunch(),
                attempt({
                    try dedupFrontWins(layers.map(\.mlp), pair, dedupFront, dedupRoute) ? true : nil
                }) == true
            {
                lock.withLock {
                    selected = (.default, dedupFront, pair.tail, false, nil, dedupRoute, .standard)
                }
                dedupOn = true
                baseDedupFront = dedupFront
                baseDedupRoute = dedupRoute
            }
            // Single-pass 8-token deduplicated front (48 GPR, 0 B spill, 8 KiB TGP):
            // pure-register cnt==1 fast path + 1x weight read for all cnt=2..8 heavy
            // experts. Bit-checked on all probes (including cnt=1..8) and load-raced
            // against the current incumbent front.
            if !packed, Qwen4ExpExpertFront.pairDedupEnabled,
                Qwen4ExpExpertFront.pairDedup1PassEnabled,
                let dedupRoute = baseDedupRoute ?? Qwen4ExpExpertFront.pairedDedupRouteLaunch(),
                let onePass = Qwen4ExpExpertFront.pairedDedupFront1PassLaunch(),
                attempt({
                    try dedupFront1PassWins(
                        layers.map(\.mlp), pair,
                        incumbentFront: baseDedupFront ?? pair.front,
                        incumbentDedupRoute: baseDedupFront != nil ? dedupRoute : nil,
                        onePassFront: onePass, dedupRoute: dedupRoute) ? true : nil
                }) == true
            {
                lock.withLock {
                    selected = (.default, onePass, pair.tail, false, nil, dedupRoute, .standard)
                }
                dedupOn = true
                dedup1PassOn = true
            }
            // Split route (off unless asked for): taken only if bit-equal and faster.
            var splitRoute: Launch?
            if !dedupOn, Qwen4ExpExpertFront.pairSplitRouteEnabled,
                let route = Qwen4ExpExpertFront.pairedRouteLaunch(),
                let split = Qwen4ExpExpertFront.pairedWindowsLaunch(packed: packed, routeFirst: true),
                attempt({
                    try splitRouteWins(
                        layers.map(\.mlp), pair, split, route, packed: packed) ? true : nil
                }) == true
            {
                lock.withLock {
                    selected = (.default, split, pair.tail, packed, route, nil, .standard)
                }
                splitRoute = route
            }
            // Single-launch TGP-combined deduplicated 8-row paired tail:
            // reads shared down_proj 1x and each unique routed down_proj 1x with
            // zero intermediate DRAM and zero 2nd launch. Bit-checked on all probes
            // (including isolated k=0..7 + shared) and raced against incumbent pair.tail.
            var tgpTailLabel: String?
            if !packed, Qwen4ExpExpertTail.pairTailTgpMode.enabled,
                let cur = lock.withLock({ selected }),
                let chosen = attempt({
                    try choosePairTailTgp(
                        layers.map(\.mlp), pair.tail, activeFront: cur.front,
                        activeRoute: cur.route, activeDedupRoute: cur.dedupRoute)
                })
            {
                lock.withLock {
                    selected = (
                        .default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute,
                        chosen.mode
                    )
                }
                tgpTailLabel = chosen.label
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
            if same != true, tgpTailLabel != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (
                            .default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute,
                            .standard
                        )
                    }
                }
                tgpTailLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, dedup1PassOn {
                if let baseDedupFront, let baseDedupRoute {
                    lock.withLock {
                        selected = (
                            .default, baseDedupFront, pair.tail, false, nil, baseDedupRoute,
                            .standard
                        )
                    }
                } else {
                    lock.withLock {
                        selected = (.default, pair.front, pair.tail, packed, nil, nil, .standard)
                    }
                    dedupOn = false
                }
                dedup1PassOn = false
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, dedupOn {
                lock.withLock {
                    selected = (.default, pair.front, pair.tail, packed, nil, nil, .standard)
                }
                dedupOn = false
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, splitRoute != nil {
                lock.withLock {
                    selected = (.default, pair.front, pair.tail, packed, nil, nil, .standard)
                }
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, wins == true {
                // Back to one router launch a window, as before this choice.
                lock.withLock { routerJoint = false }
                Qwen4ExpRouterGEMV.setPairCompactSelected(false)
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true {
                lock.withLock { selected = nil }
                for layer in layers { layer.pairedExperts.reset() }
                continue
            }
            dedup1PassSelected = dedup1PassOn
            tgpTailSelected = tgpTailLabel
            // The other layers' traces would be built in the first paired round.
            _ = attempt { try warmTraces(model.layers) ? true : nil }
            break
        }
        served = 0
        let ok = lock.withLock { selected != nil }
        let routerOn = ok && lock.withLock { routerJoint }
        let routerCompactOn = routerOn && Qwen4ExpRouterGEMV.isPairCompactSelected
        let splitOn = ok && lock.withLock { selected?.route.map { _ in true } ?? false }
        let dedupActive = ok && lock.withLock { selected?.dedupRoute.map { _ in true } ?? false }
        let dedup1PassActive = dedupActive && dedup1PassSelected
        let tgpTailActive = ok ? tgpTailSelected : nil
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-pair-experts] load-time self-check: "
            + "\(ok ? "bit-exact" : "kept two launches"), \(String(format: "%.0f", ms)) ms\n"
            + "[qwen4-pair-router] \(routerOn ? "on" : "off")\n"
            + "[qwen4-pair-router-compact] \(routerCompactOn ? "on" : "off")\n"
            + "[qwen4-pair-split-route] \(splitOn ? "on" : "off")\n"
            + "[qwen4-pair-dedup-front] \(dedupActive ? "on" : "off")\n"
            + "[qwen4-pair-dedup-front-1pass] \(dedup1PassActive ? "on" : "off")\n"
            + "[qwen4-pair-tail-tgp] \(tgpTailActive ?? "off")\n"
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

    /// Realistic 8-token route (~38 unique experts out of 64 slots, spread across
    /// all 256 experts) matching real text's cross-token expert locality for fair
    /// load-time timing of the deduplicated front.
    private static func realisticOverlapLogits(layerOffset: Int) -> (MLXArray, MLXArray) {
        var scores = [Float](repeating: 0, count: 8 * 256)
        func eid(_ idx: Int) -> Int { (idx * 37 + layerOffset * 7) & 255 }
        func set(_ tok: Int, _ slot: Int, _ idx: Int) {
            scores[tok * 256 + eid(idx)] = 8.0 - Float(slot) * 0.5 + Float(tok) * 0.01
        }
        // 2 experts x 4 tokens (8 slots)
        for t in 0 ..< 8 { set(t, 0, t < 4 ? 0 : 1) }
        // 4 experts x 3 tokens (12 slots)
        for t in 0 ..< 3 { set(t, 1, 2) }
        for t in 3 ..< 6 { set(t, 1, 3) }
        set(6, 1, 4); set(7, 1, 4); set(0, 2, 4)
        for t in 1 ..< 4 { set(t, 2, 5) }
        // 12 experts x 2 tokens (24 slots)
        set(4, 2, 6); set(5, 2, 6); set(6, 2, 7); set(7, 2, 7)
        for p in 0 ..< 4 {
            set(2 * p, 3, 8 + p); set(2 * p + 1, 3, 8 + p)
            set(2 * p, 4, 12 + p); set(2 * p + 1, 4, 12 + p)
        }
        set(0, 5, 16); set(1, 5, 16); set(2, 5, 17); set(3, 5, 17)
        // 20 experts x 1 token (20 slots) -> total 38 unique experts, 64 slots
        var next = 18
        for t in 4 ..< 8 { set(t, 5, next); next += 1 }
        for slot in 6 ... 7 {
            for t in 0 ..< 8 { set(t, slot, next); next += 1 }
        }
        let both = MLXArray(scores).reshaped(1, 8, 256).asType(.bfloat16)
        return (half(both, 0), half(both, 1))
    }

    /// Bit-check the deduplicated 8-row front on all real probes, ties (cnt=8),
    /// shared (mixed cnt=1/8), realistic overlap (cnt=1..4) and contraction; then
    /// race `dedupRoute + dedupFront + tail` against `fused.front + tail`.
    private static func dedupFrontWins(
        _ blocks: [Qwen35SparseMoeBlock], _ fused: (front: Launch, tail: Launch),
        _ dedupFront: Launch, _ dedupRoute: Launch
    ) throws -> Bool {
        var cases = [(banks: ExpertBanks, a: MLXArray, b: MLXArray, logits: (MLXArray, MLXArray))]()
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return false }
            let overlap = realisticOverlapLogits(layerOffset: i)
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_6800 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                else { return false }
                var routes = [(la, lb)]
                if j == 0 { routes.append(overlap) }
                if i == 0, j == 0 { routes += syntheticLogits() }
                for logits in routes {
                    guard
                        let want = front(fused.front, banks, a, b, logits),
                        let got = front(dedupFront, banks, a, b, logits, dedupRoute: dedupRoute),
                        try Qwen4ExpExpertFront.matches(want, got)
                    else { return false }
                }
                if j == 0 {
                    cases.append((banks, a, b, overlap))
                }
            }
        }
        guard try Qwen4ExpExpertFront.pairedDedupContractionMatches(dedupFront, dedupRoute),
            cases.count == 3
        else { return false }
        if Qwen4ExpExpertFront.pairDedupMode.force { return true }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "pair dedup front vs fused front", outputs: 2, timeGraphConstruction: false,
            trials: 12, cutoff: 0.99
        ) { alternative, i in
            var outA: MLXArray?
            var outB: MLXArray?
            for step in 0 ..< 3 {
                let c = cases[(i + step) % cases.count]
                let inA = outA.map { c.a + ($0 - $0) } ?? c.a
                let inB = outB.map { c.b + ($0 - $0) } ?? c.b
                guard
                    let products = front(
                        alternative ? dedupFront : fused.front, c.banks, inA, inB, c.logits,
                        dedupRoute: alternative ? dedupRoute : nil),
                    let y = tail(fused.tail, c.banks, products)
                else { return [] }
                outA = y.0
                outB = y.1
            }
            guard let outA, let outB else { return [] }
            return [outA, outB]
        }
    }

    /// Heavy-overlap 8-token route (29 unique experts out of 64 slots) covering
    /// every multiplicity bucket `cnt = 8, 7, 6, 5, 4, 3, 2, 1` (`1x8 + 1x7 + 1x6
    /// + 1x5 + 1x4 + 2x3 + 6x2 + 16x1`) across cross-window & varying-rank slots.
    private static func heavyOverlapLogits(layerOffset: Int) -> (MLXArray, MLXArray) {
        var scores = [Float](repeating: 0, count: 8 * 256)
        func eid(_ idx: Int) -> Int { (idx * 37 + layerOffset * 7) & 255 }
        func set(_ tok: Int, _ slot: Int, _ idx: Int) {
            scores[tok * 256 + eid(idx)] = 8.0 - Float(slot) * 0.5 + Float(tok) * 0.01
        }
        // cnt=8 (idx 0)
        for t in 0 ..< 8 { set(t, 0, 0) }
        // cnt=7 (idx 1) + start of cnt=6 (idx 2)
        for t in 0 ..< 7 { set(t, 1, 1) }
        set(7, 1, 2)
        // finish cnt=6 (idx 2) + start of cnt=5 (idx 3)
        for t in 0 ..< 5 { set(t, 2, 2) }
        for t in 5 ..< 8 { set(t, 2, 3) }
        // finish cnt=5 (idx 3) + cnt=4 (idx 4) + start of cnt=3 (idx 5)
        set(0, 3, 3); set(1, 3, 3)
        for t in 2 ..< 6 { set(t, 3, 4) }
        set(6, 3, 5); set(7, 3, 5)
        // finish cnt=3 (idx 5) + cnt=3 (idx 6) + 2x cnt=2 (idx 7, 8)
        set(0, 4, 5)
        for t in 1 ..< 4 { set(t, 4, 6) }
        set(4, 4, 7); set(5, 4, 7)
        set(6, 4, 8); set(7, 4, 8)
        // 4x cnt=2 (idx 9..12)
        for p in 0 ..< 4 {
            set(2 * p, 5, 9 + p); set(2 * p + 1, 5, 9 + p)
        }
        // 16x cnt=1 (idx 13..28)
        var next = 13
        for slot in 6 ... 7 {
            for t in 0 ..< 8 { set(t, slot, next); next += 1 }
        }
        let both = MLXArray(scores).reshaped(1, 8, 256).asType(.bfloat16)
        return (half(both, 0), half(both, 1))
    }

    /// Bit-check the single-pass 8-token deduplicated front on all real probes,
    /// `realisticOverlapLogits` (`cnt = 1..4`), `heavyOverlapLogits` (`cnt = 1..8`),
    /// `syntheticLogits()` (`ties`, `shared`), and contraction; then race against
    /// `incumbentFront` across a realistic mix of moderate and heavy-overlap routes.
    private static func dedupFront1PassWins(
        _ blocks: [Qwen35SparseMoeBlock], _ fused: (front: Launch, tail: Launch),
        incumbentFront: Launch, incumbentDedupRoute: Launch?,
        onePassFront: Launch, dedupRoute: Launch
    ) throws -> Bool {
        var cases = [(banks: ExpertBanks, a: MLXArray, b: MLXArray, logits: (MLXArray, MLXArray))]()
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return false }
            let overlap = realisticOverlapLogits(layerOffset: i)
            let heavy = heavyOverlapLogits(layerOffset: i)
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_7200 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                else { return false }
                var routes = [(la, lb)]
                if j == 0 { routes += [overlap, heavy] }
                if i == 0, j == 0 { routes += syntheticLogits() }
                for logits in routes {
                    guard
                        let want = front(fused.front, banks, a, b, logits),
                        let got = front(onePassFront, banks, a, b, logits, dedupRoute: dedupRoute),
                        try Qwen4ExpExpertFront.matches(want, got)
                    else { return false }
                }
                if j == 0 {
                    cases.append((banks, a, b, i == 1 ? heavy : overlap))
                }
            }
        }
        guard try Qwen4ExpExpertFront.pairedDedupContractionMatches(onePassFront, dedupRoute),
            cases.count == 3
        else { return false }
        if Qwen4ExpExpertFront.pairDedup1PassMode.force { return true }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "pair dedup 1pass vs incumbent", outputs: 2, timeGraphConstruction: false,
            trials: 12, cutoff: 0.99
        ) { alternative, i in
            var outA: MLXArray?
            var outB: MLXArray?
            for step in 0 ..< 3 {
                let c = cases[(i + step) % cases.count]
                let inA = outA.map { c.a + ($0 - $0) } ?? c.a
                let inB = outB.map { c.b + ($0 - $0) } ?? c.b
                guard
                    let products = front(
                        alternative ? onePassFront : incumbentFront, c.banks, inA, inB, c.logits,
                        dedupRoute: alternative ? dedupRoute : incumbentDedupRoute),
                    let y = tail(fused.tail, c.banks, products)
                else { return [] }
                outA = y.0
                outB = y.1
            }
            guard let outA, let outB else { return [] }
            return [outA, outB]
        }
    }

    /// 0-ULP bit-check and load-race single-launch TGP-combined deduplicated
    /// 8-row paired tails (`b10_r4`, `b9_r2`, `a2_r2`, or `b10_r4_ids` when
    /// `activeDedupRoute == nil`) against incumbent `incumbentTail` (`balanced4`).
    /// Probes cover all 3 layers x 3 scales, `realisticOverlapLogits`,
    /// `heavyOverlapLogits` (`cnt = 1..8`), `syntheticLogits()` (`ties`, `shared`),
    /// and isolated single-slot `k = 0..7` + shared-only (`k = 8`) checks.
    private static func choosePairTailTgp(
        _ blocks: [Qwen35SparseMoeBlock], _ incumbentTail: Launch,
        activeFront: Launch, activeRoute: Launch?, activeDedupRoute: Launch?
    ) throws -> (label: String, launch: Launch, mode: TailMode)? {
        var candidates = [(label: String, launch: Launch, mode: TailMode)]()
        if activeDedupRoute != nil {
            if let l = Qwen4ExpExpertTail.pairedTgpDedupLaunch(rowsPerSG: 4) {
                candidates.append(("b10_r4", l, .tgpDedup))
            }
            if let l = Qwen4ExpExpertTail.pairedTgpDedupLaunch(rowsPerSG: 2) {
                candidates.append(("b9_r2", l, .tgpDedup))
            }
            if let l = Qwen4ExpExpertTail.pairedTgpDedupIndLaunch() {
                candidates.append(("a2_r2", l, .tgpDedup))
            }
        } else if let l = Qwen4ExpExpertTail.pairedTgpDedupLaunch(rowsPerSG: 4, fromIds: true) {
            candidates.append(("b10_r4_ids", l, .tgpDedupIds))
        }
        guard !candidates.isEmpty else { return nil }

        struct TailCase {
            let banks: ExpertBanks
            let outputs: [MLXArray]
            let dedup: [MLXArray]?
            let ref: (MLXArray, MLXArray)
        }
        var checkCases = [TailCase]()
        var raceCases = [TailCase]()
        var layer0Heavy: (banks: ExpertBanks, outputs: [MLXArray], dedup: [MLXArray]?)?

        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return nil }
            let overlap = realisticOverlapLogits(layerOffset: i)
            let heavy = heavyOverlapLogits(layerOffset: i)
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_7800 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                else { return nil }
                var routes = [(la, lb)]
                if j == 0 { routes += [overlap, heavy] }
                if i == 0, j == 0 { routes += syntheticLogits() }
                for (rIdx, logits) in routes.enumerated() {
                    guard
                        let built = frontWithDedup(
                            activeFront, banks, a, b, logits, route: activeRoute,
                            dedupRoute: activeDedupRoute),
                        let ref = tail(incumbentTail, banks, built.outputs)
                    else { return nil }
                    try checkedEval(built.outputs + (built.dedup ?? []) + [ref.0, ref.1])
                    let tc = TailCase(
                        banks: banks, outputs: built.outputs, dedup: built.dedup, ref: ref)
                    checkCases.append(tc)
                    if j == 0, rIdx == (i == 1 ? 2 : 1) { raceCases.append(tc) }
                    if i == 0, j == 0, rIdx == 2 {
                        layer0Heavy = (banks, built.outputs, built.dedup)
                    }
                }
            }
        }
        // Isolate every routed slot k = 0..7 and the shared expert (k = 8).
        if let h0 = layer0Heavy {
            for k in 0 ... 8 {
                var outs = h0.outputs
                if k < 8 {
                    outs[0] = MLXArray.zeros([1, 8, 512], dtype: .bfloat16)
                    var w = [Float](repeating: 0, count: 64)
                    for t in 0 ..< 8 { w[t * 8 + k] = 1 }
                    outs[4] = MLXArray(w).reshaped(8, 8).asType(.bfloat16)
                } else {
                    outs[4] = MLXArray.zeros([8, 8], dtype: .bfloat16)
                    outs[1] = MLXArray([Float](repeating: 32, count: 8))
                        .reshaped(1, 8, 1).asType(.bfloat16)
                }
                guard let ref = tail(incumbentTail, h0.banks, outs) else { return nil }
                try checkedEval([outs[0], outs[1], outs[4], ref.0, ref.1])
                checkCases.append(
                    TailCase(banks: h0.banks, outputs: outs, dedup: h0.dedup, ref: ref))
            }
        }
        guard raceCases.count == 3 else { return nil }

        var exact = [(label: String, launch: Launch, mode: TailMode)]()
        var report = [String]()
        for cand in candidates {
            var ok = true
            for tc in checkCases {
                guard
                    let got = tail(
                        cand.launch, tc.banks, tc.outputs, dedup: tc.dedup, tailMode: cand.mode),
                    try Qwen4ExpExpertFront.matches([tc.ref.0, tc.ref.1], [got.0, got.1])
                else {
                    ok = false
                    break
                }
            }
            report.append("\(cand.label)=\(ok ? "exact" : "MISMATCH")")
            if ok { exact.append(cand) }
        }
        FileHandle.standardError.write(
            Data("[qwen4-pair-tail-tgp-check] \(report.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }
        if Qwen4ExpExpertTail.pairTailTgpMode.force { return exact[0] }

        var winner: (label: String, launch: Launch, mode: TailMode)?
        for cand in exact {
            let bestLaunch = winner?.launch ?? incumbentTail
            let bestMode = winner?.mode ?? .standard
            let bestName = winner?.label ?? "balanced4"
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "pair tail tgp \(cand.label) vs \(bestName)", outputs: 6,
                timeGraphConstruction: false, trials: 16, cutoff: 0.99
            ) { useCandidate, i in
                var out = [MLXArray]()
                out.reserveCapacity(6)
                for step in 0 ..< 3 {
                    let c = raceCases[(i + step) % raceCases.count]
                    guard
                        let y = tail(
                            useCandidate ? cand.launch : bestLaunch, c.banks, c.outputs,
                            dedup: (useCandidate ? cand.mode : bestMode) == .tgpDedup ? c.dedup : nil,
                            tailMode: useCandidate ? cand.mode : bestMode)
                    else { return [] }
                    out += [y.0, y.1]
                }
                return out
            }
            if faster { winner = cand }
        }
        return winner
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
        Qwen4ExpRouterGEMV.setPairCompactSelected(false)
        var cases = [(gate: Linear, a: MLXArray, b: MLXArray)]()
        var compactExact = Qwen4ExpRouterGEMV.pairCompactMode.enabled
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return false }
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_5300 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b),
                    let joint = Qwen4ExpRouterGEMV.applyPair(block.gate, a, b, compact: false),
                    let want = front(frontLaunch, banks, a, b, (la, lb), packed: packed),
                    let got = front(frontLaunch, banks, a, b, joint, packed: packed)
                else { return false }
                guard try Qwen4ExpExpertFront.matches([la, lb], [joint.0, joint.1]),
                    try Qwen4ExpExpertFront.matches(want, got)
                else { return false }
                if compactExact {
                    if let compactJoint = Qwen4ExpRouterGEMV.applyPair(
                        block.gate, a, b, compact: true),
                        try Qwen4ExpExpertFront.matches([la, lb], [compactJoint.0, compactJoint.1])
                    {
                        // Bit-exact with `apply` on this probe.
                    } else {
                        compactExact = false
                    }
                }
                cases.append((block.gate, a, b))
            }
        }
        guard !cases.isEmpty else { return false }
        if compactExact {
            let useCompact: Bool
            if Qwen4ExpRouterGEMV.pairCompactMode.force {
                useCompact = true
            } else {
                useCompact = try Qwen4ExpKernelChoice.preferAlternative(
                    "pair router compact vs stock", outputs: 32, timeGraphConstruction: false,
                    trials: 12, cutoff: 0.99
                ) { alternative, i in
                    var out = [MLXArray]()
                    for n in 0 ..< 16 {
                        let c = cases[(i * 16 + n) % cases.count]
                        guard
                            let p = Qwen4ExpRouterGEMV.applyPair(
                                c.gate, c.a, c.b, compact: alternative)
                        else { return [] }
                        out += [p.0, p.1]
                    }
                    return out
                }
            }
            Qwen4ExpRouterGEMV.setPairCompactSelected(useCompact)
        }
        let won = try Qwen4ExpKernelChoice.preferAlternative(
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
        if !won { Qwen4ExpRouterGEMV.setPairCompactSelected(false) }
        return won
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
