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
            dedupRoute: Launch?, tailSB: Bool, frontSB20: Bool, tailSB20: Bool,
            frontPanels: Qwen4ExpExpertPanels.FormatLaunches?,
            tailPanel: (launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)?
        )?

    private static func current() -> (
        front: Launch, tail: Launch, packed: Bool, route: Launch?, dedupRoute: Launch?,
        tailSB: Bool, frontSB20: Bool, tailSB20: Bool,
        frontPanels: Qwen4ExpExpertPanels.FormatLaunches?,
        tailPanel: (launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)?
    )? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return (found.front, found.tail, found.packed, found.route, found.dedupRoute,
                found.tailSB, found.frontSB20, found.tailSB20, found.frontPanels, found.tailPanel)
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
        _ logits: (MLXArray, MLXArray), packed: Bool = false, route: Launch? = nil,
        dedupRoute: Launch? = nil, frontSB20: Bool = false,
        frontPanels: Qwen4ExpExpertPanels.FormatLaunches? = nil
    ) -> [MLXArray]? {
        guard first.shape == [1, 4, 2048], second.shape == [1, 4, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            logits.0.size == 4 * 256, logits.1.size == 4 * 256,
            logits.0.dtype == .bfloat16, logits.1.dtype == .bfloat16
        else { return nil }
        var inputs = [first, second]
        for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
        let routed = banks.routed.gateUp
        let l0 = logits.0.reshaped(4, 256)
        let l1 = logits.1.reshaped(4, 256)
        if let frontPanels, let dedupRoute {
            guard let pb = Qwen4ExpExpertPanels.gateUpPanel(for: routed) else { return nil }
            let picked = dedupRoute([l0, l1])
            guard picked.count == 5 else { return nil }
            let out = frontPanels.launch(for: pb.format)(
                inputs + [pb.panel, pb.escTable, pb.eLo, picked[2], picked[3], picked[4]])
            return out.count == 3
                ? [out[0], out[1], out[2], picked[0], picked[1], picked[2], picked[3], picked[4]]
                : nil
        }
        if frontSB20 {
            guard let copy = Qwen4ExpSB20Interleaved.bank(forWeight: routed.weight, scales: routed.scales, biases: routed.biases) else { return nil }
            inputs += [routed.weight, copy.pkts, copy.meta]
        } else if packed {
            guard let copy = Qwen4ExpPackedScales.bank(for: routed.weight) else { return nil }
            inputs += [routed.weight, copy.p, copy.nibbles, copy.table, copy.params]
        } else {
            inputs += [routed.weight, routed.scales, routed.biases]
        }
        if let dedupRoute {
            let picked = dedupRoute([l0, l1])
            guard picked.count == 5 else { return nil }
            let out = launch(inputs + [picked[2], picked[3], picked[4]])
            return out.count == 3
                ? [out[0], out[1], out[2], picked[0], picked[1], picked[2], picked[3], picked[4]]
                : nil
        }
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
        _ launch: Launch, _ banks: ExpertBanks, _ front: [MLXArray], packed: Bool = false,
        interleavedSB: Bool = false, sb20i: Bool = false,
        tailPanel: (launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)? = nil
    ) -> (MLXArray, MLXArray)? {
        if let tailPanel, let pb = Qwen4ExpExpertPanels.downPanel(for: banks.routed.down) {
            let pLaunch = tailPanel.launches.launch(for: pb.format)
            if tailPanel.dedup {
                guard front.count >= 8 else { return nil }
                let out = pLaunch([
                    front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2],
                    pb.panel, pb.escTable, pb.eLo, front[5], front[6], front[7], front[4], front[1],
                ])
                return out.count == 2 ? (out[0], out[1]) : nil
            } else {
                let out = pLaunch([
                    front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2],
                    front[3], pb.panel, pb.escTable, pb.eLo, front[4], front[1],
                ])
                return out.count == 2 ? (out[0], out[1]) : nil
            }
        }
        if sb20i {
            guard !packed, let sb = Qwen4ExpSB20Interleaved.bank(forWeight: banks.routed.down.weight, scales: banks.routed.down.scales, biases: banks.routed.down.biases) else { return nil }
            let out = launch([
                front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2], front[3],
                banks.routed.down.weight, sb.pkts, sb.meta, front[4], front[1],
            ])
            return out.count == 2 ? (out[0], out[1]) : nil
        }
        if interleavedSB {
            guard !packed, let sb = Qwen4ExpExpertTail.downSB(for: banks.routed.down) else { return nil }
            let out = launch([
                front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2], front[3],
                banks.routed.down.weight, sb, front[4], front[1],
            ])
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
            let products = front(
                found.front, banks, first, second, logits, packed: found.packed,
                route: found.route, dedupRoute: found.dedupRoute, frontSB20: found.frontSB20,
                frontPanels: found.frontPanels)
        else { return nil }
        return tail(
            found.tail, banks, products, packed: found.packed,
            interleavedSB: found.tailSB, sb20i: found.tailSB20, tailPanel: found.tailPanel)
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
        wideLock.withLock { wideSelected = [:] }
        // Single-window QR=4 check before any compiled MoE trace is created.
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let layers = spread(model.layers)
        Qwen4ExpExpertFront.prepareOneGroupR4(layers)
        Qwen4ExpExpertFront.prepareSingleSB20(model.layers)
        guard Qwen4ExpCopyPrefix.adjacentLayers > 0, enabled,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMV.isEnabled()
        else {
            Qwen4ExpExpertTail.releaseDownSBIfUnused(false)
            Qwen4ExpSB20Interleaved.releaseGateUpIfUnused(false)
            Qwen4ExpSB20Interleaved.releaseDownIfUnused(false)
            return
        }
        let start = DispatchTime.now().uptimeNanoseconds
        var tailSBSelected: String?
        var frontSB20Selected = false
        var tailSB20Selected: String?
        var frontPanelSelected = false
        var tailPanelSelected: String?
        var coldBlocks = [Qwen35SparseMoeBlock]()
        for layer in spread(model.layers, count: 12) { coldBlocks.append(layer.mlp) }
        // With DARKBLOOM_QWEN4_PACKED_SCALES_JOINT=1 the launches over the packed
        // routed banks come first; any difference keeps the dense launches below.
        for packed in Qwen4ExpPackedScales.jointEnabled ? [true, false] : [false] {
            guard let pair = attempt({ try expertLaunches(layers.map(\.mlp), packed: packed) })
            else { continue }
            lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false, nil, nil) }
            // Deduplicated 8-row front: 1-TG route+compact + 4x shared reuse +
            // unique-expert routed reuse. Bit-checked on all probes + contraction,
            // raced on realistic 38/64-unique overlapping routes.
            var dedupOn = false
            if !packed, Qwen4ExpExpertFront.pairDedupEnabled,
                let dedupRoute = Qwen4ExpExpertFront.pairedDedupRouteLaunch(),
                let dedupFront = Qwen4ExpExpertFront.pairedDedupFrontLaunch(),
                attempt({
                    try dedupFrontWins(layers.map(\.mlp), pair, dedupFront, dedupRoute) ? true : nil
                }) == true
            {
                lock.withLock { selected = (.default, dedupFront, pair.tail, false, nil, dedupRoute, false, false, false, nil, nil) }
                dedupOn = true
            }
            var frontSB20Won = false
            if !packed, dedupOn, Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled,
                let cur = lock.withLock({ selected }), let dr = cur.dedupRoute,
                let dedupSB20 = Qwen4ExpExpertFront.pairedDedupFrontSB20Launch(),
                attempt({
                    try choosePairFrontSB20(
                        layers.map(\.mlp), coldBlocks: spread(model.layers, count: 8).map(\.mlp),
                        baseFront: cur.front, sb20Front: dedupSB20, dedupRoute: dr, tailLaunch: pair.tail) ? true : nil
                }) == true,
                Qwen4ExpSB20Interleaved.ensureAllGateUp(model.layers)
            {
                lock.withLock { selected = (.default, dedupSB20, cur.tail, false, nil, dr, false, true, false, nil, nil) }
                frontSB20Won = true
            }
            let origDedupOn = dedupOn
            var frontPanelWon = false
            if !packed, Qwen4ExpExpertPanels.eligibleHost,
                let cur = lock.withLock({ selected }),
                let panelDedupRoute = cur.dedupRoute ?? Qwen4ExpExpertFront.pairedDedupRouteLaunch(),
                let fp = attempt({
                    try choosePairFrontPanel(
                        layers.map(\.mlp), coldBlocks: coldBlocks,
                        incumbentFront: cur.front, incumbentDedupRoute: cur.dedupRoute,
                        incumbentSB20: cur.frontSB20, panelDedupRoute: panelDedupRoute)
                }),
                Qwen4ExpExpertPanels.packBlocks(model.layers.map(\.mlp), gateUp: true)
            {
                lock.withLock {
                    selected = (.default, cur.front, cur.tail, false, nil, panelDedupRoute, false, false, false, fp, nil)
                }
                frontPanelWon = true
                frontSB20Won = false
                dedupOn = true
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
                lock.withLock { selected = (.default, split, pair.tail, packed, route, nil, false, false, false, nil, nil) }
                splitRoute = route
            }
            var tailSBLabel: String?
            if !packed, Qwen4ExpExpertTail.downSBMode.enabled,
                let cur = lock.withLock({ selected }),
                let chosen = attempt({
                    try choosePairTailSB(
                        layers.map(\.mlp), coldBlocks: coldBlocks, cur.tail,
                        frontLaunch: cur.front, route: cur.route, dedupRoute: cur.dedupRoute,
                        frontSB20: cur.frontSB20, frontPanels: cur.frontPanels, sb20: false)
                }),
                Qwen4ExpExpertTail.ensureAllDownSB(model.layers)
            {
                lock.withLock {
                    selected = (.default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute, true, cur.frontSB20, false, cur.frontPanels, nil)
                }
                tailSBLabel = chosen.label
            }
            var tailSB20Label: String?
            if !packed, Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled,
                let cur = lock.withLock({ selected }),
                let chosen = attempt({
                    try choosePairTailSB(
                        layers.map(\.mlp), coldBlocks: coldBlocks,
                        cur.tail, incumbentSB: cur.tailSB, incumbentName: tailSBLabel ?? "dense",
                        frontLaunch: cur.front, route: cur.route, dedupRoute: cur.dedupRoute,
                        frontSB20: cur.frontSB20, frontPanels: cur.frontPanels, sb20: true)
                }),
                Qwen4ExpSB20Interleaved.ensureAllDown(model.layers)
            {
                lock.withLock {
                    selected = (.default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute, false, cur.frontSB20, true, cur.frontPanels, nil)
                }
                tailSB20Label = chosen.label
                tailSBLabel = nil
            }
            var tailPanelLabel: String?
            if !packed, Qwen4ExpExpertPanels.eligibleHost,
                let cur = lock.withLock({ selected }),
                let chosen = attempt({
                    try choosePairTailPanel(
                        layers.map(\.mlp), coldBlocks: coldBlocks,
                        incumbentTail: cur.tail, incumbentSB: cur.tailSB, incumbentSB20: cur.tailSB20,
                        incumbentName: tailSB20Label ?? tailSBLabel ?? "dense",
                        frontLaunch: cur.front, route: cur.route, dedupRoute: cur.dedupRoute,
                        frontSB20: cur.frontSB20, frontPanels: cur.frontPanels)
                }),
                Qwen4ExpExpertPanels.packBlocks(model.layers.map(\.mlp), gateUp: false)
            {
                lock.withLock {
                    selected = (.default, cur.front, cur.tail, false, cur.route, cur.dedupRoute, false, cur.frontSB20, false, cur.frontPanels, (chosen.launches, chosen.dedup))
                }
                tailPanelLabel = chosen.label
                tailSBLabel = nil
                tailSB20Label = nil
            }
            let wins: Bool? =
                routerEnabled
                ? attempt {
                    try routerPairWins(layers.map(\.mlp), pair.front, packed: packed) ? true : nil
                } : nil
            if wins == true { lock.withLock { routerJoint = true } }
            var same: Bool? = attempt { try replayMatches(layers) ? true : nil }
            if same != true, tailPanelLabel != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false, cur.frontSB20, false, cur.frontPanels, nil)
                    }
                }
                tailPanelLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, frontPanelWon {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, cur.tail, cur.packed, cur.route, origDedupOn ? cur.dedupRoute : nil, cur.tailSB, cur.frontSB20, cur.tailSB20, nil, cur.tailPanel)
                    }
                }
                frontPanelWon = false
                dedupOn = origDedupOn
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, tailSB20Label != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false, cur.frontSB20, false, cur.frontPanels, nil)
                    }
                }
                tailSB20Label = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, tailSBLabel != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false, cur.frontSB20, false, cur.frontPanels, nil)
                    }
                }
                tailSBLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, frontSB20Won, let dr = lock.withLock({ selected?.dedupRoute }),
                let dedupPlain = Qwen4ExpExpertFront.pairedDedupFrontLaunch()
            {
                lock.withLock {
                    selected = (.default, dedupPlain, pair.tail, false, nil, dr, false, false, false, nil, nil)
                }
                frontSB20Won = false
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, dedupOn {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false, nil, nil) }
                dedupOn = false
                frontSB20Won = false
                frontPanelWon = false
                tailSBLabel = nil
                tailSB20Label = nil
                tailPanelLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, splitRoute != nil {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false, nil, nil) }
                tailSBLabel = nil
                tailSB20Label = nil
                tailPanelLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, wins == true {
                lock.withLock { routerJoint = false }
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true {
                lock.withLock { selected = nil }
                for layer in layers { layer.pairedExperts.reset() }
                continue
            }
            tailSBSelected = tailSBLabel
            frontSB20Selected = frontSB20Won
            tailSB20Selected = tailSB20Label
            frontPanelSelected = frontPanelWon
            tailPanelSelected = tailPanelLabel
            _ = attempt { try warmTraces(model.layers) ? true : nil }
            break
        }
        served = 0
        let ok = lock.withLock { selected != nil }
        if ok && frontSB20Selected { Qwen4ExpSB20Interleaved.decodeKeepGateUp = true }
        let wideUses = prepareWide(
            model, coldBlocks: coldBlocks, tailLabel: tailSBSelected, tailSB20: tailSB20Selected != nil)
        let anyFrontPanel = ok && (frontPanelSelected || wideUses.frontPanel)
        let anyTailPanel = ok && (tailPanelSelected != nil || wideUses.tailPanel)
        if anyTailPanel {
            _ = Qwen4ExpExpertTail.upgradeSingleToDownPanel(model.layers, coldBlocks: coldBlocks)
        }
        if !anyFrontPanel { Qwen4ExpExpertPanels.releaseGateUp() }
        if !anyTailPanel { Qwen4ExpExpertPanels.releaseDown() }
        if ok && (tailSB20Selected != nil || wideUses.sb20i) {
            Qwen4ExpSB20Interleaved.decodeKeepDown = true
        }
        Qwen4ExpExpertTail.releaseDownSBIfUnused(ok && (tailSBSelected != nil || wideUses.sb))
        Qwen4ExpSB20Interleaved.releaseGateUpIfUnused(ok && frontSB20Selected)
        Qwen4ExpSB20Interleaved.releaseDownIfUnused(ok && (tailSB20Selected != nil || wideUses.sb20i))
        let routerOn = ok && lock.withLock { routerJoint }
        let splitOn = ok && lock.withLock { selected?.route.map { _ in true } ?? false }
        let dedupActive = ok && lock.withLock { selected?.dedupRoute.map { _ in true } ?? false }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-pair-experts] load-time self-check: "
            + "\(ok ? "bit-exact" : "kept two launches"), \(String(format: "%.0f", ms)) ms\n"
            + "[qwen4-pair-router] \(routerOn ? "on" : "off")\n"
            + "[qwen4-pair-split-route] \(splitOn ? "on" : "off")\n"
            + "[qwen4-pair-dedup-front] \(dedupActive ? "on" : "off")\n"
            + "[qwen4-pair-front-sb20i] \(ok && frontSB20Selected ? "on" : "off")\n"
            + "[qwen4-pair-panels] front=\(ok && frontPanelSelected ? "on" : "off") tail=\(ok ? (tailPanelSelected ?? "off") : "off")\n"
            + "[qwen4-pair-tail-sb] \(ok ? (tailSBSelected ?? "off") : "off")\n"
            + "[qwen4-pair-tail-sb20i] \(ok ? (tailSB20Selected ?? "off") : "off")\n"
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

    private static func spread<T>(_ items: [T], count: Int = 3) -> [T] {
        guard items.count > count, count > 1 else { return items }
        var out = [T](); out.reserveCapacity(count)
        for i in 0 ..< count { out.append(items[i * (items.count - 1) / (count - 1)]) }
        return out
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
                        try Qwen4ExpExpertFront.matches(want, Array(got.prefix(5)))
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

    private static let coldCnts: [[Int]] = [
        [4, 3, 3, 3] + Array(repeating: 2, count: 15) + Array(repeating: 1, count: 21),
        [4, 3, 3] + Array(repeating: 2, count: 15) + Array(repeating: 1, count: 24),
        [4, 3, 3] + Array(repeating: 2, count: 13) + Array(repeating: 1, count: 28),
    ]
    private static let heavyCnts: [Int] =
        [8, 7, 6, 5, 4, 3, 3] + Array(repeating: 2, count: 6) + Array(repeating: 1, count: 16)

    private static func overlapLogits(cnts: [Int], layerOffset: Int) -> (MLXArray, MLXArray) {
        var scores = [Float](repeating: 0, count: 8 * 256), slot = [Int](repeating: 0, count: 8), cur = 0
        for (idx, c) in cnts.enumerated() {
            let eid = (idx * 37 + layerOffset * 11) & 255
            for _ in 0 ..< c {
                while slot[cur] >= 8 { cur = (cur + 1) & 7 }
                scores[cur * 256 + eid] = 8.0 - Float(slot[cur]) * 0.5 + Float(cur) * 0.01
                slot[cur] += 1; cur = (cur + 1) & 7
            }
        }
        let both = MLXArray(scores).reshaped(1, 8, 256).asType(.bfloat16)
        return (half(both, 0), half(both, 1))
    }

    private static func choosePairTailSB(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        _ incumbentTail: Launch, incumbentSB: Bool = false, incumbentName: String = "dense",
        frontLaunch: Launch, route: Launch?, dedupRoute: Launch?,
        frontSB20: Bool = false, frontPanels: Qwen4ExpExpertPanels.FormatLaunches? = nil,
        sb20: Bool = false
    ) throws -> (label: String, launch: Launch)? {
        guard sb20 ? Qwen4ExpSB20Interleaved.packDown(blocks + coldBlocks, ignoreEnv: true)
                   : Qwen4ExpExpertTail.packDownSB(blocks + coldBlocks)
        else { return nil }
        let pfx = sb20 ? "sb20i" : "sb"
        var cands = [(label: String, launch: Launch)]()
        for (lbl, c) in (sb20 ? [(pfx, true)] : [(pfx, false), (pfx + "_c", true)]) {
            if let l = Qwen4ExpExpertTail.pairedWindowsLaunch(interleavedSB: !sb20, compactSB: c, sb20i: sb20) {
                cands.append((lbl, l))
            }
        }
        guard !cands.isEmpty else { return nil }
        var checks = [(banks: ExpertBanks, outs: [MLXArray], ref: (MLXArray, MLXArray))]()
        for (i, blk) in blocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                sb20 ? Qwen4ExpSB20Interleaved.bank(forWeight: banks.routed.down.weight, scales: banks.routed.down.scales, biases: banks.routed.down.biases) != nil
                     : Qwen4ExpExpertTail.downSB(for: banks.routed.down) != nil
            else { return nil }
            let r42 = overlapLogits(cnts: coldCnts[1], layerOffset: i), hv = overlapLogits(cnts: heavyCnts, layerOffset: i)
            for (j, f) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64((sb20 ? 0x5042_9000 : 0x5041_9000) + 8 * i + j))) * f).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(blk.gate, a), let lb = Qwen4ExpRouterGEMV.apply(blk.gate, b) else { return nil }
                var routes = [(la, lb)]
                if j == 0 { routes.append(r42) }
                if i == 0, j == 0 { routes += [hv] + syntheticLogits() }
                for l in routes {
                    guard let outs = front(frontLaunch, banks, a, b, l, route: route, dedupRoute: dedupRoute, frontSB20: frontSB20, frontPanels: frontPanels),
                        let ref = tail(incumbentTail, banks, outs, interleavedSB: incumbentSB) else { return nil }
                    try checkedEval(outs + [ref.0, ref.1])
                    checks.append((banks, outs, ref))
                }
            }
        }
        var exact = [(label: String, launch: Launch)](), rep = [String]()
        for cand in cands {
            var ok = true
            for tc in checks {
                guard let got = tail(cand.launch, tc.banks, tc.outs, interleavedSB: !sb20, sb20i: sb20),
                    try Qwen4ExpExpertFront.matches([tc.ref.0, tc.ref.1], [got.0, got.1])
                else { ok = false; break }
            }
            rep.append("\(cand.label)=\(ok ? "exact" : "MISMATCH")")
            if ok { exact.append(cand) }
        }
        FileHandle.standardError.write(Data("[qwen4-pair-tail-\(pfx)-check] \(rep.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }
        if let f = sb20 ? Qwen4ExpSB20Interleaved.decodeSB20Mode.force : Qwen4ExpExpertTail.downSBMode.force {
            return (f == "compact" || f == pfx + "_c") ? (exact.first { $0.label == pfx + "_c" } ?? exact[0]) : exact[0]
        }
        var race = [(banks: ExpertBanks, outs: [MLXArray])]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                sb20 ? (Qwen4ExpSB20Interleaved.bank(forWeight: banks.routed.down.weight, scales: banks.routed.down.scales, biases: banks.routed.down.biases) != nil
                        && (!incumbentSB || Qwen4ExpExpertTail.downSB(for: banks.routed.down) != nil))
                     : Qwen4ExpExpertTail.downSB(for: banks.routed.down) != nil
            else { continue }
            let x = MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64((sb20 ? 0x5042_9400 : 0x5041_9400) + i))).asType(.bfloat16)
            let l = overlapLogits(cnts: coldCnts[i % 3], layerOffset: i)
            guard let outs = front(frontLaunch, banks, half(x, 0), half(x, 1), l, route: route, dedupRoute: dedupRoute, frontSB20: frontSB20, frontPanels: frontPanels) else { continue }
            try checkedEval(outs)
            race.append((banks, outs))
        }
        guard !race.isEmpty else { return nil }
        let nCold = race.count, perStep = min(4, nCold)
        var winner: (label: String, launch: Launch)?
        for cand in exact {
            let base = winner?.launch ?? incumbentTail
            let baseSB20 = sb20 && winner != nil, baseSB = !sb20 && winner != nil ? true : (!baseSB20 && incumbentSB)
            let baseName = winner?.label ?? incumbentName
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "pair tail cold \(cand.label) vs \(baseName)", outputs: perStep * 2,
                timeGraphConstruction: false, trials: 12, cutoff: 0.985
            ) { alt, i in
                var out = [MLXArray](); out.reserveCapacity(perStep * 2)
                for step in 0 ..< perStep {
                    let c = race[(i * perStep + step) % nCold]
                    guard let y = tail(alt ? cand.launch : base, c.banks, c.outs,
                                       interleavedSB: alt ? !sb20 : baseSB, sb20i: alt ? sb20 : baseSB20)
                    else { return [] }
                    out += [y.0, y.1]
                }
                return out
            }
            if faster { winner = cand }
        }
        return winner
    }

    private static func choosePairFrontSB20(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        baseFront: Launch, sb20Front: Launch, dedupRoute: Launch, tailLaunch: Launch
    ) throws -> Bool {
        guard Qwen4ExpSB20Interleaved.packGateUp(blocks + coldBlocks, ignoreEnv: true) else { return false }
        for (i, blk) in blocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpSB20Interleaved.bank(forWeight: banks.routed.gateUp.weight, scales: banks.routed.gateUp.scales, biases: banks.routed.gateUp.biases) != nil
            else { return false }
            let ov = overlapLogits(cnts: coldCnts[1], layerOffset: i)
            for (j, f) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5042_2000 + 8 * i + j))) * f).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(blk.gate, a), let lb = Qwen4ExpRouterGEMV.apply(blk.gate, b) else { return false }
                var routes = [(la, lb)]
                if j == 0 { routes.append(ov) }
                if i == 0, j == 0 { routes += [overlapLogits(cnts: heavyCnts, layerOffset: i)] + syntheticLogits() }
                for l in routes {
                    guard let want = front(baseFront, banks, a, b, l, dedupRoute: dedupRoute),
                        let got = front(sb20Front, banks, a, b, l, dedupRoute: dedupRoute, frontSB20: true),
                        try Qwen4ExpExpertFront.matches(Array(want.prefix(5)), Array(got.prefix(5)))
                    else { return false }
                }
            }
        }
        guard try Qwen4ExpExpertFront.pairedDedupContractionMatches(sb20Front, dedupRoute, sb20: true) else {
            FileHandle.standardError.write(Data("[qwen4-pair-front-sb20i-check] contraction MISMATCH\n".utf8))
            return false
        }
        FileHandle.standardError.write(Data("[qwen4-pair-front-sb20i-check] exact\n".utf8))
        if Qwen4ExpSB20Interleaved.decodeSB20Mode.force != nil { return true }
        var race = [(banks: ExpertBanks, a: MLXArray, b: MLXArray, l: (MLXArray, MLXArray))]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpSB20Interleaved.bank(forWeight: banks.routed.gateUp.weight, scales: banks.routed.gateUp.scales, biases: banks.routed.gateUp.biases) != nil
            else { continue }
            let x = MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5042_2400 + i))).asType(.bfloat16)
            let l = overlapLogits(cnts: coldCnts[i % 3], layerOffset: i)
            eval(x, l.0, l.1)
            race.append((banks, half(x, 0), half(x, 1), l))
        }
        guard race.count >= 4 else { return false }
        let nCold = race.count, perStep = min(4, nCold)
        return try Qwen4ExpKernelChoice.preferAlternative(
            "pair front cold sb20i vs dense", outputs: perStep * 2,
            timeGraphConstruction: false, trials: 12, cutoff: 0.985
        ) { alt, i in
            var out = [MLXArray]()
            for step in 0 ..< perStep {
                let c = race[(i * perStep + step) % nCold]
                guard let prod = front(alt ? sb20Front : baseFront, c.banks, c.a, c.b, c.l, dedupRoute: dedupRoute, frontSB20: alt),
                    let y = tail(tailLaunch, c.banks, prod)
                else { return [] }
                out += [y.0, y.1]
            }
            return out
        }
    }

    private static func choosePairFrontPanel(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        incumbentFront: Launch, incumbentDedupRoute: Launch?, incumbentSB20: Bool,
        panelDedupRoute: Launch
    ) throws -> Qwen4ExpExpertPanels.FormatLaunches? {
        guard Qwen4ExpExpertPanels.packBlocks(blocks + coldBlocks, gateUp: true) else { return nil }
        let cand = Qwen4ExpExpertPanels.pairedFrontLaunches()
        for (i, blk) in blocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.gateUpPanel(for: banks.routed.gateUp) != nil
            else { return nil }
            let r42 = overlapLogits(cnts: coldCnts[1], layerOffset: i)
            let hv = overlapLogits(cnts: heavyCnts, layerOffset: i)
            for (j, f) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5042_1000 + 8 * i + j))) * f).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(blk.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(blk.gate, b)
                else { return nil }
                var routes = [(la, lb)]
                if j == 0 { routes.append(r42) }
                if i == 0, j == 0 { routes += [hv] + syntheticLogits() }
                for l in routes {
                    guard let ref = front(incumbentFront, banks, a, b, l, dedupRoute: incumbentDedupRoute, frontSB20: incumbentSB20),
                        let got = front(incumbentFront, banks, a, b, l, dedupRoute: panelDedupRoute, frontPanels: cand),
                        try Qwen4ExpExpertFront.matches(Array(ref.prefix(5)), Array(got.prefix(5)))
                    else {
                        FileHandle.standardError.write(Data("[qwen4-pair-front-panel] bit MISMATCH, off\n".utf8))
                        return nil
                    }
                }
            }
        }
        if Qwen4ExpExpertPanels.forceSelect { return cand }
        var race = [(banks: ExpertBanks, a: MLXArray, b: MLXArray, l: (MLXArray, MLXArray))]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.gateUpPanel(for: banks.routed.gateUp) != nil
            else { continue }
            let x = MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5042_2000 + i))).asType(.bfloat16)
            let (a, b) = (half(x, 0), half(x, 1))
            let l = overlapLogits(cnts: coldCnts[i % 3], layerOffset: i)
            try checkedEval(a, b, l.0, l.1)
            race.append((banks, a, b, l))
        }
        guard !race.isEmpty else { return nil }
        let nCold = race.count, perStep = min(4, nCold)
        let baseName = incumbentSB20 ? "sb20i" : (incumbentDedupRoute != nil ? "6-stream" : "one-group")
        let faster = try Qwen4ExpKernelChoice.preferAlternative(
            "pair front cold panel vs \(baseName)", outputs: perStep * 3,
            timeGraphConstruction: false, trials: 12, cutoff: 0.990
        ) { alt, i in
            var out = [MLXArray](); out.reserveCapacity(perStep * 3)
            for step in 0 ..< perStep {
                let c = race[(i * perStep + step) % nCold]
                guard let y = front(
                    incumbentFront, c.banks, c.a, c.b, c.l,
                    dedupRoute: alt ? panelDedupRoute : incumbentDedupRoute,
                    frontSB20: alt ? false : incumbentSB20,
                    frontPanels: alt ? cand : nil)
                else { return [] }
                out += [y[0], y[1], y[2]]
            }
            return out
        }
        return faster ? cand : nil
    }

    private static func choosePairTailPanel(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        incumbentTail: Launch, incumbentSB: Bool, incumbentSB20: Bool, incumbentName: String,
        frontLaunch: Launch, route: Launch?, dedupRoute: Launch?,
        frontSB20: Bool, frontPanels: Qwen4ExpExpertPanels.FormatLaunches?
    ) throws -> (label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)? {
        guard Qwen4ExpExpertPanels.packBlocks(blocks + coldBlocks, gateUp: false) else { return nil }
        var cands: [(label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)] = [
            ("panel_bal4", Qwen4ExpExpertPanels.pairedTailBalanced4Launches(), false)
        ]
        if dedupRoute != nil, Qwen4ExpExpertPanels.tailDedupEnabled {
            cands.append(("panel_dedup", Qwen4ExpExpertPanels.pairedTailTGPDedupLaunches(), true))
        }
        var checks = [(banks: ExpertBanks, outs: [MLXArray], ref: (MLXArray, MLXArray))]()
        for (i, blk) in blocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.downPanel(for: banks.routed.down) != nil
            else { return nil }
            let r42 = overlapLogits(cnts: coldCnts[1], layerOffset: i)
            let hv = overlapLogits(cnts: heavyCnts, layerOffset: i)
            for (j, f) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5043_1000 + 8 * i + j))) * f).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(blk.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(blk.gate, b)
                else { return nil }
                var routes = [(la, lb)]
                if j == 0 { routes.append(r42) }
                if i == 0, j == 0 { routes += [hv] + syntheticLogits() }
                for l in routes {
                    guard let outs = front(
                        frontLaunch, banks, a, b, l, route: route, dedupRoute: dedupRoute,
                        frontSB20: frontSB20, frontPanels: frontPanels),
                        let ref = tail(incumbentTail, banks, outs, interleavedSB: incumbentSB, sb20i: incumbentSB20)
                    else { return nil }
                    try checkedEval(outs + [ref.0, ref.1])
                    checks.append((banks, outs, ref))
                }
            }
        }
        var exact = [(label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)]()
        var rep = [String]()
        for cand in cands {
            var ok = true
            for tc in checks {
                guard let got = tail(incumbentTail, tc.banks, tc.outs, tailPanel: (cand.launches, cand.dedup)),
                    try Qwen4ExpExpertFront.matches([tc.ref.0, tc.ref.1], [got.0, got.1])
                else { ok = false; break }
            }
            rep.append("\(cand.label)=\(ok ? "exact" : "MISMATCH")")
            if ok { exact.append(cand) }
        }
        FileHandle.standardError.write(Data("[qwen4-pair-tail-panel-check] \(rep.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }
        if Qwen4ExpExpertPanels.tailDedupMode == "force", let hit = exact.first(where: { $0.dedup }) { return hit }
        if Qwen4ExpExpertPanels.forceSelect { return exact.last }
        var race = [(banks: ExpertBanks, outs: [MLXArray])]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.downPanel(for: banks.routed.down) != nil
            else { continue }
            let x = MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5043_2000 + i))).asType(.bfloat16)
            let l = overlapLogits(cnts: coldCnts[i % 3], layerOffset: i)
            guard let outs = front(
                frontLaunch, banks, half(x, 0), half(x, 1), l, route: route,
                dedupRoute: dedupRoute, frontSB20: frontSB20, frontPanels: frontPanels)
            else { continue }
            try checkedEval(outs)
            race.append((banks, outs))
        }
        guard !race.isEmpty else { return nil }
        let nCold = race.count, perStep = min(4, nCold)
        var winner: (label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)?
        for cand in exact {
            let baseName = winner?.label ?? incumbentName
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "pair tail cold \(cand.label) vs \(baseName)", outputs: perStep * 2,
                timeGraphConstruction: false, trials: 12, cutoff: 0.990
            ) { alt, i in
                var out = [MLXArray](); out.reserveCapacity(perStep * 2)
                for step in 0 ..< perStep {
                    let c = race[(i * perStep + step) % nCold]
                    let y: (MLXArray, MLXArray)?
                    if alt {
                        y = tail(incumbentTail, c.banks, c.outs, tailPanel: (cand.launches, cand.dedup))
                    } else if let w = winner {
                        y = tail(incumbentTail, c.banks, c.outs, tailPanel: (w.launches, w.dedup))
                    } else {
                        y = tail(incumbentTail, c.banks, c.outs, interleavedSB: incumbentSB, sb20i: incumbentSB20)
                    }
                    guard let y else { return [] }
                    out += [y.0, y.1]
                }
                return out
            }
            if faster { winner = cand }
        }
        return winner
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
            reference + tails, Array(joint.prefix(5)) + [combined.0, combined.1])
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

extension Qwen4ExpPairExperts {
    static var wideWindows: Int { CBv2CopiedWide.widths.first.map { $0 / 4 } ?? 0 }
    private static let wideLock = NSLock()
    nonisolated(unsafe) private static var wideSelected:
        [Int: (
            front: Launch, tail: Launch, sb: Bool, sb20i: Bool, route: Launch?,
            frontPanels: Qwen4ExpExpertPanels.FormatLaunches?,
            tailPanel: (launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)?
        )] = [:]
    nonisolated(unsafe) static var wideServed = 0

    static func wideIsServed(windows: Int) -> Bool {
        live && wideLock.withLock { wideSelected[windows] != nil }
    }

    private static func wideFront(
        _ launch: Launch, route: Launch?,
        frontPanels: Qwen4ExpExpertPanels.FormatLaunches? = nil,
        banks: ExpertBanks, x: MLXArray, logits: MLXArray
    ) -> [MLXArray] {
        var inputs = [x]
        for q in [banks.gate, banks.up, banks.gateLogit] {
            inputs += [q.weight, q.scales, q.biases]
        }
        if let frontPanels, let route {
            guard let pb = Qwen4ExpExpertPanels.gateUpPanel(for: banks.routed.gateUp) else { return [] }
            let r = route([logits])
            guard r.count == 5 else { return [] }
            let products = frontPanels.launch(for: pb.format)(
                inputs + [pb.panel, pb.escTable, pb.eLo, r[2], r[3], r[4]])
            return products.count == 3 ? products + [r[0], r[1], r[2], r[3], r[4]] : []
        }
        let gu = banks.routed.gateUp
        inputs += [gu.weight, gu.scales, gu.biases, logits]
        return launch(inputs)
    }

    private static func wideTail(
        _ launch: Launch, banks: ExpertBanks, f: [MLXArray],
        sb: Bool, sb20i: Bool,
        tailPanel: (launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)? = nil
    ) -> MLXArray? {
        if let tailPanel, let pb = Qwen4ExpExpertPanels.downPanel(for: banks.routed.down) {
            let pLaunch = tailPanel.launches.launch(for: pb.format)
            if tailPanel.dedup {
                guard f.count >= 8 else { return nil }
                return pLaunch([
                    f[0], banks.down.weight, banks.down.scales, banks.down.biases, f[2],
                    pb.panel, pb.escTable, pb.eLo, f[5], f[6], f[7], f[4], f[1],
                ]).first
            } else {
                return pLaunch([
                    f[0], banks.down.weight, banks.down.scales, banks.down.biases, f[2], f[3],
                    pb.panel, pb.escTable, pb.eLo, f[4], f[1],
                ]).first
            }
        }
        var tailInputs = [
            f[0], banks.down.weight, banks.down.scales, banks.down.biases, f[2], f[3],
            banks.routed.down.weight,
        ]
        if sb20i {
            guard let s = Qwen4ExpSB20Interleaved.bank(
                forWeight: banks.routed.down.weight, scales: banks.routed.down.scales,
                biases: banks.routed.down.biases)
            else { return nil }
            tailInputs += [s.pkts, s.meta]
        } else if sb {
            guard let s = Qwen4ExpExpertTail.downSB(for: banks.routed.down) else { return nil }
            tailInputs.append(s)
        } else {
            tailInputs += [banks.routed.down.scales, banks.routed.down.biases]
        }
        tailInputs += [f[4], f[1]]
        return launch(tailInputs).first
    }

    /// Preserve the full activation through router, front and tail. This
    /// path is published only after checking scores and expert outputs.
    static func wideExperts(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> [MLXArray]? {
        guard live, x.shape == [1, 32, 2048], x.dtype == .bfloat16,
            let sel = wideLock.withLock({ wideSelected[8] }),
            let banks = ExpertBanks(block),
            let logits = Qwen4ExpRouterGEMV.applyWide(block.gate, x)
        else { return nil }
        let f = wideFront(
            sel.front, route: sel.route, frontPanels: sel.frontPanels,
            banks: banks, x: x, logits: logits)
        guard f.count >= 5,
            let y = wideTail(sel.tail, banks: banks, f: f, sb: sel.sb, sb20i: sel.sb20i, tailPanel: sel.tailPanel)
        else { return nil }
        return [y.reshaped(1, 32, 2048)]
    }

    private static func wideOverlapLogits(layerOffset: Int) -> MLXArray {
        var groups = [MLXArray]()
        for j in 0 ..< 4 {
            let pair = overlapLogits(cnts: coldCnts[(layerOffset + j) % 3], layerOffset: layerOffset + j * 3)
            groups += [pair.0, pair.1]
        }
        return concatenated(groups, axis: 1).reshaped(32, 256)
    }

    private static func chooseWideFrontPanel(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        baseFront: Launch, route: Launch
    ) throws -> Qwen4ExpExpertPanels.FormatLaunches? {
        guard Qwen4ExpExpertPanels.packBlocks(blocks + coldBlocks, gateUp: true) else { return nil }
        let cand = Qwen4ExpExpertPanels.wideFrontLaunches()
        for (i, blk) in blocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.gateUpPanel(for: banks.routed.gateUp) != nil
            else { return nil }
            let x = (MLXRandom.normal([1, 32, 2048], key: MLXRandom.key(UInt64(0x5748_1000 + i))) * 0.5).asType(.bfloat16)
            var routes = [wideOverlapLogits(layerOffset: i)]
            if i == 0 {
                let distinct: [Float] = (0 ..< 8192).map { ($0 % 256) / 8 == $0 / 256 ? 8 : 0 }
                routes += [MLXArray.zeros([32, 256], dtype: .bfloat16),
                           MLXArray(distinct).reshaped(32, 256).asType(.bfloat16)]
            }
            for logits in routes {
                let ref = wideFront(baseFront, route: nil, banks: banks, x: x, logits: logits)
                let got = wideFront(baseFront, route: route, frontPanels: cand, banks: banks, x: x, logits: logits)
                guard ref.count >= 5, got.count >= 5,
                    try Qwen4ExpExpertFront.matches(Array(ref.prefix(5)), Array(got.prefix(5)))
                else {
                    FileHandle.standardError.write(Data("[qwen4-wide-front-panel] bit MISMATCH, off\n".utf8))
                    return nil
                }
            }
        }
        if Qwen4ExpExpertPanels.forceSelect { return cand }
        var race = [(banks: ExpertBanks, x: MLXArray, logits: MLXArray)]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.gateUpPanel(for: banks.routed.gateUp) != nil
            else { continue }
            let x = MLXRandom.normal([1, 32, 2048], key: MLXRandom.key(UInt64(0x5748_2000 + i))).asType(.bfloat16)
            let logits = wideOverlapLogits(layerOffset: i)
            try checkedEval(x, logits)
            race.append((banks, x, logits))
        }
        guard !race.isEmpty else { return nil }
        let nCold = race.count, perStep = min(4, nCold)
        let faster = try Qwen4ExpKernelChoice.preferAlternative(
            "wide front cold panel vs fused", outputs: perStep * 3,
            timeGraphConstruction: false, trials: 10, cutoff: 0.990
        ) { alt, i in
            var out = [MLXArray](); out.reserveCapacity(perStep * 3)
            for step in 0 ..< perStep {
                let c = race[(i * perStep + step) % nCold]
                let y = wideFront(
                    baseFront, route: alt ? route : nil, frontPanels: alt ? cand : nil,
                    banks: c.banks, x: c.x, logits: c.logits)
                guard y.count >= 5 else { return [] }
                out += [y[0], y[1], y[2]]
            }
            return out
        }
        return faster ? cand : nil
    }

    private static func chooseWideTailPanel(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        incumbentTail: Launch, incumbentSB: Bool, incumbentSB20: Bool,
        frontLaunch: Launch, route: Launch?, frontPanels: Qwen4ExpExpertPanels.FormatLaunches?
    ) throws -> (label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)? {
        guard Qwen4ExpExpertPanels.packBlocks(blocks + coldBlocks, gateUp: false) else { return nil }
        var cands: [(label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)] = [
            ("wide_panel_bal4", Qwen4ExpExpertPanels.flatTailBalanced4Launches(rows: 32), false)
        ]
        if route != nil, Qwen4ExpExpertPanels.tailDedupEnabled {
            cands.append(("wide_panel_dedup", Qwen4ExpExpertPanels.wideTailTGPDedupLaunches(), true))
        }
        var checks = [(banks: ExpertBanks, f: [MLXArray], ref: MLXArray)]()
        for (i, blk) in blocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.downPanel(for: banks.routed.down) != nil
            else { return nil }
            let x = (MLXRandom.normal([1, 32, 2048], key: MLXRandom.key(UInt64(0x5749_1000 + i))) * 0.5).asType(.bfloat16)
            var routes = [wideOverlapLogits(layerOffset: i)]
            if i == 0 {
                let distinct: [Float] = (0 ..< 8192).map { ($0 % 256) / 8 == $0 / 256 ? 8 : 0 }
                routes += [MLXArray.zeros([32, 256], dtype: .bfloat16),
                           MLXArray(distinct).reshaped(32, 256).asType(.bfloat16)]
            }
            for logits in routes {
                let f = wideFront(frontLaunch, route: route, frontPanels: frontPanels, banks: banks, x: x, logits: logits)
                guard f.count >= 5,
                    let ref = wideTail(incumbentTail, banks: banks, f: f, sb: incumbentSB, sb20i: incumbentSB20)
                else { return nil }
                try checkedEval(f + [ref])
                checks.append((banks, f, ref))
            }
        }
        var exact = [(label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)]()
        var rep = [String]()
        for cand in cands {
            var ok = true
            for tc in checks {
                guard let got = wideTail(incumbentTail, banks: tc.banks, f: tc.f, sb: false, sb20i: false, tailPanel: (cand.launches, cand.dedup)),
                    try Qwen4ExpExpertFront.matches([tc.ref], [got])
                else { ok = false; break }
            }
            rep.append("\(cand.label)=\(ok ? "exact" : "MISMATCH")")
            if ok { exact.append(cand) }
        }
        FileHandle.standardError.write(Data("[qwen4-wide-tail-panel-check] \(rep.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }
        if Qwen4ExpExpertPanels.tailDedupMode == "force", let hit = exact.first(where: { $0.dedup }) { return hit }
        if Qwen4ExpExpertPanels.forceSelect { return exact.last }
        var race = [(banks: ExpertBanks, f: [MLXArray])]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let banks = ExpertBanks(blk),
                Qwen4ExpExpertPanels.downPanel(for: banks.routed.down) != nil
            else { continue }
            let x = MLXRandom.normal([1, 32, 2048], key: MLXRandom.key(UInt64(0x5749_2000 + i))).asType(.bfloat16)
            let logits = wideOverlapLogits(layerOffset: i)
            let f = wideFront(frontLaunch, route: route, frontPanels: frontPanels, banks: banks, x: x, logits: logits)
            guard f.count >= 5 else { continue }
            try checkedEval(f)
            race.append((banks, f))
        }
        guard !race.isEmpty else { return nil }
        let nCold = race.count, perStep = min(4, nCold)
        let incName = incumbentSB20 ? "sb20i" : (incumbentSB ? "sb" : "dense")
        var winner: (label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)?
        for cand in exact {
            let baseName = winner?.label ?? incName
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "wide tail cold \(cand.label) vs \(baseName)", outputs: perStep,
                timeGraphConstruction: false, trials: 10, cutoff: 0.990
            ) { alt, i in
                var out = [MLXArray](); out.reserveCapacity(perStep)
                for step in 0 ..< perStep {
                    let c = race[(i * perStep + step) % nCold]
                    let y: MLXArray?
                    if alt {
                        y = wideTail(incumbentTail, banks: c.banks, f: c.f, sb: false, sb20i: false, tailPanel: (cand.launches, cand.dedup))
                    } else if let w = winner {
                        y = wideTail(incumbentTail, banks: c.banks, f: c.f, sb: false, sb20i: false, tailPanel: (w.launches, w.dedup))
                    } else {
                        y = wideTail(incumbentTail, banks: c.banks, f: c.f, sb: incumbentSB, sb20i: incumbentSB20)
                    }
                    guard let y else { return [] }
                    out.append(y)
                }
                return out
            }
            if faster { winner = cand }
        }
        return winner
    }

    fileprivate static func prepareWide(
        _ model: Qwen4ExpTextModelInner, coldBlocks: [Qwen35SparseMoeBlock],
        tailLabel: String?, tailSB20: Bool
    ) -> (sb: Bool, sb20i: Bool, frontPanel: Bool, tailPanel: Bool) {
        wideLock.withLock { wideSelected = [:] }
        for l in model.layers { l.wideExperts.reset() }
        guard wideWindows > 0, Qwen4ExpWideWindow.raceMode != "off", let cur = current(), !cur.packed
        else { return (false, false, false, false) }
        let layers = spread(model.layers), useSB = !tailSB20 && tailLabel != nil
        var report = [String](), anySB = false, anySB20i = false, anyFP = false, anyTP = false
        for n in [8] where n <= wideWindows {
            guard let front = Qwen4ExpExpertFront.wideWindowsLaunch(rows: 4 * n),
                let tail = Qwen4ExpExpertTail.wideWindowsLaunch(rows: 4 * n, interleavedSB: useSB, compactSB: tailSB20 || tailLabel == "sb_c", sb20i: tailSB20)
            else { report.append("\(4 * n) unavail"); continue }
            var fp: Qwen4ExpExpertPanels.FormatLaunches? = nil
            var wRoute: Launch? = nil
            if Qwen4ExpExpertPanels.eligibleHost {
                let candidateRoute = Qwen4ExpExpertPanels.wideRouteLaunch()
                if let chosenFP = attempt({
                    try chooseWideFrontPanel(
                        layers.map(\.mlp), coldBlocks: coldBlocks,
                        baseFront: front, route: candidateRoute)
                }), Qwen4ExpExpertPanels.packBlocks(model.layers.map(\.mlp), gateUp: true) {
                    fp = chosenFP
                    wRoute = candidateRoute
                }
            }
            var tp: (label: String, launches: Qwen4ExpExpertPanels.FormatLaunches, dedup: Bool)? = nil
            if Qwen4ExpExpertPanels.eligibleHost,
                let chosenTP = attempt({
                    try chooseWideTailPanel(
                        layers.map(\.mlp), coldBlocks: coldBlocks,
                        incumbentTail: tail, incumbentSB: useSB, incumbentSB20: tailSB20,
                        frontLaunch: front, route: wRoute, frontPanels: fp)
                }), Qwen4ExpExpertPanels.packBlocks(model.layers.map(\.mlp), gateUp: false)
            {
                tp = chosenTP
            }
            wideLock.withLock {
                wideSelected[n] = (
                    front, tail, tp == nil && useSB, tp == nil && tailSB20,
                    wRoute, fp, tp.map { ($0.launches, $0.dedup) }
                )
            }
            var ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
            if !ok, fp != nil || tp != nil {
                fp = nil; tp = nil; wRoute = nil
                for l in model.layers { l.wideExperts.reset() }
                wideLock.withLock { wideSelected[n] = (front, tail, useSB, tailSB20, nil, nil, nil) }
                ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
            }
            if ok {
                _ = attempt { try warmWideTraces(model.layers, windows: n) ? true : nil }
                if tp == nil && useSB { anySB = true }
                if tp == nil && tailSB20 { anySB20i = true }
                if fp != nil { anyFP = true }
                if tp != nil { anyTP = true }
                if fp != nil || tp != nil {
                    report.append("panel" + (fp != nil ? "+fp" : "") + (tp.map { "+\($0.label)" } ?? ""))
                }
            } else { wideLock.withLock { wideSelected[n] = nil }; for l in model.layers { l.wideExperts.reset() } }
            report.append("\(4 * n) \(ok ? "bit-exact" : "off")")
        }
        FileHandle.standardError.write(Data("[qwen4-wide-experts] (sb20i=\(anySB20i), sb=\(anySB), fp=\(anyFP), tp=\(anyTP)) \(report.joined(separator: ", "))\n".utf8))
        return (anySB, anySB20i, anyFP, anyTP)
    }
    private static func wideMatches(_ layers: [Qwen4ExpDecoderLayer], windows n: Int) throws -> Bool {
        for (i, l) in layers.enumerated() {
            for (j, f) in [Float(1), 4, 0.05, 1].enumerated() {
                let x = (MLXRandom.normal([1, 4 * n, 2048], key: MLXRandom.key(UInt64(0x5749_4400 + 64 * n + 8 * i + j))) * f).asType(.bfloat16)
                var ws = (0 ..< n).map { contiguous(x[0..., (4 * $0) ..< (4 * $0 + 4), 0...]) }
                if j == 3 { ws = Array(repeating: ws[0], count: n) }
                let input = j == 3 ? concatenated(ws, axis: 1) : x
                var reference = [MLXArray]()
                for p in stride(from: 0, to: n, by: 2) {
                    guard let pair = scores(l.mlp.gate, ws[p], ws[p + 1]) else { return false }
                    reference += [pair.0.reshaped(4, 256), pair.1.reshaped(4, 256)]
                }
                guard let routed = Qwen4ExpRouterGEMV.applyWide(l.mlp.gate, input),
                    try Qwen4ExpExpertFront.matches([concatenated(reference, axis: 0)], [routed])
                else { return false }
                let want = [concatenated(ws.map { l.mlp($0) }, axis: 1)]
                guard let got = wideExperts(l.mlp, input),
                    try Qwen4ExpExpertFront.matches(want, got)
                else { return false }
                for _ in 0 ..< 2 {
                    guard let tr = l.wideExperts.run(l.mlp, input),
                        try Qwen4ExpExpertFront.matches(want, tr)
                    else { return false }
                }
            }
        }
        return true
    }
    private static func warmWideTraces(_ layers: [Qwen4ExpDecoderLayer], windows n: Int) throws -> Bool {
        for (i, l) in layers.enumerated() {
            let x = MLXRandom.normal([1, 4 * n, 2048], key: MLXRandom.key(UInt64(0x5757_0000 + 64 * n + i))).asType(.bfloat16)
            guard let out = l.wideExperts.run(l.mlp, x) else { return false }
            try checkedEval(out)
        }
        return true
    }
}
final class Qwen4ExpWideBlock: @unchecked Sendable {
    private let lock = NSLock()
    private var compiled: [Int: @Sendable ([MLXArray]) -> [MLXArray]] = [:]
    func run(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> [MLXArray]? {
        let n = 8
        guard Qwen4ExpPairExperts.wideIsServed(windows: n), Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled,
            SwitchGLUSortScope.minimumAssignments == nil || Qwen4ExpWideWindow.rows == 4 * n,
            !CBv2ForwardShapeObservation.isActive, x.shape == [1, 32, 2048], x.dtype == .bfloat16
        else { return nil }
        let out = trace(block, windows: n)([x])
        guard out.count == 1 else { return nil }
        Qwen4ExpPairExperts.wideServed += 1; return out
    }
    func reset() { lock.withLock { compiled = [:] } }
    private func trace(_ block: Qwen35SparseMoeBlock, windows n: Int) -> @Sendable ([MLXArray]) -> [MLXArray] {
        lock.withLock {
            if let f = compiled[n] { return f }
            nonisolated(unsafe) let body = compile(inputs: [], outputs: []) { [unowned block] (a: [MLXArray]) -> [MLXArray] in
                Qwen4ExpPairExperts.wideExperts(block, a[0]) ?? []
            }
            let r: @Sendable ([MLXArray]) -> [MLXArray] = { body($0) }; compiled[n] = r; return r
        }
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
