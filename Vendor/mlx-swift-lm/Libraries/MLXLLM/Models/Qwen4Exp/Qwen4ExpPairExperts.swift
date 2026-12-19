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
            dedupRoute: Launch?, tailSB: Bool, frontSB20: Bool, tailSB20: Bool, tailReduce: Launch?
        )?

    private static func current() -> (
        front: Launch, tail: Launch, packed: Bool, route: Launch?, dedupRoute: Launch?,
        tailSB: Bool, frontSB20: Bool, tailSB20: Bool, tailReduce: Launch?
    )? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return (found.front, found.tail, found.packed, found.route, found.dedupRoute,
                found.tailSB, found.frontSB20, found.tailSB20, found.tailReduce)
    }

    static let dedupStrideMode: (enabled: Bool, force: Bool, experts: Int) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_DEDUP_STRIDE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return (false, false, 0) }
        if raw == "race" { return (true, false, 16) }
        if let n = Int(raw), (1 ... 63).contains(n) { return (true, true, n) }
        return (true, true, 16)
    }()
    nonisolated(unsafe) private(set) static var dedupStrided = false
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
        dedupRoute: Launch? = nil, frontSB20: Bool = false, includeDedupMeta: Bool = false
    ) -> [MLXArray]? {
        guard first.shape == [1, 4, 2048], second.shape == [1, 4, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            logits.0.size == 4 * 256, logits.1.size == 4 * 256,
            logits.0.dtype == .bfloat16, logits.1.dtype == .bfloat16
        else { return nil }
        var inputs = [first, second]
        for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
        let routed = banks.routed.gateUp
        if frontSB20 {
            guard let copy = Qwen4ExpSB20Interleaved.bank(forWeight: routed.weight, scales: routed.scales, biases: routed.biases) else { return nil }
            inputs += [routed.weight, copy.pkts, copy.meta]
        } else if packed {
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
            return includeDedupMeta
                ? [out[0], out[1], out[2], picked[0], picked[1], picked[2], picked[3], picked[4]]
                : [out[0], out[1], out[2], picked[0], picked[1]]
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
        interleavedSB: Bool = false, sb20i: Bool = false, tailReduce: Launch? = nil
    ) -> (MLXArray, MLXArray)? {
        if let tailReduce {
            guard !packed, front.count >= 8 else { return nil }
            var inputs = [
                front[0], banks.down.weight, banks.down.scales, banks.down.biases,
                front[2], front[5], front[6], front[7], banks.routed.down.weight,
            ]
            if sb20i {
                guard let sb = Qwen4ExpSB20Interleaved.bank(
                    forWeight: banks.routed.down.weight, scales: banks.routed.down.scales,
                    biases: banks.routed.down.biases)
                else { return nil }
                inputs += [sb.pkts, sb.meta]
            } else if interleavedSB {
                guard let sb = Qwen4ExpExpertTail.downSB(for: banks.routed.down) else { return nil }
                inputs.append(sb)
            } else {
                inputs += [banks.routed.down.scales, banks.routed.down.biases]
            }
            inputs += [front[4], front[1]]
            let mid = launch(inputs)
            guard mid.count == 2 else { return nil }
            let out = tailReduce([mid[0], mid[1]])
            return out.count == 2 ? (out[0], out[1]) : nil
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
                includeDedupMeta: found.tailReduce != nil)
        else { return nil }
        return tail(
            found.tail, banks, products, packed: found.packed,
            interleavedSB: found.tailSB, sb20i: found.tailSB20, tailReduce: found.tailReduce)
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
            dedupStrided = false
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
        var tailDedupSelected: String?
        var coldBlocks = [Qwen35SparseMoeBlock]()
        for layer in spread(model.layers, count: 12) { coldBlocks.append(layer.mlp) }
        // With DARKBLOOM_QWEN4_PACKED_SCALES_JOINT=1 the launches over the packed
        // routed banks come first; any difference keeps the dense launches below.
        for packed in Qwen4ExpPackedScales.jointEnabled ? [true, false] : [false] {
            guard let pair = attempt({ try expertLaunches(layers.map(\.mlp), packed: packed) })
            else { continue }
            lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false, nil) }
            var dedupOn = false
            var stridedOn = false
            var stockDedupFront: Launch?
            if !packed, Qwen4ExpExpertFront.pairDedupEnabled,
                let dedupRoute = Qwen4ExpExpertFront.pairedDedupRouteLaunch(),
                let dedupFront = Qwen4ExpExpertFront.pairedDedupFrontLaunch()
            {
                var fronts = [(front: Launch, strided: Bool)]()
                if dedupStrideMode.enabled,
                    let strided = Qwen4ExpExpertFront.pairedDedupFrontStridedLaunch(
                        experts: dedupStrideMode.experts, sb20: false)
                {
                    fronts.append((strided, true))
                }
                fronts.append((dedupFront, false))
                for cand in fronts {
                    if attempt({
                        try dedupFrontWins(layers.map(\.mlp), pair, cand.front, dedupRoute) ? true : nil
                    }) == true {
                        lock.withLock {
                            selected = (.default, cand.front, pair.tail, false, nil, dedupRoute, false, false, false, nil)
                            dedupStrided = cand.strided
                        }
                        dedupOn = true
                        stridedOn = cand.strided
                        stockDedupFront = dedupFront
                        break
                    }
                }
            }
            var frontSB20Won = false
            if !packed, dedupOn, Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled,
                let cur = lock.withLock({ selected }), let dr = cur.dedupRoute,
                let dedupSB20 = (stridedOn
                    ? Qwen4ExpExpertFront.pairedDedupFrontStridedLaunch(experts: dedupStrideMode.experts, sb20: true)
                    : nil) ?? Qwen4ExpExpertFront.pairedDedupFrontSB20Launch(),
                attempt({
                    try choosePairFrontSB20(
                        layers.map(\.mlp), coldBlocks: spread(model.layers, count: 8).map(\.mlp),
                        baseFront: cur.front, sb20Front: dedupSB20, dedupRoute: dr, tailLaunch: pair.tail) ? true : nil
                }) == true,
                Qwen4ExpSB20Interleaved.ensureAllGateUp(model.layers)
            {
                lock.withLock { selected = (.default, dedupSB20, cur.tail, false, nil, dr, false, true, false, nil) }
                frontSB20Won = true
            }
            var splitRoute: Launch?
            if !dedupOn, Qwen4ExpExpertFront.pairSplitRouteEnabled,
                let route = Qwen4ExpExpertFront.pairedRouteLaunch(),
                let split = Qwen4ExpExpertFront.pairedWindowsLaunch(packed: packed, routeFirst: true),
                attempt({
                    try splitRouteWins(
                        layers.map(\.mlp), pair, split, route, packed: packed) ? true : nil
                }) == true
            {
                lock.withLock { selected = (.default, split, pair.tail, packed, route, nil, false, false, false, nil) }
                splitRoute = route
            }
            var tailSBLabel: String?
            if !packed, Qwen4ExpExpertTail.downSBMode.enabled,
                let cur = lock.withLock({ selected }),
                let chosen = attempt({
                    try choosePairTailSB(
                        layers.map(\.mlp), coldBlocks: coldBlocks, cur.tail,
                        frontLaunch: cur.front, route: cur.route, dedupRoute: cur.dedupRoute,
                        frontSB20: cur.frontSB20, sb20: false)
                }),
                Qwen4ExpExpertTail.ensureAllDownSB(model.layers)
            {
                lock.withLock {
                    selected = (.default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute, true, cur.frontSB20, false, nil)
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
                        frontSB20: cur.frontSB20, sb20: true)
                }),
                Qwen4ExpSB20Interleaved.ensureAllDown(model.layers)
            {
                lock.withLock {
                    selected = (.default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute, false, cur.frontSB20, true, nil)
                }
                tailSB20Label = chosen.label
                tailSBLabel = nil
            }
            // Deduplicated W=8 TGP tail directly consuming pairedDedupRoute (u_info, u_ranks, u_count).
            var tailDedupLabel: String?
            let preDedupTail = lock.withLock { selected }
            if !packed, dedupOn, Qwen4ExpExpertTail.pairDedupTailMode.enabled,
                let cur = preDedupTail, let dr = cur.dedupRoute,
                let chosen = attempt({
                    try choosePairDedupTail(
                        layers.map(\.mlp), coldBlocks: coldBlocks,
                        incumbentTail: cur.tail, incumbentSB: cur.tailSB, incumbentSB20: cur.tailSB20,
                        incumbentName: tailSB20Label ?? tailSBLabel ?? "dense",
                        frontLaunch: cur.front, dedupRoute: dr, frontSB20: cur.frontSB20)
                })
            {
                let bankReady = chosen.sb20i
                    ? Qwen4ExpSB20Interleaved.ensureAllDown(model.layers)
                    : (chosen.sb ? Qwen4ExpExpertTail.ensureAllDownSB(model.layers) : true)
                if bankReady {
                    lock.withLock {
                        selected = (.default, cur.front, chosen.proj, false, cur.route, dr,
                                    chosen.sb, cur.frontSB20, chosen.sb20i, chosen.reduce)
                    }
                    tailDedupLabel = chosen.label
                    tailSBLabel = chosen.sb ? chosen.label : nil
                    tailSB20Label = chosen.sb20i ? chosen.label : nil
                }
            }
            let wins: Bool? =
                routerEnabled
                ? attempt {
                    try routerPairWins(layers.map(\.mlp), pair.front, packed: packed) ? true : nil
                } : nil
            if wins == true { lock.withLock { routerJoint = true } }
            var same: Bool? = attempt { try replayMatches(layers) ? true : nil }
            if same != true, tailDedupLabel != nil, let fallback = preDedupTail {
                lock.withLock { selected = fallback }
                tailDedupLabel = nil
                tailSBLabel = fallback.tailSB ? (tailSBLabel ?? "sb") : nil
                tailSB20Label = fallback.tailSB20 ? (tailSB20Label ?? "sb20i") : nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, tailSB20Label != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false, cur.frontSB20, false, nil)
                    }
                }
                tailSB20Label = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, tailSBLabel != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false, cur.frontSB20, false, nil)
                    }
                }
                tailSBLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, frontSB20Won, let dr = lock.withLock({ selected?.dedupRoute }),
                let dedupPlain = stockDedupFront ?? Qwen4ExpExpertFront.pairedDedupFrontLaunch()
            {
                lock.withLock {
                    selected = (.default, dedupPlain, pair.tail, false, nil, dr, false, false, false, nil)
                    dedupStrided = false
                }
                frontSB20Won = false
                stridedOn = false
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, dedupOn {
                lock.withLock {
                    selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false, nil)
                    dedupStrided = false
                }
                dedupOn = false
                frontSB20Won = false
                stridedOn = false
                tailSBLabel = nil
                tailSB20Label = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, splitRoute != nil {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false, nil) }
                tailSBLabel = nil
                tailSB20Label = nil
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
            tailDedupSelected = tailDedupLabel
            _ = attempt { try warmTraces(model.layers) ? true : nil }
            break
        }
        served = 0
        let ok = lock.withLock { selected != nil }
        let wideUses = prepareWide(
            model, tailLabel: tailSBSelected, tailSB20: tailSB20Selected != nil)
        let keepGateUp = ok && (frontSB20Selected || wideUses.frontSB20)
        let keepDownSB20 = ok && (tailSB20Selected != nil || wideUses.sb20i)
        if keepGateUp { Qwen4ExpSB20Interleaved.decodeKeepGateUp = true }
        if keepDownSB20 { Qwen4ExpSB20Interleaved.decodeKeepDown = true }
        Qwen4ExpExpertTail.releaseDownSBIfUnused(ok && (tailSBSelected != nil || wideUses.sb))
        Qwen4ExpSB20Interleaved.releaseGateUpIfUnused(keepGateUp)
        Qwen4ExpSB20Interleaved.releaseDownIfUnused(keepDownSB20)
        let routerOn = ok && lock.withLock { routerJoint }
        let splitOn = ok && lock.withLock { selected?.route.map { _ in true } ?? false }
        let dedupActive = ok && lock.withLock { selected?.dedupRoute.map { _ in true } ?? false }
        let strideActive = ok && lock.withLock { dedupStrided }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-pair-experts] load-time self-check: "
            + "\(ok ? "bit-exact" : "kept two launches"), \(String(format: "%.0f", ms)) ms\n"
            + "[qwen4-pair-router] \(routerOn ? "on" : "off")\n"
            + "[qwen4-pair-split-route] \(splitOn ? "on" : "off")\n"
            + "[qwen4-pair-dedup-front] \(dedupActive ? (strideActive ? "on(strided)" : "on") : "off")\n"
            + "[qwen4-pair-front-sb20i] \(ok && frontSB20Selected ? "on" : "off")\n"
            + "[qwen4-pair-tail-sb] \(ok ? (tailSBSelected ?? "off") : "off")\n"
            + "[qwen4-pair-tail-sb20i] \(ok ? (tailSB20Selected ?? "off") : "off")\n"
            + "[qwen4-pair-dedup-tail] \(ok ? (tailDedupSelected ?? "off") : "off")\n"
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
        frontSB20: Bool = false, sb20: Bool = false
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
                    guard let outs = front(frontLaunch, banks, a, b, l, route: route, dedupRoute: dedupRoute, frontSB20: frontSB20),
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
            guard let outs = front(frontLaunch, banks, half(x, 0), half(x, 1), l, route: route, dedupRoute: dedupRoute, frontSB20: frontSB20) else { continue }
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
                        try Qwen4ExpExpertFront.matches(want, got)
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

    private static func choosePairDedupTail(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        incumbentTail: Launch, incumbentSB: Bool, incumbentSB20: Bool, incumbentName: String,
        frontLaunch: Launch, dedupRoute: Launch, frontSB20: Bool
    ) throws -> (label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)? {
        let allBlocks = blocks + coldBlocks
        let hasSB = Qwen4ExpExpertTail.downSBMode.enabled
            && Qwen4ExpExpertTail.packDownSB(allBlocks)
        let hasSB20 = Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled
            && Qwen4ExpSB20Interleaved.packDown(allBlocks, ignoreEnv: true)
        var cands = [(label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)]()
        func addFormat(sb: Bool, sb20i: Bool, sfx: String) {
            for (rv, se, tag) in [(4, 40, "sr4w40"), (4, 16, "sr4"), (2, 40, "sr2w40")] {
                if let pair = Qwen4ExpExpertTail.pairedSplitDedupLaunches(
                    r: rv, strideExperts: se, interleavedSB: sb, sb20i: sb20i)
                {
                    cands.append(("\(tag)\(sfx)", pair.proj, pair.reduce, sb, sb20i))
                }
            }
        }
        if hasSB20 { addFormat(sb: false, sb20i: true, sfx: "+sb20i") }
        if hasSB { addFormat(sb: true, sb20i: false, sfx: "+sb") }
        if !hasSB && !hasSB20 { addFormat(sb: false, sb20i: false, sfx: "") }
        guard !cands.isEmpty else { return nil }

        var checks = [(banks: ExpertBanks, outs: [MLXArray], ref: (MLXArray, MLXArray))]()
        for (i, blk) in blocks.enumerated() {
            guard let b = ExpertBanks(blk) else { return nil }
            for (j, f) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5041_8200 + 8 * i + j))) * f).asType(.bfloat16)
                let (a, c) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(blk.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(blk.gate, c)
                else { return nil }
                var routes = [(la, lb)]
                if j == 0 {
                    routes.append(overlapLogits(cnts: coldCnts[i % coldCnts.count], layerOffset: i))
                    routes.append(overlapLogits(cnts: heavyCnts, layerOffset: i + 3))
                }
                if i == 0, j == 0 { routes += syntheticLogits() }
                for lg in routes {
                    guard let outs = front(
                        frontLaunch, b, a, c, lg, dedupRoute: dedupRoute,
                        frontSB20: frontSB20, includeDedupMeta: true),
                        let ref = tail(
                            incumbentTail, b, outs,
                            interleavedSB: incumbentSB, sb20i: incumbentSB20, tailReduce: nil)
                    else { return nil }
                    try checkedEval([ref.0, ref.1] + outs)
                    checks.append((b, outs, ref))
                }
            }
        }
        guard !checks.isEmpty else { return nil }

        var exact = [(label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)]()
        var logParts = [String]()
        for cand in cands {
            var ok = true
            for ck in checks {
                guard let got = tail(
                    cand.proj, ck.banks, ck.outs,
                    interleavedSB: cand.sb, sb20i: cand.sb20i, tailReduce: cand.reduce)
                else { ok = false; break }
                guard try Qwen4ExpExpertFront.matches([ck.ref.0, ck.ref.1], [got.0, got.1]) else {
                    ok = false; break
                }
            }
            logParts.append("\(cand.label)=\(ok ? "exact" : "MISMATCH")")
            if ok { exact.append(cand) }
        }
        FileHandle.standardError.write(
            Data("[qwen4-pair-dedup-tail-check] \(logParts.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }

        if let forced = Qwen4ExpExpertTail.pairDedupTailMode.force {
            if forced == "force" { return exact[0] }
            if let hit = exact.first(where: { $0.label.lowercased() == forced }) { return hit }
        }

        var race = [(banks: ExpertBanks, outs: [MLXArray])]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let b = ExpertBanks(blk) else { continue }
            let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5041_8400 + i))) * 0.25).asType(.bfloat16)
            let lg = overlapLogits(cnts: coldCnts[i % coldCnts.count], layerOffset: i)
            guard let outs = front(
                frontLaunch, b, half(x, 0), half(x, 1), lg,
                dedupRoute: dedupRoute, frontSB20: frontSB20, includeDedupMeta: true)
            else { continue }
            try checkedEval(outs)
            race.append((b, outs))
        }
        guard race.count >= 4 else { return nil }
        let nCold = race.count, perStep = min(4, nCold)
        var best: (label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)?
        var curTail = incumbentTail, curSB = incumbentSB, curSB20 = incumbentSB20
        var curReduce: Launch? = nil
        var curName = incumbentName
        for cand in exact {
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "pair dedup tail cold \(cand.label) vs \(curName)",
                outputs: perStep * 2, timeGraphConstruction: false, trials: 12, cutoff: 0.975
            ) { alt, i in
                var out = [MLXArray](); out.reserveCapacity(perStep * 2)
                for step in 0 ..< perStep {
                    let c = race[(i * perStep + step) % nCold]
                    guard let y = tail(
                        alt ? cand.proj : curTail, c.banks, c.outs,
                        interleavedSB: alt ? cand.sb : curSB,
                        sb20i: alt ? cand.sb20i : curSB20,
                        tailReduce: alt ? cand.reduce : curReduce)
                    else { return [] }
                    out += [y.0, y.1]
                }
                return out
            }
            if won {
                best = cand
                (curTail, curSB, curSB20, curReduce, curName) =
                    (cand.proj, cand.sb, cand.sb20i, cand.reduce, cand.label)
            }
        }
        return best
    }
}

extension Qwen4ExpPairExperts {
    static var wideWindows: Int { CBv2CopiedWide.widths.first.map { $0 / 4 } ?? 0 }
    private static let wideLock = NSLock()
    nonisolated(unsafe) private static var wideSelected:
        [Int: (front: Launch, route: Launch?, tail: Launch, tailReduce: Launch?, sb: Bool, sb20i: Bool, frontSB20: Bool)] = [:]
    nonisolated(unsafe) static var wideServed = 0

    static func wideIsServed(windows: Int) -> Bool {
        live && wideLock.withLock { wideSelected[windows] != nil }
    }

    private static func wideRunFront(
        _ frontLaunch: Launch, _ routeLaunch: Launch?, _ banks: ExpertBanks,
        _ x: MLXArray, _ logitsFlat: MLXArray, frontSB20: Bool
    ) -> (outs: [MLXArray], csr: [MLXArray]?)? {
        var inputs = [x]
        for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
        let routed = banks.routed.gateUp
        if frontSB20 {
            guard let sb = Qwen4ExpSB20Interleaved.bank(
                forWeight: routed.weight, scales: routed.scales, biases: routed.biases)
            else { return nil }
            inputs += [routed.weight, sb.pkts, sb.meta]
        } else {
            inputs += [routed.weight, routed.scales, routed.biases]
        }
        if let routeLaunch {
            let p = routeLaunch([logitsFlat])
            guard p.count == 6 else { return nil }
            let f = frontLaunch(inputs + [p[2], p[3], p[4], p[5]])
            guard f.count == 3 else { return nil }
            return ([f[0], f[1], f[2], p[0], p[1]], [p[2], p[3], p[4], p[5]])
        }
        let f = frontLaunch(inputs + [logitsFlat])
        return f.count == 5 ? (f, nil) : nil
    }

    private static func wideRunTail(
        _ tailLaunch: Launch, _ banks: ExpertBanks, _ f: [MLXArray], _ csr: [MLXArray]?,
        sb: Bool, sb20i: Bool, tailReduce: Launch?
    ) -> MLXArray? {
        var tailInputs: [MLXArray]
        if tailReduce != nil {
            guard let csr, csr.count == 4 else { return nil }
            tailInputs = [
                f[0], banks.down.weight, banks.down.scales, banks.down.biases,
                f[2], csr[0], csr[1], csr[2], csr[3], banks.routed.down.weight,
            ]
        } else {
            tailInputs = [
                f[0], banks.down.weight, banks.down.scales, banks.down.biases,
                f[2], f[3], banks.routed.down.weight,
            ]
        }
        if sb20i {
            guard let b = Qwen4ExpSB20Interleaved.bank(
                forWeight: banks.routed.down.weight, scales: banks.routed.down.scales,
                biases: banks.routed.down.biases)
            else { return nil }
            tailInputs += [b.pkts, b.meta]
        } else if sb {
            guard let b = Qwen4ExpExpertTail.downSB(for: banks.routed.down) else { return nil }
            tailInputs.append(b)
        } else {
            tailInputs += [banks.routed.down.scales, banks.routed.down.biases]
        }
        tailInputs += [f[4], f[1]]
        if let tailReduce {
            let mid = tailLaunch(tailInputs)
            guard mid.count == 2 else { return nil }
            let out = tailReduce([mid[0], mid[1]])
            return out.count == 1 ? out[0] : nil
        }
        let out = tailLaunch(tailInputs)
        return out.count == 1 ? out[0] : nil
    }

    static func wideExpertsFlat(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> MLXArray? {
        let rows = x.ndim == 3 ? x.dim(1) : 0
        guard live, rows % 8 == 0, x.shape == [1, rows, 2048], x.dtype == .bfloat16,
            let sel = wideLock.withLock({ wideSelected[rows / 4] }),
            let banks = ExpertBanks(block)
        else { return nil }
        let logitsFlat: MLXArray
        if let lg = Qwen4ExpRouterGEMV.applyWide(block.gate, x) {
            logitsFlat = lg
        } else {
            var ls = [MLXArray]()
            for p in 0 ..< rows / 8 {
                let a = contiguous(x[0..., (8 * p) ..< (8 * p + 4), 0...])
                let b = contiguous(x[0..., (8 * p + 4) ..< (8 * p + 8), 0...])
                guard let l = scores(block.gate, a, b) else { return nil }
                ls += [l.0.reshaped(4, 256), l.1.reshaped(4, 256)]
            }
            logitsFlat = concatenated(ls, axis: 0)
        }
        guard let fr = wideRunFront(
            sel.front, sel.route, banks, x, logitsFlat, frontSB20: sel.frontSB20),
            let y = wideRunTail(
                sel.tail, banks, fr.outs, fr.csr,
                sb: sel.sb, sb20i: sel.sb20i, tailReduce: sel.tailReduce)
        else { return nil }
        return y.expandedDimensions(axis: 0)
    }

    static func wideExperts(_ block: Qwen35SparseMoeBlock, _ windows: [MLXArray]) -> [MLXArray]? {
        let n = windows.count
        guard let y = wideExpertsFlat(block, concatenated(windows, axis: 1)) else { return nil }
        return (0 ..< n).map { y[0..., (4 * $0) ..< (4 * $0 + 4), 0...] }
    }

    /// Realistic W=32 (~112 unique / 256 slots) or W=64 (~200 unique / 512 slots) overlapping routes.
    private static func wideOverlapLogits(rows: Int, layerOffset: Int) -> MLXArray {
        let cnts: [Int] = rows == 64
            ? (Array(repeating: 10, count: 8) + Array(repeating: 6, count: 16)
                + Array(repeating: 4, count: 32) + Array(repeating: 2, count: 64)
                + Array(repeating: 1, count: 80))
            : (rows == 48
                ? (Array(repeating: 8, count: 8) + Array(repeating: 5, count: 16)
                    + Array(repeating: 3, count: 32) + Array(repeating: 2, count: 48)
                    + Array(repeating: 1, count: 48))
                : (Array(repeating: 6, count: 6) + Array(repeating: 4, count: 14)
                    + Array(repeating: 3, count: 20) + Array(repeating: 2, count: 32)
                    + Array(repeating: 1, count: 40)))
        var scores = [Float](repeating: 0, count: rows * 256)
        var slot = [Int](repeating: 0, count: rows)
        var cur = 0
        for (idx, c) in cnts.enumerated() {
            let eid = (idx * 37 + layerOffset * 13) & 255
            for _ in 0 ..< c {
                while slot[cur] >= 8 { cur = (cur + 1) % rows }
                scores[cur * 256 + eid] = 8.0 - Float(slot[cur]) * 0.5 + Float(cur) * 0.0025
                slot[cur] += 1; cur = (cur + 1) % rows
            }
        }
        return MLXArray(scores).reshaped(rows, 256).asType(.bfloat16)
    }

    fileprivate static func prepareWide(
        _ model: Qwen4ExpTextModelInner, tailLabel: String?, tailSB20: Bool
    ) -> (sb: Bool, sb20i: Bool, frontSB20: Bool) {
        wideLock.withLock { wideSelected = [:] }
        for l in model.layers { l.wideExperts.reset() }
        guard wideWindows > 0, Qwen4ExpWideWindow.raceMode != "off", let cur = current(), !cur.packed
        else { return (false, false, false) }
        let layers = spread(model.layers)
        let coldLayers = spread(model.layers, count: 12)
        let useSB = !tailSB20 && tailLabel != nil
        var report = [String](), anySB = false, anySB20i = false, anyFrontSB20 = false
        for n in CBv2CopiedWide.widths.map({ $0 / 4 }).sorted() where n <= wideWindows {
            let rows = 4 * n
            _ = Qwen4ExpRouterGEMV.checkWide(layers, width: rows)
            guard let baseFront = Qwen4ExpExpertFront.wideWindowsLaunch(rows: rows),
                let baseTail = Qwen4ExpExpertTail.wideWindowsLaunch(
                    rows: rows, interleavedSB: useSB,
                    compactSB: tailSB20 || tailLabel == "sb_c", sb20i: tailSB20)
            else { report.append("\(rows) unavail"); continue }

            var chosenFront = baseFront
            var chosenRoute: Launch? = nil
            var chosenFrontSB20 = false
            var chosenTail = baseTail
            var chosenTailReduce: Launch? = nil
            var chosenTailSB = useSB
            var chosenTailSB20 = tailSB20
            var frontTag = "fused"
            var tailTag = tailSB20 ? "bal+sb20i" : (useSB ? "bal+sb" : "bal")

            // 1. Try 0-ULP deduplicated W=32/64 front (true 1x weight reuse per 4-token chunk + grid-stride)
            let seFront = rows == 64 ? 64 : 48
            if [32, 48, 64].contains(rows),
                let wRoute = Qwen4ExpExpertFront.wideDedupRouteLaunch(rows: rows),
                let wFront = Qwen4ExpExpertFront.wideDedupFrontLaunch(rows: rows, sb20: false, strideExperts: seFront)
            {
                let frontChoice = attempt {
                    try chooseWideDedupFront(
                        rows: rows, layers, cold: coldLayers, baseFront: baseFront,
                        route: wRoute, dedupFront: wFront,
                        dedupFrontSB20: Qwen4ExpExpertFront.wideDedupFrontLaunch(rows: rows, sb20: true, strideExperts: seFront))
                }
                if let fc = frontChoice {
                    let guOK = fc.sb20 ? Qwen4ExpSB20Interleaved.ensureAllGateUp(model.layers) : true
                    if guOK {
                        chosenFront = fc.front
                        chosenRoute = wRoute
                        chosenFrontSB20 = fc.sb20
                        frontTag = fc.sb20 ? "dedup+sb20i" : "dedup"
                    }
                }
            }

            // 2. If wideDedupRoute is active, try 0-ULP deduplicated W=32/48/64 split_v2 tail consuming CSR directly
            if [32, 48, 64].contains(rows), let wRoute = chosenRoute, Qwen4ExpExpertTail.wideDedupTailMode.enabled {
                let tailChoice = attempt {
                    try chooseWideDedupTail(
                        rows: rows, layers, cold: coldLayers,
                        frontLaunch: chosenFront, routeLaunch: wRoute, frontSB20: chosenFrontSB20,
                        baseTail: baseTail, baseSB: useSB, baseSB20: tailSB20, baseName: tailTag)
                }
                if let tc = tailChoice {
                    let bankOK = tc.sb20i
                        ? Qwen4ExpSB20Interleaved.ensureAllDown(model.layers)
                        : (tc.sb ? Qwen4ExpExpertTail.ensureAllDownSB(model.layers) : true)
                    if bankOK {
                        chosenTail = tc.proj
                        chosenTailReduce = tc.reduce
                        chosenTailSB = tc.sb
                        chosenTailSB20 = tc.sb20i
                        tailTag = "dedup-" + tc.label
                    }
                }
            }

            wideLock.withLock {
                wideSelected[n] = (
                    chosenFront, chosenRoute, chosenTail, chosenTailReduce,
                    chosenTailSB, chosenTailSB20, chosenFrontSB20)
            }
            var ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
            if !ok, (chosenRoute != nil || chosenTailReduce != nil) {
                wideLock.withLock {
                    wideSelected[n] = (baseFront, nil, baseTail, nil, useSB, tailSB20, false)
                }
                for l in model.layers { l.wideExperts.reset() }
                (chosenRoute, chosenFrontSB20, chosenTailSB, chosenTailSB20, chosenTailReduce) =
                    (nil, false, useSB, tailSB20, nil)
                frontTag = "fused(fb)"; tailTag = "bal(fb)"
                ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
            }
            if ok {
                _ = attempt { try warmWideTraces(model.layers, windows: n) ? true : nil }
                if chosenTailSB { anySB = true }
                if chosenTailSB20 { anySB20i = true }
                if chosenFrontSB20 { anyFrontSB20 = true }
            } else {
                wideLock.withLock { wideSelected[n] = nil }
                for l in model.layers { l.wideExperts.reset() }
            }
            report.append("\(rows) \(ok ? "bit-exact(\(frontTag)/\(tailTag))" : "off")")
        }
        FileHandle.standardError.write(
            Data("[qwen4-wide-experts] (sb20i=\(anySB20i), sb=\(anySB), frontSB20=\(anyFrontSB20)) \(report.joined(separator: ", "))\n".utf8))
        return (anySB, anySB20i, anyFrontSB20)
    }

    private static func wideSyntheticLogits(rows: Int) -> [MLXArray] {
        var ties = [Float](repeating: 0, count: rows * 256); ties[0] = 0.001
        var sh = [Float](repeating: 0, count: rows * 256)
        for t in 0 ..< rows {
            for s in 0 ..< 8 {
                sh[t * 256 + (s < 4 ? [0, 255, 1, 254][s] : (4 * t + s) & 255)] = 4 + Float((s + 3 * t) % 8) * 0.5
            }
        }
        return [
            MLXArray(ties).reshaped(rows, 256).asType(.bfloat16),
            MLXArray(sh).reshaped(rows, 256).asType(.bfloat16),
        ]
    }

    private static func chooseWideDedupFront(
        rows: Int, _ layers: [Qwen4ExpDecoderLayer], cold: [Qwen4ExpDecoderLayer],
        baseFront: Launch, route: Launch, dedupFront: Launch, dedupFrontSB20: Launch?
    ) throws -> (front: Launch, sb20: Bool)? {
        let syn = wideSyntheticLogits(rows: rows)
        var sb20Available = false
        if dedupFrontSB20 != nil {
            sb20Available = Qwen4ExpSB20Interleaved.packGateUp((layers + cold).map(\.mlp), ignoreEnv: true)
        }
        var plainOK = true
        var sb20OK = sb20Available && dedupFrontSB20 != nil
        for (i, l) in layers.enumerated() {
            guard let b = ExpertBanks(l.mlp) else { return nil }
            for (j, f) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x5732_2000 + rows * 32 + 8 * i + j))) * f).asType(.bfloat16)
                var lps = [MLXArray]()
                for p in 0 ..< rows / 8 {
                    guard let s = scores(
                        l.mlp.gate,
                        contiguous(x[0..., (8 * p) ..< (8 * p + 4), 0...]),
                        contiguous(x[0..., (8 * p + 4) ..< (8 * p + 8), 0...]))
                    else { return nil }
                    lps += [s.0.reshaped(4, 256), s.1.reshaped(4, 256)]
                }
                var rs = [concatenated(lps, axis: 0)]
                if j == 0 { rs.append(wideOverlapLogits(rows: rows, layerOffset: i)) }
                if i == 0, j == 0 { rs += syn }
                for r in rs {
                    guard let want = wideRunFront(baseFront, nil, b, x, r, frontSB20: false)?.outs else { return nil }
                    if plainOK {
                        guard let got = wideRunFront(dedupFront, route, b, x, r, frontSB20: false)?.outs,
                            try Qwen4ExpExpertFront.matches(want, got)
                        else { plainOK = false; break }
                    }
                    if sb20OK, let dfSB = dedupFrontSB20 {
                        if let got = wideRunFront(dfSB, route, b, x, r, frontSB20: true)?.outs,
                            try Qwen4ExpExpertFront.matches(want, got)
                        {
                        } else { sb20OK = false }
                    }
                }
                if !plainOK && !sb20OK { return nil }
                if j == 0 {
                    let x0 = contiguous(x[0..., 0 ..< 4, 0...])
                    let x8 = concatenated(Array(repeating: x0, count: rows / 4), axis: 1)
                    guard let l0 = Qwen4ExpRouterGEMV.apply(l.mlp.gate, x0) else { return nil }
                    let l8 = concatenated(Array(repeating: l0.reshaped(4, 256), count: rows / 4), axis: 0)
                    guard let want = wideRunFront(baseFront, nil, b, x8, l8, frontSB20: false)?.outs else { return nil }
                    if plainOK {
                        if let got = wideRunFront(dedupFront, route, b, x8, l8, frontSB20: false)?.outs,
                            try Qwen4ExpExpertFront.matches(want, got)
                        {} else { plainOK = false }
                    }
                    if sb20OK, let dfSB = dedupFrontSB20 {
                        if let got = wideRunFront(dfSB, route, b, x8, l8, frontSB20: true)?.outs,
                            try Qwen4ExpExpertFront.matches(want, got)
                        {} else { sb20OK = false }
                    }
                }
            }
        }
        FileHandle.standardError.write(
            Data("[qwen4-wide\(rows)-dedup-front-check] plain=\(plainOK ? "exact" : "MISMATCH") sb20i=\(sb20OK ? "exact" : "off")\n".utf8))
        guard plainOK || sb20OK else { return nil }
        if Qwen4ExpExpertFront.wideDedupMode == "force" {
            return plainOK ? (dedupFront, false) : (dedupFrontSB20!, true)
        }
        var race = [(b: ExpertBanks, x: MLXArray, l: MLXArray)]()
        for (i, layer) in cold.enumerated() {
            guard let b = ExpertBanks(layer.mlp) else { continue }
            let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x5732_4000 + rows * 32 + i))) * 0.25).asType(.bfloat16)
            let lg = wideOverlapLogits(rows: rows, layerOffset: i)
            try checkedEval([x, lg]); race.append((b, x, lg))
        }
        guard race.count >= 4 else { return nil }
        let nC = race.count, per = min(4, nC)
        var best: (front: Launch, sb20: Bool)?
        if plainOK {
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "wide\(rows) dedup front vs fused cold", outputs: per * 5,
                timeGraphConstruction: false, trials: 12, cutoff: 0.985
            ) { alt, i in
                var out = [MLXArray]()
                for s in 0 ..< per {
                    let c = race[(i * per + s) % nC]
                    guard let o = wideRunFront(
                        alt ? dedupFront : baseFront, alt ? route : nil, c.b, c.x, c.l, frontSB20: false)?.outs
                    else { return [] }
                    out += o
                }
                return out
            }
            if won { best = (dedupFront, false) }
        }
        if sb20OK, let dfSB = dedupFrontSB20 {
            let incFront = best?.front ?? baseFront
            let incRoute = best != nil ? route : nil
            let incName = best != nil ? "dedup" : "fused"
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "wide\(rows) dedup front sb20i vs \(incName) cold", outputs: per * 5,
                timeGraphConstruction: false, trials: 12, cutoff: 0.985
            ) { alt, i in
                var out = [MLXArray]()
                for s in 0 ..< per {
                    let c = race[(i * per + s) % nC]
                    guard let o = wideRunFront(
                        alt ? dfSB : incFront, alt ? route : incRoute,
                        c.b, c.x, c.l, frontSB20: alt)?.outs
                    else { return [] }
                    out += o
                }
                return out
            }
            if won { best = (dfSB, true) }
        }
        return best
    }

    private static func chooseWideDedupTail(
        rows: Int, _ layers: [Qwen4ExpDecoderLayer], cold: [Qwen4ExpDecoderLayer],
        frontLaunch: Launch, routeLaunch: Launch, frontSB20: Bool,
        baseTail: Launch, baseSB: Bool, baseSB20: Bool, baseName: String
    ) throws -> (label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)? {
        let allBlocks = (layers + cold).map(\.mlp)
        let hasSB = Qwen4ExpExpertTail.downSBMode.enabled && Qwen4ExpExpertTail.packDownSB(allBlocks)
        let hasSB20 = Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled
            && Qwen4ExpSB20Interleaved.packDown(allBlocks, ignoreEnv: true)
        var cands = [(label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)]()
        let seTail = 64
        func addFormat(sb: Bool, sb20i: Bool, sfx: String) {
            for rv in [4, 2] {
                if let pair = Qwen4ExpExpertTail.wideSplitDedupLaunches(
                    rows: rows, r: rv, strideExperts: seTail, interleavedSB: sb, sb20i: sb20i)
                {
                    cands.append(("sr\(rv)\(sfx)", pair.proj, pair.reduce, sb, sb20i))
                }
            }
        }
        if hasSB20 { addFormat(sb: false, sb20i: true, sfx: "+sb20i") }
        if hasSB { addFormat(sb: true, sb20i: false, sfx: "+sb") }
        if !hasSB && !hasSB20 { addFormat(sb: false, sb20i: false, sfx: "") }
        guard !cands.isEmpty else { return nil }

        let syn = wideSyntheticLogits(rows: rows)
        var checks = [(b: ExpertBanks, f: [MLXArray], csr: [MLXArray], ref: MLXArray)]()
        for (i, l) in layers.enumerated() {
            guard let b = ExpertBanks(l.mlp) else { return nil }
            for (j, fScale) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x5732_8000 + rows * 32 + 8 * i + j))) * fScale).asType(.bfloat16)
                var rs = [wideOverlapLogits(rows: rows, layerOffset: i + j)]
                if i == 0, j == 0 { rs += syn }
                for r in rs {
                    guard let fr = wideRunFront(frontLaunch, routeLaunch, b, x, r, frontSB20: frontSB20),
                        let csr = fr.csr,
                        let ref = wideRunTail(baseTail, b, fr.outs, nil, sb: baseSB, sb20i: baseSB20, tailReduce: nil)
                    else { return nil }
                    try checkedEval([ref] + fr.outs + csr)
                    checks.append((b, fr.outs, csr, ref))
                }
            }
        }
        guard !checks.isEmpty else { return nil }

        var exact = [(label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)]()
        var logParts = [String]()
        for cand in cands {
            var ok = true
            for ck in checks {
                guard let got = wideRunTail(
                    cand.proj, ck.b, ck.f, ck.csr,
                    sb: cand.sb, sb20i: cand.sb20i, tailReduce: cand.reduce)
                else { ok = false; break }
                guard try Qwen4ExpExpertFront.matches([ck.ref], [got]) else { ok = false; break }
            }
            logParts.append("\(cand.label)=\(ok ? "exact" : "MISMATCH")")
            if ok { exact.append(cand) }
        }
        FileHandle.standardError.write(
            Data("[qwen4-wide\(rows)-dedup-tail-check] \(logParts.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }
        if let forced = Qwen4ExpExpertTail.wideDedupTailMode.force {
            if forced == "force" { return exact[0] }
            if let hit = exact.first(where: { $0.label.lowercased() == forced }) { return hit }
        }

        var race = [(b: ExpertBanks, f: [MLXArray], csr: [MLXArray])]()
        for (i, layer) in cold.enumerated() {
            guard let b = ExpertBanks(layer.mlp) else { continue }
            let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x5732_9000 + rows * 32 + i))) * 0.25).asType(.bfloat16)
            let lg = wideOverlapLogits(rows: rows, layerOffset: i)
            guard let fr = wideRunFront(frontLaunch, routeLaunch, b, x, lg, frontSB20: frontSB20),
                let csr = fr.csr
            else { continue }
            try checkedEval(fr.outs + csr)
            race.append((b, fr.outs, csr))
        }
        guard race.count >= 4 else { return nil }
        let nC = race.count, per = min(4, nC)
        var best: (label: String, proj: Launch, reduce: Launch, sb: Bool, sb20i: Bool)?
        var curTail = baseTail, curSB = baseSB, curSB20 = baseSB20
        var curReduce: Launch? = nil
        var curName = baseName
        for cand in exact {
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "wide\(rows) dedup tail cold \(cand.label) vs \(curName)",
                outputs: per, timeGraphConstruction: false, trials: 12, cutoff: 0.985
            ) { alt, i in
                var out = [MLXArray](); out.reserveCapacity(per)
                for step in 0 ..< per {
                    let c = race[(i * per + step) % nC]
                    guard let y = wideRunTail(
                        alt ? cand.proj : curTail, c.b, c.f, alt ? c.csr : (curReduce != nil ? c.csr : nil),
                        sb: alt ? cand.sb : curSB,
                        sb20i: alt ? cand.sb20i : curSB20,
                        tailReduce: alt ? cand.reduce : curReduce)
                    else { return [] }
                    out.append(y)
                }
                return out
            }
            if won {
                best = cand
                (curTail, curSB, curSB20, curReduce, curName) =
                    (cand.proj, cand.sb, cand.sb20i, cand.reduce, cand.label)
            }
        }
        return best
    }

    private static func wideMatches(_ layers: [Qwen4ExpDecoderLayer], windows n: Int) throws -> Bool {
        for (i, l) in layers.enumerated() {
            for (j, f) in [Float(1), 4, 0.05, 1].enumerated() {
                let x = (MLXRandom.normal([1, 4 * n, 2048], key: MLXRandom.key(UInt64(0x5749_4400 + 64 * n + 8 * i + j))) * f).asType(.bfloat16)
                var ws = (0 ..< n).map { contiguous(x[0..., (4 * $0) ..< (4 * $0 + 4), 0...]) }
                if j == 3 { ws = Array(repeating: ws[0], count: n) }
                let want = ws.map { l.mlp($0) }
                guard let got = wideExperts(l.mlp, ws), got.count == n, try Qwen4ExpExpertFront.matches(want, got) else { return false }
                for _ in 0 ..< 2 {
                    guard let tr = l.wideExperts.run(l.mlp, ws) else { break }
                    guard try Qwen4ExpExpertFront.matches(want, tr) else { return false }
                }
            }
        }
        return true
    }

    private static func warmWideTraces(_ layers: [Qwen4ExpDecoderLayer], windows n: Int) throws -> Bool {
        for (i, l) in layers.enumerated() {
            let x = MLXRandom.normal([1, 4 * n, 2048], key: MLXRandom.key(UInt64(0x5757_0000 + 64 * n + i))).asType(.bfloat16)
            if let flat = l.wideExperts.runFlat(l.mlp, x) { try checkedEval([flat]) }
        }
        return true
    }
}
final class Qwen4ExpWideBlock: @unchecked Sendable {
    private let lock = NSLock()
    private var compiled: [Int: @Sendable ([MLXArray]) -> [MLXArray]] = [:]
    private var compiledFlat: [Int: @Sendable ([MLXArray]) -> [MLXArray]] = [:]
    func runFlat(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> MLXArray? {
        let rows = x.ndim == 3 ? x.dim(1) : 0, n = rows / 4
        guard rows % 8 == 0, x.shape == [1, rows, 2048], x.dtype == .bfloat16,
            Qwen4ExpPairExperts.wideIsServed(windows: n), Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled,
            SwitchGLUSortScope.minimumAssignments == nil || Qwen4ExpWideWindow.rows == rows,
            !CBv2ForwardShapeObservation.isActive
        else { return nil }
        let out = traceFlat(block, rows: rows)([x])
        guard out.count == 1 else { return nil }
        Qwen4ExpPairExperts.wideServed += 1; return out[0]
    }
    func run(_ block: Qwen35SparseMoeBlock, _ ws: [MLXArray]) -> [MLXArray]? {
        let n = ws.count
        guard Qwen4ExpPairExperts.wideIsServed(windows: n), Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled,
            SwitchGLUSortScope.minimumAssignments == nil || Qwen4ExpWideWindow.rows == 4 * n,
            !CBv2ForwardShapeObservation.isActive, ws.allSatisfy({ $0.shape == [1, 4, 2048] && $0.dtype == .bfloat16 })
        else { return nil }
        let out = trace(block, windows: n)(ws)
        guard out.count == n else { return nil }
        Qwen4ExpPairExperts.wideServed += 1; return out
    }
    func reset() { lock.withLock { compiled = [:]; compiledFlat = [:] } }
    private func traceFlat(_ block: Qwen35SparseMoeBlock, rows: Int) -> @Sendable ([MLXArray]) -> [MLXArray] {
        lock.withLock {
            if let f = compiledFlat[rows] { return f }
            nonisolated(unsafe) let body = compile(inputs: [], outputs: []) { [unowned block] (a: [MLXArray]) -> [MLXArray] in
                Qwen4ExpPairExperts.wideExpertsFlat(block, a[0]).map { [$0] } ?? []
            }
            let r: @Sendable ([MLXArray]) -> [MLXArray] = { body($0) }; compiledFlat[rows] = r; return r
        }
    }
    private func trace(_ block: Qwen35SparseMoeBlock, windows n: Int) -> @Sendable ([MLXArray]) -> [MLXArray] {
        lock.withLock {
            if let f = compiled[n] { return f }
            nonisolated(unsafe) let body = compile(inputs: [], outputs: []) { [unowned block] (a: [MLXArray]) -> [MLXArray] in
                Qwen4ExpPairExperts.wideExperts(block, a) ?? []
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
