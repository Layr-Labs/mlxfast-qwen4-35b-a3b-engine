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
            dedupRoute: Launch?, tailSB: Bool, frontSB20: Bool, tailSB20: Bool
        )?

    private static func current() -> (
        front: Launch, tail: Launch, packed: Bool, route: Launch?, dedupRoute: Launch?,
        tailSB: Bool, frontSB20: Bool, tailSB20: Bool
    )? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return (found.front, found.tail, found.packed, found.route, found.dedupRoute,
                found.tailSB, found.frontSB20, found.tailSB20)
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
        dedupRoute: Launch? = nil, frontSB20: Bool = false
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
            return out.count == 3 ? [out[0], out[1], out[2], picked[0], picked[1]] : nil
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
        interleavedSB: Bool = false, sb20i: Bool = false
    ) -> (MLXArray, MLXArray)? {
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
                route: found.route, dedupRoute: found.dedupRoute, frontSB20: found.frontSB20)
        else { return nil }
        return tail(
            found.tail, banks, products, packed: found.packed,
            interleavedSB: found.tailSB, sb20i: found.tailSB20)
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
        var coldBlocks = [Qwen35SparseMoeBlock]()
        for layer in spread(model.layers, count: 12) { coldBlocks.append(layer.mlp) }
        // With DARKBLOOM_QWEN4_PACKED_SCALES_JOINT=1 the launches over the packed
        // routed banks come first; any difference keeps the dense launches below.
        for packed in Qwen4ExpPackedScales.jointEnabled ? [true, false] : [false] {
            guard let pair = attempt({ try expertLaunches(layers.map(\.mlp), packed: packed) })
            else { continue }
            lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false) }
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
                lock.withLock { selected = (.default, dedupFront, pair.tail, false, nil, dedupRoute, false, false, false) }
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
                lock.withLock { selected = (.default, dedupSB20, cur.tail, false, nil, dr, false, true, false) }
                frontSB20Won = true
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
                lock.withLock { selected = (.default, split, pair.tail, packed, route, nil, false, false, false) }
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
                    selected = (.default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute, true, cur.frontSB20, false)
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
                    selected = (.default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute, false, cur.frontSB20, true)
                }
                tailSB20Label = chosen.label
                tailSBLabel = nil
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
            if same != true, tailSB20Label != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false, cur.frontSB20, false)
                    }
                }
                tailSB20Label = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, tailSBLabel != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false, cur.frontSB20, false)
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
                    selected = (.default, dedupPlain, pair.tail, false, nil, dr, false, false, false)
                }
                frontSB20Won = false
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, dedupOn {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false) }
                dedupOn = false
                frontSB20Won = false
                tailSBLabel = nil
                tailSB20Label = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, splitRoute != nil {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false, false, false) }
                tailSBLabel = nil
                tailSB20Label = nil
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
            tailSBSelected = tailSBLabel
            frontSB20Selected = frontSB20Won
            tailSB20Selected = tailSB20Label
            // The other layers' traces would be built in the first paired round.
            _ = attempt { try warmTraces(model.layers) ? true : nil }
            break
        }
        served = 0
        let ok = lock.withLock { selected != nil }
        if ok && frontSB20Selected { Qwen4ExpSB20Interleaved.decodeKeepGateUp = true }
        let wideUses = prepareWide(
            model, tailLabel: tailSBSelected, tailSB20: tailSB20Selected != nil)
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
        if !sb20 {
            cands += Qwen4ExpExpertTail.pairedOptTailLaunches()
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
}

extension Qwen4ExpPairExperts {
    static var wideWindows: Int { CBv2CopiedWide.widths.first.map { $0 / 4 } ?? 0 }
    private static let wideLock = NSLock()
    nonisolated(unsafe) private static var wideSelected:
        [Int: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?)] = [:]
    nonisolated(unsafe) static var wideServed = 0

    static func wideIsServed(windows: Int) -> Bool {
        live && wideLock.withLock { wideSelected[windows] != nil }
    }

    // Load-only. Project the seeded activations onto the separating planes
    // of their eighth and ninth logits. Check the actual BF16 router again.
    private static func cutoffInputs(
        _ x: MLXArray, _ logits: MLXArray, _ w: MLXArray
    ) throws -> MLXArray? {
        let a = x.asType(.float32), b = logits.asType(.float32), c = w.asType(.float32)
        try checkedEval([a, b, c])
        var data = a.asArray(Float.self)
        let z = b.asArray(Float.self), weight = c.asArray(Float.self)
        guard data.count == 32 * 2048, z.count == 32 * 256, weight.count == 256 * 2048
        else { return nil }
        for row in 0 ..< 32 {
            let ix = (0 ..< 256).sorted { z[256 * row + $0] > z[256 * row + $1] }
            let i = ix[7] * 2048, j = ix[8] * 2048
            var dot: Float = 0, norm: Float = 0
            for k in 0 ..< 2048 {
                let d = weight[i + k] - weight[j + k]
                dot += data[row * 2048 + k] * d
                norm += d * d
            }
            guard norm > 0, (dot / norm).isFinite else { return nil }
            let scale = dot / norm
            for k in 0 ..< 2048 {
                data[row * 2048 + k] -= scale * (weight[i + k] - weight[j + k])
            }
        }
        return MLXArray(data).reshaped(1, 32, 2048).asType(.bfloat16)
    }

    /// Preserve the full activation through router, front and tail. This
    /// path is published only after checking scores and expert outputs.
    private static func runWideFront(
        _ front: Launch, _ project: Launch?, _ inputs: [MLXArray]
    ) -> [MLXArray]? {
        let f = front(inputs)
        guard f.count == 5 else { return nil }
        guard let project else { return f }
        // f[2] has only tile zero initialized. Never read or return it.
        let yr = project([inputs[0], inputs[10], inputs[11], inputs[12], f[3]])
        guard yr.count == 1 else { return nil }
        return [f[0], f[1], yr[0], f[3], f[4]]
    }

    static func wideExperts(
        _ block: Qwen35SparseMoeBlock, _ x: MLXArray, checkingAgainst stock: Launch? = nil,
        stress: Bool = false, logits forced: MLXArray? = nil
    ) -> [MLXArray]? {
        guard live, x.shape == [1, 32, 2048], x.dtype == .bfloat16,
            let sel = wideLock.withLock({ wideSelected[8] }),
            let banks = ExpertBanks(block),
            let logits = forced ?? Qwen4ExpRouterGEMV.applyWide(block.gate, x)
        else { return nil }
        var inputs = [x]
        for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
        let routed = banks.routed.gateUp
        inputs += [routed.weight, routed.scales, routed.biases, logits]
        guard let f = runWideFront(sel.front, sel.project, inputs) else { return nil }
        if let stock {
            guard (try? Qwen4ExpExpertFront.matches(stock(inputs), f)) == true else { return nil }
            if stress {
                var v = [Float](repeating: 0, count: 32 * 256)
                for row in 1 ..< 32 {
                    // Keep the first cutoff witnesses in their original ID order.
                    // Row 6 repeats row 1 on a different activation.
                    let shift = row <= 6 ? 0 : (row - 1) * 37
                    for id in 7 ..< 256 {
                        let j = row * 256 + ((id + shift) % 256)
                        switch row % 5 {
                        case 0: v[j] = -128
                        case 2: v[j] = id == 7 ? -1.578125 : -6.75
                        case 3: v[j] = id == 7 || id == 255 ? -0.1435546875 : -5.03125
                        case 4: v[j] = id == 7 ? 0 : (id == 255 ? -0.0001220703125 : -16)
                        default: v[j] = id == 7 ? -0.1435546875 : (id == 255 ? -0.14453125 : -5.03125)
                        }
                    }
                }
                var args = inputs
                args[13] = MLXArray(v).reshaped(32, 256).asType(.bfloat16)
                guard let trial = runWideFront(sel.front, sel.project, args),
                    (try? Qwen4ExpExpertFront.matches(stock(args), trial)) == true
                else { return nil }
            }
        }
        var tailInputs = [
            f[0], banks.down.weight, banks.down.scales, banks.down.biases, f[2], f[3],
            banks.routed.down.weight,
        ]
        if sel.sb20i {
            guard let sb = Qwen4ExpSB20Interleaved.bank(
                forWeight: banks.routed.down.weight, scales: banks.routed.down.scales,
                biases: banks.routed.down.biases)
            else { return nil }
            tailInputs += [sb.pkts, sb.meta]
        } else if sel.sb {
            guard let sb = Qwen4ExpExpertTail.downSB(for: banks.routed.down) else { return nil }
            tailInputs.append(sb)
        } else {
            tailInputs += [banks.routed.down.scales, banks.routed.down.biases]
        }
        tailInputs += [f[4], f[1]]
        let out = Qwen4ExpWideGroupTail.served(rows: 32)
            .flatMap { Qwen4ExpWideGroupTail.run($0, tailInputs) }.map { [$0] } ?? sel.tail(tailInputs)
        guard out.count == 1 else { return nil }
        return [out[0].reshaped(1, 32, 2048)]
    }

    /// `DARKBLOOM_QWEN4_WIDE_STOCK_PREFIX`: unset = check, control and race; `force` = check and
    /// control only; `0` = the original front. `DARKBLOOM_QWEN4_WIDE_PREFIX_DECODE`: `alt` (default),
    /// `half2`, or `0`/`stock` (the stock Q4 unpack in the indexed projection).
    nonisolated(unsafe) private static var prefixTies = 0
    private static let prefixMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_STOCK_PREFIX"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false", "no"].contains(r ?? "") ? "off" : "race")
    }()
    private static let prefixDecode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PREFIX_DECODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "alt"
        return r == "half2" ? "half2" : (["0", "off", "false", "no", "stock"].contains(r) ? "stock" : "alt")
    }()

    /// Negative control: a projection that skips its last eight groups must differ from stock,
    /// with the correct results kept alive so its output buffer cannot already hold them.
    private static func missingTileSeen(
        _ block: Qwen35SparseMoeBlock, stock: Launch, prefix: Launch, project: Launch, holey: Launch
    ) throws -> Bool {
        let x = (MLXRandom.normal([1, 32, 2048], key: MLXRandom.key(0x5749_7000)) * 0.5).asType(.bfloat16)
        guard let banks = ExpertBanks(block), let logits = Qwen4ExpRouterGEMV.applyWide(block.gate, x) else { return false }
        var inputs = [x]
        for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
        let routed = banks.routed.gateUp
        inputs += [routed.weight, routed.scales, routed.biases, logits]
        let reference = stock(inputs)
        try checkedEval(reference)
        guard let good = runWideFront(prefix, project, inputs),
            try Qwen4ExpExpertFront.matches(reference, good)
        else { return false }
        // Both correct results stay alive, so the skipping launch cannot be handed a buffer that
        // already holds these outputs.
        let seen = try withExtendedLifetime((reference, good)) { () -> Bool in
            guard let bad = runWideFront(prefix, holey, inputs) else { return false }
            return try !Qwen4ExpExpertFront.matches(reference, bad)
        }
        return seen
    }

    /// Router logits giving exactly `unique` distinct experts over 32 rows x 8 (ids spread by x97 mod 256).
    private static func diversityLogits(unique: Int) -> MLXArray {
        var v = [Float](repeating: -8, count: 32 * 256)
        for t in 0 ..< 32 {
            for k in 0 ..< 8 { v[t * 256 + ((t * 8 + k) % unique) * 97 % 256] = 4 - 0.25 * Float(k) }
        }
        return MLXArray(v).reshaped(32, 256).asType(.bfloat16)
    }

    /// Dependent chain of 32-row MoE blocks (each output is the next input) over at least 24 layer
    /// steps (the model's layers repeated) at 86 / 113 / 163 unique experts. Served regime: default
    /// command-buffer limits, an untimed warm chain before each sample, the timed chain built first
    /// and evaluated in one call (commits back to back). 16 balanced pairs, median prefix/stock.
    /// Also measured, for the log only: both arms with one command buffer per chain.
    /// Unique experts per 32-row round used by the race: p10 / median / p90 / max of the real model's
    /// per-layer counts on the held-copy prompt (54 / 71 / 87 / 103), weighted 0.2 / 0.5 / 0.2 / 0.1.
    static let raceDiversity = [54, 71, 87, 103]
    private static let raceWeights = [0.2, 0.5, 0.2, 0.1]
    private static func weightedMean(_ r: [Double]) -> Double {
        guard r.count == raceWeights.count else { return 9.9 }
        return exp(zip(r, raceWeights).map { log($0) * $1 }.reduce(0, +))
    }

    /// Diagnostic (`DARKBLOOM_QWEN4_WIDE_FRONT_TAIL_TABLE=1`, off by default): front stock|prefix x
    /// tail stock|grouped against stock+stock at each race diversity, served regime, 8 balanced pairs.
    private static func frontTailTable(
        _ all: [Qwen4ExpDecoderLayer], windows n: Int, rows: Int,
        stock: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?),
        prefix: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?)
    ) {
        guard let grouped = Qwen4ExpWideGroupTail.served(rows: rows) else { return }
        defer { Qwen4ExpWideGroupTail.set(rows: rows, grouped) }
        let base = spread(all, count: min(24, all.count))
        var chainLayers = base
        while chainLayers.count < 24 { chainLayers += base }
        let x0 = (MLXRandom.normal([1, 32, 2048], key: MLXRandom.key(0x5749_7200)) * 0.5).asType(.bfloat16)
        let arms: [(String, (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?), Bool)] = [
            ("stock+stock", stock, false), ("stock+grouped", stock, true),
            ("prefix+stock", prefix, false), ("prefix+grouped", prefix, true),
        ]
        var out = [String]()
        for u in raceDiversity {
            let logits = diversityLogits(unique: u)
            try? checkedEval([x0, logits])
            func sample(_ arm: (String, (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?), Bool)) -> Double? {
                wideLock.withLock { wideSelected[n] = arm.1 }
                Qwen4ExpWideGroupTail.set(rows: rows, arm.2 ? grouped : nil)
                func build(_ layers: [Qwen4ExpDecoderLayer]) -> MLXArray? {
                    var x = x0
                    for l in layers {
                        guard let y = wideExperts(l.mlp, x, logits: logits)?.first else { return nil }
                        x = y
                    }
                    return x
                }
                guard let warm = build(base), (try? checkedEval(warm)) != nil, let x = build(chainLayers) else { return nil }
                let t0 = DispatchTime.now().uptimeNanoseconds
                guard (try? checkedEval(x)) != nil else { return nil }
                return Double(DispatchTime.now().uptimeNanoseconds - t0)
            }
            var cells = ["\(u)u:"]
            for arm in arms.dropFirst() {
                _ = sample(arm); _ = sample(arms[0])
                var rs = [Double]()
                for trial in 0 ..< 8 {
                    let first = trial % 2 == 1
                    guard let a = sample(first ? arm : arms[0]), let b = sample(first ? arms[0] : arm) else { break }
                    rs.append(first ? a / max(b, 1) : b / max(a, 1))
                }
                cells.append(rs.count == 8 ? String(format: "%@=%.4f", arm.0, rs.sorted()[4]) : "\(arm.0)=failed")
            }
            out.append(cells.joined(separator: " "))
        }
        FileHandle.standardError.write(Data("[qwen4-wide-front-tail] vs front stock + tail stock (served regime, 24-layer chain, 8 pairs): \(out.joined(separator: " | "))\n".utf8))
    }

    private static func raceDiversities(
        _ all: [Qwen4ExpDecoderLayer], windows n: Int,
        stock: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?),
        prefix: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?)
    ) -> (served: [Double], oneBuffer: [Double])? {
        let base = spread(all, count: min(24, all.count))
        var chainLayers = base
        while chainLayers.count < 24 { chainLayers += base }
        let x0 = (MLXRandom.normal([1, 32, 2048], key: MLXRandom.key(0x5749_7100)) * 0.5).asType(.bfloat16)
        var served = [Double](), single = [Double]()
        for u in raceDiversity {
            let logits = diversityLogits(unique: u)
            func build(_ sel: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?), _ layers: [Qwen4ExpDecoderLayer]) -> MLXArray? {
                wideLock.withLock { wideSelected[n] = sel }
                var x = x0
                for l in layers {
                    guard let y = wideExperts(l.mlp, x, logits: logits)?.first else { return nil }
                    x = y
                }
                return x
            }
            func sample(_ sel: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, project: Launch?), oneBuffer: Bool) -> Double? {
                guard let warm = build(stock, base), (try? checkedEval(warm)) != nil,
                    let x = build(sel, chainLayers)
                else { return nil }
                let t0 = DispatchTime.now().uptimeNanoseconds
                let ok: Bool = oneBuffer
                    ? GPU.withCommandBufferLimits(.init(operations: 1 << 20, megabytes: 1 << 20)) { (try? checkedEval(x)) != nil }
                    : (try? checkedEval(x)) != nil
                return ok ? Double(DispatchTime.now().uptimeNanoseconds - t0) : nil
            }
            try? checkedEval([x0, logits])
            for oneBuffer in [false, true] {
                guard sample(prefix, oneBuffer: oneBuffer) != nil, sample(stock, oneBuffer: oneBuffer) != nil else { return nil }
                var rs = [Double]()
                for trial in 0 ..< (oneBuffer ? 8 : 16) {
                    let prefixFirst = trial % 2 == 1
                    guard let a = sample(prefixFirst ? prefix : stock, oneBuffer: oneBuffer),
                        let b = sample(prefixFirst ? stock : prefix, oneBuffer: oneBuffer)
                    else { return nil }
                    rs.append(prefixFirst ? a / max(b, 1) : b / max(a, 1))
                }
                let median = rs.sorted()[rs.count / 2]
                if oneBuffer { single.append(median) } else { served.append(median) }
            }
        }
        return (served, single)
    }

    fileprivate static func prepareWide(_ model: Qwen4ExpTextModelInner, tailLabel: String?, tailSB20: Bool) -> (sb: Bool, sb20i: Bool) {
        wideLock.withLock { wideSelected = [:] }
        for l in model.layers { l.wideExperts.reset() }
        guard wideWindows > 0, Qwen4ExpWideWindow.raceMode != "off", let cur = current(), !cur.packed else { return (false, false) }
        let layers = spread(model.layers), useSB = !tailSB20 && tailLabel != nil
        var report = [String](), anySB = false, anySB20i = false
        for n in [8] where n <= wideWindows {
            guard let front = Qwen4ExpExpertFront.wideWindowsLaunch(rows: 4 * n),
                let tail = Qwen4ExpExpertTail.wideWindowsLaunch(rows: 4 * n, interleavedSB: useSB, compactSB: tailSB20 || tailLabel == "sb_c", sb20i: tailSB20)
            else { report.append("\(4 * n) unavail"); continue }
            // The grouped tail (its own check and race) first; the front's checks and race then run
            // on whatever tail it selected, in both arms.
            Qwen4ExpWideGroupTail.prepare(
                model.layers.map(\.mlp), rows: 4 * n, form: tailSB20 ? 2 : (useSB ? 1 : 0), stock: tail)
            var ok = false
            var tag = ""
            if prefixMode != "off", let prefix = Qwen4ExpExpertFront.wideWindowsLaunch(rows: 4 * n, prefix: true) {
                if let proj = Qwen4ExpExpertFront.wideIndexedProjection(decode: prefixDecode),
                    let holey = Qwen4ExpExpertFront.wideIndexedProjection(decode: prefixDecode, missingTiles: true)
                {
                    var line = "decode=\(prefixDecode)"
                    wideLock.withLock { wideSelected[n] = (prefix, tail, useSB, tailSB20, proj) }
                    ok = attempt { try wideMatches(layers, windows: n, checkingAgainst: front) ? true : nil } == true
                    line += ok ? " bits=same plane-ties=\(prefixTies)" : " bits=DIFFER"
                    if ok, let l0 = layers.first {
                        // The comparison must see a projection that skips tiles, even in a reused buffer.
                        ok = attempt { try missingTileSeen(l0.mlp, stock: front, prefix: prefix, project: proj, holey: holey) ? true : nil } == true
                        line += ok ? " control=fired" : " control=NOT-fired"
                    }
                    if ok, Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FRONT_TAIL_TABLE"] == "1" {
                        frontTailTable(model.layers, windows: n, rows: 4 * n, stock: (front, tail, useSB, tailSB20, nil),
                            prefix: (prefix, tail, useSB, tailSB20, proj))
                        wideLock.withLock { wideSelected[n] = (prefix, tail, useSB, tailSB20, proj) }
                    }
                    if ok && prefixMode == "race" {
                        let r = attempt {
                            raceDiversities(model.layers, windows: n, stock: (front, tail, useSB, tailSB20, nil),
                                prefix: (prefix, tail, useSB, tailSB20, proj))
                        }
                        if let r {
                            let g = weightedMean(r.served), g1 = weightedMean(r.oneBuffer)
                            line += " race[served: default commits, warm, 24-layer chain, 16 pairs] "
                                + zip(raceDiversity, r.served).map { String(format: "%du=%.4f", $0, $1) }.joined(separator: " ")
                                + String(format: " weighted=%.4f (one-buffer ", g)
                                + zip(raceDiversity, r.oneBuffer).map { String(format: "%du=%.4f", $0, $1) }.joined(separator: " ")
                                + String(format: " weighted=%.4f)", g1)
                            ok = g < 0.98
                        } else { line += " race=failed"; ok = false }
                        wideLock.withLock { wideSelected[n] = (prefix, tail, useSB, tailSB20, proj) }
                    }
                    if ok {
                        ok = attempt { try warmWideTraces(model.layers, windows: n) ? true : nil } == true
                    }
                    FileHandle.standardError.write(Data("[qwen4-wide-front-prefix] \(line) -> serves \(ok ? "prefix" : "stock")\n".utf8))
                    if ok { tag = " prefix_\(prefixDecode)" }
                    else { for l in model.layers { l.wideExperts.reset() } }
                }
            }
            if !ok {
                wideLock.withLock { wideSelected[n] = (front, tail, useSB, tailSB20, nil) }
                ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
            }
            if !ok, Qwen4ExpWideGroupTail.drop(rows: 4 * n) {
                for l in model.layers { l.wideExperts.reset() }
                ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
            }
            if ok {
                if tag.isEmpty {
                    _ = attempt { try warmWideTraces(model.layers, windows: n) ? true : nil }
                }
                if useSB { anySB = true }; if tailSB20 { anySB20i = true }
            } else { wideLock.withLock { wideSelected[n] = nil }; for l in model.layers { l.wideExperts.reset() } }
            report.append("\(4 * n) \(ok ? "bit-exact" : "off")\(tag)")
        }
        FileHandle.standardError.write(Data("[qwen4-wide-experts] (sb20i=\(tailSB20), sb=\(useSB)) \(report.joined(separator: ", "))\n".utf8))
        return (anySB, anySB20i)
    }
    private static func wideMatches(_ layers: [Qwen4ExpDecoderLayer], windows n: Int, checkingAgainst stock: Launch? = nil) throws -> Bool {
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
                if i == 0, j == 0, let stock {
                    guard let tied = try cutoffInputs(input, routed, l.mlp.gate.weight),
                        let actual = Qwen4ExpRouterGEMV.applyWide(l.mlp.gate, tied)
                    else { return false }
                    let z = actual.asType(.float32)
                    try checkedEval([z])
                    let values = z.asArray(Float.self)
                    guard values.count == 32 * 256 else { return false }
                    let ties = (0 ..< 32).filter { row in
                        let sorted = values[(256 * row) ..< (256 * (row + 1))].sorted(by: >)
                        return sorted[7] == sorted[8]
                    }
                    // Rows projected onto the 8th/9th separating plane: exact ties when BF16 allows,
                    // near-ties otherwise. Exact ties are also forced through the logits (stress rows).
                    prefixTies = ties.count
                    guard let tiedOut = wideExperts(l.mlp, tied, checkingAgainst: stock) else { return false }
                    try checkedEval(tiedOut)
                }
                guard let got = wideExperts(l.mlp, input, checkingAgainst: stock, stress: i == 0 && j == 0),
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
