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
            dedupRoute: Launch?, tailSB: Bool
        )?

    private static func current() -> (
        front: Launch, tail: Launch, packed: Bool, route: Launch?, dedupRoute: Launch?, tailSB: Bool
    )? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return (found.front, found.tail, found.packed, found.route, found.dedupRoute, found.tailSB)
    }
    static var isServed: Bool { current() != nil }

    /// Both windows' router scores from one launch
    /// (`Qwen4ExpRouterGEMV.applyPair`): the router bank is read once a layer
    /// for the pair. Taken only where `routerPairWins` held at load.
    /// `DARKBLOOM_QWEN4_MTP_PAIR_ROUTER=0` keeps one router launch a window.
    static let routerEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_ROUTER")
    nonisolated(unsafe) private static var routerJoint = false

    /// The deduplicated eight-row front (`pairedDedupFrontLaunch`) dispatches
    /// one threadgroup for every row tile of all 64 slots, `128 + 1 + 64 * 128`
    /// in all, and the `(64 - u_count) * 128` past the unique experts only read
    /// `u_count` and leave (about 3,300 a layer at 38 unique experts, 40 layers a
    /// paired pass). The strided form (`pairedDedupFrontStridedLaunch`) walks the
    /// same `u_count * 128` routed items with `experts * 128` threadgroups in a
    /// grid stride, in the same heavy-first order. Every item runs the stock
    /// body: the same loads, products, order of additions, roundings and stores
    /// to the same `yr` slot; only which threadgroup runs it changes. Compared
    /// bit for bit with the stock dedup front at load (real router routes, the
    /// realistic, heavy, cold, all-same, all-distinct and synthetic routes, three
    /// input scales); a difference or an error keeps the
    /// stock front. `DARKBLOOM_QWEN4_PAIR_DEDUP_STRIDE=0` disables, the default
    /// selects it on the bit comparison alone (no timing race), `=race` races it
    /// against the slot grid, `=N` (1...63) sets the stride to N experts of tiles
    /// (default 16, 2,048 threadgroups).
    static let dedupStrideMode: (enabled: Bool, force: Bool, experts: Int) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_DEDUP_STRIDE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return (false, false, 0) }
        // Default: bit-checked, no load-time timing race (deterministic across
        // per-pair worker boots). `=race` opts into the warm-cache race.
        if raw == "race" { return (true, false, 16) }
        if let n = Int(raw), (1 ... 63).contains(n) { return (true, true, n) }
        return (true, true, 16)
    }()
    /// Whether the strided dedup front was selected at the last load.
    nonisolated(unsafe) private(set) static var dedupStrided = false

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
        dedupRoute: Launch? = nil, panel: Qwen4ExpGateUpPanel? = nil
    ) -> [MLXArray]? {
        guard first.shape == [1, 4, 2048], second.shape == [1, 4, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            logits.0.size == 4 * 256, logits.1.size == 4 * 256,
            logits.0.dtype == .bfloat16, logits.1.dtype == .bfloat16
        else { return nil }
        var inputs = [first, second]
        for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
        let routed = banks.routed.gateUp
        if let panel {
            guard !packed, dedupRoute != nil, panel.matches(routed) else { return nil }
            inputs.append(panel.data)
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
        interleavedSB: Bool = false
    ) -> (MLXArray, MLXArray)? {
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
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray,
        plan: PanelPlan? = nil, down: DownPlan? = nil
    ) -> (MLXArray, MLXArray)? {
        guard let found = current(), let banks = ExpertBanks(block),
            let logits = scores(block.gate, first, second),
            let products = front(
                plan?.launch ?? found.front, banks, first, second, logits, packed: found.packed,
                route: found.route, dedupRoute: found.dedupRoute, panel: plan?.panel)
        else { return nil }
        if let down, down.panel.matches(banks.routed.down) {
            return down.run(banks.down, products)
        }
        return tail(
            found.tail, banks, products, packed: found.packed, interleavedSB: found.tailSB)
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
        for layer in model.layers { layer.pairedExperts.reset() }
        // Single-window QR=4 check before any compiled MoE trace is created.
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let layers = spread(model.layers)
        Qwen4ExpExpertFront.prepareOneGroupR4(layers)
        guard Qwen4ExpCopyPrefix.adjacentLayers > 0, enabled,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMV.isEnabled()
        else {
            Qwen4ExpExpertTail.releaseDownSBIfUnused(false)
            return
        }
        let start = DispatchTime.now().uptimeNanoseconds
        var tailSBSelected: String?
        var stridedSelected = false
        var coldBlocks = [Qwen35SparseMoeBlock]()
        for layer in spread(model.layers, count: 12) { coldBlocks.append(layer.mlp) }
        // With DARKBLOOM_QWEN4_PACKED_SCALES_JOINT=1 the launches over the packed
        // routed banks come first; any difference keeps the dense launches below.
        for packed in Qwen4ExpPackedScales.jointEnabled ? [true, false] : [false] {
            guard let pair = attempt({ try expertLaunches(layers.map(\.mlp), packed: packed) })
            else { continue }
            lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false) }
            // Deduplicated 8-row front: 1-TG route+compact + 4x shared reuse +
            // unique-expert routed reuse. Bit-checked on all probes + contraction,
            // raced on realistic 38/64-unique overlapping routes.
            var dedupOn = false
            // The stock dedup front, kept to fall back to from the strided one.
            var stockDedupFront: Launch?
            var stridedOn = false
            if !packed, Qwen4ExpExpertFront.pairDedupEnabled,
                let dedupRoute = Qwen4ExpExpertFront.pairedDedupRouteLaunch(),
                let dedupFront = Qwen4ExpExpertFront.pairedDedupFrontLaunch()
            {
                // Grid-stride routed tiles (`DARKBLOOM_QWEN4_PAIR_DEDUP_STRIDE`)
                // first: the same bit checks and race against the fused front as
                // the stock dedup front, which is tried next if it loses or differs.
                var fronts: [(front: Launch, strided: Bool)] = []
                if dedupStrideMode.enabled,
                    let strided = Qwen4ExpExpertFront.pairedDedupFrontStridedLaunch(
                        experts: dedupStrideMode.experts)
                {
                    fronts.append((strided, true))
                }
                fronts.append((dedupFront, false))
                for candidate in fronts {
                    guard
                        attempt({
                            try dedupFrontWins(
                                layers.map(\.mlp), pair, candidate.front, dedupRoute,
                                label: candidate.strided
                                    ? "pair dedup front strided vs fused front"
                                    : "pair dedup front vs fused front")
                                ? true : nil
                        }) == true
                    else { continue }
                    lock.withLock {
                        selected = (.default, candidate.front, pair.tail, false, nil, dedupRoute, false)
                    }
                    dedupOn = true
                    stockDedupFront = dedupFront
                    stridedOn = candidate.strided
                    break
                }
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
                lock.withLock { selected = (.default, split, pair.tail, packed, route, nil, false) }
                splitRoute = route
            }
            var tailSBLabel: String?
            if !packed, Qwen4ExpExpertTail.downSBMode.enabled,
                let cur = lock.withLock({ selected }),
                let chosen = attempt({
                    try choosePairTailSB(
                        layers.map(\.mlp), coldBlocks: coldBlocks, pair.tail,
                        frontLaunch: cur.front, route: cur.route, dedupRoute: cur.dedupRoute)
                }),
                Qwen4ExpExpertTail.ensureAllDownSB(model.layers)
            {
                lock.withLock {
                    selected = (.default, cur.front, chosen.launch, false, cur.route, cur.dedupRoute, true)
                }
                tailSBLabel = chosen.label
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
            if same != true, tailSBLabel != nil {
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, cur.front, pair.tail, cur.packed, cur.route, cur.dedupRoute, false)
                    }
                }
                tailSBLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, stridedOn, let stock = stockDedupFront {
                // Back to the stock dedup front, keeping every other choice.
                lock.withLock {
                    if let cur = selected {
                        selected = (.default, stock, cur.tail, cur.packed, cur.route, cur.dedupRoute, cur.tailSB)
                    }
                }
                stridedOn = false
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, dedupOn {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false) }
                dedupOn = false
                stridedOn = false
                tailSBLabel = nil
                for layer in layers { layer.pairedExperts.reset() }
                same = attempt { try replayMatches(layers) ? true : nil }
            }
            if same != true, splitRoute != nil {
                lock.withLock { selected = (.default, pair.front, pair.tail, packed, nil, nil, false) }
                tailSBLabel = nil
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
            if dedupOn, let cur = current(), let route = cur.dedupRoute,
                attempt({
                    try installPanels(model.layers, incumbent: cur.front, route: route) ? true : nil
                }) == true
            {
                let ok = attempt { try replayMatches(layers) ? true : nil } == true
                if !ok {
                    // All layers revert together, before any serving trace is warmed.
                    for layer in model.layers { layer.pairedExperts.reset() }
                }
                FileHandle.standardError.write(Data("[qwen4-pair-gate-up-panel] replay=\(ok)\n".utf8))
            }
            if !packed, let cur = current(),
                ["1", "true", "on", "yes"].contains(
                    (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_DOWN_PANEL"] ?? "").lowercased()),  // opt-in: no gain measured, saves 6 GB
                let plans = attempt({
                    try downPlans(model.layers, incumbent: cur.tail, sb: cur.tailSB,
                        frontLaunch: cur.front, route: cur.route, dedupRoute: cur.dedupRoute)
                })
            {
                for (layer, plan) in zip(model.layers, plans) { layer.pairedExperts.setDown(plan) }
                let ok = attempt { try replayMatches(layers) ? true : nil } == true
                if !ok { for layer in model.layers { layer.pairedExperts.setDown(nil) } }
                FileHandle.standardError.write(Data("[qwen4-pair-down-panel] replay=\(ok)\n".utf8))
            }
            tailSBSelected = tailSBLabel
            stridedSelected = stridedOn && dedupOn
            // The other layers' traces would be built in the first paired round.
            _ = attempt { try warmTraces(model.layers) ? true : nil }
            break
        }
        Qwen4ExpExpertTail.releaseDownSBIfUnused(tailSBSelected != nil)
        served = 0
        let ok = lock.withLock { selected != nil }
        let routerOn = ok && lock.withLock { routerJoint }
        let splitOn = ok && lock.withLock { selected?.route.map { _ in true } ?? false }
        let dedupActive = ok && lock.withLock { selected?.dedupRoute.map { _ in true } ?? false }
        let stridedActive = dedupActive && stridedSelected
        lock.withLock { dedupStrided = stridedActive }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-pair-experts] load-time self-check: "
            + "\(ok ? "bit-exact" : "kept two launches"), \(String(format: "%.0f", ms)) ms\n"
            + "[qwen4-pair-router] \(routerOn ? "on" : "off")\n"
            + "[qwen4-pair-split-route] \(splitOn ? "on" : "off")\n"
            + "[qwen4-pair-dedup-front] \(dedupActive ? "on" : "off")\n"
            + "[qwen4-pair-dedup-stride] \(stridedActive ? "on experts=\(dedupStrideMode.experts)" : "off")\n"
            + "[qwen4-pair-tail-sb] \(ok ? (tailSBSelected ?? "off") : "off")\n"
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
        _ dedupFront: Launch, _ dedupRoute: Launch,
        label: String = "pair dedup front vs fused front"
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
            label, outputs: 2, timeGraphConstruction: false,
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

    /// Eight rows of eight ranks with all 64 slots on distinct experts
    /// (`u_count` 64, the most strided passes) or every row on the same eight
    /// experts (`u_count` 8, threadgroups with no item).
    private static func uniqueLogits(distinct: Bool, layerOffset: Int) -> (MLXArray, MLXArray) {
        var scores = [Float](repeating: 0, count: 8 * 256)
        for t in 0 ..< 8 {
            for k in 0 ..< 8 {
                let eid =
                    distinct
                    ? ((t * 8 + k) * 3 + layerOffset * 5) & 255
                    : ((k * 31 + 5 + layerOffset * 3) & 255)
                scores[t * 256 + eid] = 8.0 - Float(k) * 0.5 + Float(t) * 0.01
            }
        }
        let both = MLXArray(scores).reshaped(1, 8, 256).asType(.bfloat16)
        return (half(both, 0), half(both, 1))
    }

    /// The strided dedup front against the stock dedup front, all five outputs,
    /// on real router routes at three input scales and on the realistic,
    /// heavy, cold, all-distinct, all-same and synthetic routes; then
    /// `dedupRoute + front + tail` chained over the probe layers on the
    /// realistic routes. False keeps the stock dedup front.
    private static func stridedDedupWins(
        _ blocks: [Qwen35SparseMoeBlock], _ fused: (front: Launch, tail: Launch),
        _ dedupFront: Launch, _ strided: Launch, _ dedupRoute: Launch
    ) throws -> Bool {
        var cases = [(banks: ExpertBanks, a: MLXArray, b: MLXArray, logits: (MLXArray, MLXArray))]()
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return false }
            let realistic = realisticOverlapLogits(layerOffset: i)
            var extra: [(MLXArray, MLXArray)] = [
                realistic,
                overlapLogits(cnts: heavyCnts, layerOffset: i),
                overlapLogits(cnts: coldCnts[i % coldCnts.count], layerOffset: i),
                uniqueLogits(distinct: true, layerOffset: i),
                uniqueLogits(distinct: false, layerOffset: i),
            ]
            if i == 0 { extra += syntheticLogits() }
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5044_5300 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                else { return false }
                var routes = [(la, lb)]
                if j == 0 { routes += extra }
                for logits in routes {
                    guard
                        let want = front(dedupFront, banks, a, b, logits, dedupRoute: dedupRoute),
                        let got = front(strided, banks, a, b, logits, dedupRoute: dedupRoute),
                        try Qwen4ExpExpertFront.matches(want, got)
                    else { return false }
                }
                if j == 0 { cases.append((banks, a, b, realistic)) }
            }
        }
        guard cases.count == blocks.count, !cases.isEmpty else { return false }
        if dedupStrideMode.force { return true }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "pair dedup front strided vs slots", outputs: 2, timeGraphConstruction: false,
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
                        alternative ? strided : dedupFront, c.banks, inA, inB, c.logits,
                        dedupRoute: dedupRoute),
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

    /// A candidate runs only where the existing compact route passed. Keep
    /// the alternate layout with the layer and let the compiled trace capture
    /// it as a constant just like the original banks.
    struct PanelPlan: @unchecked Sendable {
        let panel: Qwen4ExpGateUpPanel?
        let launch: Launch
    }

    private struct PanelProbe {
        let banks: ExpertBanks
        let panel: Qwen4ExpGateUpPanel?
        let a: MLXArray
        let b: MLXArray
        let logits: (MLXArray, MLXArray)
    }

    private static func installPanels(
        _ layers: [Qwen4ExpDecoderLayer], incumbent: Launch, route: Launch
    ) throws -> Bool {
        guard dedupStrideMode.enabled, layers.count == 40 else { return false }
        let joint = Qwen4ExpMagicDecode.enabled
            && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PAIR_SHARE_UNPACK")
        let bytes = 256 * 512 * 576 * 4 * layers.count
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        let usePanel = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PAIR_GATE_UP_PANEL")
            && Memory.activeMemory + bytes + (16 << 30) <= min(ram, Memory.memoryLimit)
        guard usePanel || joint else { return false }

        // Only the probe layers need a copy unless a schedule wins.
        var panels = [ObjectIdentifier: Qwen4ExpGateUpPanel]()
        func copy(_ bank: Packed) throws -> Qwen4ExpGateUpPanel? {
            let key = ObjectIdentifier(bank.weight)
            if let hit = panels[key] { return hit.matches(bank) ? hit : nil }
            guard let panel = try Qwen4ExpGateUpPanel.make(bank) else { return nil }
            panels[key] = panel
            return panel
        }
        var checks = [(PanelProbe, [MLXArray])]()
        var race = [PanelProbe]()
        for (i, layer) in spread(layers, count: 6).enumerated() {
            guard let banks = ExpertBanks(layer.mlp) else { return false }
            let panel = usePanel ? try copy(banks.routed.gateUp) : nil
            if usePanel && panel == nil { return false }
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x4755_0000 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(layer.mlp.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(layer.mlp.gate, b)
                else { return false }
                var routes = [(la, lb)]
                if j == 0 {
                    let timed = i % 3 == 0 ? realisticOverlapLogits(layerOffset: i)
                        : overlapLogits(cnts: coldCnts[i % 3], layerOffset: i)
                    race.append(PanelProbe(banks: banks, panel: panel, a: a, b: b, logits: timed))
                    routes.append(timed)
                    if i == 0 {
                        routes += syntheticLogits() + [
                            uniqueLogits(distinct: true, layerOffset: i),
                            uniqueLogits(distinct: false, layerOffset: i),
                            overlapLogits(cnts: heavyCnts, layerOffset: i),
                        ]
                    }
                }
                for logits in routes {
                    guard let want = front(incumbent, banks, a, b, logits, dedupRoute: route)
                    else { return false }
                    try checkedEval(want)
                    checks.append((PanelProbe(banks: banks, panel: panel, a: a, b: b, logits: logits), want))
                }
            }
        }
        func run(_ p: PanelProbe, _ launch: Launch?, packed: Bool) -> [MLXArray]? {
            front(launch ?? incumbent, p.banks, p.a, p.b, p.logits, dedupRoute: route,
                  panel: packed ? p.panel : nil)
        }
        var best: Launch?
        var bestUsesPanel = false
        typealias Schedule = Qwen4ExpExpertFront.PanelSchedule
        var variants: [(Schedule?, Bool)] = []
        if usePanel { variants += [(.direct, false), (.broadcast, false), (.preload, false)] }
        if joint {
            variants.append((nil, true))
            if usePanel { variants += [(.direct, true), (.broadcast, true)] }
        }
        for (schedule, shared) in variants {
            let packed = schedule != nil
            let label = (schedule?.rawValue ?? "original layout") + (shared ? " joint" : "")
            guard let candidate = Qwen4ExpExpertFront.pairedDedupFrontStridedLaunch(
                experts: dedupStrideMode.experts, panel: schedule, shareUnpack: shared),
                try Qwen4ExpExpertFront.pairedDedupContractionMatches(candidate, route, panel: packed)
            else { continue }
            var exact = true
            for (p, want) in checks {
                guard let got = run(p, candidate, packed: packed), try Qwen4ExpExpertFront.matches(want, got)
                else { exact = false; break }
            }
            guard exact else { continue }
            // Two independent banks per call, three calls per timed sample.
            let wins = try Qwen4ExpKernelChoice.preferAlternative(
                "pair gate up panel " + label, outputs: 10, timeGraphConstruction: false,
                trials: 16, cutoff: best == nil ? 0.975 : 0.985
            ) { alt, i in
                let kernel = alt ? candidate : best
                let useCopy = alt ? packed : bestUsesPanel
                guard let a = run(race[2 * i], kernel, packed: useCopy),
                    let b = run(race[2 * i + 1], kernel, packed: useCopy)
                else { return [] }
                return a + b
            }
            if wins { best = candidate; bestUsesPanel = packed }
        }
        guard let best else { return false }
        var plans = [PanelPlan]()
        for layer in layers {
            guard let banks = ExpertBanks(layer.mlp) else { return false }
            let panel = bestUsesPanel ? try copy(banks.routed.gateUp) : nil
            if bestUsesPanel && panel == nil { return false }
            plans.append(PanelPlan(panel: panel, launch: best))
        }
        for (layer, plan) in zip(layers, plans) { layer.pairedExperts.reset(panel: plan) }
        return true
    }

    private static func choosePairTailSB(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        _ incumbentTail: Launch, frontLaunch: Launch, route: Launch?, dedupRoute: Launch?
    ) throws -> (label: String, launch: Launch)? {
        guard Qwen4ExpExpertTail.packDownSB(blocks + coldBlocks) else { return nil }
        var cands = [(label: String, launch: Launch)]()
        for (lbl, c) in [("sb", false), ("sb_c", true)] {
            if let l = Qwen4ExpExpertTail.pairedWindowsLaunch(interleavedSB: true, compactSB: c) { cands.append((lbl, l)) }
        }
        guard !cands.isEmpty else { return nil }
        var checks = [(banks: ExpertBanks, outs: [MLXArray], ref: (MLXArray, MLXArray))]()
        for (i, blk) in blocks.enumerated() {
            guard let banks = ExpertBanks(blk), Qwen4ExpExpertTail.downSB(for: banks.routed.down) != nil else { return nil }
            let r42 = overlapLogits(cnts: coldCnts[1], layerOffset: i), hv = overlapLogits(cnts: heavyCnts, layerOffset: i)
            for (j, f) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5041_9000 + 8 * i + j))) * f).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(blk.gate, a), let lb = Qwen4ExpRouterGEMV.apply(blk.gate, b) else { return nil }
                var routes = [(la, lb)]
                if j == 0 { routes.append(r42) }
                if i == 0, j == 0 { routes += [hv] + syntheticLogits() }
                for l in routes {
                    guard let outs = front(frontLaunch, banks, a, b, l, route: route, dedupRoute: dedupRoute),
                        let ref = tail(incumbentTail, banks, outs) else { return nil }
                    try checkedEval(outs + [ref.0, ref.1])
                    checks.append((banks, outs, ref))
                }
            }
        }
        var exact = [(label: String, launch: Launch)](), rep = [String]()
        for cand in cands {
            var ok = true
            for tc in checks {
                guard let got = tail(cand.launch, tc.banks, tc.outs, interleavedSB: true),
                    try Qwen4ExpExpertFront.matches([tc.ref.0, tc.ref.1], [got.0, got.1])
                else { ok = false; break }
            }
            rep.append("\(cand.label)=\(ok ? "exact" : "MISMATCH")")
            if ok { exact.append(cand) }
        }
        FileHandle.standardError.write(Data("[qwen4-pair-tail-sb-check] \(rep.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }
        if let f = Qwen4ExpExpertTail.downSBMode.force {
            if f == "compact" || f == "sb_c" { return exact.first { $0.label == "sb_c" } ?? exact[0] }
            return exact[0]
        }
        var race = [(banks: ExpertBanks, outs: [MLXArray])]()
        for (i, blk) in coldBlocks.enumerated() {
            guard let banks = ExpertBanks(blk), Qwen4ExpExpertTail.downSB(for: banks.routed.down) != nil else { continue }
            let x = MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x5041_9400 + i))).asType(.bfloat16)
            let l = overlapLogits(cnts: coldCnts[i % 3], layerOffset: i)
            guard let outs = front(frontLaunch, banks, half(x, 0), half(x, 1), l, route: route, dedupRoute: dedupRoute) else { continue }
            try checkedEval(outs)
            race.append((banks, outs))
        }
        guard !race.isEmpty else { return nil }
        let nCold = race.count, perStep = min(4, nCold)
        var winner: (label: String, launch: Launch)?
        for cand in exact {
            let base = winner?.launch ?? incumbentTail, baseSB = winner != nil, baseName = winner?.label ?? "dense"
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "pair tail cold \(cand.label) vs \(baseName)", outputs: perStep * 2,
                timeGraphConstruction: false, trials: 12, cutoff: 0.985
            ) { alt, i in
                var out = [MLXArray](); out.reserveCapacity(perStep * 2)
                for step in 0 ..< perStep {
                    let c = race[(i * perStep + step) % nCold]
                    guard let y = tail(alt ? cand.launch : base, c.banks, c.outs, interleavedSB: alt || baseSB)
                    else { return [] }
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

    private var downPlan: Qwen4ExpPairExperts.DownPlan?

    func setDown(_ plan: Qwen4ExpPairExperts.DownPlan?) {
        lock.withLock {
            compiled = nil
            downPlan = plan
        }
    }

    private var panelPlan: Qwen4ExpPairExperts.PanelPlan?

    /// Forget the trace at load time when its router or weight layout changes.
    func reset(panel: Qwen4ExpPairExperts.PanelPlan? = nil) {
        lock.withLock {
            compiled = nil
            panelPlan = panel
            downPlan = nil
        }
    }

    private func trace(_ block: Qwen35SparseMoeBlock) -> @Sendable ([MLXArray]) -> [MLXArray] {
        lock.withLock {
            if let compiled { return compiled }
            let plan = panelPlan, down = downPlan
            // The layer owns both the block and this trace.
            nonisolated(unsafe) let body = compile(inputs: [], outputs: []) {
                [unowned block] (args: [MLXArray]) -> [MLXArray] in
                Qwen4ExpPairExperts.experts(block, args[0], args[1], plan: plan, down: down)
                    .map { [$0.0, $0.1] } ?? []
            }
            let run: @Sendable ([MLXArray]) -> [MLXArray] = { body($0) }
            compiled = run
            return run
        }
    }
}

extension Qwen4ExpPairExperts {
    struct DownPlan: @unchecked Sendable {
        let panel: Qwen4ExpDownPanel
        let launch: Launch

        func run(_ shared: Packed, _ front: [MLXArray]) -> (MLXArray, MLXArray)? {
            let out = launch([
                front[0], shared.weight, shared.scales, shared.biases, front[2], front[3],
                panel.data, front[4], front[1],
            ])
            return out.count == 2 ? (out[0], out[1]) : nil
        }
    }

    private struct DownProbe {
        let banks: ExpertBanks
        let panel: Qwen4ExpDownPanel
        let inputs: [MLXArray]
        let reference: [MLXArray]
    }

    /// Race on twelve distinct layer banks. Only retain the alternate layout
    /// if it beats the selected tail, including any factor packing it uses.
    private static func downPlans(
        _ layers: [Qwen4ExpDecoderLayer], incumbent: Launch, sb: Bool,
        frontLaunch: Launch, route: Launch?, dedupRoute: Launch?
    ) throws -> [DownPlan]? {
        let bytes = 256 * 512 * 288 * 4 * layers.count
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        guard layers.count == 40,
            Memory.activeMemory + bytes + (16 << 30) <= min(ram, Memory.memoryLimit)
        else { return nil }
        var panels = [ObjectIdentifier: Qwen4ExpDownPanel]()
        func copy(_ bank: Packed) throws -> Qwen4ExpDownPanel? {
            let key = ObjectIdentifier(bank.weight)
            if let hit = panels[key] { return hit.matches(bank) ? hit : nil }
            guard let panel = try Qwen4ExpDownPanel.make(bank) else { return nil }
            panels[key] = panel
            return panel
        }

        var checks = [DownProbe](), timed = [DownProbe]()
        for (i, layer) in spread(layers, count: 12).enumerated() {
            guard let banks = ExpertBanks(layer.mlp), let panel = try copy(banks.routed.down)
            else { return nil }
            let x = (MLXRandom.normal([1, 8, 2048], key: MLXRandom.key(UInt64(0x4450_0000 + i)))
                * [Float(1), 4, 0.05][i % 3]).asType(.bfloat16)
            let (a, b) = (half(x, 0), half(x, 1))
            guard let logits = scores(layer.mlp.gate, a, b) else { return nil }
            var routes = [overlapLogits(cnts: coldCnts[i % 3], layerOffset: i), logits]
            if i == 0 {
                routes += syntheticLogits() + [
                    uniqueLogits(distinct: true, layerOffset: i),
                    uniqueLogits(distinct: false, layerOffset: i),
                    overlapLogits(cnts: heavyCnts, layerOffset: i),
                ]
            }
            for (j, l) in routes.enumerated() {
                guard let inputs = front(frontLaunch, banks, a, b, l, route: route, dedupRoute: dedupRoute),
                    let ref = tail(incumbent, banks, inputs, interleavedSB: sb)
                else { return nil }
                try checkedEval(inputs + [ref.0, ref.1])
                let probe = DownProbe(banks: banks, panel: panel, inputs: inputs, reference: [ref.0, ref.1])
                checks.append(probe)
                if j == 0 { timed.append(probe) }
            }
        }
        func run(_ p: DownProbe, _ kernel: Launch?) -> [MLXArray] {
            let result: (MLXArray, MLXArray)?
            if let kernel {
                result = DownPlan(panel: p.panel, launch: kernel).run(p.banks.down, p.inputs)
            } else {
                result = tail(incumbent, p.banks, p.inputs, interleavedSB: sb)
            }
            return result.map { [$0.0, $0.1] } ?? []
        }
        var best: Launch?
        for broadcast in [false, true] {
            guard let kernel = Qwen4ExpExpertTail.pairedPanelLaunch(broadcast: broadcast),
                try checks.allSatisfy({ try Qwen4ExpExpertFront.matches($0.reference, run($0, kernel)) })
            else { continue }
            let wins = try Qwen4ExpKernelChoice.preferAlternative(
                "pair down quad broadcast=\(broadcast)", outputs: 8, timeGraphConstruction: false,
                trials: 16, cutoff: best == nil ? 0.975 : 0.985
            ) { alt, i in
                (0 ..< 4).flatMap { run(timed[i * 4 + $0], alt ? kernel : best) }
            }
            if wins { best = kernel }
        }
        guard let best else { return nil }
        var plans = [DownPlan]()
        for layer in layers {
            guard let banks = ExpertBanks(layer.mlp), let panel = try copy(banks.routed.down)
            else { return nil }
            plans.append(DownPlan(panel: panel, launch: best))
        }
        return plans
    }
}
