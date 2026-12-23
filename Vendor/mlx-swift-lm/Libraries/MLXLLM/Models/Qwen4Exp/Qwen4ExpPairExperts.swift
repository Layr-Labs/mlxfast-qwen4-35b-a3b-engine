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
		Qwen4ExpExpertFront.prepareSmallCodes(model.layers)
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
	/// `DARKBLOOM_QWEN4_FRONT_PAIRS_20=0`: gate and up at 24 rows not on them.
	private static let frontPairs20 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_PAIRS_20")
	nonisolated(unsafe) private static var shortFront: Qwen4ExpAccelTail.Short.Served?
	/// `DARKBLOOM_QWEN4_FRONT_PAIRS_ONCE=0`: the 24-row gate and up widen their pairs in every block, as before (`wideRoutedOnlyLaunch(once:)`).
	private static let frontPairsOnce = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_PAIRS_ONCE")
	/// `DARKBLOOM_QWEN4_FRONT_READY_ROWS=0`: they prepare their activations in every SIMD group, as before (`wideRoutedOnlyLaunch(ready:)`).
	private static let frontReadyRows = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_READY_ROWS")
	/// `DARKBLOOM_QWEN4_FRONT_CODES_AHEAD=0`: they read a block's codes in front of its own products, as before (`wideRoutedOnlyLaunch(ahead:)`).
	private static let frontCodesAhead = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_CODES_AHEAD")
	/// The route launch that also prepares the rows, where `shortFront` reads them.
	nonisolated(unsafe) private static var readyRoute: Launch?
	nonisolated(unsafe) private static var wideSelected:
		[Int: (front: Launch, tail: Launch, sb: Bool, sb20i: Bool, route: Launch?, sums: Launch?, sharedFour: Launch?, settled: Qwen4ExpSettledGateUp.Plan?)] = [:]
	nonisolated(unsafe) static var wideServed = 0

	static func wideIsServed(windows: Int) -> Bool {
		live && wideLock.withLock { wideSelected[windows] != nil }
	}

	private static func runWideFront(
		_ front: Launch, route: Launch?, sums: Launch?, sharedFour: Launch? = nil,
		banks: ExpertBanks, x: MLXArray, logits: MLXArray
	) -> [MLXArray]? {
		let routed = banks.routed.gateUp
		if let route, let sharedFour {
			let r = route([logits])
			guard r.count == 2 else { return nil }
			var shIn = [x]
			for q in [banks.gate, banks.up, banks.gateLogit] { shIn += [q.weight, q.scales, q.biases] }
			if Qwen4ExpWideGroupFront.besideFront { shIn.append(r[0]) }
			let sh = sharedFour(shIn)
			guard sh.count == 2 else { return nil }
			var rIn = [x, routed.weight, routed.scales, routed.biases, r[0]]
			if let sums {
				guard let s = sums([x]).first else { return nil }
				rIn.append(s)
			}
			let yr = front(rIn)
			guard yr.count == 1 else { return nil }
			return [sh[0], sh[1], yr[0], r[0], r[1]]
		}
		var inputs = [x]
		for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
		inputs += [routed.weight, routed.scales, routed.biases]
		if let route {
			let r = route([logits])
			guard r.count == 2 else { return nil }
			inputs.append(r[0])
			if let sums {
				guard let s = sums([x]).first else { return nil }
				inputs.append(s)
			}
			let f = front(inputs)
			guard f.count == 3 else { return nil }
			return [f[0], f[1], f[2], r[0], r[1]]
		}
		inputs.append(logits)
		let f = front(inputs)
		return f.count == 5 ? f : nil
	}

	/// The shared expert's rows beside the router and its gate and up beside the route (`DARKBLOOM_QWEN4_SHARED_BESIDE_ROUTE=1`), not beside the
	/// route and the routed experts. The same launches, so the same bits.
	private static let sharedBesideRoute = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SHARED_BESIDE_ROUTE"] == "1"

	/// What differs between the routed experts of the front at `rows` rows and the same launch on 20-bit pairs, on every layer and expert: ordinary rows of three
	/// sizes, some numbers times 2^-110, some near the end of the range, infinities and NaN. nil: nothing.
	fileprivate static func shortFrontDiffers(_ short: Qwen4ExpAccelTail.Short.Served, _ front: Launch, _ blocks: [Qwen35SparseMoeBlock], rows: Int) throws -> String? {
		let slots = rows * 8
		for (i, block) in blocks.enumerated() {
			guard let bank = ExpertBanks(block)?.routed.gateUp else { return "no bank" }
			for j in 0 ..< 6 {
				// Typed one by one: the judge's compiler gives up on long expressions.
				let sizes: [Float] = [0.5, 4, 0.05, 1, 1, 1], key: MLXArray = MLXRandom.key(UInt64(0x5749_7000 + 8 * i + j))
				var x: MLXArray = MLXRandom.normal([1, rows, 2048], key: key) * MLXArray(sizes[j])
				if j == 3 {
					let tiny: [Float] = (0 ..< 2048).map { (c: Int) -> Float in c % 7 == 3 ? 0x1p-110 : 1 }
					x = x * MLXArray(tiny)
				}
				if j == 4 {
					let large: [Float] = (0 ..< 2048).map { (c: Int) -> Float in c % 97 == 5 ? 0x1p105 : 1 }
					x = x * MLXArray(large)
				}
				if j == 5 {
					let odd: [Float] = (0 ..< rows * 2048).map { (c: Int) -> Float in
						if c % 6151 == 9 { return Float.infinity }
						return c % 9001 == 4 ? Float.nan : 0
					}
					x = x + MLXArray(odd, [1, rows, 2048])
				}
				let slotIDs: [UInt32] = (0 ..< slots).map { (c: Int) -> UInt32 in UInt32((c * 5 + j * 97) % 256) }
				let ids: MLXArray = MLXArray(slotIDs, [rows, 8])
				let inputs: [MLXArray] = [x.asType(.bfloat16), bank.weight, bank.scales, bank.biases, ids]
				let want = front(inputs)
				guard want.count == 1, let got = short(inputs, bank.weight) else { return "no launch" }
				guard try Qwen4ExpExpertFront.matches(want, [got]) else { return "layer \(i) input \(j) differs" }
			}
		}
		return nil
	}

	/// Each layer's gate and up pairs by its weights: `made`, or the replay front's own table.
	fileprivate static func shortFrontTables(_ blocks: [Qwen35SparseMoeBlock], made: (Int) -> Qwen4ExpReplayFront.Small?) throws -> [ObjectIdentifier: Qwen4ExpAccelTail.Short.Served.Table]? {
		var tables = [ObjectIdentifier: Qwen4ExpAccelTail.Short.Served.Table]()
		for (i, block) in blocks.enumerated() {
			guard let bank = ExpertBanks(block)?.routed.gateUp, bank.weight.shape == [256, 1024, 256], let small = try made(i) ?? Qwen4ExpReplayFront.Small.make(bank.scales, bank.biases) else { return nil }
			tables[ObjectIdentifier(bank.weight)] = .init(w: bank.weight, pairs: small.pairs, keys: small.keys)
		}
		return tables.count == blocks.count ? tables : nil
	}

	/// `runWideFront` with the shared expert's gate and up settled on the matrix units. The rows' pass and the lane sums run beside the route, the
	/// product beside the routed experts: as many barriers as before. `bound`: the layer's tables, looked up before a trace.
	private static func runSettledFront(
		_ front: Launch, route: Launch, sums: Launch?, settled: Qwen4ExpSettledGateUp.Plan, bound: [MLXArray]?,
		banks: ExpertBanks, x: MLXArray, logits: MLXArray, short: Qwen4ExpAccelTail.Short.Served? = nil, ready: Launch? = nil
	) -> [MLXArray]? {
		/// The routed experts, with the scales and biases in 20 bits where `short` has them.
		func experts(_ inputs: [MLXArray]) -> [MLXArray] {
			guard let short else { return front(inputs) }
			return short(inputs, banks.routed.gateUp.weight).map { [$0] } ?? []
		}
		if sharedBesideRoute {
			// Rows' pass and lane sums beside the router, the product beside the route, both of which leave cores idle; then the routed experts alone.
			let own: MLXArray = depends(input: x.reshaped([settled.w, 2048]).reshaped([1, settled.w, 2048]), dependencies: [logits])
			guard var ready = settled.prep(own) else { return nil }
			var tied = [ready[0]]
			var inputs = [x, banks.routed.gateUp.weight, banks.routed.gateUp.scales, banks.routed.gateUp.biases]
			if let sums {
				guard let s = sums([depends(input: own, dependencies: [ready[0]])]).first else { return nil }
				inputs.append(s)
				tied.append(s)
			}
			let r = route([depends(input: logits, dependencies: tied)])
			guard r.count == 2 else { return nil }
			ready[0] = depends(input: ready[0], dependencies: [r[0]])
			var a = [x]
			for q in [banks.gate, banks.up, banks.gateLogit] { a += [q.weight, q.scales, q.biases] }
			guard let shared = settled.apply(ready: ready, a, bound: bound) else { return nil }
			inputs.insert(depends(input: r[0], dependencies: [shared[0]]), at: 4)
			let y = experts(inputs)
			guard y.count == 1 else { return nil }
			return [shared[0], shared[1], y[0], r[0], r[1]]
		}
		// With `ready` the route also leaves the rows as `short` reads them: two more arrays of its own launch, so the routed experts wait for them
		// as they wait for the ids.
		let prepared: Bool = ready != nil && short != nil && sums == nil && !sharedBesideRoute
		let routed = banks.routed.gateUp, r = prepared ? ready!([logits, x]) : route([logits])
		guard r.count == (prepared ? 4 : 2) else { return nil }
		// The input of a compiled trace has no stream of its own: a reshape puts it on this one.
		let late: MLXArray = depends(input: x.reshaped([settled.w, 2048]).reshaped([1, settled.w, 2048]), dependencies: [r[0]])
		guard let ready = settled.prep(late) else { return nil }
		var a = [x]
		for q in [banks.gate, banks.up, banks.gateLogit] { a += [q.weight, q.scales, q.biases] }
		var own = [x, routed.weight, routed.scales, routed.biases]
		var before = ready
		if let sums {
			guard let s = sums([depends(input: late, dependencies: [ready[0]])]).first else { return nil }
			own.append(s)
			before[0] = depends(input: ready[0], dependencies: [s])
		}
		guard let sh = settled.apply(ready: before, a, bound: bound) else { return nil }
		own.insert(depends(input: r[0], dependencies: [sh[0]]), at: 4)
		if prepared { own += [r[2], r[3]] }
		let yr = experts(own)
		guard yr.count == 1 else { return nil }
		return [sh[0], sh[1], yr[0], r[0], r[1]]
	}

	/// What differs between the routed experts at 24 rows as they serve (`now`, behind `route`) and a form of `wideRoutedOnlyLaunch(ready:once:)`
	/// (`form`, behind `prepares` where it reads prepared rows), on every layer: the inputs of `shortFrontDiffers`, routes with every expert, and the ids
	/// and scores of the route launch itself. nil: nothing.
	fileprivate static func frontFormDiffers(
		_ form: Qwen4ExpAccelTail.Short.Served, prepares: Launch?, now: Qwen4ExpAccelTail.Short.Served, route: Launch, _ blocks: [Qwen35SparseMoeBlock], rows: Int
	) throws -> String? {
		for (i, block) in blocks.enumerated() {
			guard let bank = ExpertBanks(block)?.routed.gateUp else { return "no bank" }
			for j in 0 ..< 6 {
				let sizes: [Float] = [0.5, 4, 0.05, 1, 1, 1], key: MLXArray = MLXRandom.key(UInt64(0x5749_7800 + 8 * i + j))
				var x: MLXArray = MLXRandom.normal([1, rows, 2048], key: key) * MLXArray(sizes[j])
				if j == 3 {
					let tiny: [Float] = (0 ..< 2048).map { (c: Int) -> Float in c % 7 == 3 ? 0x1p-110 : 1 }
					x = x * MLXArray(tiny)
				}
				if j == 4 {
					let large: [Float] = (0 ..< 2048).map { (c: Int) -> Float in c % 97 == 5 ? 0x1p105 : 1 }
					x = x * MLXArray(large)
				}
				if j == 5 {
					let odd: [Float] = (0 ..< rows * 2048).map { (c: Int) -> Float in
						if c % 6151 == 9 { return Float.infinity }
						return c % 9001 == 4 ? Float.nan : 0
					}
					x = x + MLXArray(odd, [1, rows, 2048])
				}
				x = x.asType(.bfloat16)
				let logits: MLXArray = frontFormLogits(rows: rows, seed: 8 * i + j, shared: j % 2 == 1)
				let r = route([logits])
				guard r.count == 2 else { return "no route" }
				var inputs: [MLXArray] = [x, bank.weight, bank.scales, bank.biases, r[0]]
				guard let want = now(inputs, bank.weight) else { return "no launch" }
				var routes: [MLXArray] = []
				if let prepares {
					let p = prepares([logits, x])
					guard p.count == 4 else { return "no route" }
					inputs[4] = p[0]
					inputs += [p[2], p[3]]
					routes = [p[0], p[1]]
				}
				guard let got = form(inputs, bank.weight) else { return "no launch" }
				guard try Qwen4ExpExpertFront.matches([want] + (routes.isEmpty ? [] : [r[0], r[1]]), [got] + routes) else { return "layer \(i) input \(j) differs" }
			}
		}
		return nil
	}

	/// Router logits of `rows` rows with eight experts each. `shared`: as a copied passage has them, several rows an expert
	/// (`Qwen4ExpWideGroupFront.routeIDs(.uneven)`); else every slot another expert in turn.
	fileprivate static func frontFormLogits(rows: Int, seed: Int, shared: Bool) -> MLXArray {
		let turn: [UInt32] = (0 ..< rows * 8).map { (c: Int) -> UInt32 in UInt32((c * 5 + seed * 97) % 256) }
		let ids: [UInt32] = shared ? Qwen4ExpWideGroupFront.routeIDs(.uneven, rows: rows, seed: 0x5749_7900 + seed) : turn
		var values = [Float](repeating: 0, count: rows * 256)
		for (c, e) in ids.enumerated() { values[c / 8 * 256 + Int(e)] = 2 + 0.1 * Float(c % 8) }
		return MLXArray(values, [rows, 256]).asType(.bfloat16)
	}

	/// On top of `shortFront`, each behind its own switch and its own race: the codes read a block ahead, the pairs widened once a SIMD group, then the rows
	/// prepared once in the route launch. A form is first compared on every layer (`frontFormDiffers`), then raced against what serves, route launch and routed experts together, one
	/// run behind the other on eight layers in turn, with routes as a copied passage has them. `whole`: whole blocks, after each change.
	private static func speedFront(_ all: [Qwen4ExpDecoderLayer], windows n: Int, route: Launch, whole: () -> Bool) {
		let rows = 4 * n, blocks = all.map(\.mlp)
		guard rows == 24, frontPairsOnce || frontReadyRows || frontCodesAhead, let today = wideLock.withLock({ shortFront }) else { return }
		var best = today
		var once = false, early = false, notes = [String]()
		let banks: [Packed] = (0 ..< 8).compactMap { i in ExpertBanks(blocks[(2 * i + 1) * blocks.count / 16])?.routed.gateUp }
		guard banks.count == 8 else { return }
		let cases: [(x: MLXArray, logits: MLXArray)] = (0 ..< 8).map { i in
			let x: MLXArray = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x5749_7A00 + i))) * MLXArray(Float(0.25))).asType(.bfloat16)
			return (x, frontFormLogits(rows: rows, seed: 64 + i, shared: true))
		}
		eval(cases.map(\.x) + cases.map(\.logits))
		let zero = MLXArray(Float(0)).asType(.bfloat16)
		func faster(_ name: String, _ form: Qwen4ExpAccelTail.Short.Served, _ prepares: Launch?, than now: Qwen4ExpAccelTail.Short.Served, _ nowPrepares: Launch?) throws -> Bool {
			var last: MLXArray?, calls = 0
			return try Qwen4ExpKernelChoice.preferAlternative(name, outputs: 3, timeGraphConstruction: false, trials: 24, cutoff: 0.98) { alt, i in
				let at = (calls / 6 * 3 + i) % 8
				calls += 1
				var x = cases[at].x, logits = cases[at].logits
				if i > 0, let last {
					x = x + last
					logits = logits + last
				}
				let launch = alt ? form : now, lead = alt ? prepares : nowPrepares, bank = banks[at]
				let r = lead.map { $0([logits, x]) } ?? route([logits])
				guard r.count == (lead == nil ? 2 : 4) else { return [] }
				guard let y = launch([x, bank.weight, bank.scales, bank.biases, r[0]] + (lead == nil ? [] : [r[2], r[3]]), bank.weight) else { return [] }
				last = y[0, 0] * zero
				return [y, r[0], r[1]]
			}
		}
		var lead: Launch?
		for step in 0 ..< 3 {
			let ready = step == 2, kept = lead != nil
			guard [frontCodesAhead, frontPairsOnce, frontReadyRows][step] else { continue }
			let name: String = ["24-row front codes a block ahead", "24-row front pairs widened once", "24-row front prepared rows"][step]
			var note = "not offered"
			let made = attempt { () -> (Qwen4ExpAccelTail.Short.Served, Launch?)? in
				guard let launch = Qwen4ExpExpertFront.wideRoutedOnlyLaunch(
					rows: rows, small: true, pairs: true, ready: ready || kept, once: once || step == 1, ahead: early || step == 0)
				else { return nil }
				let prepares: Launch? = ready ? Qwen4ExpExpertFront.wideReadyRouteLaunch(rows: rows) : lead
				guard !ready || prepares != nil else { return nil }
				let form = Qwen4ExpAccelTail.Short.Served(launch: launch, tables: best.tables)
				if let wrong = try frontFormDiffers(form, prepares: prepares, now: today, route: route, blocks, rows: rows) { note = wrong; return nil }
				guard try faster(name, form, prepares, than: best, lead) else { note = "bit-exact on \(blocks.count) layers, slower"; return nil }
				return (form, prepares)
			}
			if let made {
				let before = wideLock.withLock { () -> (Qwen4ExpAccelTail.Short.Served?, Launch?) in
					let held = (shortFront, readyRoute)
					shortFront = made.0
					readyRoute = made.1
					return held
				}
				for l in all { l.wideExperts.reset(windows: n) }
				if whole() {
					best = made.0
					lead = made.1
					if step == 0 { early = true }
					if step == 1 { once = true }
					note = "bit-exact on \(blocks.count) layers and whole blocks, selected"
				} else {
					wideLock.withLock { shortFront = before.0; readyRoute = before.1 }
					note = "a whole block differs"
				}
				for l in all { l.wideExperts.reset(windows: n) }
			}
			notes.append("\(name): \(note)")
		}
		FileHandle.standardError.write(Data("[qwen4-wide-moe] W=\(rows) routed gate and up, \(notes.joined(separator: "; "))\n".utf8))
	}

	// Only the activation is traced. Resolve the immutable coefficient
	// and projection tables while descriptor lookups are still available.
	// These are copies of the width plans, held only by this layer's trace.
	struct TracePlans {
		var front: Qwen4ExpWideGroupFront.Launches?
		var tail: Qwen4ExpWideGroupTail.Launches?
		/// The settled shared gate and up where `front` is nil: the plan, and the layer's tables.
		var shared: (plan: Qwen4ExpSettledGateUp.Plan, bound: [MLXArray]?)?
		/// The routed experts of the front at 24 rows on 20-bit pairs.
		var short: Qwen4ExpAccelTail.Short.Served?
		/// Its route launch, where `short` reads prepared rows.
		var ready: Launch? = nil
	}

	static func plansForTrace(_ block: Qwen35SparseMoeBlock, rows: Int) -> TracePlans? {
		guard let banks = ExpertBanks(block) else { return nil }
		var front = Qwen4ExpWideGroupFront.served(rows: rows)
		var tail = Qwen4ExpWideGroupTail.served(rows: rows)
		if var plan = front {
			if let pair = plan.paired {
				let routed = banks.routed.gateUp
				plan.boundCoefficients = pair.bank.lookup(routed.scales, routed.biases)
				plan.boundRows = plan.packedRows?.bank.lookup(routed.weight)
			}
			if let accel = plan.accel {
				let routed = banks.routed.gateUp
				plan.accel?.bound = accel.table(routed.weight, routed.scales, routed.biases)
			}
			if plan.replay?.without.contains(ObjectIdentifier(block)) == true { plan.replay = nil }
			if let replay = plan.replay {
				let routed = banks.routed.gateUp
				plan.replay?.bound = replay.bank(routed.weight, routed.scales, routed.biases)
			}
			if var matrix = plan.matrix {
				let g = banks.gate, u = banks.up
				matrix.bound = matrix.lookup([g.weight, g.scales, g.biases, u.weight, u.scales, u.biases])
				matrix.settledBound = matrix.settled?.table(g.weight, g.scales, g.biases)
				plan.matrix = matrix
			}
			front = plan
		}
		if var matrix = tail?.matrix {
			let d = banks.down
			matrix.bound = matrix.lookup(d.weight, d.scales, d.biases)
			let ends = matrix.settled?.product.table(d.weight, d.scales, d.biases)
			matrix.settled?.bound = ends
			tail?.matrix = matrix
		}
		if let whole = tail?.whole { tail?.whole?.bound = whole.plan.table(banks.down.weight, banks.down.scales, banks.down.biases) }
		let g = banks.gate
		let shared = wideLock.withLock { wideSelected[rows / 4]?.settled }.map { (plan: $0, bound: $0.table(g.weight, g.scales, g.biases)) }
		let short: (Qwen4ExpAccelTail.Short.Served?, Launch?) = rows == 24 ? wideLock.withLock({ (shortFront, readyRoute) }) : (nil, nil)
		return TracePlans(front: front, tail: tail, shared: shared, short: short.0, ready: short.0 == nil ? nil : short.1)
	}

	/// Preserve the full activation through router, front and tail. This
	/// path is published only after checking scores and expert outputs.
	static func wideExperts(
		_ block: Qwen35SparseMoeBlock, _ x: MLXArray, plans: TracePlans? = nil, sink: Qwen4ExpSettledQ8.Sink? = nil
	) -> [MLXArray]? {
		let rows = x.ndim == 3 ? x.dim(1) : 0
		guard live, rows >= 24, rows % 4 == 0, x.shape == [1, rows, 2048], x.dtype == .bfloat16,
			let sel = wideLock.withLock({ wideSelected[rows / 4] }),
			let banks = ExpertBanks(block),
			let logits = Qwen4ExpSettledRouter.serve(block.gate, x) ?? Qwen4ExpRouterGEMV.applyWide(block.gate, x)
		else { return nil }
		let f: [MLXArray]
		var packets: [MLXArray]?
		var cut: Qwen4ExpAccelFront.Routed?
		let tail = plans?.tail ?? Qwen4ExpWideGroupTail.served(rows: rows)
		var open: Qwen4ExpSettledGateUp.Open?
		let shared: (plan: Qwen4ExpSettledGateUp.Plan, bound: [MLXArray]?)? = plans != nil ? plans!.shared : sel.settled.map { ($0, nil) }
		if let gf = plans?.front ?? Qwen4ExpWideGroupFront.served(rows: rows) {
			var inputs = [x]
			for q in [banks.gate, banks.up, banks.gateLogit] { inputs += [q.weight, q.scales, q.biases] }
			let routed = banks.routed.gateUp
			inputs += [routed.weight, routed.scales, routed.biases, logits]
			var front = gf
			if tail?.closes != true { front.closing = nil }
			guard let grouped = Qwen4ExpWideGroupFront.runWithPackets(front, inputs, open: &open) else { return nil }
			f = grouped.outputs
			packets = grouped.packets
			cut = grouped.routed
		} else if let shared, let route = sel.route, sel.sharedFour != nil {
			guard let sf = runSettledFront(
				sel.front, route: route, sums: sel.sums, settled: shared.plan, bound: shared.bound, banks: banks, x: x, logits: logits, short: plans?.short,
				ready: plans?.ready) else { return nil }
			f = sf
		} else {
			guard let sf = runWideFront(sel.front, route: sel.route, sums: sel.sums, sharedFour: sel.sharedFour, banks: banks, x: x, logits: logits) else { return nil }
			f = sf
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
		let out = tail
			.flatMap {
				Qwen4ExpWideGroupTail.run(
					$0, tailInputs, packets: packets, routed: cut,
					original: sel.sb20i ? (banks.routed.down.scales, banks.routed.down.biases) : nil, sink: sink, open: open)
			}.map { [$0] } ?? (open == nil ? sel.tail(tailInputs) : [])
		guard out.count == 1 else { return nil }
		return [out[0].reshaped(1, rows, 2048)]
	}

	/// The launch of the routed gate and up at 24 rows with four addresses worked out once a slot in place of every load's own, two steps a turn, from
	/// `8186082a` (patternrecognition9-del) after `b96c38af` (iwantaname21). The same products in the same order; serves once every layer gives the bits of
	/// the launch before and whole blocks theirs. `DARKBLOOM_QWEN4_FRONT_FIXED_24=0`: no.
	private static let fixedOpening = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FRONT_FIXED_24"] != "0"
	private static func openingReads(_ before: Qwen4ExpAccelTail.Short.Served) throws -> Qwen4ExpAccelTail.Short.Served? {
		guard let kernel = Qwen4ExpExpertFront.wideRoutedOnlyLaunch(rows: 24, small: true, pairs: true, fixed: true) else { return nil }
		return .init(launch: kernel, tables: before.tables)
	}

	/// Gate and up at 24 rows on the 20-bit pairs that the prompt's panels and the replay front read. It serves once every layer gives the present launch's bits
	/// and whole blocks theirs; no race.
	private static func shortenFront(_ all: [Qwen4ExpDecoderLayer], windows n: Int, some: [Qwen4ExpDecoderLayer]) {
		guard frontPairs20, let sel = wideLock.withLock({ wideSelected[n] }), sel.settled != nil, sel.route != nil, sel.sharedFour != nil, sel.sums == nil,
			Qwen4ExpWideGroupFront.served(rows: 4 * n) == nil, all.allSatisfy({ $0.promptPanels.up?.pairs?.small != nil })
		else { return }
		var note = "not offered"
		let made = attempt { () -> Qwen4ExpAccelTail.Short.Served? in
			guard let launch = Qwen4ExpExpertFront.wideRoutedOnlyLaunch(rows: 4 * n, small: true, pairs: true),
				let tables = try shortFrontTables(all.map(\.mlp), made: { all[$0].promptPanels.up?.pairs?.small }) else { return nil }
			let served = Qwen4ExpAccelTail.Short.Served(launch: launch, tables: tables)
			if let wrong = try shortFrontDiffers(served, sel.front, all.map(\.mlp), rows: 4 * n) { note = wrong; return nil }
			return served
		}
		var switched = false
		if var made {
			if fixedOpening, n == 6, let next = attempt({ try openingReads(made) }),
				attempt({ try shortFrontDiffers(next, sel.front, all.map(\.mlp), rows: 24) == nil ? true : nil }) == true {
				made = next
				switched = true
			}
			wideLock.withLock { shortFront = made }
			for l in all { l.wideExperts.reset(windows: n) }
			if attempt({ try wideMatches(some, windows: n) ? true : nil }) == true { note = "bit-exact on \(all.count) layers, serves" } else {
				wideLock.withLock { shortFront = nil }
				note = "a whole block differs"
			}
			for l in all { l.wideExperts.reset(windows: n) }
		}
		FileHandle.standardError.write(Data("[qwen4-wide-moe] W=\(4 * n) routed gate and up on 20-bit pairs: \(note)\(switched ? ", fixed reads" : "")\n".utf8))
		if wideLock.withLock({ shortFront }) != nil, let route = sel.route {
			speedFront(all, windows: n, route: route) { attempt({ try wideMatches(some, windows: n) ? true : nil }) == true }
		}
	}

	fileprivate static func prepareWide(_ model: Qwen4ExpTextModelInner, tailLabel: String?, tailSB20: Bool) -> (sb: Bool, sb20i: Bool) {
		wideLock.withLock { wideSelected = [:]; shortFront = nil; readyRoute = nil }
		for l in model.layers { l.wideExperts.reset() }
		guard wideWindows > 0, Qwen4ExpWideWindow.raceMode != "off", let cur = current(), !cur.packed else { return (false, false) }
		let layers = spread(model.layers)
		var report = [String](), anySB = false, anySB20i = false
		var gateUpCoefficients: Qwen4ExpWideGroupFront.Coefficients?
		var rowTiles: Qwen4ExpWideGroupFront.RowTiles?
		var accelTables: Qwen4ExpAccelFront.Tables?
		var accelTailTables: Qwen4ExpAccelTail.Tables?
		var settledGateUpTables: Qwen4ExpSettledGateUp.Table?
		var packedDown: Qwen4ExpWideGroupTail.DownPairs?
		let experts = model.layers.map(\.mlp)
		let frontBank = Qwen4ExpWideWindow.MatrixBank.sharedBank(experts, down: false)
		let downBank = Qwen4ExpWideWindow.MatrixBank.sharedBank(experts, down: true)
		// The narrow winner can use interleaved metadata while wide tiles
		// need one word per scale and bias pair. Keep the narrow plan and
		// reuse the wide tables only if every layer already has its own.
		let narrowSB20 = tailSB20
		let alternate = narrowSB20 && Qwen4ExpSB20Interleaved.decodeSB20Mode.force == nil
			&& Qwen4ExpAccelFront.enabled && Qwen4ExpAccelTail.enabled
			&& experts.allSatisfy { block in
				guard let banks = ExpertBanks(block) else { return false }
				return Qwen4ExpExpertTail.downSB(for: banks.routed.down) != nil
			}
		for n in [6, 8, 16, 24, 26, 32] where n <= wideWindows && CBv2CopiedWide.widths.contains(4 * n) {
			let rows = 4 * n
			let wideSB = alternate && Qwen4ExpAccelFront.widths.contains(rows)
				? Qwen4ExpExpertTail.wideWindowsLaunch(rows: rows, interleavedSB: true, compactSB: false, sb20i: false) : nil
			let tailSB20 = narrowSB20 && wideSB == nil
			let useSB = wideSB != nil || (!tailSB20 && tailLabel != nil)
			guard let baseFront = Qwen4ExpExpertFront.wideWindowsLaunch(rows: rows),
				let tail = wideSB ?? Qwen4ExpExpertTail.wideWindowsLaunch(rows: rows, interleavedSB: useSB, compactSB: tailSB20 || tailLabel == "sb_c", sb20i: tailSB20)
			else { report.append("\(rows) unavail"); continue }
			Qwen4ExpWideGroupTail.prepare(
				model.layers.map(\.mlp), rows: rows, form: tailSB20 ? 2 : (useSB ? 1 : 0), stock: tail,
				packedDown: &packedDown, sharedBank: downBank)
			wideLock.withLock { wideSelected[n] = (baseFront, tail, useSB, tailSB20, nil, nil, nil, nil) }
			var ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
			if !ok, Qwen4ExpWideGroupTail.drop(rows: rows) {
				for l in model.layers { l.wideExperts.reset(windows: n) }
				ok = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
			}
			if ok {
				// Bit-check & cold-race separate 32-row route + precomputed sums front on 12 cold layers.
				var bestFront = baseFront
				var bestRoute: Launch? = nil
				var bestSums: Launch? = nil
				var bestSharedFour: Launch? = nil
				var bestFrontLbl = "fused"
				if let wRoute = Qwen4ExpExpertFront.wideRouteLaunch(rows: rows) {
					let coldLayers = spread(model.layers, count: min(12, model.layers.count))
					var raceInputs = [(banks: ExpertBanks, x: MLXArray, logits: MLXArray, frontOut: [MLXArray])]()
					for (i, l) in coldLayers.enumerated() {
						let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x5760_0000 + i))) * 0.5).asType(.bfloat16)
						guard let banks = ExpertBanks(l.mlp),
							let logits = Qwen4ExpRouterGEMV.applyWide(l.mlp.gate, x),
							let fOut = runWideFront(baseFront, route: nil, sums: nil, banks: banks, x: x, logits: logits),
							(try? checkedEval([x, logits] + fOut)) != nil
						else { continue }
						raceInputs.append((banks, x, logits, fOut))
					}
					if !raceInputs.isEmpty {
						let nCold = raceInputs.count, perStep = min(4, nCold)
						var frontCands = [(label: String, front: Launch, route: Launch, sums: Launch?, sharedFour: Launch?)]()
						if let fSep = Qwen4ExpExpertFront.wideWindowsLaunch(rows: rows, routeFirst: true) {
							frontCands.append(("sep_route", fSep, wRoute, nil, nil))
						}
						if let fSepSums = Qwen4ExpExpertFront.wideWindowsLaunch(rows: rows, routeFirst: true, precomputedSums: true) {
							frontCands.append(("sep_route_sums", fSepSums, wRoute, Qwen4ExpExpertFront.wideLaneSumsLaunch(rows: rows), nil))
						}
						// The same two fronts with the shared expert read once per eight rows.
						if Qwen4ExpExpertFront.wideSharedFoldEnabled {
							for c in frontCands {
								guard let f = Qwen4ExpExpertFront.wideWindowsLaunch(
									rows: rows, routeFirst: true, precomputedSums: c.sums != nil, sharedFold: true)
								else { continue }
								frontCands.append((c.label + "_shared8", f, c.route, c.sums, nil))
							}
						}
						if rows <= 32, let sh4 = Qwen4ExpWideGroupFront.standaloneSharedFourLaunch(rows: rows) {
							if let fR = Qwen4ExpExpertFront.wideRoutedOnlyLaunch(rows: rows, precomputedSums: false) {
								frontCands.append(("sep_route_sh4", fR, wRoute, nil, sh4))
							}
							if let fRS = Qwen4ExpExpertFront.wideRoutedOnlyLaunch(rows: rows, precomputedSums: true) {
								frontCands.append(("sep_route_sums_sh4", fRS, wRoute, Qwen4ExpExpertFront.wideLaneSumsLaunch(rows: rows), sh4))
							}
							if Qwen4ExpExpertFront.smallCodes, let fS = Qwen4ExpExpertFront.wideRoutedOnlyLaunch(rows: rows, small: true) {
								frontCands.append(("sep_route_sh4_small", fS, wRoute, nil, sh4))
							}
						}
						for c in frontCands {
							let exact = attempt { () -> Bool? in
								for item in raceInputs.prefix(3) {
									guard let got = runWideFront(c.front, route: c.route, sums: c.sums, sharedFour: c.sharedFour, banks: item.banks, x: item.x, logits: item.logits),
										try Qwen4ExpExpertFront.matches(item.frontOut, got)
									else { return false }
								}
								return true
							} == true
							guard exact else { continue }
							let won = attempt {
								try Qwen4ExpKernelChoice.preferAlternative(
									"wide32 front \(c.label) vs \(bestFrontLbl)", outputs: perStep * 5,
									timeGraphConstruction: false, trials: 12, cutoff: 0.985
								) { alt, i in
									var out = [MLXArray](); out.reserveCapacity(perStep * 5)
									for step in 0 ..< perStep {
										let it = raceInputs[(i * perStep + step) % nCold]
										guard let r = alt
											? runWideFront(c.front, route: c.route, sums: c.sums, sharedFour: c.sharedFour, banks: it.banks, x: it.x, logits: it.logits)
											: runWideFront(bestFront, route: bestRoute, sums: bestSums, sharedFour: bestSharedFour, banks: it.banks, x: it.x, logits: it.logits)
										else { return [] }
										out += r
									}
									return out
								}
							} == true
							if won { bestFront = c.front; bestRoute = c.route; bestSums = c.sums; bestSharedFour = c.sharedFour; bestFrontLbl = c.label }
						}
						FileHandle.standardError.write(Data("[qwen4-wide-moe-opt] W=\(rows) front=\(bestFrontLbl)\n".utf8))
					}
				}
				if bestRoute != nil {
					for l in model.layers { l.wideExperts.reset(windows: n) }
					wideLock.withLock { wideSelected[n] = (bestFront, tail, useSB, tailSB20, bestRoute, bestSums, bestSharedFour, nil) }
					if attempt({ try wideMatches(layers, windows: n) ? true : nil }) != true {
						for l in model.layers { l.wideExperts.reset(windows: n) }
						wideLock.withLock { wideSelected[n] = (baseFront, tail, useSB, tailSB20, nil, nil, nil, nil) }
					}
				}
				if let sel = wideLock.withLock({ wideSelected[n] }) {
					let sf = sel.front, sr = sel.route, ss = sel.sums, ssh4 = sel.sharedFour
					Qwen4ExpWideGroupFront.prepare(
						model.layers.map(\.mlp), rows: rows, resident: &gateUpCoefficients,
						rowTiles: &rowTiles, accelTables: &accelTables, sharedBank: frontBank,
						stock: { a in
							if let route = sr, let sh4 = ssh4 {
								let r = route([a[13]])
								guard r.count == 2 else { return [] }
								let sh = sh4(Array(a[0 ..< 10]) + (Qwen4ExpWideGroupFront.besideFront ? [r[0]] : []))
								guard sh.count == 2 else { return [] }
								var rIn = [a[0], a[10], a[11], a[12], r[0]]
								if let sums = ss {
									guard let sum = sums([a[0]]).first else { return [] }
									rIn.append(sum)
								}
								let yr = sf(rIn)
								guard yr.count == 1 else { return [] }
								return [sh[0], sh[1], yr[0], r[0], r[1]]
							}
							if let route = sr {
								let r = route([a[13]])
								guard r.count == 2 else { return [] }
								var inputs = [a[0]] + Array(a[1 ..< 10]) + [a[10], a[11], a[12], r[0]]
								if let sums = ss, let s = sums([a[0]]).first { inputs.append(s) }
								let f = sf(inputs)
								guard f.count == 3 else { return [] }
								return [f[0], f[1], f[2], r[0], r[1]]
							}
							return sf(a)
						})
					if let route = Qwen4ExpWideGroupFront.served(rows: rows)?.accel?.route {
						// The tail's cut: the front's own launch when the two are the same.
						let own = Qwen4ExpAccelFront.tailCut(rows: rows) == Qwen4ExpAccelFront.frontCut
							? nil : Qwen4ExpAccelFront.routeLaunch(rows: rows, Qwen4ExpAccelFront.tailCut(rows: rows))
						Qwen4ExpWideGroupTail.accelerate(experts, rows: rows, cut: own ?? route, tables: &accelTailTables)
						if Qwen4ExpWideGroupTail.served(rows: rows)?.accel != nil { Qwen4ExpWideGroupFront.setTailRoute(own, rows: rows) }
						Qwen4ExpWideGroupTail.settle(experts, rows: rows, cut: own ?? route)
						Qwen4ExpWideGroupFront.settleShared(experts, rows: rows, tables: &settledGateUpTables)
						Qwen4ExpWideGroupFront.closeOnTiles(experts, rows: rows)
						Qwen4ExpWideGroupFront.joinTailRows(experts, rows: rows)
						Qwen4ExpWideGroupTail.shorten(experts, rows: rows, cut: own ?? route, panels: model.layers.map { $0.promptPanels.down })
					}
					// Last, on top of the front as it is: the routed experts in one launch. It goes again if a whole block differs, before what follows.
					let replays = Qwen4ExpWideGroupFront.serveReplay(
						experts, rows: rows, panels: model.layers.map { $0.promptPanels.up },
						stock: { i, x, logits in
							ExpertBanks(experts[i]).flatMap {
								runWideFront(sel.front, route: sel.route, sums: sel.sums, sharedFour: sel.sharedFour, banks: $0, x: x, logits: logits)
							}
						})
					if replays {
						for l in model.layers { l.wideExperts.reset(windows: n) }
						if attempt({ try wideMatches(layers, windows: n) ? true : nil }) != true { Qwen4ExpWideGroupFront.dropReplay(rows: rows) }
					}
					if Qwen4ExpWideGroupFront.served(rows: rows) != nil {
						for l in model.layers { l.wideExperts.reset(windows: n) }
						var groupedOK = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
						if !groupedOK, Qwen4ExpWideGroupFront.dropJoinedRows(rows: rows) {
							for l in model.layers { l.wideExperts.reset(windows: n) }
							groupedOK = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
						}
						if !groupedOK, Qwen4ExpWideGroupFront.dropSettledShared(rows: rows) {
							for l in model.layers { l.wideExperts.reset(windows: n) }
							groupedOK = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
						}
						if !groupedOK, Qwen4ExpWideGroupTail.dropAccel(rows: rows) {
							Qwen4ExpWideGroupFront.setTailRoute(nil, rows: rows)
							for l in model.layers { l.wideExperts.reset(windows: n) }
							groupedOK = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
						}
						if !groupedOK, Qwen4ExpWideGroupFront.dropAccel(rows: rows) {
							for l in model.layers { l.wideExperts.reset(windows: n) }
							groupedOK = attempt { try wideMatches(layers, windows: n) ? true : nil } == true
						}
						if !groupedOK {
							_ = Qwen4ExpWideGroupFront.drop(rows: rows)
							for l in model.layers { l.wideExperts.reset(windows: n) }
							_ = attempt { try wideMatches(layers, windows: n) ? true : nil }
						}
					}
					// On top of all: the shared expert's open outputs closed by the tail's rows launch.
					if Qwen4ExpWideGroupFront.closeByRows(experts, rows: rows) {
						let same = attempt { try closedMatches(model.layers, windows: n) ? true : nil } == true
						if !same { Qwen4ExpWideGroupFront.setClosing(nil, rows: rows) }
						for l in model.layers { l.wideExperts.reset(windows: n) }
						Qwen4ExpSettledGateUp.say("W=\(rows): closed by rows: " + (same ? "bit-exact on all layers, serves" : "a whole block differs, not used"))
					}
				}
				settleShared(experts, layers, windows: n, tables: &settledGateUpTables) { for l in model.layers { l.wideExperts.reset(windows: n) } }
				if Qwen4ExpWideGroupTail.settleWhole(experts, rows: rows) {
					for l in model.layers { l.wideExperts.reset(windows: n) }
					if attempt({ try wideMatches(layers, windows: n) ? true : nil }) != true {
						Qwen4ExpWideGroupTail.dropWhole(rows: rows)
						report.append("\(rows) settled shared down differs")
					}
					for l in model.layers { l.wideExperts.reset(windows: n) }
				}
				if rows == 24 {
					shortenFront(model.layers, windows: n, some: layers)
					Qwen4ExpWideGroupTail.shorten(experts, rows: rows, cut: nil, panels: model.layers.map { $0.promptPanels.down })
					for l in model.layers { l.wideExperts.reset(windows: n) }
				}
				_ = attempt { try warmWideTraces(model.layers, windows: n) ? true : nil }
				if useSB { anySB = true }; if tailSB20 { anySB20i = true }
			} else {
				_ = Qwen4ExpWideGroupFront.drop(rows: rows)
				wideLock.withLock { wideSelected[n] = nil }
				for l in model.layers { l.wideExperts.reset(windows: n) }
			}
			report.append("\(rows) \(ok ? "bit-exact" : "off")")
		}
		// akki-rock05 (ecc4835f): behind both widths, whose replay fronts read one copy of the codes, the copy in the order of the
		// matrix units, or as it is.
		if Qwen4ExpReplayFront.widths.allSatisfy({ CBv2CopiedWide.widths.contains($0) }) {
			let windows: [Int] = Qwen4ExpReplayFront.widths.map { $0 / 4 }
			var touched = false
			_ = Qwen4ExpWideGroupFront.serveUnitCodes(
				experts,
				reset: {
					touched = true
					for n in windows { for l in model.layers { l.wideExperts.reset(windows: n) } }
				},
				whole: { rows in
					let same: Bool? = attempt { try wideMatches(layers, windows: rows / 4) ? true : nil }
					return same == true
				})
			if touched { for n in windows { _ = attempt { try warmWideTraces(model.layers, windows: n) ? true : nil } } }
		}
		if Qwen4ExpReplayFront.enabled {
			for rows in Qwen4ExpReplayFront.widths where CBv2CopiedWide.widths.contains(rows) {
				let n: Int = rows / 4
				Qwen4ExpWideGroupFront.tuneReplay(experts, rows: rows) {
					for layer in model.layers { layer.wideExperts.reset(windows: n) }
					let same: Bool? = attempt { try wideMatches(layers, windows: n) }
					let warmed: Bool? = attempt { try warmWideTraces(model.layers, windows: n) }
					return same == true && warmed == true
				}
			}
		}
		// Every served width must still hold all its traces: one lost here is rebuilt in the first timed round.
		let traced = CBv2CopiedWide.widths.sorted().map { rows in
			"\(rows) \(model.layers.filter { $0.wideExperts.traced(windows: rows / 4) }.count)/\(model.layers.count)"
		}
		FileHandle.standardError.write(Data("[qwen4-wide-experts] traces \(traced.joined(separator: ", "))\n".utf8))
		FileHandle.standardError.write(Data("[qwen4-wide-experts] (sb20i=\(anySB20i), sb=\(anySB)) \(report.joined(separator: ", "))\n".utf8))
		return (anySB, anySB20i)
	}
	/// The shared expert's gate and up settled beside the present routed front. It serves once every layer gives the present launch's bits on every
	/// kind of input, and whole blocks theirs.
	private static func settleShared(
		_ blocks: [Qwen35SparseMoeBlock], _ layers: [Qwen4ExpDecoderLayer], windows n: Int, tables: inout Qwen4ExpSettledGateUp.Table?, reset: () -> Void
	) {
		typealias Settled = Qwen4ExpSettledGateUp
		let rows = 4 * n
		guard let tile = Settled.few[rows], tile == 24 ? Settled.nearest24 : Settled.nearest, Qwen4ExpWideGroupFront.served(rows: rows) == nil,
			let sel = wideLock.withLock({ wideSelected[n] }), sel.route != nil, let present = sel.sharedFour
		else { return }
		var note = "a launch failed"
		let made = attempt { () -> Settled.Plan? in
			if tables == nil {
				guard let all = Settled.layers(blocks) else { note = "a layer has another shape or range"; return nil }
				tables = try Settled.pack(all)
			}
			guard let table = tables else { note = "no room"; return nil }
			let fronts: [[MLXArray]] = blocks.compactMap { ExpertBanks($0) }.map { b in
				[b.gate, b.up, b.gateLogit].flatMap { q -> [MLXArray] in [q.weight, q.scales, q.biases] }
			}
			guard fronts.count == blocks.count else { note = "banks unavailable"; return nil }
			let ids = Qwen4ExpWideGroupFront.besideFront ? [MLXArray.zeros([rows, 8], dtype: .uint32)] : []
			guard let plan = try Settled.plan(w: rows, fronts: fronts, tables: table, tile: tile, present: { a in present(a + ids) }) else { note = "a layer differs"; return nil }
			return plan
		}
		if let made {
			wideLock.withLock { wideSelected[n]?.settled = made }
			reset()
			if attempt({ try wideMatches(layers, windows: n) ? true : nil }) == true {
				note = "tiles of \(tile) rows, bit-exact on \(blocks.count) layers, serves"
			} else {
				wideLock.withLock { wideSelected[n]?.settled = nil }
				note = "a whole block differs"
			}
			reset()
		}
		Settled.say("W=\(rows): \(note)")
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
	/// Every layer's block with the shared expert closed by rows against the one that closes in the tiles, into a residual as served and without one.
	private static func closedMatches(_ layers: [Qwen4ExpDecoderLayer], windows n: Int) throws -> Bool {
		for (i, l) in layers.enumerated() {
			guard let now = plansForTrace(l.mlp, rows: 4 * n) else { return false }
			var before = now
			before.front?.closing = nil
			let x = (MLXRandom.normal([1, 4 * n, 2048], key: MLXRandom.key(UInt64(0x5743_0000 + 64 * n + i))) * Float(i % 2 == 0 ? 0.25 : 4)).asType(.bfloat16)
			guard let want = wideExperts(l.mlp, x, plans: before), let got = wideExperts(l.mlp, x, plans: now) else { return false }
			let sink = Qwen4ExpSettledQ8.sink(for: want[0], size: MLXArray(Float(1)), one: i % 2 == 1, 0xD00 + i)
			try checkedEval([sink.hyper, sink.injection])
			guard let a = wideExperts(l.mlp, x, plans: before, sink: sink), let b = wideExperts(l.mlp, x, plans: now, sink: sink) else { return false }
			let equal = [(want[0], got[0]), (a[0], b[0])].map { ($0.view(dtype: .uint16) .== $1.view(dtype: .uint16)).all() }
			try checkedEval(equal)
			guard equal.allSatisfy({ $0.item(Bool.self) }) else { return false }
		}
		return true
	}
	private static func warmWideTraces(_ layers: [Qwen4ExpDecoderLayer], windows n: Int) throws -> Bool {
		for (i, l) in layers.enumerated() {
			let x = MLXRandom.normal([1, 4 * n, 2048], key: MLXRandom.key(UInt64(0x5757_0000 + 64 * n + i))).asType(.bfloat16)
			var first = l.wideExperts.run(l.mlp, x)
			if first == nil, l.wideExperts.traced(windows: n) {
				// A trace that declined while it was built replays that decline on every
				// round: rebuild it once here, at load, instead of serving unfused silently.
				l.wideExperts.reset(windows: n)
				first = l.wideExperts.run(l.mlp, x)
				FileHandle.standardError.write(Data(
					"[qwen4-wide-moe] W=\(4 * n) layer \(i): empty trace rebuilt, \(first == nil ? "still empty" : "serving")\n".utf8))
			}
			guard let out = first else { return false }
			try checkedEval(out)
			if Qwen4ExpWideGroupTail.absorbs(4 * n) {
				let sink = Qwen4ExpSettledQ8.sink(for: out[0], size: MLXArray(Float(1)), one: true, 0xC00 + i)
				try checkedEval([sink.hyper, sink.injection])
				guard let y = l.wideExperts.run(l.mlp, x, sink: sink) else { return false }
				try checkedEval(y)
			}
		}
		return true
	}
}
final class Qwen4ExpWideBlock: @unchecked Sendable {
	private let lock = NSLock()
	/// `kept`: the groups of `Qwen4ExpKept` the trace writes into.
	private struct Key: Hashable { let windows: Int, sink: Bool, kept: Int }
	private var compiled: [Key: @Sendable ([MLXArray]) -> [MLXArray]] = [:]
	/// `sink`: the residual the block's output goes into, where nothing else reads it.
	func run(_ block: Qwen35SparseMoeBlock, _ x: MLXArray, sink: Qwen4ExpSettledQ8.Sink? = nil) -> [MLXArray]? {
		let n = x.ndim == 3 ? x.dim(1) / 4 : 0
		guard n >= 6, Qwen4ExpPairExperts.wideIsServed(windows: n), Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled,
			SwitchGLUSortScope.minimumAssignments == nil || Qwen4ExpWideWindow.rows == 4 * n,
			!CBv2ForwardShapeObservation.isActive, x.shape == [1, 4 * n, 2048], x.dtype == .bfloat16
		else { return nil }
		var out = [MLXArray]()
		if let sink, sink.fits(4 * n) { out = trace(block, windows: n, sink: true)([x, sink.hyper, sink.injection]) }
		if out.count != 1 { out = trace(block, windows: n)([x]) }
		guard out.count == 1 else { return nil }
		Qwen4ExpPairExperts.wideServed += 1; return out
	}
	/// Drops the traces of one width, or of all. The other widths' selections did not change.
	func reset(windows n: Int? = nil) {
		lock.withLock { if let n { compiled = compiled.filter { $0.key.windows != n } } else { compiled = [:] } }
	}
	func traced(windows n: Int) -> Bool { lock.withLock { compiled[Key(windows: n, sink: false, kept: 0)] != nil } }
	private func trace(_ block: Qwen35SparseMoeBlock, windows n: Int, sink: Bool = false) -> @Sendable ([MLXArray]) -> [MLXArray] {
		lock.withLock {
			let key = Key(windows: n, sink: sink, kept: Qwen4ExpKept.open?.groups.rawValue ?? 0)
			if let f = compiled[key] { return f }
			let plans = Qwen4ExpPairExperts.plansForTrace(block, rows: 4 * n)
			nonisolated(unsafe) let body = compile(inputs: [], outputs: []) { [unowned block] (a: [MLXArray]) -> [MLXArray] in
				Qwen4ExpPairExperts.wideExperts(block, a[0], plans: plans, sink: a.count == 3 ? .init(hyper: a[1], injection: a[2]) : nil) ?? []
			}
			let r: @Sendable ([MLXArray]) -> [MLXArray] = { body($0) }; compiled[key] = r; return r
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
