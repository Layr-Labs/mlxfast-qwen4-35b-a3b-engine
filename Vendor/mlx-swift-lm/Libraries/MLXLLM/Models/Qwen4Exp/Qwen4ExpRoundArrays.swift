// Copyright © 2026 Eigen Labs.
//
// The mixers' largest arrays in a wide round (104 and 128 rows) written again by its later layers.
//
// A round of 128 rows writes 1.7 GB, but a layer is done with an array long before its memory comes back, which happens when the command buffer has
// ended. So nearly every output went to memory that the caches had lost. Here the first launch of a round that makes such an array is the ordinary one,
// and the same launch of every later mixer gets that array as an input which it writes (`mutableInputs`). The statements that write are the same ones.
// The launches that take their large outputs as inputs are from d1c74287-5120-4238-9659-1276a1e9d8ea (Meganpark980320), which keeps its arrays from
// load on. Here none is made at load and none outlives its round: the set belongs to one call of `cbv2ForwardResidual`.
//
// Why no launch reads what a later one has written over it. MLX lets a launch wait for the writer of what it reads, also across command buffers. For
// one that writes what an earlier one has read, it does so inside an encoder only. So each array needs a chain of launches, each reading what the one
// before wrote, from every reader to the next writer:
//   stream    read by the next mixer's norm, by the list of the output or tail launch between them (its result is the branch) and at layer 1 by the
//             residual in front of the per-layer embedding. The two mixers of a layer have an array each, so the next writer of an array is the norm
//             two mixers on; it reads the stream the next norm wrote and the branch.
//   normed    read by its own mixer's product, injection, closing and up projection. The up projection reads what the others wrote. Its two outputs
//             lead to the branch and are the branch's factors, and the next norm, the next writer, reads both.
//   octets, sums  read by the same mixer's closing.
// The last layer has arrays of its own, so what leaves a round (stream, states, keys, values, logits) is never written again. A mixer that cannot use
// the set makes new arrays, and the set stays as it is: its next writer still reads what follows from all readers.
//
// `DARKBLOOM_QWEN4_ROUND_ARRAYS=0`: every launch makes its own arrays. Load log: `[qwen4-round-arrays]`.
import Foundation
import MLX
import MLXLMCommon

final class Qwen4ExpRoundArrays: @unchecked Sendable {
	typealias Launch = MLXFast.MLXFastKernel.Launch
	enum Slot: Hashable { case attentionStream, expertsStream, normed, octets, sums }

	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_ROUND_ARRAYS")
	/// The round of 128 rows was faster with separate arrays per layer. Set
	/// DARKBLOOM_QWEN4_ROUND_ARRAYS_128=1 to share these arrays there as in 261d9e02.
	private static let enabled128 = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUND_ARRAYS_128"] == "1"
	/// Reuse the routed tail's `rounded` and `yp` buffers across layers within a wide round.
	/// `DARKBLOOM_QWEN4_ROUND_TAIL=0`: off.
	static let tailEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_ROUND_TAIL")
	/// Set around the layers of a round but the last.
	@TaskLocal static var open: Qwen4ExpRoundArrays?
	/// The widths that passed the check at load. Written while a model loads, only read from then on.
	nonisolated(unsafe) private static var served = Set<Int>()
	nonisolated(unsafe) private static var tailServed = Set<Int>()

	/// A set for one round of `rows` rows, still empty.
	static func round(rows: Int) -> Qwen4ExpRoundArrays? {
		let m = served.contains(rows), t = tailServed.contains(rows)
		return (m || t) ? .init(allowsMixers: m, allowsTail: t) : nil
	}

	let allowsMixers: Bool
	let allowsTail: Bool
	init(allowsMixers: Bool = true, allowsTail: Bool = false) {
		self.allowsMixers = allowsMixers
		self.allowsTail = allowsTail
	}

	/// Behind the latest launch that wrote each.
	private var arrays = [Slot: MLXArray]()
	private var mixers: (attention: ObjectIdentifier, experts: ObjectIdentifier)?
	private var tailBuffers: (rounded: MLXArray, products: MLXArray)?
	/// Launches that wrote into an array of the set.
	private(set) var writes = 0
	private(set) var tailWrites = 0

	func takeTail() -> (rounded: MLXArray, products: MLXArray)? { tailBuffers }
	func storeTail(rounded: MLXArray, products: MLXArray, reused: Bool) {
		tailBuffers = (rounded, products)
		if reused { tailWrites += 1 }
	}

	/// Before each layer: its two mixers.
	func enter(_ attention: Qwen4ExpGatedResidual, _ experts: Qwen4ExpGatedResidual) {
		mixers = (ObjectIdentifier(attention), ObjectIdentifier(experts))
	}
	/// Where a mixer of the present layer leaves its stream. By its place in the layer, so never the array it reads.
	func stream(of mixer: Qwen4ExpGatedResidual) -> Slot? {
		guard allowsMixers, let mixers else { return nil }
		let id = ObjectIdentifier(mixer)
		return id == mixers.attention ? .attentionStream : id == mixers.experts ? .expertsStream : nil
	}

	func holds(_ slot: Slot) -> Bool { arrays[slot] != nil }

	/// The outputs of `first`. `large`: the places among them of the arrays `slots`, which `again` takes behind the inputs instead of making them.
	func write(_ slots: [Slot], at large: [Int], _ inputs: [MLXArray], first: Launch, again: Launch) -> [MLXArray] {
		let held: [MLXArray] = slots.compactMap { arrays[$0] }
		guard held.count == slots.count else {
			let made: [MLXArray] = first(inputs)
			for (slot, place) in zip(slots, large) where place < made.count { arrays[slot] = made[place] }
			return made
		}
		let small: [MLXArray] = again(inputs + held)
		guard let mark = small.first else { return [] }
		// `mark` goes first: `depends` runs on the stream of its first input.
		let written: [MLXArray] = depends(inputs: [mark] + held, dependencies: [mark])
		guard written.count == held.count + 1 else { return [] }
		var all: [MLXArray] = small
		for (i, place) in large.enumerated() {
			arrays[slots[i]] = written[i + 1]
			all.insert(written[i + 1], at: place)
		}
		writes += 1
		return all
	}

	// MARK: Load

	/// On all layers but the last: every launch on given rows into arrays that hold another input's results, then all in a chain as in a round, against the
	/// launches with arrays of their own.
	static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
		served = []
		tailServed = []
		guard enabled, layers.count > 2, Device.defaultDevice().deviceType == .gpu else { return }
		let used = Array(layers.dropLast())
		for w in CBv2CopiedWide.widths.sorted() where Qwen4ExpHCFront.widths.contains(w) && (w != 128 || enabled128) {
			if agree("W=\(w) mixers' streams, normed copy and sums", "\(2 * used.count) mixers", { try mixersDiffer(used, w) }) { served.insert(w) }
		}
		if tailEnabled {
			for w in CBv2CopiedWide.widths.sorted() where Qwen4ExpAccelFront.widths.contains(w) {
				if agree("W=\(w) routed tail rounded and products", "\(used.count) layers", { try tailDiffer(used, w) }) { tailServed.insert(w) }
			}
		}
	}

	/// `differ`: what is wrong, or nil.
	private static func agree(_ what: String, _ number: String, _ differ: () throws -> String?) -> Bool {
		var fault: String? = "a launch failed"
		try? withError { error in
			let found: String? = try differ()
			try error.check()
			fault = found
		}
		let text: String = fault.map { "not used, \($0)" } ?? "bit-exact on \(number) and their chain, serves"
		FileHandle.standardError.write(Data("[qwen4-round-arrays] \(what): \(text)\n".utf8))
		return fault == nil
	}

	private typealias Values = (hyper: MLXArray, branch: MLXArray, factors: MLXArray)

	private static func values(_ w: Int, _ seed: Int) throws -> Values {
		func normal(_ last: Int, _ i: Int) -> MLXArray {
			let x: MLXArray = MLXRandom.normal([1, w, last], key: MLXRandom.key(UInt64(0x5241_0000 + 16 * w + 4 * seed + i)))
			return x.asType(.bfloat16)
		}
		let v: Values = (normal(8192, 0), normal(2048, 1), normal(4, 2))
		try checkedEval([v.hyper, v.branch, v.factors])
		return v
	}
	private static func same(_ a: [MLXArray], _ b: [MLXArray]) throws -> Bool {
		guard a.count == b.count, !a.isEmpty else { return false }
		let each: [MLXArray] = zip(a, b).map { arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16)) }
		let all: MLXArray = stacked(each).all()
		try checkedEval([all])
		return all.item(Bool.self)
	}
	private static func mixer(_ m: Qwen4ExpGatedResidual, _ v: Values, _ set: Qwen4ExpRoundArrays?) -> Values? {
		$open.withValue(set) { Qwen4ExpHCFused.applyWide(m, hyper: v.hyper, pending: (v.branch, v.factors)).map { ($0.0, $0.1, $0.2) } }
	}
	/// The mixers in a row, each on the outputs of the one before. The last stream behind all.
	private static func chain(_ used: [Qwen4ExpDecoderLayer], _ x: Values, _ set: Qwen4ExpRoundArrays?) -> [MLXArray]? {
		var v = x, all = [MLXArray]()
		for l in used {
			set?.enter(l.attnHyperConnection, l.mlpHyperConnection)
			for m in [l.attnHyperConnection, l.mlpHyperConnection] {
				guard let y = mixer(m, v, set) else { return nil }
				v = y
				all += [v.branch, v.factors]
			}
		}
		return all + [v.hyper]
	}

	private static func mixersDiffer(_ used: [Qwen4ExpDecoderLayer], _ w: Int) throws -> String? {
		let x = try values(w, 0), other = try values(w, 1)
		func all(_ v: Values) -> [MLXArray] { [v.hyper, v.branch, v.factors] }
		for l in used {
			for m in [l.attnHyperConnection, l.mlpHyperConnection] {
				let set = Qwen4ExpRoundArrays()
				set.enter(l.attnHyperConnection, l.mlpHyperConnection)
				guard let old = mixer(m, x, nil), let before = mixer(m, other, set) else { return "a mixer has no launch" }
				try checkedEval(all(before))
				guard let new = mixer(m, x, set) else { return "a mixer has no launch" }
				guard set.writes == 2 else { return "the front of the mixers has another form" }
				guard try same(all(old), all(new)) else { return "a mixer differs" }
			}
		}
		let set = Qwen4ExpRoundArrays()
		guard let old = chain(used, x, nil), let new = chain(used, x, set) else { return "a mixer has no launch" }
		// Every norm but the first two, which make a stream each, and every product but the first.
		guard set.writes == 4 * used.count - 3 else { return "the chain made \(set.writes) such writes" }
		// By themselves, as in a round.
		try checkedEval(new)
		return try same(old, new) ? nil : "the chain of mixers differs"
	}

	private static func tailDiffer(_ used: [Qwen4ExpDecoderLayer], _ w: Int) throws -> String? {
		let x = try values(w, 2), other = try values(w, 3)
		func runLayer(_ l: Qwen4ExpDecoderLayer, _ v: Values, _ set: Qwen4ExpRoundArrays?) -> MLXArray? {
			$open.withValue(set) { l.wideExperts.run(l.mlp, v.branch, sink: .init(hyper: v.hyper, injection: v.factors))?.first }
		}
		for l in used {
			let set = Qwen4ExpRoundArrays(allowsMixers: false, allowsTail: true)
			guard let old = runLayer(l, x, nil), let before = runLayer(l, other, set) else { return "a layer has no wide tail launch" }
			try checkedEval([before])
			guard let new = runLayer(l, x, set) else { return "a layer has no reused tail launch" }
			guard set.tailWrites == 1 else { return "the routed tail did not reuse its arrays" }
			guard try same([old], [new]) else { return "a layer's routed tail differs" }
		}
		let set = Qwen4ExpRoundArrays(allowsMixers: false, allowsTail: true)
		var oldChain = [MLXArray](), newChain = [MLXArray]()
		var vOld = x, vNew = x
		for l in used {
			guard let yo = runLayer(l, vOld, nil), let yn = runLayer(l, vNew, set) else { return "chain layer missing launch" }
			oldChain.append(yo); newChain.append(yn)
			vOld = (vOld.hyper, yo, vOld.factors)
			vNew = (vNew.hyper, yn, vNew.factors)
		}
		guard set.tailWrites == used.count - 1 else { return "the chain made \(set.tailWrites) tail reuses" }
		try checkedEval(oldChain + newChain)
		return try same(oldChain, newChain) ? nil : "the chain of routed tails differs"
	}
}
