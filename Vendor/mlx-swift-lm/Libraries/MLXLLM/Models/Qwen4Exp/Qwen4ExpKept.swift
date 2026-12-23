// Arrays of our own for the largest outputs of a wide round (104 and 128 rows): allocated and written once at load, then kept.
//
// A round of 128 rows writes 1.7 GB in about 4,000 arrays, and at most 19 MB of it has a reader still to come at any moment. The launches of a
// layer are done with an array long before its memory comes back, which happens when the command buffer has ended. So most of the round's arrays
// were blocks nothing had been written to yet. The launches below get the array as an input that they write (`mutableInputs`) and keep their
// other outputs; the statements that write are the same ones.
//
// Why no launch reads what a later one has written over it:
//   1. Only `cbv2ForwardResidual` opens the set (`round`), for the layers of one window of one request, built one after the other, and never for the
//      last layer: what leaves the round (its last stream, states, keys, values, logits) is never one of these arrays.
//   2. Each array has one writer a layer or mixer, and all its readers are launches of that same mixer or layer; the mixers' stream is read by
//      the next mixer as well, so it has two arrays, taken in turn.
//   3. Every reader has an output that the next writer of the array waits for: the next mixer's stream holds the branch, the branch the experts,
//      the experts the mixer's row, that row its closing, its product and its norm. MLX sets a barrier or a fence between a launch and one that reads
//      its output, so a chain of such pairs orders the reader before the writer. Inside an encoder it also sets one between a reader and a writer.
//      The attention's scores and weights are read by the launches that lead to its output alone, and that output is the branch.
//      The recurrence: its rows and z are read by the norm alone, the normed rows by the output projection, whose output is the branch. What a later round
//      reads stays in arrays of MLX's: the tape, the states, and q, k, v, a and b, which their lists fill in place in the product's array and whose rows the
//      convolution's replay takes.
//   4. A round starts with the set only when the last layer's branch of the round before has been computed (`last`), and that waits for all of them.
//      Otherwise, as for two requests in turn, it runs with arrays of its own as before.
//   5. The CPU never reads them, and MLX gives no memory away that has another owner: `Qwen4ExpKept` holds every array.
// So a launch may read one of these arrays only if its own output goes into the branch or its factors. A new reader for which that does not hold (one that
// only writes a state, say) would break point 3, and nothing would report it.
//
// By groups, each with a switch and a load check of its own (every mixer or layer by itself), then all groups that passed on the chain of all layers.
// `DARKBLOOM_QWEN4_KEPT_ARRAYS=0` turns all off, `DARKBLOOM_QWEN4_KEPT_MIXERS=0` / `_TAIL=0` / `_ATTENTION=0` / `_RECURRENCE=0` that group. Load log: `[qwen4-kept]`.
import Cmlx
import Foundation
import MLX
import MLXLMCommon

final class Qwen4ExpKept: @unchecked Sendable {
	struct Groups: OptionSet, Sendable {
		let rawValue: Int
		/// The mixers' two streams and their product's sums.
		static let mixers = Groups(rawValue: 1)
		/// The routed experts' last step: the rounded activations of a layer's slots and their products, which the closing sum reads.
		static let tail = Groups(rawValue: 2)
		/// The attention's scores and weights.
		static let attention = Groups(rawValue: 4)
		/// The recurrence's z, its rows and their norm.
		static let recurrence = Groups(rawValue: 8)

		static let all: [(group: Groups, name: String, key: String)] = [
			(.mixers, "mixers' streams and sums", "DARKBLOOM_QWEN4_KEPT_MIXERS"),
			(.tail, "experts' activations and products", "DARKBLOOM_QWEN4_KEPT_TAIL"),
			(.attention, "the attention's scores and weights", "DARKBLOOM_QWEN4_KEPT_ATTENTION"),
			(.recurrence, "the recurrence's z, rows and normed rows", "DARKBLOOM_QWEN4_KEPT_RECURRENCE"),
		]
		/// Those the switches allow.
		static let wanted: Groups = all.reduce(into: []) { if Qwen4ExpPrefillMoE.flag($1.key) { $0.insert($1.group) } }
	}

	/// What one mixer writes: the stream that goes on, its normed copy, the product's sums.
	struct Mixer {
		let hidden: MLXArray, normed: MLXArray, sums: MLXArray
	}

	static let enabled: Bool = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_KEPT_ARRAYS")
	/// What the last step of a layer's routed experts writes, for eight slots a row.
	struct Tail {
		let rounded: MLXArray, products: MLXArray
	}

	/// The product that gives the recurrence's z, z with its open outputs filled in, the recurrence's rows and the normed ones.
	struct Recurrence {
		let z: MLXArray, closed: MLXArray, values: MLXArray, normed: MLXArray
	}

	/// Set around one layer of a round.
	@TaskLocal static var open: Qwen4ExpKept?

	private static let lock = NSLock()
	nonisolated(unsafe) private static var served = [Int: Qwen4ExpKept]()

	let rows: Int
	/// Those in use: at load the ones under test, then the ones that passed.
	private(set) var groups: Groups = []
	/// The memory. `large` and `small` have several users whose lives follow each other: a mixer's readers are done before the layer's experts begin, for these
	/// begin with its row, and the experts' readers before the next mixer's norm, which waits for their branch. The attention stands where the experts do:
	/// it begins with its mixer's row, and the next norm waits for its output. The recurrence
	/// with its rows as well. z is written beside other launches, so that it and the normed rows have arrays of their own.
	private let streams: [MLXArray], large: MLXArray, small: MLXArray
	private let normed: MLXArray, sums: MLXArray
	private let rounded: MLXArray, products: MLXArray
	private let scores: MLXArray, weights: MLXArray, attended: CBv2KeptAttention?
	private let recurrent: Recurrence?  // its own three arrays only where the group is wanted
	private var turn = 0
	private var writes = 0
	private var building = false
	private var last: MLXArray?

	private init(rows w: Int) {
		rows = w
		streams = (0 ..< 2).map { _ in MLXArray.zeros([1, w, 8192], dtype: .bfloat16) }
		large = MLXArray.zeros([w * 32768], dtype: .bfloat16)
		small = MLXArray.zeros([w * 20480], dtype: .bfloat16)
		normed = large[0 ..< w * 8192].reshaped([1, w, 8192])
		products = large[0 ..< w * 16384].reshaped([8 * w, 2048])
		rounded = small[0 ..< (8 * w + 32) * 512].reshaped([8 * w + 32, 512])
		sums = small[0 ..< w * 4096].view(dtype: .float32).reshaped([w * 8, 256])  // two runs a node; behind joined ones half of it
		scores = large.view(dtype: .float32)
		weights = small.view(dtype: .float16)
		attended = CBv2KeptAttention(rows: w, scores: scores, weights: weights)
		recurrent = !Groups.wanted.contains(.recurrence) ? nil : Recurrence(
			z: MLXArray.zeros([1, w, 4096], dtype: .bfloat16),
			closed: MLXArray.zeros([1, w, 4096], dtype: .bfloat16), values: small[0 ..< w * 4096].reshaped([1, w, 32, 128]),
			normed: MLXArray.zeros([1, w, 32, 128], dtype: .bfloat16))
	}

	private var memory: [MLXArray] {
		let apart: [MLXArray] = recurrent.map { [$0.z, $0.closed, $0.normed] } ?? []
		return streams + [large, small] + apart
	}
	private var views: [MLXArray] {
		let rows: [MLXArray] = recurrent.map { [$0.values] } ?? [], other: [MLXArray] = attended?.arrays ?? []
		return [normed, sums, rounded, products, scores, weights] + rows + other
	}

	func holdsMixers(rows w: Int) -> Bool { w == rows && groups.contains(.mixers) }

	/// nil for another width. Each call takes the other one of the two streams, but for a mixer that leaves its own out (`Qwen4ExpLateResidual`): the
	/// next one still reads the stream before it.
	func mixer(rows w: Int, leaves: Bool = false) -> Mixer? {
		guard holdsMixers(rows: w) else { return nil }
		if !leaves { turn ^= 1 }
		writes += 1
		return Mixer(hidden: streams[turn], normed: normed, sums: sums)
	}

	func tail(rows w: Int) -> Tail? {
		guard w == rows, groups.contains(.tail) else { return nil }
		writes += 1
		return Tail(rounded: rounded, products: products)
	}

	func attention(rows w: Int) -> CBv2KeptAttention? {
		guard w == rows, groups.contains(.attention) else { return nil }
		writes += 1
		return attended
	}

	func recurrence(rows w: Int) -> Recurrence? {
		guard w == rows, groups.contains(.recurrence), let recurrent else { return nil }
		writes += 1
		return recurrent
	}

	/// Whether a width gets the set at load, for those who make their launches before.
	static func wants(_ group: Groups, rows w: Int) -> Bool { enabled && Groups.wanted.contains(group) && w >= 104 }

	/// `kept` with its large output in `memory`, or `plain` with an array of MLX's: the same outputs in the same order.
	static func launch(
		_ kept: MLXFast.MLXFastKernel.Launch?, _ inputs: [MLXArray], into memory: MLXArray?, else plain: MLXFast.MLXFastKernel.Launch
	) -> [MLXArray] {
		guard let kept, let memory else { return plain(inputs) }
		let others: [MLXArray] = kept(inputs + [memory])
		// A call that MLX refuses returns nothing. The error stands, so a check fails by it; its caller reads by index and needs arrays to get there.
		guard let mark = others.first else { return plain(inputs) }
		return written([memory], mark) + others
	}

	/// The arrays for those who read them: behind the launch that writes them, of which `mark` is an output. It stands first because `depends` runs on the
	/// stream of its first input, and an evaluated array names none: MLX then takes the thread's own default, a second stream, and every launch on both
	/// sides waits for the other's event (22 ms a decode on an M5 Max; found by the review of the first measurement).
	static func written(_ arrays: [MLXArray], _ mark: MLXArray) -> [MLXArray] {
		let all: [MLXArray] = depends(inputs: [mark] + arrays, dependencies: [mark])  // MLX wants more inputs than outputs
		return Array(all.dropFirst())
	}

	// MARK: Serving

	/// The set for a round of `rows` rows, nil if there is none or the round before may still be running.
	static func round(rows w: Int) -> Qwen4ExpKept? {
		guard enabled, let own = lock.withLock({ served[w] }) else { return nil }
		guard !own.building else { return own.refused("the round before was given up") }
		if let last = own.last {
			var done = false
			guard _mlx_array_is_available(&done, last.ctx) == 0, done else { return own.refused("the round before may still be running") }
		}
		own.last = nil
		own.building = true
		return own
	}

	/// The branch of the round's last layer, which waits for every launch that reads the set. A round that does not get here leaves the set closed.
	func ended(_ branch: MLXArray) {
		last = branch
		building = false
	}

	private var refusals = 0
	/// The first one alone goes to the log.
	private func refused(_ why: String) -> Qwen4ExpKept? {
		if refusals == 0 { Self.say("W=\(rows): a round without the arrays, \(why)") }
		refusals += 1
		return nil
	}

	// MARK: Load

	/// A mixer's outputs: the stream that goes on, the row for the layer's branch, the branch's four factors.
	typealias Out = (hidden: MLXArray, mixed: MLXArray, factors: MLXArray)

	/// `run`: mixer i on a stream with a pending branch and its factors. `experts`: layer i's branch from its second mixer's outputs. `recurrent`: the layers
	/// with a recurrence, `recurrence`: such a layer's branch from its first mixer's outputs, and what the step leaves for later rounds.
	static func prepare(
		rows w: Int, layers: Int, recurrent: [Int], run: (Int, Out) -> Out?,
		recurrence: (Int, Out) -> (branch: MLXArray, left: [MLXArray])?, experts: (Int, Out) -> MLXArray?
	) {
		lock.withLock { served[w] = nil }
		guard enabled, layers > 1, !Groups.wanted.isEmpty else { return }
		func normal(_ shape: [Int], _ seed: Int) -> MLXArray {
			let x: MLXArray = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x4B45_0000 + 256 * seed + w)))
			return x.asType(.bfloat16)
		}
		let own = Qwen4ExpKept(rows: w), start: Out = (hidden: normal([1, w, 8192], 1), mixed: normal([1, w, 2048], 2), factors: normal([1, w, 4], 3))

		/// The outputs with and without the arrays, bit for bit; nil, or what went wrong.
		func fault(_ count: Int, _ what: String, _ outputs: (Int) -> [MLXArray]?) -> String? {
			var text = "a launch failed"
			let same: Bool? = try? withError { error -> Bool in
				for i in 0 ..< count {
					let writes = own.writes
					guard let old = outputs(i), let new = $open.withValue(own, operation: { outputs(i) }) else { return false }
					guard own.writes != writes else { text = "no launch writes into them"; return false }
					// The new ones by themselves first: a round has no other form between its launches.
					try checkedEval(new)
					guard let bits = equal(old, new) else { return false }
					try checkedEval([bits])
					try error.check()
					guard bits.item(Bool.self) else { text = "\(what) \(i) differs"; return false }
				}
				return true
			}
			return same == true ? nil : text
		}
		/// The attention has a check of its own: it needs pages, not layers.
		func attended() -> String? {
			guard let given = own.attended else { return "other sizes" }
			return given.fault()
		}
		/// A recurrence's branch, then what it leaves behind, read only when a mixer, a layer's experts and another recurrence have written into the set:
		/// that is how a later round reads it.
		func stepped() -> String? {
			var text = "a launch failed"
			let same: Bool? = try? withError { error -> Bool in
				for (n, i) in recurrent.enumerated() {
					let writes = own.writes, next: Int = recurrent[(n + 1) % recurrent.count]
					guard let old = recurrence(i, start), let new = $open.withValue(own, operation: { recurrence(i, start) }) else { return false }
					guard own.writes != writes else { text = "no launch writes into them"; return false }
					try checkedEval([new.branch])
					let behind: [MLXArray]? = $open.withValue(own) { () -> [MLXArray]? in
						guard let mixed = run(2 * i + 1, start), let branch = experts(i, start), let step = recurrence(next, start) else { return nil }
						return [mixed.hidden, mixed.mixed, mixed.factors, branch, step.branch]
					}
					guard let behind else { return false }
					try checkedEval(behind)
					try checkedEval(new.left)
					guard let bits = equal([old.branch] + old.left, [new.branch] + new.left) else { return false }
					try checkedEval([bits])
					try error.check()
					guard bits.item(Bool.self) else { text = "recurrence \(i) differs"; return false }
				}
				return !recurrent.isEmpty
			}
			return same == true ? nil : text
		}
		/// All layers in one evaluation, each on the outputs of the one before, as a round chains them.
		func chain(late: Bool = false) -> [MLXArray]? {
			var x = start, all = [MLXArray]()
			for i in 0 ..< 2 * layers {
				let leaves: Bool = late && i % 2 == 1 && i + 1 < 2 * layers
				guard let y = Qwen4ExpLateResidual.$leaves.withValue(leaves, operation: { run(i, x) }) else { return nil }
				x = y
				if i % 2 == 0, own.groups.contains(.recurrence), recurrent.contains(i / 2) {
					guard let made = recurrence(i / 2, y) else { return nil }
					x.mixed = made.branch
				}
				if i % 2 == 1 {
					guard let branch = experts(i / 2, y) else { return nil }
					x.mixed = branch
				}
				all += [x.mixed, x.factors]
			}
			return all + [x.hidden]
		}
		/// Each layer's closing sum for a residual that lacks the branch before, against the one with it formed. The branch in question about as large
		/// as the residual, or half a step of it.
		func lateSums() -> String? {
			var text = "a launch failed"
			let same: Bool? = try? withError { error -> Bool in
				for i in 0 ..< layers {
					guard let plain = experts(i, start) else { return false }
					let size: MLXArray = sqrt(plain.asType(.float32).square().mean()) * Float(i % 2 == 0 ? 1 : 181)
					let hyper: MLXArray = contiguous((start.hidden.asType(.float32) * size).asType(.bfloat16))
					let before: MLXArray = contiguous((normal([1, w, 2048], 4 + i % 8).asType(.float32) * size).asType(.bfloat16))
					let gates: MLXArray = contiguous(start.factors[0..., .stride(by: -1), 0...])
					let formed: MLXArray = Qwen4ExpLateResidual.formed(hyper, before, gates)
					try checkedEval([hyper, before, gates, formed])
					let left: MLXArray = Qwen4ExpLateResidual.hold(hyper, before, gates)
					guard let old = experts(i, (hidden: formed, mixed: start.mixed, factors: start.factors)),
						let new = experts(i, (hidden: left, mixed: start.mixed, factors: start.factors)), let bits = equal([old], [new])
					else { return false }
					try checkedEval([bits])
					try error.check()
					guard bits.item(Bool.self) else { text = "the closing sum of layer \(i) differs"; return false }
				}
				return true
			}
			return same == true ? nil : text
		}
		let first: [MLXArray] = own.memory + own.views + [start.hidden, start.mixed, start.factors]
		let room: Bool? = try? withError { error -> Bool in
			try checkedEval(first)
			try error.check()
			return true
		}
		guard room == true else {
			say("W=\(w): not used, no room")
			return
		}
		var good: Groups = [], names = [String]()
		for (group, name, _) in Groups.all where Groups.wanted.contains(group) {
			own.groups = group
			let wrong: String?
			if group == .mixers {
				wrong = fault(2 * layers, "mixer") { i -> [MLXArray]? in run(i, start).map { [$0.hidden, $0.mixed, $0.factors] } }
			} else if group == .attention {
				wrong = attended()
			} else if group == .recurrence {
				own.groups = good.union(group)
				wrong = stepped()
			} else {
				wrong = fault(layers, "layer") { i -> [MLXArray]? in experts(i, start).map { [$0] } }
			}
			if let wrong { say("W=\(w): \(name) not used, \(wrong)"); continue }
			good.insert(group)
			let count: Int = group == .recurrence ? recurrent.count : layers
			let extent: String = group == .attention ? "alone and window behind window" : "on \(count) layers and their chain"
			names.append("\(name) in arrays of our own, bit-exact \(extent)")
		}
		own.groups = good
		guard !good.isEmpty else { return }
		if good != .attention, let wrong = fault(1, "the chain of layers", { _ in chain() }) { say("W=\(w): not used, \(wrong)"); return }
		if good.contains(.mixers), Qwen4ExpLateResidual.enabled {
			let since: Int = Qwen4ExpLateResidual.taken
			var wrong: String? = lateSums()
			if wrong == nil { wrong = fault(1, "the chain", { _ in chain(late: true) }) }
			Qwen4ExpLateResidual.decide(rows: w, wrong, since: since, count: layers - 1)
		}
		lock.withLock { served[w] = own }
		let size: Int = own.memory.reduce(0) { $0 + $1.nbytes }
		for name in names { say("W=\(w): \(name), serves") }
		say("W=\(w): \(size >> 10) KB kept")
	}

	static func equal(_ a: [MLXArray], _ b: [MLXArray]) -> MLXArray? {
		guard a.count == b.count, zip(a, b).allSatisfy({ $0.shape == $1.shape && $0.dtype == $1.dtype }) else { return nil }
		let each: [MLXArray] = zip(a, b).map { x, y in
			let type: DType = x.dtype.size == 2 ? .uint16 : .uint32
			return arrayEqual(x.view(dtype: type), y.view(dtype: type))
		}
		return stacked(each).all()
	}

	private static func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-kept] \(text)\n".utf8)) }
}
