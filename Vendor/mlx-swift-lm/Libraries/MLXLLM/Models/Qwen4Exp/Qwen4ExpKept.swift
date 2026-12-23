// Arrays of our own for the largest outputs of a wide round (104 and 128 rows): allocated and written once at load, then kept.
//
// From submissions d1c74287 and 977dcc56 (Meganpark980320), items 156 and 174 of their notes. A round writes 1.7 GB in about 4,000 arrays, and at most
// 19 MB of it has a reader still to come. The memory comes back only when the command buffer has ended, so most arrays were blocks nothing had been
// written to yet. The launches below get the array as an input that they write (`mutableInputs`); the statements that write are the same ones.
//
// Why no launch reads what a later one has written over it. MLX lets a writer wait for launches that only read its array inside one encoder, not across
// two. So every reader needs a path to the next writer on which each launch reads what the one before wrote; `depends` alone is no such step.
//   1. `cbv2ForwardResidual` alone opens the set, for the layers of one window but the last: what leaves the round is never one of these arrays.
//   2. The next norm reads the up projection's factors, that reads the closing's rows, that the product's sums: normed copy and sums.
//   3. The next norm reads the branch. The output projection (each part of it) and the experts' closing sum lead into it, and they alone read the stream
//      beside that norm. The stream after it is read by the mixer after, so there are two, taken in turn.
//   4. Scores and weights lead into the attention's output, that into the branch. The experts' two launches lead into their closing sum.
//   5. A round opens the set only when the last branch of the round before has been computed: all of the above lead into it.
// The table with files and lines is in the note of the submission. A NEW READER OF ONE OF THESE ARRAYS NEEDS SUCH A PATH; nothing reports a missing one.
//
// `DARKBLOOM_QWEN4_KEPT_ARRAYS=0` turns them off; `DARKBLOOM_QWEN4_KEPT_MIXERS=0` / `_TAIL=0` / `_ATTENTION=0` leaves that group out.
// `DARKBLOOM_QWEN4_KEPT_SPOIL`: see `CBv2KeptAttention.Spoil`. Load log: `[qwen4-kept]`.
import Cmlx
import Foundation
import MLX
import MLXLMCommon

final class Qwen4ExpKept: @unchecked Sendable {
	typealias Spoil = CBv2KeptAttention.Spoil
	struct Groups: OptionSet, Sendable {
		let rawValue: Int
		/// The mixers' two streams, the normed copy and their product's sums.
		static let mixers = Groups(rawValue: 1)
		/// The routed experts' rounded activations and products.
		static let tail = Groups(rawValue: 2)
		/// The attention's scores and weights.
		static let attention = Groups(rawValue: 4)
		static let all: [(group: Groups, name: String, key: String)] = [
			(.mixers, "mixers' streams and sums", "DARKBLOOM_QWEN4_KEPT_MIXERS"),
			(.tail, "experts' activations and products", "DARKBLOOM_QWEN4_KEPT_TAIL"),
			(.attention, "attention's scores and weights", "DARKBLOOM_QWEN4_KEPT_ATTENTION"),
		]
		static let wanted: Groups = all.reduce(into: []) { if Qwen4ExpPrefillMoE.flag($1.key) { $0.insert($1.group) } }
	}
	struct Mixer { let hidden: MLXArray, normed: MLXArray, sums: MLXArray, before: MLXArray }
	struct Tail { let rounded: MLXArray, products: MLXArray }

	static let enabled: Bool = CBv2KeptAttention.enabled
	static func wants(_ group: Groups) -> Bool { enabled && Groups.wanted.contains(group) }
	/// Set around one layer of a round.
	@TaskLocal static var open: Qwen4ExpKept?

	private static let lock = NSLock()
	nonisolated(unsafe) private static var served = [Int: Qwen4ExpKept]()

	let rows: Int
	private(set) var groups: Groups = []
	/// `large`: a mixer's normed copy, then the attention's scores or the experts' products. `small`: the sums, then the weights or the rounded activations.
	private let streams: [MLXArray], large: MLXArray, small: MLXArray
	private let normed: MLXArray, sums: MLXArray, rounded: MLXArray, products: MLXArray
	private let attended: CBv2KeptAttention?
	private var turn = 0, writes = 0, building = false, rounds = 0, refusals = 0
	private var last: MLXArray?

	/// `runs`: the sums' rows a node of a row, 1 where the two runs are joined, else 2.
	private init(rows w: Int, runs: Int) {
		rows = w
		streams = (0 ..< 2).map { _ in MLXArray.zeros([1, w, 8192], dtype: .bfloat16) }
		large = MLXArray.zeros([w * 32768], dtype: .bfloat16)
		small = MLXArray.zeros([w * 20480], dtype: .bfloat16)
		normed = large[0 ..< w * 8192].reshaped([1, w, 8192])
		products = large[0 ..< w * 16384].reshaped([8 * w, 2048])
		rounded = small[0 ..< (8 * w + 32) * 512].reshaped([8 * w + 32, 512])
		sums = small[0 ..< w * 2048 * runs].view(dtype: .float32).reshaped([w * 4 * runs, 256])
		attended = CBv2KeptAttention(rows: w, scores: large.view(dtype: .float32), weights: small.view(dtype: .float16))
	}
	private var memory: [MLXArray] { streams + [large, small] }

	/// nil for another width. Each call takes the other one of the two streams.
	func mixer(rows w: Int) -> Mixer? {
		guard w == rows, groups.contains(.mixers) else { return nil }
		turn ^= 1
		writes += 1
		return Mixer(hidden: streams[turn], normed: normed, sums: sums, before: streams[turn ^ 1])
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
	/// What the experts' trace holds of the set, 0: nothing.
	var tracedExperts: Int { (groups.contains(.tail) ? 1 : 0) + (Spoil.late ? 2 : 0) }

	static func written(_ arrays: [MLXArray], _ mark: MLXArray) -> [MLXArray] { CBv2KeptAttention.written(arrays, mark) }
	/// Debug: `y`, behind a launch that spoils what a mixer, an attention or the experts shared, once `y[0]` has been made from it.
	func spoiled(_ y: [MLXArray]) -> [MLXArray] { Spoil.late ? Spoil.behind(y, [large, small]) : y }

	// MARK: Serving

	/// The set for a round of `rows` rows, nil if there is none or the round before may still be running.
	static func round(rows w: Int) -> Qwen4ExpKept? {
		guard enabled, let own = lock.withLock({ served[w] }) else { return nil }
		own.rounds += 1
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
	func ended(_ branch: MLXArray) -> MLXArray {
		let out: MLXArray = Spoil.late ? Spoil.behind([branch], memory)[0] : branch
		last = out
		building = false
		return out
	}
	/// The 1st, 10th, 100th ... goes to the log.
	private func refused(_ why: String) -> Qwen4ExpKept? {
		refusals += 1
		if [1, 10, 100, 1000, 10000].contains(refusals) { Self.say("W=\(rows): \(refusals) of \(rounds) rounds without the arrays, \(why)") }
		return nil
	}

	// MARK: Load

	/// A mixer's outputs: the stream that goes on, the row for the layer's branch, the branch's four factors.
	typealias Out = (hidden: MLXArray, mixed: MLXArray, factors: MLXArray)

	/// `run`: mixer i on a stream with a pending branch and its factors. `experts`: layer i's branch from its second mixer's outputs.
	static func prepare(rows w: Int, runs: Int, layers: Int, run: (Int, Out) -> Out?, experts: (Int, Out) -> MLXArray?) {
		lock.withLock { served[w] = nil }
		guard enabled, layers > 1, !Groups.wanted.isEmpty else { return }
		func normal(_ shape: [Int], _ seed: Int) -> MLXArray {
			let x: MLXArray = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x4B45_0000 + 256 * seed + w)))
			return x.asType(.bfloat16)
		}
		let own = Qwen4ExpKept(rows: w, runs: runs), start: Out = (hidden: normal([1, w, 8192], 1), mixed: normal([1, w, 2048], 2), factors: normal([1, w, 4], 3))

		/// The outputs with and without the arrays, bit for bit; nil, or what went wrong. `first`: a trace is made here, so a write has to be counted.
		func fault(_ count: Int, _ what: String, first: Bool = true, _ outputs: (Int) -> [MLXArray]?) -> String? {
			var text = "a launch failed"
			let same: Bool? = try? withError { error -> Bool in
				for i in 0 ..< count {
					let writes = own.writes
					guard let old = outputs(i), let new = $open.withValue(own, operation: { outputs(i) }) else { return false }
					guard !first || own.writes != writes else { text = "no launch writes into them"; return false }
					// The new ones by themselves first: a round has no other form between its launches.
					try checkedEval(new)
					guard let bits = equal(old, new) else { text = "other shapes"; return false }
					try checkedEval([bits])
					try error.check()
					guard bits.item(Bool.self) else { text = "\(what) \(i) differs"; return false }
				}
				return true
			}
			return same == true ? nil : text
		}
		/// All layers in one evaluation, each on the outputs of the one before, as a round chains them.
		func chain() -> [MLXArray]? {
			var x = start, all = [MLXArray]()
			for i in 0 ..< 2 * layers {
				guard let y = run(i, x) else { return nil }
				x = y
				if i % 2 == 1 {
					guard let branch = experts(i / 2, y) else { return nil }
					x.mixed = branch
				}
				all += [x.mixed, x.factors]
			}
			return all + [x.hidden]
		}
		let views: [MLXArray] = [own.normed, own.sums, own.rounded, own.products] + (own.attended?.arrays ?? [])
		let first: [MLXArray] = own.memory + views + [start.hidden, start.mixed, start.factors]
		let room: Bool? = try? withError { error -> Bool in
			try checkedEval(first)
			try error.check()
			return true
		}
		guard room == true else { return say("W=\(w): not used, no room") }
		var good: Groups = []
		for (group, name, _) in Groups.all where Groups.wanted.contains(group) {
			own.groups = group
			let wrong: String?
			if group == .mixers {
				wrong = fault(2 * layers, "mixer") { i -> [MLXArray]? in run(i, start).map { [$0.hidden, $0.mixed, $0.factors] } }
			} else if group == .tail {
				wrong = fault(layers, "layer") { i -> [MLXArray]? in experts(i, start).map { [$0] } }
			} else {
				wrong = own.attended.map { $0.fault() } ?? "other sizes"
			}
			if wrong == nil { good.insert(group) }
			say("W=\(w): \(name) " + (wrong.map { "not used, " + $0 } ?? "bit-exact"))
		}
		own.groups = good
		guard !good.isEmpty else { return }
		if good != .attention, let wrong = fault(1, "the chain of layers", first: false, { _ in chain() }) { return say("W=\(w): not used, \(wrong)") }
		lock.withLock { served[w] = own }
		let size: Int = own.memory.reduce(0) { $0 + $1.nbytes }
		say("W=\(w): groups \(good.rawValue) serve, \(size >> 10) KB kept" + (Spoil.mode.isEmpty ? "" : ", spoil \(Spoil.mode)"))
	}

	private static func equal(_ a: [MLXArray], _ b: [MLXArray]) -> MLXArray? {
		guard a.count == b.count, zip(a, b).allSatisfy({ $0.shape == $1.shape && $0.dtype == $1.dtype }) else { return nil }
		let each: [MLXArray] = zip(a, b).map { x, y in
			let type: DType = x.dtype.size == 2 ? .uint16 : .uint32
			return arrayEqual(x.view(dtype: type), y.view(dtype: type))
		}
		return stacked(each).all()
	}
	private static func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-kept] \(text)\n".utf8)) }
}
