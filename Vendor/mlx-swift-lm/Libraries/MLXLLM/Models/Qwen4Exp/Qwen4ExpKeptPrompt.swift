// Arrays of our own for the large outputs at the start of a 512-row prompt: allocated and written once at load, then kept.
//
// A prompt begins with an empty pool, so each of its first outputs is new memory, and the host pays for it (about 17 us a MB, mostly for the residency
// set) while the GPU has nothing to do yet. By the third layer the first buffers have ended, blocks come back and the GPU is busy. So the embedded rows
// and the large outputs of the first two layers (13 arrays, 105 MB) go into arrays that exist already. The launches get the array as an input that they
// write (`mutableInputs`); the statements that write are the same ones.
//
// Why no launch reads what a later one has written over it:
//   1. An array is given out once a prompt (`take`), so within a prompt it has one writer and nothing writes over it.
//   2. The next prompt gets the set only when the factors of the third layer's second mixer in the prompt before have been computed (`last`). They wait
//      for that layer's first norm, which reads the second layer's whole outcome, so for every reader: a reader's output goes into the stream or
//      the branch, or it is a state that the same launch writes. Otherwise, as for two prompts at once, a prompt runs with arrays of its own as before.
//   3. What leaves the first two layers (stream, branch, factors, recurrent states) is never one of these arrays: they are other outputs, or copies.
//   4. The CPU never reads them, and MLX gives no memory away that has another owner: `Qwen4ExpKeptPrompt` holds every array.
//
// The load check runs the first three layers on two prompts in a row, the second from the states of the first, with and without the arrays, and
// compares stream, branch, factors and states bit for bit. `DARKBLOOM_QWEN4_KEPT_PROMPT=0`: off. Load log: `[qwen4-kept]`.
import Cmlx
import Foundation
import MLX
import MLXLMCommon

final class Qwen4ExpKeptPrompt: @unchecked Sendable {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	/// The launches with an array here, in the order of a prompt.
	enum Slot: Int, CaseIterable {
		case tableRows, embedded  // layer 0's input products by token, the embedded rows
		case stream, normed, gateUp, down  // layer 0: its second mixer's streams, its experts' products
		case gated, gatedNormed, convolved, firstNormed  // layer 1: the per-layer embedding, its first mixer's normed stream
		case input0, input1, input2  // layer 1: the recurrence's input products

		var shape: [Int] {
			let widths = Qwen4ExpPrefillDense.delayedWidths
			switch self {
			case .tableRows: return [512, 12352]
			case .embedded: return [512, 8192]
			case .stream, .normed, .gated, .gatedNormed, .convolved, .firstNormed: return [1, 512, 8192]
			case .gateUp: return [4096, 1, 512]
			case .down: return [4096, 1, 2048]
			case .input0: return [1, 256, widths[0]]
			case .input1: return [1, 256, widths[1]]
			case .input2: return [1, 256, widths[2]]
			}
		}
	}

	static let rows: Int = 512
	/// The layers that write into the set, and the one whose factors end it.
	static let layers: Int = 2
	static let enabled: Bool = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_KEPT_PROMPT")
	/// Set around the embedding and each of the first layers of a prompt.
	@TaskLocal static var open: Qwen4ExpKeptPrompt?

	private static let lock = NSLock()
	nonisolated(unsafe) private static var served: Qwen4ExpKeptPrompt?

	private let arrays: [MLXArray]
	private var taken = Set<Int>()
	private var launches = [Slot: Launch]()
	private var building = false
	private var last: MLXArray?
	private var refusals = 0

	private init() {
		arrays = Slot.allCases.map { MLXArray.zeros($0.shape, dtype: .bfloat16) }
	}

	/// The open set's array for this launch, nil without a set, for another shape or the second time in a prompt.
	static func take(_ slot: Slot, _ shape: [Int]) -> MLXArray? {
		guard let own = open, shape == slot.shape, own.taken.insert(slot.rawValue).inserted else { return nil }
		return own.arrays[slot.rawValue]
	}

	/// The launch of a slot, bound the first time.
	static func launch(_ slot: Slot, _ make: () -> Launch) -> Launch {
		guard let own = open else { return make() }
		if let bound = own.launches[slot] { return bound }
		let bound: Launch = make()
		own.launches[slot] = bound
		return bound
	}

	// MARK: Layer 0's rows by token

	/// `table.take(ids, axis: 0)` into the kept array: 512 rows of 12,352.
	static func rows(of table: MLXArray, _ ids: MLXArray) -> MLXArray? {
		guard open != nil, table.ndim == 2, table.dtype == .bfloat16, ids.dtype == .int32, ids.ndim == 1,
			let own = take(.tableRows, [ids.dim(0), table.dim(1)])
		else { return nil }
		let copy: Launch = launch(.tableRows) {
			copyRows.prepare(
				template: [("ROWS", table.dim(0)), ("QUADS", table.dim(1) / 4)], grid: (table.dim(1) / 4, ids.dim(0), 1), threadGroup: (256, 1, 1),
				outputShapes: [[1]], outputDTypes: [.uint32])
		}
		let mark: [MLXArray] = copy([ids, table, own])
		return Qwen4ExpKept.written([own], mark[0]).first
	}

	private static let copyRows = MLXFast.metalKernel(
		name: "qwen4_kept_table_rows", inputNames: ["ids", "table", "out"], outputNames: ["mark"],
		source: """
const uint x = thread_position_in_grid.x, t = thread_position_in_grid.y;
int row = ids[t];
if (row < 0) row += ROWS;
((device ushort4*)out)[size_t(t) * QUADS + x] = ((const device ushort4*)table)[size_t(row) * QUADS + x];
""",
		ensureRowContiguous: true, mutableInputs: ["out"])

	// MARK: Serving

	/// The set for a prompt, nil if there is none or the prompt before may still be running.
	static func begin() -> Qwen4ExpKeptPrompt? {
		guard enabled, let own = lock.withLock({ served }) else { return nil }
		return own.start() ? own : nil
	}

	private func start() -> Bool {
		guard !building else { return refused("the prompt before was given up") }
		if let last {
			var done = false
			guard _mlx_array_is_available(&done, last.ctx) == 0, done else { return refused("the prompt before may still be running") }
		}
		last = nil
		building = true
		taken.removeAll(keepingCapacity: true)
		return true
	}

	/// The factors of the third layer's second mixer. A prompt that does not get here leaves the set closed.
	func ended(_ factors: MLXArray) {
		last = factors
		building = false
	}

	/// The first one alone goes to the log.
	private func refused(_ why: String) -> Bool {
		if refusals == 0 { Self.say("a prompt without the arrays, \(why)") }
		refusals += 1
		return false
	}

	// MARK: Load

	static func prepare(_ model: Qwen4ExpTextModelInner, vocabulary: Int, spec: CBv2RecurrentStateSpec) {
		lock.withLock { served = nil }
		let count: Int = layers + 1
		guard enabled, model.layers.count > count, vocabulary > rows, model.layers[0 ..< count].allSatisfy({ $0.isLinear }),
			Device.defaultDevice().deviceType == .gpu
		else { return }
		let used: Set<Int> = Set((0 ..< count).flatMap { [$0, Qwen4ExpNGramGeometry.recurrentLayerIndex($0)] })
		let states = CBv2RecurrentStateSpec(layers: spec.layers.filter { used.contains($0.modelLayerIndex) })

		/// Two prompts in a row through the first three layers: what each leaves behind.
		func run(_ own: Qwen4ExpKeptPrompt?) throws -> [MLXArray]? {
			let request = try CBv2RecurrentRequestState(spec: states)
			var all = [MLXArray]()
			for prompt in 0 ..< 2 {
				let text: [Int32] = (0 ..< rows).map { Int32(($0 * 7919 + prompt * 104_729 + 11) % vocabulary) }
				let ids: MLXArray = MLXArray(text).reshaped(1, rows)
				if let own, !own.start() { return nil }
				let state = try request.bind()
				let embedded: MLXArray = $open.withValue(own) { model.embedAndTile(ids) }
				var residual: Qwen4ExpDecoderLayer.Residual = .hidden(embedded)
				for i in 0 ..< count {
					residual = $open.withValue(i < layers ? own : nil) {
						model.layers[i].cbv2ForwardDeferred(
							residual, inputIds: ids, modelLayerIndex: i, attentionCache: nil, recurrentState: [state], positionIds: nil)
					}
				}
				guard case .pending(let branch, let hyper, let factors) = residual else { return nil }
				own?.ended(factors)
				let left: [MLXArray] = try state.evaluate()
				let outputs: [MLXArray] = [branch, hyper, factors] + left
				try checkedEval(outputs)
				try state.commit()
				all += outputs
			}
			return all
		}
		let own = Qwen4ExpKeptPrompt()
		var text = "a launch failed"
		let same: Bool? = try? withError { error -> Bool in
			try checkedEval(own.arrays)
			try error.check()
			CBv2DeferredHostFill.resolveBeforeEvaluation()
			guard let old = try run(nil), let new = try run(own) else { return false }
			try error.check()
			guard !own.taken.isEmpty else { text = "no launch writes into them"; return false }
			guard let bits = Qwen4ExpKept.equal(old, new) else { text = "other shapes"; return false }
			try checkedEval([bits])
			try error.check()
			text = "a prompt differs"
			return bits.item(Bool.self)
		}
		Memory.clearCache()
		guard same == true else {
			say("prompt: not used, \(text)")
			return
		}
		lock.withLock { served = own }
		let size: Int = own.arrays.reduce(0) { $0 + $1.nbytes }
		say("prompt: \(own.taken.count) of \(own.arrays.count) outputs in arrays of our own (\(size >> 20) MB), bit-exact on two prompts in a row, serves")
	}

	private static func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-kept] \(text)\n".utf8)) }
}

/// Shared dependency and bit-equality helpers for `Qwen4ExpKeptPrompt` kept-array writes.
enum Qwen4ExpKept {
	static func written(_ arrays: [MLXArray], _ mark: MLXArray) -> [MLXArray] {
		let all: [MLXArray] = depends(inputs: [mark] + arrays, dependencies: [mark])
		return Array(all.dropFirst())
	}

	static func equal(_ a: [MLXArray], _ b: [MLXArray]) -> MLXArray? {
		guard a.count == b.count, zip(a, b).allSatisfy({ $0.shape == $1.shape && $0.dtype == $1.dtype }) else { return nil }
		let each: [MLXArray] = zip(a, b).map { x, y in
			let type: DType = x.dtype.size == 2 ? .uint16 : .uint32
			return arrayEqual(x.view(dtype: type), y.view(dtype: type))
		}
		return stacked(each).all()
	}
}
