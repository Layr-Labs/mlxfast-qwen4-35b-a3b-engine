// From submission 9fea0fb0 (`Qwen4ExpLateResidual`), on the arrays of `Qwen4ExpKept`.
//
// A round of 104 or 128 rows writes its residual, four streams of 2,048 values a row, once a mixer: twice a layer. The one behind the attention or the
// recurrence has two readers: the next layer's first mixer, and the experts' closing sum at the few outputs whose value it still has to choose. So that
// mixer leaves it out. The next one takes the residual before it with both branches and forms the two sums in the engine's order, each rounded; the
// closing sum forms the values it tests.
//
// The layer hands on an array that would hold the residual, made from the same three only if something reads it, so no reader has to know. The next mixer
// and the closing sum know it by identity. What reads the older residual later than before is the closing sum and the next layer's first norm: both lead
// to the stream after it, so the order that `Qwen4ExpKept` relies on covers them.
// Serves inside a round with those arrays alone, after a check at load. `DARKBLOOM_QWEN4_HC_LATE_RESIDUAL=0`: every mixer writes its own. Load log:
// `[qwen4-late-residual]`.
import Foundation
import MLX

enum Qwen4ExpLateResidual {
	struct Parts: @unchecked Sendable {
		/// The residual, not evaluated, and what it is made from.
		let made: MLXArray, hyper: MLXArray, branch: MLXArray, inject: MLXArray
	}
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_LATE_RESIDUAL")
	/// Set by a layer around its second mixer.
	@TaskLocal static var leaves = false
	private static let lock = NSLock()
	nonisolated(unsafe) private static var last: Parts?
	/// Layers whose next one takes the pending branch in its first mixer, inside the same arrays.
	nonisolated(unsafe) private static var layers = Set<Int>()
	nonisolated(unsafe) private static var serving = Set<Int>()
	/// Residuals that a next mixer formed.
	nonisolated(unsafe) private(set) static var taken = 0

	private static let injection = MLXFast.metalKernel(
		name: "qwen4_late_residual", inputNames: ["hyper", "branch", "inject"], outputNames: ["hidden"], source: """
const uint m = thread_position_in_grid.y, c = thread_position_in_grid.x * 4u, s = c >> 11u;
const bfloat4 weighted = *(const device bfloat4*)(branch + m * 2048u + (c & 2047u)) * inject[m * 4u + s];
*(device bfloat4*)(hidden + m * 8192u + c) = *(const device bfloat4*)(hyper + m * 8192u + c) + weighted;
""", header: "using namespace metal;\n", ensureRowContiguous: true)
	/// The residual itself, a launch that runs only if its result is read.
	static func formed(_ hyper: MLXArray, _ branch: MLXArray, _ inject: MLXArray) -> MLXArray {
		let w: Int = hyper.dim(1)
		let launch = injection.prepare(
			template: [], grid: (2048, w, 1), threadGroup: (256, 1, 1), outputShapes: [[1, w, 8192]], outputDTypes: [.bfloat16])
		return launch([hyper, branch, inject])[0]
	}

	/// The residual ahead of a per-layer embedding, which a round always forms: in `formed`'s launch where it was a product and a sum of whole streams.
	/// Serves where the check at load found the same bits. `DARKBLOOM_QWEN4_HC_AHEAD_IN_ONE=0`: the two launches.
	static func ahead(_ hyper: MLXArray, _ branch: MLXArray, _ inject: MLXArray) -> MLXArray? {
		let w: Int = hyper.ndim == 3 ? hyper.dim(1) : 0
		guard inOne.contains(w), Qwen4ExpWideWindow.rows == w, hyper.shape == [1, w, 8192], branch.shape == [1, w, 2048], inject.shape == [1, w, 4],
			hyper.dtype == .bfloat16, branch.dtype == .bfloat16, inject.dtype == .bfloat16 else { return nil }
		return formed(hyper, branch, inject)
	}
	/// Widths at which `ahead` serves. Written while a model loads.
	nonisolated(unsafe) private static var inOne = Set<Int>()
	static func checkAhead() {
		inOne = []
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_AHEAD_IN_ONE") else { return }
		for w in [24, 104, 128] {
			func normal(_ last: Int, _ k: Int) -> MLXArray { MLXRandom.normal([1, w, last], key: MLXRandom.key(UInt64(0x4c52_0000 + 32 * w + k))) }
			let same: Bool? = try? withError { error -> Bool in
				for (i, size) in [Float(0.25), 2.5, 0.02, 40].enumerated() {
					let hyper: MLXArray = contiguous((normal(8192, 3 * i) * size).asType(.bfloat16)), branch: MLXArray = contiguous((normal(2048, 3 * i + 1) * size).asType(.bfloat16))
					let inject: MLXArray = contiguous((sigmoid(normal(4, 3 * i + 2)) * Float(2)).asType(.bfloat16))
					try checkedEval([hyper, branch, inject])
					let want: MLXArray = Qwen4ExpGatedResidual.hyperInjectionGraph(branch: branch, hyper: hyper, injection: inject)
					guard try Qwen4ExpWideWindows.bitEqual([want], [formed(hyper, branch, inject)]) else { return false }
					try error.check()
				}
				return true
			}
			if same == true { inOne.insert(w) }
			FileHandle.standardError.write(Data("[qwen4-late-residual] W=\(w): ahead of the embedding in one launch \(same == true ? "bit-exact, serves" : "differs, not used")\n".utf8))
		}
	}

	/// What a mixer hands on in the place of the residual it leaves out.
	static func hold(_ hyper: MLXArray, _ branch: MLXArray, _ inject: MLXArray) -> MLXArray {
		let made: MLXArray = formed(hyper, branch, inject)
		lock.withLock { last = Parts(made: made, hyper: hyper, branch: branch, inject: inject) }
		return made
	}
	/// The parts of `residual` if it was left out, once.
	static func take(_ residual: MLXArray) -> Parts? {
		lock.withLock {
			guard let parts = last, parts.made === residual else { return nil }
			last = nil
			taken += 1
			return parts
		}
	}
	/// The sink of a branch that goes into `hyper`, which may have been left out.
	static func sink(hyper: MLXArray, injection: MLXArray) -> Qwen4ExpSettledQ8.Sink {
		let held: Parts? = lock.withLock { last }
		guard let held, held.made === hyper else { return .init(hyper: hyper, injection: injection) }
		return .init(hyper: held.hyper, injection: injection, before: (branch: held.branch, inject: held.inject))
	}
	static func may(_ layer: Int, rows: Int) -> Bool {
		guard enabled, rows >= 104, Qwen4ExpKept.open != nil else { return false }
		return lock.withLock { serving.contains(rows) && layers.contains(layer) }
	}

	// MARK: Load

	static func install(_ all: Set<Int>) { lock.withLock { (last, layers, serving) = (nil, all, []) } }

	/// `wrong`: what the check of a width found, nil if nothing. `count`: residuals the chain of all layers had to leave.
	static func decide(rows w: Int, _ wrong: String?, since: Int, count: Int) {
		let used: Int = taken - since
		let fault: String? = wrong ?? (used == count ? nil : "\(used) of \(count) left out")
		lock.withLock {
			last = nil
			if fault == nil { serving.insert(w) }
		}
		let text: String = fault.map { "not used, \($0)" } ?? "bit-exact on \(count) layers and their chain, serves"
		FileHandle.standardError.write(Data("[qwen4-late-residual] W=\(w): residuals left to the next mixer \(text)\n".utf8))
	}
}
