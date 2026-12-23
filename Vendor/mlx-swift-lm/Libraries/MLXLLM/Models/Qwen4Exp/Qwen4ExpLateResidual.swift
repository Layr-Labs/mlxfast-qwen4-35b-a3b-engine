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
