// Copyright © 2026 Eigen Labs.
//
// The rounds of 104 and 128 rows write their residual, four streams of 2,048 values a row, once a mixer: twice a layer. The one behind the attention or
// the recurrence is read by the next layer's first mixer and by the experts' closing sum, there only at the few outputs in doubt. So that mixer leaves
// it out: the next one takes the residual before it with both branches and forms the two sums, in the engine's order with each rounding, and the closing
// sum forms the values it tests. The prompt pass does the same with its two mixers (`injectTwoThenProject`).
//
// Nothing depends on who reads it: the layer hands on an array that would hold the residual, made from the same three only if something asks for it.
// The next mixer knows it by identity.
// In a round that writes its arrays again (`Qwen4ExpRoundArrays`) what reads the older residual later than before is the closing sum and the next
// layer's first norm; the order there covers both.
// `DARKBLOOM_QWEN4_HC_LATE_RESIDUAL=0`: every mixer writes its own. Load log: `[qwen4-late-residual]`, `[qwen4-round-arrays]`.
import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpLateResidual {
	struct Parts: @unchecked Sendable {
		/// The residual, not evaluated.
		let made: MLXArray
		/// What it is made from.
		let hyper: MLXArray, branch: MLXArray, inject: MLXArray
	}
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_LATE_RESIDUAL")
	/// Set by a layer around its second mixer.
	@TaskLocal static var leaves = false
	private static let lock = NSLock()
	nonisolated(unsafe) private static var last: Parts?
	/// Layers whose successor takes the pending branch in its first mixer: not the last one, none before a per-layer embedding.
	nonisolated(unsafe) private static var layers = Set<Int>()
	nonisolated(unsafe) private static var expertsFail = Set<Int>(), expertsHeld = [Int: Set<Int>](), serving = Set<Int>(), count = 0
	/// Residuals that a next mixer formed.
	nonisolated(unsafe) private(set) static var taken = 0

	private static let injection = MLXFast.metalKernel(
		name: "qwen4_late_residual", inputNames: ["hyper", "branch", "inject"], outputNames: ["hidden"], source: """
const uint m = thread_position_in_grid.y, c = thread_position_in_grid.x * 4u, s = c >> 11u;
const bfloat4 weighted = *(const device bfloat4*)(branch + m * 2048u + (c & 2047u)) * inject[m * 4u + s];
*(device bfloat4*)(hidden + m * 8192u + c) = *(const device bfloat4*)(hyper + m * 8192u + c) + weighted;
""", header: "using namespace metal;\n", ensureRowContiguous: true)
	private static let launches = [24, 104, 128].map { w in
		(w, injection.prepare(template: [], grid: (2048, w, 1), threadGroup: (256, 1, 1), outputShapes: [[1, w, 8192]], outputDTypes: [.bfloat16]))
	}
	/// The residual itself, a launch that runs only if its result is read.
	static func formed(_ hyper: MLXArray, _ branch: MLXArray, _ inject: MLXArray) -> MLXArray {
		launches.first { $0.0 == hyper.dim(1) }!.1([hyper, branch, inject])[0]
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
	private static func checkAhead() {
		inOne = []
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_AHEAD_IN_ONE") else { return }
		for w in launches.map(\.0) {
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
	static func sink(hyper: MLXArray, injection: MLXArray) -> Qwen4ExpSettledQ8.Sink {
		let parts: Parts? = lock.withLock { last.flatMap { $0.made === hyper ? $0 : nil } }
		guard let parts else { return .init(hyper: hyper, injection: injection) }
		return .init(hyper: parts.hyper, injection: injection, before: (parts.branch, parts.inject))
	}
	static func may(_ layer: Int, rows: Int) -> Bool { serving.contains(rows) && layers.contains(layer) }

	// MARK: Load

	static func install(_ all: [Qwen4ExpDecoderLayer]) {
		lock.withLock { last = nil }
		(expertsFail, expertsHeld, serving, count) = ([], [:], [], all.count)
		layers = Set(all.indices.dropLast().filter { !all[$0 + 1].hasPLE && all[$0 + 1].ple == nil })
	}
	/// The experts' closing sum for a sink still to be formed against the one with it formed.
	static func checkExperts(_ l: Qwen4ExpDecoderLayer, _ x: MLXArray, _ y: [MLXArray], rows: Int, _ i: Int) throws {
		func normal(_ shape: [Int], _ k: Int) -> MLXArray { MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x1223_7700 + 8 * i + k))) }
		// The branch in question about as large as the residual, or half a step of it.
		let size: MLXArray = sqrt(y[0].asType(.float32).square().mean()) * Float(i % 2 == 0 ? 1 : 181)
		let hyper: MLXArray = contiguous((normal([1, rows, 8192], 0) * size).asType(.bfloat16)), branch: MLXArray = contiguous((normal([1, rows, 2048], 1) * size).asType(.bfloat16))
		let gates: MLXArray = contiguous((sigmoid(normal([1, rows, 4], 2)) * Float(2)).asType(.bfloat16)), mine: MLXArray = contiguous((sigmoid(normal([1, rows, 4], 3)) * Float(2)).asType(.bfloat16))
		guard let formed = Qwen4ExpHCFused.wideInjected(hyper: hyper, branch: branch, injection: gates) else { expertsFail.insert(rows); return }
		try checkedEval([formed, mine])
		guard let want = l.wideExperts.run(l.mlp, x, sink: .init(hyper: formed, injection: mine))?.first,
			let got = l.wideExperts.run(l.mlp, x, sink: .init(hyper: hyper, injection: mine, before: (branch, gates)))?.first,
			try Qwen4ExpWideWindows.bitEqual([want], [got]) else { expertsFail.insert(rows); return }
		expertsHeld[rows, default: []].insert(i)
	}
	/// Behind the checks of the mixers and the experts: from here on, at a width whose sum held on every layer.
	static func arm() {
		checkAhead()
		guard enabled else { return }
		for w in [104, 128] {
			let held: Int = expertsHeld[w]?.count ?? 0, experts: Bool = !expertsFail.contains(w) && held > 0 && held == count
			if experts { serving.insert(w) }
			FileHandle.standardError.write(Data("[qwen4-late-residual] W=\(w): the experts' closing sum \(experts ? "bit-exact on \(held) layers, serves" : "differs or was not checked on every layer (\(held) of \(count)), not used")\n".utf8))
		}
	}
	static func drop(_ w: Int) { serving.remove(w) }
}
