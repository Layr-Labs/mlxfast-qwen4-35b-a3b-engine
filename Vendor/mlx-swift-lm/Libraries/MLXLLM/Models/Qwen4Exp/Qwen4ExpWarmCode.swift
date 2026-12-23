import Foundation
import MLX
import MLXLMCommon

/// From `dfcdd193` (patternrecognition9-del). A layer of a wide round runs some 25 other pipelines before it comes back to one, whose code is out of the GPU's instruction caches by then.
/// A launch of a few threadgroups of the same pipeline beside the work ahead of it brings the code in. It reads constant arrays and the weights,
/// long loops run once (`few`), and nobody reads what it writes. `DARKBLOOM_QWEN4_WARM_CODE=0`: none.
enum Qwen4ExpWarmCode {
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WARM_CODE")
	/// From `cb73d714` (patternrecognition9-del): the same for the mixers of a wide round (`Qwen4ExpHCFront.warmed`). These launches store nothing and have
	/// outputs of size 0; with whole ones their author's round took 6 ms more. The rows of the rounds that have them: 128. Inside one build on an M5 Max
	/// a decode of 128 rows took 0.18 ms less with them and one of 24 and 104 rows 0.43 ms more. `DARKBLOOM_QWEN4_WARM_MIXERS=0`: none, `=104`: both.
	static let mixers: Set<Int> = {
		guard enabled, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WARM_MIXERS") else { return [] }
		return Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WARM_MIXERS"] == "104" ? [104, 128] : [128]
	}()
	/// Threadgroups of such a launch, one for every other core. The body has to run: a launch that returns at once brings nothing in.
	static let groups = 20
	/// Metal: `few` in such a launch, whose threadgroups are one SIMD group, for a kernel that serves with more of them. This signal costs the
	/// serving launch nothing; the number of threadgroups or counts in a buffer cost it 1 to 3 us.
	static let few = "const bool few = threads_per_threadgroup.x == 32u;\n"

	/// `still`, constant arrays, for a launch to be encoded behind those that make `made` and `others`. It should be the last one of its phase: 20
	/// threadgroups ahead of a product shift that one's threadgroups on the cores, which costs more than the launch saves (`cb73d714`).
	static func behind(_ made: MLXArray, and others: [MLXArray] = [], _ still: [MLXArray]) -> [MLXArray] {
		// `depends` runs on the stream of its first input's maker.
		Array(depends(inputs: [made] + still, dependencies: [made] + others).dropFirst())
	}
	/// `x` for a reader that is encoded behind the launches that made `warm`. Those write nothing it reads, so that they ask for no barrier.
	static func ahead(_ x: MLXArray, _ warm: [MLXArray]) -> MLXArray { warm.isEmpty ? x : depends(input: x, dependencies: warm) }
}
