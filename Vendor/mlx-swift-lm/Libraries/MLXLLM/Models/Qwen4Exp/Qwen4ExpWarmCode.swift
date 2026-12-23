import Foundation
import MLX

/// The code of a wide mixer's launches brought in a launch ahead (`Qwen4ExpHCFront.warmed`), as `Qwen4ExpSettledQ8.Warm` does it for the recurrence's
/// input. From `cb73d714-09bb-44fd-a247-c022137e1db1` (patternrecognition9-del), in the form of Meganpark980320's `8bca70e6`. A few threadgroups of the
/// pipeline that serves next run beside the launch ahead of it, on constant arrays. They store nothing and have outputs of size 0: with whole ones
/// their author's round took 6 ms more. At 128 rows alone: with one of 24 and 104 rows the second author's decode took 0.43 ms more.
/// `DARKBLOOM_QWEN4_WARM_MIXERS=0` or `DARKBLOOM_QWEN4_WARM_CODE=0`: none.
enum Qwen4ExpWarmCode {
	static let mixers: Set<Int> = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WARM_CODE") && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WARM_MIXERS") ? [128] : []
	/// Threadgroups of such a launch, one for every other core. The body has to run: a launch that returns at once brings nothing in.
	static let groups = 20
	/// Metal: `few` in such a launch, whose threadgroups are one SIMD group, for a kernel that serves with more of them.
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
