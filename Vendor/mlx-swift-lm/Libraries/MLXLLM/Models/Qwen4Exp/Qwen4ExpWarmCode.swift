import Foundation
import MLX
import MLXLMCommon

/// A layer of a wide round runs some 25 other pipelines before it comes back to one, whose code is out of the GPU's instruction caches by then.
/// A launch of a few threadgroups of the same pipeline beside the work ahead of it brings the code in. It reads constant arrays and the weights,
/// long loops run once (`few`), and nobody reads what it writes. `DARKBLOOM_QWEN4_WARM_CODE=0`: none.
enum Qwen4ExpWarmCode {
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WARM_CODE")
	/// The widths whose mixers ask for their code ahead. `DARKBLOOM_QWEN4_WARM_MIXERS=0`: none, `=128`: that one. The switch by width is after
	/// `d50fd3ae` (Meganpark980320), whose rounds of 104 rows took longer with it.
	static let mixers: Set<Int> = {
		let asked: String = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WARM_MIXERS"] ?? "128"
		return enabled ? Set(asked.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }) : []
	}()
	/// Threadgroups of such a launch, one for every other core. The body has to run: a launch that returns at once brings nothing in.
	static let groups = 20
	/// Metal: `few` in such a launch, whose threadgroups are one SIMD group, for a kernel that serves with more of them. This signal costs the
	/// serving launch nothing; the number of threadgroups or counts in a buffer cost it 1 to 3 us.
	static let few = "const bool few = threads_per_threadgroup.x == 32u;\n"

	/// `still`, constant arrays, for a launch to be encoded behind those that make `made`. It has to be the last one of its phase: 20 threadgroups
	/// ahead of a product shift its threadgroups on the cores, which costs 8 to 25 us (kernel probe), where the same behind it save 5 to 7.
	static func behind(_ made: MLXArray, and others: [MLXArray] = [], _ still: [MLXArray]) -> [MLXArray] {
		// `depends` runs on the stream of its first input's maker.
		Array(depends(inputs: [made] + still, dependencies: [made] + others).dropFirst())
	}
	/// `x` for a reader that is encoded behind the launches that made `warm`. Those write nothing it reads, so that they ask for no barrier.
	static func ahead(_ x: MLXArray, _ warm: [MLXArray]) -> MLXArray { warm.isEmpty ? x : depends(input: x, dependencies: warm) }
}
