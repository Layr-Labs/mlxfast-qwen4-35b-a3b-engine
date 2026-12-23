import Foundation
import MLX
import MLXLMCommon

/// The code of a wide round's recurrence brought in a launch ahead, as `Qwen4ExpSettledQ8.Warm` does it for the recurrence's input and
/// `Qwen4ExpHCFront.Warm` for the mixers. From `79ff5be7-a256-449b-a740-6ad31b5c041d` (patternrecognition9-del). A few threadgroups of the pipeline that
/// serves next run beside the launch ahead of it, on constant arrays. Here they store nothing and have outputs of size 0.
enum Qwen4ExpWarmCode {
	/// The widths whose recurrence has it (`Qwen4ExpGDNWideSplit`). At 104 rows its author's gain is within the error.
	/// `DARKBLOOM_QWEN4_WARM_RECURRENCE=0` or `DARKBLOOM_QWEN4_WARM_CODE=0`: none, `DARKBLOOM_QWEN4_WARM_RECURRENCE=104,128`: both.
	static let recurrence: Set<Int> = {
		let asked: String = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WARM_RECURRENCE"] ?? "128"
		let widths: [Int] = asked.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
		return Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WARM_CODE") ? Set(widths) : []
	}()
	/// Threadgroups of such a launch, one for every other core. The body has to run: a launch that returns at once brings nothing in.
	static let groups = 20
	/// Metal: `few` in such a launch, whose threadgroups are one SIMD group, for a kernel that serves with more of them.
	static let few = "const bool few = threads_per_threadgroup.x == 32u;\n"

	/// `still`, constant arrays, for a launch to be encoded behind the one that makes `made`.
	static func behind(_ made: MLXArray, _ still: [MLXArray]) -> [MLXArray] {
		// `depends` runs on the stream of its first input's maker.
		Array(depends(inputs: [made] + still, dependencies: [made]).dropFirst())
	}
	/// `x` for a reader that is encoded behind the launches that made `warm`. Those write nothing it reads, so that they ask for no barrier.
	static func ahead(_ x: MLXArray, _ warm: [MLXArray]) -> MLXArray { warm.isEmpty ? x : depends(input: x, dependencies: warm) }
}
