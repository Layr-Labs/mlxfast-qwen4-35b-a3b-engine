// Copyright © 2026 Eigen Labs.

import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// A round's next large product finds its first codes in the shared cache: they are read beside a launch that computes much and reads little. A product
/// starts on all cores at once, and they all wait for memory then. One word of every 64 bytes, folded into numbers that nobody reads.
/// The layer of `CBv2PromptLead` goes without.
/// From submission 9fea0fb0-8292-4cf3-badf-86c8b6eb2980 (iwantaname21).
enum Qwen4ExpFetchAhead {
	/// Where: `recurrence`: the output's codes, beside the recurrence; `down`: the input's or query's, beside the attention mixer's down.
	enum Place { case recurrence, down }
	private struct Key: Hashable { let place: Place, rows: Int }
	/// `DARKBLOOM_QWEN4_<switch>=0`: that one off. The ones without `serves` run only with `=1`.
	private static let sizes: [(at: Key, kilobytes: Int, threads: Int, key: String, serves: Bool)] = [
		(Key(place: .recurrence, rows: 128), 3072, 2048, "FETCH_OUT_128", false),
		(Key(place: .recurrence, rows: 104), 5120, 2048, "FETCH_OUT_104", true),
		(Key(place: .down, rows: 24), 4096, 4096, "FETCH_DOWN_24", false),
	]
	private static let launches: [Key: MLXFast.MLXFastKernel.Launch] = {
		let kernel = MLXFast.metalKernel(
			name: "qwen4_fetch_ahead", inputNames: ["codes"], outputNames: ["fold"],
			source: """
const device uint* w = (const device uint*)codes;
uint x = 0u;
for (uint i = thread_position_in_grid.x; i < uint(READS); i += uint(THREADS)) x ^= w[i * 16u];
x = simd_xor(x);
if (thread_index_in_simdgroup == 0u) fold[thread_position_in_grid.x / 32u] = x;
""", ensureRowContiguous: false)
		var made = [Key: MLXFast.MLXFastKernel.Launch]()
		for size in sizes where size.serves ? Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_" + size.key) : Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_" + size.key] == "1" {
			made[size.at] = kernel.prepare(
				template: [("READS", size.kilobytes * 16), ("THREADS", size.threads)], grid: (size.threads, 1, 1), threadGroup: (32, 1, 1),
				outputShapes: [[size.threads / 32]], outputDTypes: [.uint32])
		}
		return made
	}()

	/// Set by a decoder layer around its attention mixer: the projection that reads what the mixer makes.
	struct Reader: @unchecked Sendable { let linear: Linear }
	@TaskLocal static var reader: Reader?

	/// `y`, with the first codes of `next` read beside the launch that made it.
	static func beside(_ y: MLXArray, _ place: Place, _ next: Linear? = reader?.linear) -> MLXArray {
		let at = Key(place: place, rows: y.dim(1))
		guard let next, !CBv2PromptLead.building, let launch = launches[at], let codes = Qwen4ExpSettledQ8.codes(next, rows: at.rows),
			let size = sizes.first(where: { $0.at == at }), codes.nbytes >= size.kilobytes * 1024 else { return y }
		// `depends` runs on the stream of its first input's maker.
		return depends(input: y, dependencies: launch([depends(inputs: [y, codes], dependencies: [y])[1]]))
	}

	/// For `Qwen4ExpFirstUse`.
	static func firstUse() -> [MLXArray] {
		let codes = MLXArray.zeros([(sizes.map(\.kilobytes).max() ?? 0) * 1024], dtype: .int8)
		return launches.values.flatMap { $0([codes]) }
	}
}
