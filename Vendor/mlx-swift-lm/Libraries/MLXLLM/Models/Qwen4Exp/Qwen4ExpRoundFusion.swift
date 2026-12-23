// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXLMCommon

/// Check the actual dispatch pair before installing its replacement. All arrays,
/// including the factors used by later decisions, are compared by storage bits.
enum Qwen4ExpRoundFusion {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	static func enabled(_ name: String) -> Bool { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_" + name) }

	static func check(_ name: String, _ w: Int, _ body: () throws -> Bool) -> Bool {
		let ok: Bool = (try? withError { fault -> Bool in
			let same: Bool = try body()
			try fault.check()
			return same
		}) ?? false
		Qwen4ExpWideWindows.report("\(name) W=\(w)", ok ? "bit-exact, selected" : "kept original")
		return ok
	}

	static func normal(_ shape: [Int], _ seed: Int, _ scale: Float = 1) -> MLXArray {
		let values: MLXArray = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x6530_0000 + seed)))
		return (values * scale).asType(.bfloat16)
	}

	/// Sixteen SIMD groups still normalize sixteen heads. After the bf16 rounding,
	/// eight of them pick up 256 adjacent channels each for the rows pass.
	static func gatedRows(_ w: Int, steps: Int, kept: Bool = false) -> Launch? {
		guard let norm = Qwen4ExpGDNWideSplit.valuesSource,
			let pack: String = Qwen4ExpWideWindows.edited(Qwen4ExpSettledQ8.rowsSource, [
				("thread_position_in_grid.x, m = thread_position_in_grid.y",
				 "threadgroup_position_in_grid.y * 256u + local, m = threadgroup_position_in_grid.z"),
				("m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u)",
				 "as_type<uint4>(pair[local])"),
			]),
			let write: String = Qwen4ExpWideWindows.edited(norm, [
				("4 * lane) = result;", "4 * lane) = result;\n    heads[32u * simdgroup_index_in_threadgroup + lane] = result;")
			])
		else { return nil }
		let source: String = "threadgroup bfloat4 heads[512];\n{\n" + write + """

		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint local = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
		if (local >= 256u) return;
		const threadgroup uint4* pair = (const threadgroup uint4*)heads;
		\(pack)
		// At W=104 the last matrix tile also reads eight padded rows.
		if (m + uint(W) < uint(PAD)) {
		  const uint padBlock = (m + uint(W)) / 16u, padT = (m + uint(W)) % 16u;
		  *(device uint4*)(xp + (padBlock * G + g) * 1024u + (o / 4u) * 512u + padT * 32u + (o % 4u) * 8u) = uint4(0u);
		  if (o == 0u) gx[(padBlock * G + g) * 16u + padT] = 0.0f;
		  if (lane == 0u) wild[(m + uint(W)) * 16u + i] = 0;
		}
		"""
		let rows: Int = (w + 15) / 16 * 16
		let given: [String] = kept ? ["y"] : []
		let names: [String] = ["y", "xp", "gx", "lim", "sp", "wild"]
		let shapes: [[Int]] = [[1, w, 32, 128], [rows * 4096], [rows * 64], [rows * 128], [w, 512], [rows, 16]]
		let types: [DType] = [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .uint8]
		let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
			name: kept ? "qwen4_gdn_gated_rows_kept" : "qwen4_gdn_gated_rows", inputNames: ["yr", "zg", "nw", "eps"] + given,
			outputNames: Array(names.dropFirst(given.count)), source: source,
			header: Qwen4ExpGDNWideSplit.header, ensureRowContiguous: true, mutableInputs: given)
		return kernel.prepare(
			template: [("T", DType.bfloat16), ("K", 4096), ("W", w), ("R", 16), ("STEPS", steps), ("JOIN", 2), ("PAD", rows)],
			grid: (32, 32, w), threadGroup: (32, 16, 1),
			outputShapes: Array(shapes.dropFirst(given.count)), outputDTypes: Array(types.dropFirst(given.count)))
	}

	static func gatedMatches(_ w: Int, _ launch: Launch, values: Launch, rows: Launch, kept: Launch) throws -> Bool {
		let dims: [Int] = [1, w, 32, 128]
		for i in 0 ..< 4 {
			let scale: Float = [1, 0.001, 12, 0][i]
			let input: [MLXArray] = [
				normal(dims, i, scale), normal(dims, 16 + i, Float(i + 1)), normal([128], 32 + i), MLXArray([Float(1e-6)])]
			guard let y = values(input).first else { return false }
			let want: [MLXArray] = [y] + rows([y.reshaped(1, w, 4096)])
			var got: [MLXArray] = launch(input)
			guard got.count == 6 else { return false }
			// Only the live rows of lim are initialized or read in either graph.
			got[3] = got[3][0 ..< (w * 128)]
			var live: [MLXArray] = want
			live[3] = live[3][0 ..< (w * 128)]
			guard try Qwen4ExpWideWindows.bitEqual(live, got) else { return false }
			let memory: MLXArray = MLXArray.zeros(dims, dtype: .bfloat16)
			try checkedEval([memory])
			var owned: [MLXArray] = Qwen4ExpKept.launch(kept, input, into: memory, else: launch)
			guard owned.count == 6 else { return false }
			owned[3] = owned[3][0 ..< (w * 128)]
			guard try Qwen4ExpWideWindows.bitEqual(live, owned) else { return false }
		}
		return true
	}
}
