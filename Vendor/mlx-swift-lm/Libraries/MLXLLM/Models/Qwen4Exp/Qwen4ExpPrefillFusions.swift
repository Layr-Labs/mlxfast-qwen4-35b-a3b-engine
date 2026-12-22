import Foundation
import MLX
import MLXLMCommon

private func qwen4Shot4Off(_ key: String) -> Bool {
	let raw = Qwen4ExpEnvironment.snapshot[key]?
		.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	return ["0", "false", "off", "no"].contains(raw ?? "")
}

private func qwen4Shot4Log(_ message: String) {
	FileHandle.standardError.write(Data("[qwen4-shot4] \(message)\n".utf8))
}

/// Count of differing 16-bit words; -1 when shape or dtype differ.
private func qwen4Shot4Mismatches(_ got: MLXArray, _ want: MLXArray) -> Int {
	guard got.shape == want.shape, got.dtype == want.dtype, got.dtype.size == 2 else { return -1 }
	return notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
		.asType(.int32).sum().item(Int.self)
}

private func qwen4Shot4Noise(_ shape: [Int], seed: UInt64, scale: Float) -> MLXArray {
	(MLXRandom.normal(shape, key: MLXRandom.key(seed)) * scale).asType(.bfloat16)
}

/// `weightedExpertUnsort` and `Qwen4ExpFusions.sharedExpertCombine` in one
/// launch for prompt windows: the routed rows' slot-order BF16 weighted sum
/// read through the inverse permutation, then `+ sigmoid(gate) * shared`.
/// Removes one launch and the `[T, 2048]` intermediate per MoE block.
/// Kill: `DARKBLOOM_QWEN4_MOE_PREFILL_FUSED_COMBINE=0`.
enum Qwen4ExpMoEPrefillCombine {
	static let flag = "DARKBLOOM_QWEN4_MOE_PREFILL_FUSED_COMBINE"
	static let enabledByEnvironment = !qwen4Shot4Off(flag)

	private static let lock = NSLock()
	nonisolated(unsafe) private static var verifiedFlag = false
	nonisolated(unsafe) private static var useFour = false
	/// Set by `preCheck` only.
	static var verified: Bool { lock.withLock { verifiedFlag } }

	/// `sortedOutputs [T*K, H]`, `inverseOrder [T*K]` uint32, `weights [T, K]`,
	/// `sharedGate` T values, `sharedY` T*H values, all BF16; nil where not covered.
	static func apply(
		sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
		sharedGate: MLXArray, sharedY: MLXArray, outputShape: [Int]
	) -> MLXArray? {
		let state: (Bool, Bool) = lock.withLock { (verifiedFlag, useFour) }
		guard enabledByEnvironment, state.0,
			covers(
				sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
				sharedGate: sharedGate, sharedY: sharedY)
		else { return nil }
		return launch(
			sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
			sharedGate: sharedGate, sharedY: sharedY, four: state.1
		).reshaped(outputShape)
	}

	/// `weightedExpertUnsort`'s preconditions, plus the shared inputs.
	private static func covers(
		sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
		sharedGate: MLXArray, sharedY: MLXArray
	) -> Bool {
		guard Device.defaultDevice().deviceType == .gpu,
			ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
			sortedOutputs.ndim == 2, sortedOutputs.dtype == .bfloat16,
			sortedOutputs.dim(1) % 64 == 0,
			inverseOrder.ndim == 1, inverseOrder.dtype == .uint32,
			weights.ndim == 2, weights.dim(1) >= 1, weights.size >= 64,
			weights.dtype == .bfloat16,
			sortedOutputs.dim(0) == weights.size, inverseOrder.size == weights.size,
			sharedGate.dtype == .bfloat16, sharedGate.size == weights.dim(0),
			sharedY.dtype == .bfloat16, sharedY.size == weights.dim(0) * sortedOutputs.dim(1)
		else { return false }
		return true
	}

	private static func launch(
		sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
		sharedGate: MLXArray, sharedY: MLXArray, four: Bool = false
	) -> MLXArray {
		let hidden = sortedOutputs.dim(1)
		let tokens = weights.dim(0)
		let wide: Bool = four && hidden == 2048 && tokens == 512 && weights.dim(1) == 8
		return (wide ? fourKernel : kernel)(
			[
				sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
				sharedY.reshaped([tokens, hidden]),
			],
			template: [("T", sortedOutputs.dtype), ("K", weights.dim(1))],
			grid: (wide ? 512 : hidden, tokens, 1), threadGroup: wide ? (512, 1, 1) : (64, 4, 1),
			outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
	}

	/// Bit check against the two-launch path at T = 17, 128 and 512 (K = 8,
	/// H = 2048), three magnitudes. One mismatch keeps today's path.
	@discardableResult
	static func preCheck(hidden: Int = 2_048, topK: Int = 8) -> (checked: Int, failed: Int) {
		guard enabledByEnvironment, Qwen4ExpFusions.isEnabled,
			Qwen4WeightedExpertUnsort.isEnabled()
		else { return (0, 0) }
		var four = !qwen4Shot4Off("DARKBLOOM_QWEN4_MOE_PREFILL_COMBINE_FOUR")
			&& hidden == 2048 && topK == 8
		var checked = 0
		var failed = 0
		for (index, tokens) in [17, 128, 512].enumerated() {
			for (m, magnitude) in [Float(0.05), 1, 30].enumerated() {
				let seed = UInt64(12_000 + index * 10 + m)
				let assignments = tokens * topK
				let sorted = qwen4Shot4Noise([assignments, hidden], seed: seed, scale: magnitude)
				// A real permutation: the order of random keys.
				let inverse = argSort(MLXRandom.normal([assignments], key: MLXRandom.key(seed + 1)))
					.asType(.uint32)
				let weights = MLX.softmax(
					MLXRandom.normal([tokens, topK], key: MLXRandom.key(seed + 2)), axis: -1
				).asType(.bfloat16)
				let gate = qwen4Shot4Noise([1, tokens, 1], seed: seed + 3, scale: 4)
				let shared = qwen4Shot4Noise([1, tokens, hidden], seed: seed + 4, scale: magnitude)
				guard
					covers(
						sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
						sharedGate: gate, sharedY: shared)
				else { return (checked, checked) }
				let got = launch(
					sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
					sharedGate: gate, sharedY: shared
				).reshaped([1, tokens, hidden])
				let want = Qwen4ExpFusions.sharedExpertCombine(
					weightedExpertUnsort(
						sortedOutputs: sorted, inverseOrder: inverse, weights: weights
					).reshaped([1, tokens, hidden]), gate, shared)
				CBv2DeferredHostFill.resolveBeforeEvaluation()
				eval(got, want)
				checked += 1
				if qwen4Shot4Mismatches(got, want) != 0 { failed += 1 }
				if four, tokens == 512 {
					four = (try? withError { fault -> Bool in
						let wide: MLXArray = launch(
							sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
							sharedGate: gate, sharedY: shared, four: true
						).reshaped([1, tokens, hidden])
						try fault.check()
						try checkedEval(wide)
						try fault.check()
						return qwen4Shot4Mismatches(wide, got) == 0
					}) ?? false
				}
			}
		}
		let serves: Bool = four && checked == 9 && failed == 0
		lock.withLock {
			verifiedFlag = checked > 0 && failed == 0
			useFour = serves
		}
		qwen4Shot4Log("moe-prefill-combine four features, \(serves ? "same bits, serves" : "off")")
		qwen4Shot4Log(
			"moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched"
				+ (failed == 0 ? "" : " (keeps the two-launch path)"))
		return (checked, failed)
	}

	// iwantaname21 (98495755). Four adjacent features per thread. Keep the slot order and BF16 rounding of each term.
	// Compare all three magnitudes with the scalar launch at the only size served.
	private static let fourKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
		name: "qwen4_moe_prefill_unsort_combine_shared_four",
		inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
		outputNames: ["output"],
		source: """
const uint feature = thread_position_in_grid.x * 4u, width = threads_per_grid.x * 4u;
uint token = thread_position_in_grid.y;

vec<T, 4> accumulator = vec<T, 4>((T)0);
const uint assignment_base = token * (uint)K;
for (uint slot = 0; slot < (uint)K; ++slot) {
    const uint assignment = assignment_base + slot;
    const uint sorted_row = (uint)inverse_order[assignment];
    const float4 term = float4(*(const device vec<T, 4>*)(sorted_outputs + sorted_row * width + feature));
    const float by = (float)weights[assignment];
    const vec<T, 4> weighted = vec<T, 4>(term * by);
    accumulator = accumulator + weighted;
}
const T g = gate[token];
const T s = Qwen4PrefillCombineSigmoid()(g);
const vec<T, 4> weighted_shared = s * *(const device vec<T, 4>*)(shared + token * width + feature);
*(device vec<T, 4>*)(output + token * width + feature) = accumulator + weighted_shared;
""",
		header: """
struct Qwen4PrefillCombineSigmoid {
  template <typename U>
  U operator()(U x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
""",
		ensureRowContiguous: true)

	// Lines 1-13: `weighted_expert_unsort` (SwitchLayers.swift). Tail:
	// `qwen4_a3b_combine_shared_bf16_exact` (Qwen4ExpMoEDecodeFusions.swift).
	private static let kernel = MLXFast.metalKernel(
		name: "qwen4_moe_prefill_unsort_combine_shared",
		inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
		outputNames: ["output"],
		source: """
uint feature = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;

T accumulator = (T)0;
const uint assignment_base = token * (uint)K;
for (uint slot = 0; slot < (uint)K; ++slot) {
    const uint assignment = assignment_base + slot;
    const uint sorted_row = (uint)inverse_order[assignment];
    const T weighted = (T)(
        (float)sorted_outputs[sorted_row * threads_per_grid.x + feature]
        * (float)weights[assignment]);
    accumulator = accumulator + weighted;
}
const T g = gate[token];
const T s = Qwen4PrefillCombineSigmoid()(g);
const T weighted_shared = s * shared[token * threads_per_grid.x + feature];
output[token * threads_per_grid.x + feature] = accumulator + weighted_shared;
""",
		header: """
struct Qwen4PrefillCombineSigmoid {
  template <typename U>
  U operator()(U x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
""",
		ensureRowContiguous: true)
}
