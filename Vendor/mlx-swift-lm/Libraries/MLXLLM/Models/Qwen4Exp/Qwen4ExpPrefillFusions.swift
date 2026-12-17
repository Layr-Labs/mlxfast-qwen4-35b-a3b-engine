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
    nonisolated(unsafe) private static var singleRowVerifiedFlag = false
    /// Set by `preCheck` only.
    static var verified: Bool { lock.withLock { verifiedFlag } }
    static var singleRowVerified: Bool { lock.withLock { singleRowVerifiedFlag } }

    /// Separately checked one-token eligibility path (`tokens == 1, K == 8`)
    /// for Layer 39's single-row routed MoE, preserving exact sequential 8-way
    /// BF16 combine + `sigmoid(gate) * shared`.
    static func applySingleRow(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, outputShape: [Int],
        probe: Bool = false
    ) -> MLXArray? {
        guard enabledByEnvironment, probe || singleRowVerified,
            Device.defaultDevice().deviceType == .gpu,
            sortedOutputs.ndim == 2, sortedOutputs.dtype == .bfloat16,
            sortedOutputs.dim(0) == 8, sortedOutputs.dim(1) % 64 == 0,
            inverseOrder.ndim == 1, inverseOrder.dtype == .uint32, inverseOrder.size == 8,
            weights.ndim == 2, weights.shape == [1, 8], weights.dtype == .bfloat16,
            sharedGate.dtype == .bfloat16, sharedGate.size == 1,
            sharedY.dtype == .bfloat16, sharedY.size == sortedOutputs.dim(1)
        else { return nil }
        let hidden = sortedOutputs.dim(1)
        return kernel(
            [
                sortedOutputs, inverseOrder, weights, sharedGate.reshaped([1]),
                sharedY.reshaped([1, hidden]),
            ],
            template: [("T", sortedOutputs.dtype), ("K", 8)],
            grid: (hidden, 1, 1), threadGroup: (64, 1, 1),
            outputShapes: [[1, hidden]], outputDTypes: [.bfloat16])[0].reshaped(outputShape)
    }

    /// `sortedOutputs [T*K, H]`, `inverseOrder [T*K]` uint32, `weights [T, K]`,
    /// `sharedGate` T values, `sharedY` T*H values, all BF16; nil where not covered.
    static func apply(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, outputShape: [Int]
    ) -> MLXArray? {
        guard enabledByEnvironment, verified,
            covers(
                sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
                sharedGate: sharedGate, sharedY: sharedY)
        else { return nil }
        return launch(
            sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
            sharedGate: sharedGate, sharedY: sharedY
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
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1)
        let tokens = weights.dim(0)
        return kernel(
            [
                sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
                sharedY.reshaped([tokens, hidden]),
            ],
            template: [("T", sortedOutputs.dtype), ("K", weights.dim(1))],
            grid: (hidden, tokens, 1), threadGroup: (64, 4, 1),
            outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
    }

    /// Bit check against the two-launch path at T = 17, 128 and 512 (K = 8,
    /// H = 2048), three magnitudes. One mismatch keeps today's path.
    @discardableResult
    static func preCheck(hidden: Int = 2_048, topK: Int = 8) -> (checked: Int, failed: Int) {
        guard enabledByEnvironment, Qwen4ExpFusions.isEnabled,
            Qwen4WeightedExpertUnsort.isEnabled()
        else { return (0, 0) }
        // Separately check the one-token combine path against the exact two-launch
        // BF16 arithmetic (slot-order weighted sum + sigmoid(gate) * shared).
        var singleOK = true
        for (m, magnitude) in [Float(0.05), 1, 30].enumerated() {
            let seed = UInt64(12_900 + m)
            let sorted = qwen4Shot4Noise([topK, hidden], seed: seed, scale: magnitude)
            let inverse = MLXArray((0 ..< topK).map { UInt32($0) })
            let weights = MLX.softmax(
                MLXRandom.normal([1, topK], key: MLXRandom.key(seed + 1)), axis: -1
            ).asType(.bfloat16)
            let gate = qwen4Shot4Noise([1, 1, 1], seed: seed + 2, scale: 4)
            let shared = qwen4Shot4Noise([1, 1, hidden], seed: seed + 3, scale: magnitude)
            guard
                let got = applySingleRow(
                    sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                    sharedGate: gate, sharedY: shared, outputShape: [1, 1, hidden], probe: true)
            else {
                singleOK = false
                break
            }
            var acc = MLXArray.zeros([1, 1, hidden], dtype: .bfloat16)
            for slot in 0 ..< topK {
                let row = sorted[slot ..< (slot + 1), 0...].reshaped([1, 1, hidden])
                let w = weights[0 ..< 1, slot ..< (slot + 1)].reshaped([1, 1, 1])
                let term = (row.asType(.float32) * w.asType(.float32)).asType(.bfloat16)
                acc = (acc + term).asType(.bfloat16)
            }
            let want = Qwen4ExpFusions.sharedExpertCombine(acc, gate, shared)
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(got, want)
            if qwen4Shot4Mismatches(got, want) != 0 {
                singleOK = false
                break
            }
        }
        lock.withLock { singleRowVerifiedFlag = singleOK }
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
            }
        }
        lock.withLock { verifiedFlag = checked > 0 && failed == 0 }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched"
                + (failed == 0 ? "" : " (keeps the two-launch path)")
                + ", single-row=\(singleOK ? "ok" : "off")")
        return (checked, failed)
    }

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
