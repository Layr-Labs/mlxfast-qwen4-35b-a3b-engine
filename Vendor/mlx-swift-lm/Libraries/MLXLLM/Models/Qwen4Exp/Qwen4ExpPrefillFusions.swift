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
    /// Set by `preCheck` only.
    static var verified: Bool { lock.withLock { verifiedFlag } }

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

    private static let vec4Mode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_COMBINE_V4"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        return ["0", "false", "off", "no"].contains(r) ? "off" : (r == "force" ? "force" : "race")
    }()
    nonisolated(unsafe) private static var vec4Selected = false

    private static func launch(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, forceVec4: Bool? = nil
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1), tokens = weights.dim(0), k = weights.dim(1)
        let useV4 = (forceVec4 ?? lock.withLock({ vec4Selected })) && k == 8 && hidden % 256 == 0
        let inputs = [
            sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
            sharedY.reshaped([tokens, hidden]),
        ]
        if useV4 {
            return kernelV4(
                inputs, template: [("T", sortedOutputs.dtype)],
                grid: (hidden / 4, tokens, 1), threadGroup: (64, 4, 1),
                outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
        }
        return kernel(
            inputs, template: [("T", sortedOutputs.dtype), ("K", k)],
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
        var checked = 0
        var failed = 0
        var vec4OK = true
        var vec4Note = "off"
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
                if vec4Mode != "off" {
                    let gotV4 = launch(
                        sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                        sharedGate: gate, sharedY: shared, forceVec4: true
                    ).reshaped([1, tokens, hidden])
                    eval(gotV4)
                    let mm = qwen4Shot4Mismatches(gotV4, want)
                    if mm != 0 { vec4OK = false; vec4Note = "mismatch(\(mm)@T\(tokens))" }
                }
            }
        }
        let okBase = checked > 0 && failed == 0
        var v4Win = false
        if okBase, vec4Mode != "off", vec4OK, hidden % 256 == 0, topK == 8 {
            if vec4Mode == "force" { v4Win = true; vec4Note = "forced" }
            else if let r = try? coldRaceV4(hidden: hidden) {
                v4Win = r.won; vec4Note = String(format: "%@ ratio=%.4f", r.won ? "selected" : "kept scalar", r.ratio)
            }
        }
        lock.withLock { verifiedFlag = okBase; vec4Selected = v4Win }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched, v4=\(vec4Note)"
                + (failed == 0 ? "" : " (keeps the two-launch path)"))
        return (checked, failed)
    }

    private static func coldRaceV4(hidden: Int) throws -> (won: Bool, ratio: Double) {
        let t = 512, n = 8, asgn = t * 8
        let bufs = (0 ..< n).map { i in
            let s = UInt64(13_000 + i * 10)
            return (
                qwen4Shot4Noise([asgn, hidden], seed: s, scale: 1),
                argSort(MLXRandom.normal([asgn], key: MLXRandom.key(s + 1))).asType(.uint32),
                MLX.softmax(MLXRandom.normal([t, 8], key: MLXRandom.key(s + 2)), axis: -1).asType(.bfloat16),
                qwen4Shot4Noise([1, t, 1], seed: s + 3, scale: 4),
                qwen4Shot4Noise([1, t, hidden], seed: s + 4, scale: 1)
            )
        }
        for b in bufs { eval(b.0, b.1, b.2, b.3, b.4) }
        return try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
            bufs.map { launch(sortedOutputs: $0.0, inverseOrder: $0.1, weights: $0.2, sharedGate: $0.3, sharedY: $0.4, forceVec4: alt) }
        }
    }

    private static let sigmoidHeader = """
        struct Qwen4PrefillCombineSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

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
        header: sigmoidHeader,
        ensureRowContiguous: true)

    private static let kernelV4 = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_v4",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            const uint H = threads_per_grid.x * 4u, f = thread_position_in_grid.x * 4u, token = thread_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup, ab = token * 8u;
            const uint sr = lane < 8u ? inverse_order[ab + lane] : 0u;
            const float wt = lane < 8u ? float(weights[ab + lane]) : 0.0f;
            vec<T, 4> acc = vec<T, 4>(T(0));
            #pragma clang loop unroll(full)
            for (uint slot = 0u; slot < 8u; ++slot) {
              const uint row = simd_shuffle(sr, ushort(slot));
              const float w = simd_shuffle(wt, ushort(slot));
              const vec<T, 4> x = *(const device vec<T, 4>*)(sorted_outputs + size_t(row) * H + f);
              #pragma clang loop unroll(full)
              for (int i = 0; i < 4; ++i) acc[i] = acc[i] + T(float(x[i]) * w);
            }
            const T s = Qwen4PrefillCombineSigmoid()(gate[token]);
            const vec<T, 4> sh = *(const device vec<T, 4>*)(shared + size_t(token) * H + f);
            vec<T, 4> out;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) { const T ws = s * sh[i]; out[i] = acc[i] + ws; }
            *(device vec<T, 4>*)(output + size_t(token) * H + f) = out;
            """,
        header: sigmoidHeader,
        ensureRowContiguous: true)
}
