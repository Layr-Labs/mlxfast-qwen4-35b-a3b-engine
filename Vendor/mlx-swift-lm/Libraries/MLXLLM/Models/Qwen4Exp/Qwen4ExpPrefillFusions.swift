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
    nonisolated(unsafe) private static var useVec8Flag = false
    /// Set by `preCheck` only.
    static var verified: Bool { lock.withLock { verifiedFlag } }
    private static let vec8Mode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_COMBINE_VEC8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return raw == "force" ? "force" : "race"
    }()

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
        _ sortedOutputs: MLXArray, _ inverseOrder: MLXArray, _ weights: MLXArray,
        _ sharedGate: MLXArray, _ sharedY: MLXArray, vec8: Bool
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1)
        let tokens = weights.dim(0)
        let inputs = [
            sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
            sharedY.reshaped([tokens, hidden]),
        ]
        if vec8 {
            return vec8Kernel(
                inputs, template: [("T", sortedOutputs.dtype), ("K", weights.dim(1))],
                grid: (hidden / 8, tokens, 1), threadGroup: (32, 4, 1),
                outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
        }
        return kernel(
            inputs, template: [("T", sortedOutputs.dtype), ("K", weights.dim(1))],
            grid: (hidden, tokens, 1), threadGroup: (64, 4, 1),
            outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
    }

    private static func launch(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> MLXArray {
        let canVec8 = lock.withLock { useVec8Flag }
            && sortedOutputs.dim(1) % 256 == 0 && weights.dim(1) <= 32
        return launch(
            sortedOutputs, inverseOrder, weights, sharedGate, sharedY, vec8: canVec8)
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
        var vec8Ok = vec8Mode != "off" && hidden % 256 == 0 && topK <= 32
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
                    sorted, inverse, weights, gate, shared, vec8: false
                ).reshaped([1, tokens, hidden])
                let want = Qwen4ExpFusions.sharedExpertCombine(
                    weightedExpertUnsort(
                        sortedOutputs: sorted, inverseOrder: inverse, weights: weights
                    ).reshaped([1, tokens, hidden]), gate, shared)
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(got, want)
                checked += 1
                if qwen4Shot4Mismatches(got, want) != 0 { failed += 1 }
                if vec8Ok {
                    let gv8 = launch(
                        sorted, inverse, weights, gate, shared, vec8: true
                    ).reshaped([1, tokens, hidden])
                    eval(gv8)
                    if qwen4Shot4Mismatches(gv8, want) != 0
                        || qwen4Shot4Mismatches(gv8, got) != 0
                    { vec8Ok = false }
                }
            }
        }
        var chooseVec8 = false
        var vec8Note = "off"
        if failed == 0, vec8Ok {
            if vec8Mode == "force" {
                chooseVec8 = true
                vec8Note = "forced"
            } else {
                // 8 independent T=512 probes (~160 MB >> 48 MB SLC, cutoff=0.985).
                let probes = (0 ..< 8).map { i -> (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) in
                    let seed = UInt64(13_000 + i * 7), t = 512, a = t * topK
                    let so = qwen4Shot4Noise([a, hidden], seed: seed, scale: 1)
                    let io = argSort(MLXRandom.normal([a], key: MLXRandom.key(seed + 1))).asType(.uint32)
                    let wt = MLX.softmax(MLXRandom.normal([t, topK], key: MLXRandom.key(seed + 2)), axis: -1).asType(.bfloat16)
                    let gt = qwen4Shot4Noise([1, t, 1], seed: seed + 3, scale: 4)
                    let sh = qwen4Shot4Noise([1, t, hidden], seed: seed + 4, scale: 1)
                    eval(so, io, wt, gt, sh)
                    return (so, io, wt, gt, sh)
                }
                if let res = try? Qwen4ExpPrefillMoEAhead.coldRace(pairs: 12, cutoff: 0.985, run: { alt in
                    probes.map { p in launch(p.0, p.1, p.2, p.3, p.4, vec8: alt) }
                }) {
                    chooseVec8 = res.won
                    vec8Note = String(format: "vec8=%.4f->%@", res.ratio, res.won ? "vec8" : "scalar")
                }
            }
        }
        lock.withLock {
            verifiedFlag = checked > 0 && failed == 0
            useVec8Flag = chooseVec8
        }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched, \(vec8Note)"
                + (failed == 0 ? "" : " (keeps the two-launch path)"))
        return (checked, failed)
    }

    private static let vec8Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_vec8",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            const uint f8 = thread_position_in_grid.x * 8u;
            const uint t = thread_position_in_grid.y;
            const uint H = threads_per_grid.x * 8u;
            const uint lane = thread_index_in_simdgroup;
            const uint base = t * (uint)K;
            const uint sr0 = (lane < (uint)K) ? (uint)inverse_order[base + lane] : 0u;
            const float wt0 = (lane < (uint)K) ? (float)weights[base + lane] : 0.0f;
            const T sg = Qwen4PrefillCombineSigmoid()(gate[t]);
            vec<T, 8> acc = vec<T, 8>((T)0);
            if (K == 8) {
                #pragma clang loop unroll(disable)
                for (ushort s = 0; s < 8; s += 4) {
                    const uint4 v0 = *(const device uint4*)(sorted_outputs + size_t(simd_shuffle(sr0, s)) * H + f8);
                    const uint4 v1 = *(const device uint4*)(sorted_outputs + size_t(simd_shuffle(sr0, ushort(s + 1))) * H + f8);
                    const uint4 v2 = *(const device uint4*)(sorted_outputs + size_t(simd_shuffle(sr0, ushort(s + 2))) * H + f8);
                    const uint4 v3 = *(const device uint4*)(sorted_outputs + size_t(simd_shuffle(sr0, ushort(s + 3))) * H + f8);
                    const float w0 = simd_shuffle(wt0, s);
                    const float w1 = simd_shuffle(wt0, ushort(s + 1));
                    const float w2 = simd_shuffle(wt0, ushort(s + 2));
                    const float w3 = simd_shuffle(wt0, ushort(s + 3));
                    const vec<T, 8> b0 = as_type<vec<T, 8>>(v0), b1 = as_type<vec<T, 8>>(v1);
                    const vec<T, 8> b2 = as_type<vec<T, 8>>(v2), b3 = as_type<vec<T, 8>>(v3);
                    #pragma clang loop unroll(full)
                    for (ushort j = 0; j < 8; ++j) { const T wv = (T)((float)b0[j] * w0); acc[j] = acc[j] + wv; }
                    #pragma clang loop unroll(full)
                    for (ushort j = 0; j < 8; ++j) { const T wv = (T)((float)b1[j] * w1); acc[j] = acc[j] + wv; }
                    #pragma clang loop unroll(full)
                    for (ushort j = 0; j < 8; ++j) { const T wv = (T)((float)b2[j] * w2); acc[j] = acc[j] + wv; }
                    #pragma clang loop unroll(full)
                    for (ushort j = 0; j < 8; ++j) { const T wv = (T)((float)b3[j] * w3); acc[j] = acc[j] + wv; }
                }
            } else {
                #pragma clang loop unroll(disable)
                for (ushort s = 0; s < (ushort)K; ++s) {
                    const uint sr = simd_shuffle(sr0, s);
                    const float w = simd_shuffle(wt0, s);
                    const uint4 v = *(const device uint4*)(sorted_outputs + size_t(sr) * H + f8);
                    const vec<T, 8> bv = as_type<vec<T, 8>>(v);
                    #pragma clang loop unroll(full)
                    for (ushort j = 0; j < 8; ++j) {
                        const T wv = (T)((float)bv[j] * w);
                        acc[j] = acc[j] + wv;
                    }
                }
            }
            const uint4 sv = *(const device uint4*)(shared + size_t(t) * H + f8);
            const vec<T, 8> sbv = as_type<vec<T, 8>>(sv);
            vec<T, 8> o;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 8; ++j) {
                const T ws = sg * sbv[j];
                o[j] = acc[j] + ws;
            }
            *(device uint4*)(output + size_t(t) * H + f8) = as_type<uint4>(o);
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
