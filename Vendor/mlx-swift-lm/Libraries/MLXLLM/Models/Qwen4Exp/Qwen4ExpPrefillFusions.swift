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
    static let vecFlag = "DARKBLOOM_QWEN4_MOE_PREFILL_COMBINE_VEC"
    static let enabledByEnvironment = !qwen4Shot4Off(flag)
    static let vecEnabledByEnvironment = !qwen4Shot4Off(vecFlag)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedFlag = false
    nonisolated(unsafe) private static var vecSelected = false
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

    private static func launch(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1)
        let topK = weights.dim(1)
        if vecEnabledByEnvironment && lock.withLock({ vecSelected }) && hidden % 256 == 0
            && topK <= 32
        {
            return launchVec(
                sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
                sharedGate: sharedGate, sharedY: sharedY)
        }
        return launchScalar(
            sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
            sharedGate: sharedGate, sharedY: sharedY)
    }

    private static func launchScalar(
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

    private static func launchVec(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1)
        let tokens = weights.dim(0)
        let gridY = ((tokens + 3) / 4) * 4
        return vecKernel(
            [
                sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
                sharedY.reshaped([tokens, hidden]),
            ],
            template: [
                ("T", sortedOutputs.dtype), ("K", weights.dim(1)),
                ("H", hidden), ("T_COUNT", tokens),
            ],
            grid: (32, gridY, 1), threadGroup: (32, 4, 1),
            outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
    }

    /// Bit check against the two-launch path at T = 17, 128 and 512 (K = 8,
    /// H = 2048), three magnitudes. Also verifies vectorized combine, prefill
    /// 0-barrier MoE router, and low-TG QSA prefill indexer at load time.
    @discardableResult
    static func preCheck(hidden: Int = 2_048, topK: Int = 8) -> (checked: Int, failed: Int) {
        Qwen4ExpPrefillMoE.preCheckRouter()
        Qwen4ExpNativeIndexer.preCheckPrefill(dtype: .bfloat16)
        guard enabledByEnvironment, Qwen4ExpFusions.isEnabled,
            Qwen4WeightedExpertUnsort.isEnabled()
        else { return (0, 0) }
        var checked = 0
        var failed = 0
        var vecOk = vecEnabledByEnvironment && hidden % 256 == 0 && topK <= 32
        var timedProbes: [(MLXArray, MLXArray, MLXArray, MLXArray, MLXArray)] = []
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
                let got = launchScalar(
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
                if vecOk {
                    let gotVec = launchVec(
                        sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                        sharedGate: gate, sharedY: shared
                    ).reshaped([1, tokens, hidden])
                    eval(gotVec)
                    if qwen4Shot4Mismatches(gotVec, want) != 0 { vecOk = false }
                    if tokens == 512 {
                        timedProbes.append((sorted, inverse, weights, gate, shared))
                    }
                }
            }
        }
        let baseOk = checked > 0 && failed == 0
        var vecWins = false
        if baseOk && vecOk && timedProbes.count == 3 {
            vecWins = (try? Qwen4ExpKernelChoice.preferAlternative(
                "pfmoe combine uint4 vs scalar T=512", outputs: 1
            ) { alt, i in
                let p = timedProbes[i]
                return [alt
                    ? launchVec(
                        sortedOutputs: p.0, inverseOrder: p.1, weights: p.2,
                        sharedGate: p.3, sharedY: p.4)
                    : launchScalar(
                        sortedOutputs: p.0, inverseOrder: p.1, weights: p.2,
                        sharedGate: p.3, sharedY: p.4)]
            }) ?? false
        }
        lock.withLock {
            verifiedFlag = baseOk
            vecSelected = vecWins
        }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched, vec=\(vecWins ? "selected" : "kept scalar")"
                + (failed == 0 ? "" : " (keeps the two-launch path)"))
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

    /// 1 simdgroup per token, 4 tokens/TG, coalesced uint4 (8 x BF16) loads/stores
    /// and simd_shuffle broadcast of inverse_order/weights/gate (0 TG mem, 0 barriers).
    private static let vecKernel = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_vec",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            const uint token = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            if (token >= uint(T_COUNT)) {
                return;
            }
            const uint lane = thread_index_in_simdgroup;
            uint my_row = 0u;
            float my_w = 0.0f;
            if (lane < uint(K)) {
                const size_t assignment = size_t(token) * uint(K) + lane;
                my_row = uint(inverse_order[assignment]);
                my_w = float(weights[assignment]);
            }
            const ushort gate_bits = simd_shuffle(
                lane == 0u ? as_type<ushort>(Qwen4PrefillCombineSigmoid()(gate[token])) : ushort(0),
                ushort(0));
            const T s_gate = as_type<T>(gate_bits);

            constexpr uint CHUNKS = uint(H) / 256u;
            for (uint chunk = 0; chunk < CHUNKS; ++chunk) {
                const uint feat8 = chunk * 256u + lane * 8u;
                const uint4 sh_u = *((const device uint4*)(shared + size_t(token) * uint(H) + feat8));
                T acc[8];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 8; ++i) {
                    acc[i] = T(0);
                }
                _Pragma("clang loop unroll(full)")
                for (uint slot = 0; slot < uint(K); ++slot) {
                    const uint sr = simd_shuffle(my_row, ushort(slot));
                    const float wf = simd_shuffle(my_w, ushort(slot));
                    const uint4 so_u = *((const device uint4*)(
                        sorted_outputs + size_t(sr) * uint(H) + feat8));
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < 4; ++q) {
                        const ushort2 p = as_type<ushort2>(so_u[q]);
                        const T w0 = T(float(as_type<T>(p.x)) * wf);
                        const T w1 = T(float(as_type<T>(p.y)) * wf);
                        acc[2 * q] = acc[2 * q] + w0;
                        acc[2 * q + 1] = acc[2 * q + 1] + w1;
                    }
                }
                uint4 out_u;
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < 4; ++q) {
                    const ushort2 sp = as_type<ushort2>(sh_u[q]);
                    const T r0 = acc[2 * q] + (s_gate * as_type<T>(sp.x));
                    const T r1 = acc[2 * q + 1] + (s_gate * as_type<T>(sp.y));
                    out_u[q] = as_type<uint>(ushort2(as_type<ushort>(r0), as_type<ushort>(r1)));
                }
                *((device uint4*)(output + size_t(token) * uint(H) + feat8)) = out_u;
            }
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
