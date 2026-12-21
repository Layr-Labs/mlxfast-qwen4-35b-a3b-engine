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
    /// Vectorized (uint4/uint2) + TGP-cached metadata/sigmoid prefill combine.
    /// Kill: `DARKBLOOM_QWEN4_MOE_PREFILL_COMBINE_VEC=0`.
    static let vecFlag = "DARKBLOOM_QWEN4_MOE_PREFILL_COMBINE_VEC"
    static let vecEnabledByEnvironment = !qwen4Shot4Off(vecFlag)

    private struct VectorLaunchFailure: Error {}

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedFlag = false
    nonisolated(unsafe) private static var vecModeSelected = 0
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
        let mode = vecEnabledByEnvironment ? lock.withLock { vecModeSelected } : 0
        if mode != 0, sortedOutputs.dim(1) % 8 == 0, weights.dim(1) <= 32,
            let vector = launchVec(
                mode: mode,
                sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
                sharedGate: sharedGate, sharedY: sharedY)
        {
            return vector.reshaped(outputShape)
        }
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

    private static func launchVec(
        mode: Int,
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> MLXArray? {
        let hidden = sortedOutputs.dim(1)
        let tokens = weights.dim(0)
        let k = weights.dim(1)
        let inputs = [
            sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
            sharedY.reshaped([tokens, hidden]),
        ]
        if mode == 1 {
            // 1 TG per 2048-dim row (256 threads x 8 BF16 = 2048): 16B uint4 loads/stores,
            // 1 sigmoid + 8 metadata loads per token in TGP.
            let tx = 256
            let ty = 1
            let gx = ((hidden / 8) + tx - 1) / tx
            return vec8Kernel(
                inputs,
                template: [("T", sortedOutputs.dtype), ("K", k), ("TX", tx), ("TY", ty)],
                grid: (gx * tx, tokens, 1), threadGroup: (tx, ty, 1),
                outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16]).first
        } else if mode == 2 {
            // 4 tokens x 512 features per TG (64x4 threads, 16B uint4 loads/stores).
            let tx = 64
            let ty = 4
            let gx = ((hidden / 8) + tx - 1) / tx
            let gy = (tokens + ty - 1) / ty
            return vec8Kernel(
                inputs,
                template: [("T", sortedOutputs.dtype), ("K", k), ("TX", tx), ("TY", ty)],
                grid: (gx * tx, gy * ty, 1), threadGroup: (tx, ty, 1),
                outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16]).first
        } else {
            // 4 tokens x 256 features per TG (64x4 threads, 8B uint2 loads/stores).
            let tx = 64
            let ty = 4
            let gx = ((hidden / 4) + tx - 1) / tx
            let gy = (tokens + ty - 1) / ty
            return vec4Kernel(
                inputs,
                template: [("T", sortedOutputs.dtype), ("K", k), ("TX", tx), ("TY", ty)],
                grid: (gx * tx, gy * ty, 1), threadGroup: (tx, ty, 1),
                outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16]).first
        }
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
        let ok = checked > 0 && failed == 0
        lock.withLock {
            verifiedFlag = ok
            vecModeSelected = 0
        }
        var vecNote = ""
        if ok, vecEnabledByEnvironment, hidden % 8 == 0, topK <= 32 {
            // Strictly error-isolated 0-ULP check + 8-layer cold race (160 MiB >> 48 MiB SLC)
            // for vectorized TGP-cached combine; preserves incumbent on any fault or non-win.
            let vecRes: (Int, String) = (try? withError { fault -> (Int, String) in
                let candidates: [(Int, String)] = [(1, "v8_row"), (2, "v8_t4"), (3, "v4_t4")]
                var passing: [(Int, String)] = []
                for (mode, lbl) in candidates {
                    var modeOK = true
                    for (index, tokens) in [17, 128, 512].enumerated() {
                        for (m, magnitude) in [Float(0.05), 1, 30].enumerated() {
                            let seed = UInt64(12_000 + index * 10 + m)
                            let assignments = tokens * topK
                            let sorted = qwen4Shot4Noise([assignments, hidden], seed: seed, scale: magnitude)
                            let inverse = argSort(MLXRandom.normal([assignments], key: MLXRandom.key(seed + 1)))
                                .asType(.uint32)
                            let weights = MLX.softmax(
                                MLXRandom.normal([tokens, topK], key: MLXRandom.key(seed + 2)), axis: -1
                            ).asType(.bfloat16)
                            let gate = qwen4Shot4Noise([1, tokens, 1], seed: seed + 3, scale: 4)
                            let shared = qwen4Shot4Noise([1, tokens, hidden], seed: seed + 4, scale: magnitude)
                            let ref = launch(
                                sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                                sharedGate: gate, sharedY: shared)
                            guard let got = launchVec(
                                mode: mode,
                                sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                                sharedGate: gate, sharedY: shared)
                            else { throw VectorLaunchFailure() }
                            try fault.check()
                            CBv2DeferredHostFill.resolveBeforeEvaluation()
                            try checkedEval(ref, got)
                            if qwen4Shot4Mismatches(got, ref) != 0 {
                                modeOK = false
                                break
                            }
                        }
                        if !modeOK { break }
                    }
                    if modeOK { passing.append((mode, lbl)) }
                }
                guard !passing.isEmpty else { return (0, "; vec=mismatch") }
                // 8 independent 512-token layers: 8 * (16 + 2 + 2) = 160 MiB >> 48 MiB SLC.
                let coldLayers = 8
                let raceTokens = 512
                let raceAssign = raceTokens * topK
                var bankData: [(MLXArray, MLXArray, MLXArray, MLXArray, MLXArray)] = []
                bankData.reserveCapacity(coldLayers)
                for idx in 0 ..< coldLayers {
                    let seed = UInt64(12_400 + idx * 10)
                    let sorted = qwen4Shot4Noise([raceAssign, hidden], seed: seed, scale: 1.0)
                    let inverse = argSort(MLXRandom.normal([raceAssign], key: MLXRandom.key(seed + 1)))
                        .asType(.uint32)
                    let weights = MLX.softmax(
                        MLXRandom.normal([raceTokens, topK], key: MLXRandom.key(seed + 2)), axis: -1
                    ).asType(.bfloat16)
                    let gate = qwen4Shot4Noise([1, raceTokens, 1], seed: seed + 3, scale: 4)
                    let shared = qwen4Shot4Noise([1, raceTokens, hidden], seed: seed + 4, scale: 1.0)
                    try checkedEval(sorted, inverse, weights, gate, shared)
                    bankData.append((sorted, inverse, weights, gate, shared))
                }
                func runCold(_ mode: Int) throws -> [MLXArray] {
                    var outs: [MLXArray] = []
                    outs.reserveCapacity(coldLayers)
                    for b in bankData {
                        if mode == 0 {
                            outs.append(launch(
                                sortedOutputs: b.0, inverseOrder: b.1, weights: b.2,
                                sharedGate: b.3, sharedY: b.4))
                        } else {
                            guard let result = launchVec(
                                mode: mode,
                                sortedOutputs: b.0, inverseOrder: b.1, weights: b.2,
                                sharedGate: b.3, sharedY: b.4)
                            else { throw VectorLaunchFailure() }
                            outs.append(result)
                        }
                    }
                    return outs
                }
                var best = 0
                var parts: [String] = []
                for (mode, lbl) in passing {
                    let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                        try runCold(alt ? mode : best)
                    }
                    try fault.check()
                    parts.append("\(lbl)=" + String(format: "%.4f", r.ratio))
                    if r.won { best = mode }
                }
                let sel = passing.first(where: { $0.0 == best })?.1 ?? "scalar"
                return (best, "; vec:\(sel) (" + parts.joined(separator: ", ") + ")")
            }) ?? (0, "; vec=err")
            if vecRes.0 != 0 {
                lock.withLock { vecModeSelected = vecRes.0 }
            }
            vecNote = vecRes.1
        }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched"
                + (failed == 0 ? "" : " (keeps the two-launch path)") + vecNote)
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
        header: combineHeader,
        ensureRowContiguous: true)

    private static let combineHeader = """
        struct Qwen4PrefillCombineSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    private static let vec8Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_v8",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            threadgroup uint s_row[TY][K];
            threadgroup float s_w[TY][K];
            threadgroup T s_gate[TY];
            const uint lx = thread_position_in_threadgroup.x;
            const uint ly = thread_position_in_threadgroup.y;
            const uint token = threadgroup_position_in_grid.y * uint(TY) + ly;
            const uint M = uint(gate_shape[0]);
            const uint H = uint(sorted_outputs_shape[1]);
            if (token < M) {
                const uint assignment_base = token * uint(K);
                for (uint slot = lx; slot < uint(K); slot += uint(TX)) {
                    const uint assignment = assignment_base + slot;
                    s_row[ly][slot] = (uint)inverse_order[assignment];
                    s_w[ly][slot] = (float)weights[assignment];
                }
                if (lx == 0u) {
                    s_gate[ly] = Qwen4PrefillCombineSigmoid()(gate[token]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint feat = (threadgroup_position_in_grid.x * uint(TX) + lx) * 8u;
            if (token >= M || feat >= H) return;
            vec<T, 4> acc0 = vec<T, 4>((T)0);
            vec<T, 4> acc1 = vec<T, 4>((T)0);
            for (uint slot = 0u; slot < uint(K); ++slot) {
                const uint sorted_row = s_row[ly][slot];
                const float w_f = s_w[ly][slot];
                const uint4 pk = *(const device uint4*)(
                    sorted_outputs + (size_t)sorted_row * H + feat);
                const vec<T, 4> u0 = as_type<vec<T, 4>>(pk.xy);
                const vec<T, 4> u1 = as_type<vec<T, 4>>(pk.zw);
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    acc0[j] = acc0[j] + (T)((float)u0[j] * w_f);
                    acc1[j] = acc1[j] + (T)((float)u1[j] * w_f);
                }
            }
            const T s = s_gate[ly];
            const uint4 spk = *(const device uint4*)(shared + (size_t)token * H + feat);
            const vec<T, 4> sh0 = as_type<vec<T, 4>>(spk.xy);
            const vec<T, 4> sh1 = as_type<vec<T, 4>>(spk.zw);
            vec<T, 4> o0;
            vec<T, 4> o1;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                o0[j] = acc0[j] + (s * sh0[j]);
                o1[j] = acc1[j] + (s * sh1[j]);
            }
            *(device uint4*)(output + (size_t)token * H + feat) =
                uint4(as_type<uint2>(o0), as_type<uint2>(o1));
            """,
        header: combineHeader,
        ensureRowContiguous: true)

    private static let vec4Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_v4",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            threadgroup uint s_row[TY][K];
            threadgroup float s_w[TY][K];
            threadgroup T s_gate[TY];
            const uint lx = thread_position_in_threadgroup.x;
            const uint ly = thread_position_in_threadgroup.y;
            const uint token = threadgroup_position_in_grid.y * uint(TY) + ly;
            const uint M = uint(gate_shape[0]);
            const uint H = uint(sorted_outputs_shape[1]);
            if (token < M) {
                const uint assignment_base = token * uint(K);
                for (uint slot = lx; slot < uint(K); slot += uint(TX)) {
                    const uint assignment = assignment_base + slot;
                    s_row[ly][slot] = (uint)inverse_order[assignment];
                    s_w[ly][slot] = (float)weights[assignment];
                }
                if (lx == 0u) {
                    s_gate[ly] = Qwen4PrefillCombineSigmoid()(gate[token]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint feat = (threadgroup_position_in_grid.x * uint(TX) + lx) * 4u;
            if (token >= M || feat >= H) return;
            vec<T, 4> acc = vec<T, 4>((T)0);
            for (uint slot = 0u; slot < uint(K); ++slot) {
                const uint sorted_row = s_row[ly][slot];
                const float w_f = s_w[ly][slot];
                const uint2 pk = *(const device uint2*)(
                    sorted_outputs + (size_t)sorted_row * H + feat);
                const vec<T, 4> u = as_type<vec<T, 4>>(pk);
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    acc[j] = acc[j] + (T)((float)u[j] * w_f);
                }
            }
            const T s = s_gate[ly];
            const uint2 spk = *(const device uint2*)(shared + (size_t)token * H + feat);
            const vec<T, 4> sh = as_type<vec<T, 4>>(spk);
            vec<T, 4> out;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                out[j] = acc[j] + (s * sh[j]);
            }
            *(device uint2*)(output + (size_t)token * H + feat) = as_type<uint2>(out);
            """,
        header: combineHeader,
        ensureRowContiguous: true)
}
