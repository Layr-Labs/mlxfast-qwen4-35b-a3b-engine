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
/// Vectorized to 4 BF16 elements (`vec<T, 4>`) per thread by default (0-ULP
/// identical per-element reduction order, 4x fewer threads, 64-bit coalesced
/// loads/stores).
/// Kill: `DARKBLOOM_QWEN4_MOE_PREFILL_FUSED_COMBINE=0` (two-launch path),
///       `DARKBLOOM_QWEN4_PFMOE_VEC_COMBINE=0` (scalar fused kernel).
enum Qwen4ExpMoEPrefillCombine {
    static let flag = "DARKBLOOM_QWEN4_MOE_PREFILL_FUSED_COMBINE"
    static let vecFlag = "DARKBLOOM_QWEN4_PFMOE_VEC_COMBINE"
    static let vec8Flag = "DARKBLOOM_QWEN4_PFMOE_COMBINE_VEC8"
    static let enabledByEnvironment = !qwen4Shot4Off(flag)
    static let vecEnabledByEnvironment = !qwen4Shot4Off(vecFlag)
    static let vec8Mode = Qwen4ExpGDNHalfOut.parseRaceMode(vec8Flag)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedFlag = false
    nonisolated(unsafe) private static var vecVerifiedFlag = false
    nonisolated(unsafe) private static var vec8VerifiedFlag = false
    /// Set by `preCheck` only.
    static var verified: Bool { lock.withLock { verifiedFlag } }

    /// `sortedOutputs [T*K, H]`, `inverseOrder [T*K]` uint32, `weights [T, K]`,
    /// `sharedGate` T values, `sharedY` T*H values, all BF16; nil where not covered.
    static func apply(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, outputShape: [Int]
    ) -> MLXArray? {
        let (isVerified, useVec, useVec8) = lock.withLock {
            (verifiedFlag, vecVerifiedFlag, vec8VerifiedFlag)
        }
        guard enabledByEnvironment, isVerified,
            covers(
                sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
                sharedGate: sharedGate, sharedY: sharedY)
        else { return nil }
        return launch(
            sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
            sharedGate: sharedGate, sharedY: sharedY,
            width: useVec8 ? 8 : (useVec ? 4 : 1)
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
        sharedGate: MLXArray, sharedY: MLXArray, width: Int
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1)
        let tokens = weights.dim(0)
        let inputs = [
            sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
            sharedY.reshaped([tokens, hidden]),
        ]
        if width == 8 || width == 4 {
            let h = hidden / width
            return (width == 8 ? vec8Kernel : vec4Kernel)(
                inputs,
                template: [("T", sortedOutputs.dtype), ("K", weights.dim(1))],
                grid: (h, tokens, 1), threadGroup: (min(64, h), 4, 1),
                outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
        }
        return kernel(
            inputs,
            template: [("T", sortedOutputs.dtype), ("K", weights.dim(1))],
            grid: (hidden, tokens, 1), threadGroup: (64, 4, 1),
            outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
    }

    /// Bit check against the two-launch path at T = 17, 128 and 512 (K = 8,
    /// H = 2048), three magnitudes. Also verifies and load-races 128-bit `vec8`
    /// against `vec4` on 512-token probes.
    @discardableResult
    static func preCheck(hidden: Int = 2_048, topK: Int = 8) -> (checked: Int, failed: Int) {
        guard enabledByEnvironment, Qwen4ExpFusions.isEnabled,
            Qwen4WeightedExpertUnsort.isEnabled()
        else { return (0, 0) }
        typealias Probe = (s: MLXArray, inv: MLXArray, w: MLXArray, g: MLXArray, sh: MLXArray)
        var probes512 = [Probe]()
        func checkVariant(width: Int, capture512: Bool = false) -> (checked: Int, failed: Int) {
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
                    if capture512 && tokens == 512 {
                        eval(sorted, inverse, weights, gate, shared)
                        probes512.append((sorted, inverse, weights, gate, shared))
                    }
                    let got = launch(
                        sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                        sharedGate: gate, sharedY: shared, width: width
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
            return (checked, failed)
        }
        if vecEnabledByEnvironment {
            let v4 = checkVariant(width: 4, capture512: vec8Mode != .off)
            if v4.checked > 0 && v4.failed == 0 {
                var use8 = false, note = ""
                if vec8Mode != .off {
                    let v8 = checkVariant(width: 8)
                    if v8.checked > 0 && v8.failed == 0 {
                        if vec8Mode == .force { use8 = true; note = ", vec8 forced" }
                        else if probes512.count == 3 {
                            use8 = (try? Qwen4ExpKernelChoice.preferAlternative(
                                "moe prefill combine vec8 vs vec4", outputs: 1, trials: 16, cutoff: 0.985
                            ) { alt, i in
                                let p = probes512[i]
                                return [launch(sortedOutputs: p.s, inverseOrder: p.inv, weights: p.w, sharedGate: p.g, sharedY: p.sh, width: alt ? 8 : 4)]
                            }) ?? false
                            note = use8 ? ", vec8 selected" : ", vec8 kept vec4"
                        }
                    } else { note = ", vec8 \(v8.failed) bad" }
                }
                lock.withLock { verifiedFlag = true; vecVerifiedFlag = true; vec8VerifiedFlag = use8 }
                qwen4Shot4Log("moe-prefill-combine vec4 self-check: \(v4.checked) probes, 0 mismatched\(note)")
                return v4
            }
            qwen4Shot4Log("moe-prefill-combine vec4 self-check: \(v4.checked) probes, \(v4.failed) mismatched (falling back to scalar)")
        }
        let scalarRes = checkVariant(width: 1)
        lock.withLock {
            verifiedFlag = scalarRes.checked > 0 && scalarRes.failed == 0
            vecVerifiedFlag = false
            vec8VerifiedFlag = false
        }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(scalarRes.checked) probes, \(scalarRes.failed) mismatched"
                + (scalarRes.failed == 0 ? "" : " (keeps the two-launch path)"))
        return scalarRes
    }

    private static let sigmoidHeader = """
        struct Qwen4PrefillCombineSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        template <typename T>
        inline void qwen4_combine_vec4_step(
            thread vec<T, 4>& acc, const device vec<T, 4>* sorted4,
            uint sorted_row, uint hidden4, uint f4, T wt) {
          const vec<T, 4> v = sorted4[size_t(sorted_row) * size_t(hidden4) + size_t(f4)];
          const T w0 = (T)((float)v[0] * (float)wt);
          const T w1 = (T)((float)v[1] * (float)wt);
          const T w2 = (T)((float)v[2] * (float)wt);
          const T w3 = (T)((float)v[3] * (float)wt);
          acc[0] = acc[0] + w0;
          acc[1] = acc[1] + w1;
          acc[2] = acc[2] + w2;
          acc[3] = acc[3] + w3;
        }
        template <typename T>
        inline void qwen4_combine_vec8_step(
          thread vec<T, 4>& a0, thread vec<T, 4>& a1, const device uint4* s8,
          uint row, uint h8, uint f8, T wt) {
          #pragma clang fp contract(off)
          const uint4 raw = s8[size_t(row) * size_t(h8) + size_t(f8)];
          const vec<T, 4> v0 = as_type<vec<T, 4>>(raw.xy), v1 = as_type<vec<T, 4>>(raw.zw);
          const float wf = (float)wt;
          for (int c = 0; c < 4; ++c) {
            const T w0 = (T)((float)v0[c] * wf), w1 = (T)((float)v1[c] * wf);
            a0[c] = a0[c] + w0; a1[c] = a1[c] + w1;
          }
        }

        """

    private static let vec8Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_vec8",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
#pragma clang fp contract(off)
const uint f8 = thread_position_in_grid.x, tok = thread_position_in_grid.y, h8 = threads_per_grid.x, base = tok * (uint)K;
const device uint4* s8 = (const device uint4*)sorted_outputs;
vec<T, 4> a0 = vec<T, 4>((T)0), a1 = vec<T, 4>((T)0);
if (K == 8) {
  const uint4 r[2] = {*((const device uint4*)(inverse_order + base)), *((const device uint4*)(inverse_order + base + 4))};
  const uint4 wr = *((const device uint4*)(weights + base));
  const vec<T, 4> w[2] = {as_type<vec<T, 4>>(wr.xy), as_type<vec<T, 4>>(wr.zw)};
  for (int p = 0; p < 2; ++p) for (int i = 0; i < 4; ++i) qwen4_combine_vec8_step(a0, a1, s8, r[p][i], h8, f8, w[p][i]);
} else {
  for (uint slot = 0; slot < (uint)K; ++slot) qwen4_combine_vec8_step(a0, a1, s8, inverse_order[base + slot], h8, f8, weights[base + slot]);
}
const T s = Qwen4PrefillCombineSigmoid()(gate[tok]);
const size_t oi = size_t(tok) * size_t(h8) + size_t(f8);
const uint4 sh = ((const device uint4*)shared)[oi];
const vec<T, 4> sh0 = as_type<vec<T, 4>>(sh.xy), sh1 = as_type<vec<T, 4>>(sh.zw);
vec<T, 4> o0, o1;
for (int c = 0; c < 4; ++c) { const T ws0 = s * sh0[c], ws1 = s * sh1[c]; o0[c] = a0[c] + ws0; o1[c] = a1[c] + ws1; }
((device uint4*)output)[oi] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
""",
        header: sigmoidHeader,
        ensureRowContiguous: true)

    private static let vec4Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_vec4",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
const uint f4 = thread_position_in_grid.x, token = thread_position_in_grid.y;
const uint hidden4 = threads_per_grid.x;
const device vec<T, 4>* sorted4 = (const device vec<T, 4>*)sorted_outputs;
const uint base = token * (uint)K;
vec<T, 4> acc = vec<T, 4>((T)0);
if (K == 8) {
  const uint4 r0 = *((const device uint4*)(inverse_order + base));
  const uint4 r1 = *((const device uint4*)(inverse_order + base + 4));
  const vec<T, 4> w0 = *((const device vec<T, 4>*)(weights + base));
  const vec<T, 4> w1 = *((const device vec<T, 4>*)(weights + base + 4));
  qwen4_combine_vec4_step(acc, sorted4, r0.x, hidden4, f4, w0[0]);
  qwen4_combine_vec4_step(acc, sorted4, r0.y, hidden4, f4, w0[1]);
  qwen4_combine_vec4_step(acc, sorted4, r0.z, hidden4, f4, w0[2]);
  qwen4_combine_vec4_step(acc, sorted4, r0.w, hidden4, f4, w0[3]);
  qwen4_combine_vec4_step(acc, sorted4, r1.x, hidden4, f4, w1[0]);
  qwen4_combine_vec4_step(acc, sorted4, r1.y, hidden4, f4, w1[1]);
  qwen4_combine_vec4_step(acc, sorted4, r1.z, hidden4, f4, w1[2]);
  qwen4_combine_vec4_step(acc, sorted4, r1.w, hidden4, f4, w1[3]);
} else {
  for (uint slot = 0; slot < (uint)K; ++slot) {
    qwen4_combine_vec4_step(acc, sorted4, inverse_order[base + slot], hidden4, f4, weights[base + slot]);
  }
}
const T g = gate[token];
const T s = Qwen4PrefillCombineSigmoid()(g);
const size_t oi = size_t(token) * size_t(hidden4) + size_t(f4);
const vec<T, 4> sh = ((const device vec<T, 4>*)shared)[oi];
const T ws0 = s * sh[0];
const T ws1 = s * sh[1];
const T ws2 = s * sh[2];
const T ws3 = s * sh[3];
vec<T, 4> out_v;
out_v[0] = acc[0] + ws0;
out_v[1] = acc[1] + ws1;
out_v[2] = acc[2] + ws2;
out_v[3] = acc[3] + ws3;
((device vec<T, 4>*)output)[oi] = out_v;
""",
        header: sigmoidHeader,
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
        header: sigmoidHeader,
        ensureRowContiguous: true)
}
