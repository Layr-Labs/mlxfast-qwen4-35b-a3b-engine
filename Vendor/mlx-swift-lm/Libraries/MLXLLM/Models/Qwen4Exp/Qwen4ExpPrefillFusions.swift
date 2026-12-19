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
        if ["0", "false", "off", "no"].contains(r) { return "off" }
        if r == "force8" || r == "v8" { return "force8" }
        return r == "force" ? "force" : "race"
    }()
    nonisolated(unsafe) private static var selectedVec = 0

    private static func launch(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray, forceVec: Int? = nil
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1), tokens = weights.dim(0), k = weights.dim(1)
        let v = forceVec ?? lock.withLock { selectedVec }
        let inputs = [
            sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
            sharedY.reshaped([tokens, hidden]),
        ]
        if v == 8 && k == 8 && hidden % 512 == 0 {
            return kernelV8(
                inputs, template: [("T", sortedOutputs.dtype)],
                grid: (hidden / 8, tokens, 1), threadGroup: (64, 4, 1),
                outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
        }
        if v == 4 && k == 8 && hidden % 256 == 0 {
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
        var vecOK: [Int: Bool] = [4: true, 8: true]
        var vecNote = "off"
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
                    for v in [4, 8] where vecOK[v] == true {
                        let gv = launch(
                            sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                            sharedGate: gate, sharedY: shared, forceVec: v
                        ).reshaped([1, tokens, hidden])
                        eval(gv)
                        let mm = qwen4Shot4Mismatches(gv, want)
                        if mm != 0 { vecOK[v] = false; vecNote = "v\(v) mismatch(\(mm)@T\(tokens))" }
                    }
                }
            }
        }
        let okBase = checked > 0 && failed == 0
        var pickVec = 0
        if okBase, vec4Mode != "off", hidden % 512 == 0, topK == 8 {
            if vec4Mode == "force8", vecOK[8] == true { pickVec = 8; vecNote = "forced v8" }
            else if vec4Mode == "force", vecOK[4] == true { pickVec = 4; vecNote = "forced v4" }
            else if let r = try? coldRaceVec(hidden: hidden, ok: vecOK) {
                pickVec = r.pick; vecNote = r.note
            }
        }
        lock.withLock { verifiedFlag = okBase; selectedVec = pickVec }
        qwen4Shot4Log(
            "moe-prefill-combine self-check: \(checked) probes, \(failed) mismatched, vec=\(vecNote)"
                + (failed == 0 ? "" : " (keeps the two-launch path)"))
        Qwen4ExpQSAPrefillGate.preCheck()
        return (checked, failed)
    }

    private static func coldRaceVec(hidden: Int, ok: [Int: Bool]) throws -> (pick: Int, note: String) {
        defer { Memory.clearCache() }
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
        var best = 0, parts = [String]()
        for v in [4, 8] where ok[v] == true {
            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                let use = alt ? v : best
                return bufs.map { launch(sortedOutputs: $0.0, inverseOrder: $0.1, weights: $0.2, sharedGate: $0.3, sharedY: $0.4, forceVec: use) }
            }
            parts.append(String(format: "v%d=%.4f", v, r.ratio))
            if r.won { best = v }
        }
        return (best, "\(best == 0 ? "scalar" : "v\(best)") (\(parts.joined(separator: " ")))")
    }

    fileprivate static let sigmoidHeader = """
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

    // 16 B uint4 load/store per thread across 671 MB sorted_outputs/prefill (47 GPR, 0 B TGP, 0 B spill).
    private static let kernelV8 = MLXFast.metalKernel(
        name: "qwen4_moe_prefill_unsort_combine_shared_v8",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "gate", "shared"],
        outputNames: ["output"],
        source: """
            const uint H = threads_per_grid.x * 8u, f = thread_position_in_grid.x * 8u, token = thread_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup, ab = token * 8u;
            const uint sr = lane < 8u ? inverse_order[ab + lane] : 0u;
            const float wt = lane < 8u ? float(weights[ab + lane]) : 0.0f;
            vec<T, 8> acc = vec<T, 8>(T(0));
            #pragma clang loop unroll(full)
            for (uint slot = 0u; slot < 8u; ++slot) {
              const uint row = simd_shuffle(sr, ushort(slot));
              const float w = simd_shuffle(wt, ushort(slot));
              const vec<T, 8> x = *(const device vec<T, 8>*)(sorted_outputs + size_t(row) * H + f);
              #pragma clang loop unroll(full)
              for (int i = 0; i < 8; ++i) acc[i] = acc[i] + T(float(x[i]) * w);
            }
            const T s = Qwen4PrefillCombineSigmoid()(gate[token]);
            const vec<T, 8> sh = *(const device vec<T, 8>*)(shared + size_t(token) * H + f);
            vec<T, 8> out;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) { const T ws = s * sh[i]; out[i] = acc[i] + ws; }
            *(device vec<T, 8>*)(output + size_t(token) * H + f) = out;
            """,
        header: sigmoidHeader,
        ensureRowContiguous: true)
}

/// Fused strided `x * sigmoid(gate)` for QSA dense prefill (`[1, L, H, 256]`,
/// zero div/mod 3D grid, 4 SGs/TG, `vec<T,4>` 30 GPR or `vec<T,8>` 42 GPR,
/// 0 B spill, 0 B TGP, 0 allocas). Kill: `DARKBLOOM_QWEN4_QSA_PREFILL_GATE=0`.
enum Qwen4ExpQSAPrefillGate {
    private static let mode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_PREFILL_GATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(r) { return "off" }
        if r == "force4" || r == "force" { return "force4" }
        return r == "force8" ? "force8" : "race"
    }()
    private static let lock = NSLock()
    nonisolated(unsafe) private static var selectedVec = 0

    static func apply(_ x: MLXArray, gate: MLXArray) -> MLXArray? {
        let vec = lock.withLock { selectedVec }
        guard mode != "off", vec > 0, x.ndim == 4, x.dim(0) == 1, x.dim(1) >= 17,
            x.dim(3) == 256, x.dtype == .bfloat16, gate.shape == x.shape, gate.dtype == .bfloat16
        else { return nil }
        return launch(x, gate: gate, vec: vec)
    }

    private static func launch(_ x: MLXArray, gate: MLXArray, vec: Int) -> MLXArray {
        let l = x.dim(1), h = x.dim(2), hg = (h + 3) / 4
        return kernel(
            [x, gate], template: [("T", x.dtype), ("V", vec)],
            grid: (32, hg * 4, l), threadGroup: (32, 4, 1),
            outputShapes: [[1, l, h, 256]], outputDTypes: [x.dtype])[0]
    }

    static func preCheck(heads: Int = 16) {
        lock.withLock { selectedVec = 0 }
        guard mode != "off", Device.defaultDevice().deviceType == .gpu else { return }
        var ok = [4: true, 8: true]
        var note = ""
        for (i, l) in [17, 128, 512].enumerated() {
            for (m, mag) in [Float(0.05), 1, 30].enumerated() {
                let s = UInt64(14_000 + i * 10 + m)
                let rawA = qwen4Shot4Noise([1, heads, l, 256], seed: s, scale: mag)
                let rawQ = qwen4Shot4Noise([1, l, heads, 512], seed: s + 1, scale: mag)
                let x = rawA.transposed(0, 2, 1, 3)
                let g = rawQ.split(parts: 2, axis: -1)[1]
                let want = Qwen35DecodeFusions.sigmoidGate(x, g)
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(want)
                for v in [4, 8] where ok[v] == true {
                    let got = launch(x, gate: g, vec: v)
                    eval(got)
                    if qwen4Shot4Mismatches(got, want) != 0 { ok[v] = false }
                }
            }
        }
        var pick = 0
        if mode == "force8", ok[8] == true { pick = 8; note = "forced=v8" }
        else if mode == "force4", ok[4] == true { pick = 4; note = "forced=v4" }
        else if ok[4] == true || ok[8] == true {
            let bufs = (0 ..< 10).map { i -> (MLXArray, MLXArray) in
                let s = UInt64(15_000 + i * 10)
                let a = qwen4Shot4Noise([1, heads, 512, 256], seed: s, scale: 1)
                let q = qwen4Shot4Noise([1, 512, heads, 512], seed: s + 1, scale: 2)
                return (a.transposed(0, 2, 1, 3), q.split(parts: 2, axis: -1)[1])
            }
            for b in bufs { eval(b.0, b.1) }
            var notes = [String]()
            for v in [4, 8] where ok[v] == true {
                if let r = try? Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985, run: { alt in
                    let cur = alt ? v : pick
                    return bufs.map { cur > 0 ? launch($0.0, gate: $0.1, vec: cur) : Qwen35DecodeFusions.sigmoidGate($0.0, $0.1) }
                }) {
                    notes.append(String(format: "v%d=%.4f", v, r.ratio))
                    if r.won { pick = v }
                }
            }
            note = notes.joined(separator: " ")
        } else { note = "mismatch" }
        lock.withLock { selectedVec = pick }
        qwen4Shot4Log("qsa-prefill-gate: \(pick > 0 ? "v\(pick)" : "scalar") (\(note))")
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_prefill_sigmoid_gate",
        inputNames: ["x", "g"],
        outputNames: ["y"],
        source: """
            constexpr int D = 256, ELEMS_PER_SG = 32 * V;
            const uint H = uint(x_shape[2]);
            const uint h = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            if (h >= H) return;
            const uint t = threadgroup_position_in_grid.z;
            const int64_t xs1 = x_strides[1], xs2 = x_strides[2], xs3 = x_strides[3];
            const int64_t gs1 = g_strides[1], gs2 = g_strides[2], gs3 = g_strides[3];
            const device T* xp = x + int64_t(t) * xs1 + int64_t(h) * xs2;
            const device T* gp = g + int64_t(t) * gs1 + int64_t(h) * gs2;
            device T* yp = y + (size_t(t) * H + h) * D;
            const bool fast = (xs3 == 1 && gs3 == 1
                && (reinterpret_cast<ulong>(xp) & (V * 2 - 1)) == 0
                && (reinterpret_cast<ulong>(gp) & (V * 2 - 1)) == 0);
            const uint lane = thread_index_in_simdgroup;
            for (uint d0 = lane * uint(V); d0 < uint(D); d0 += uint(ELEMS_PER_SG)) {
              vec<T, V> xv, gv, yv;
              if (fast) {
                xv = *(const device vec<T, V>*)(xp + d0);
                gv = *(const device vec<T, V>*)(gp + d0);
              } else {
                #pragma clang loop unroll(full)
                for (int i = 0; i < V; ++i) {
                  xv[i] = xp[int64_t(d0 + uint(i)) * xs3];
                  gv[i] = gp[int64_t(d0 + uint(i)) * gs3];
                }
              }
              #pragma clang loop unroll(full)
              for (int i = 0; i < V; ++i) {
                yv[i] = xv[i] * Qwen4PrefillCombineSigmoid()(gv[i]);
              }
              *(device vec<T, V>*)(yp + d0) = yv;
            }
            """,
        header: Qwen4ExpMoEPrefillCombine.sigmoidHeader,
        ensureRowContiguous: false)

    // Fused causal QSA prefill NAX SDPA + sigmoid(gate) for L in {128,256,384,512}
    // (offset==0, HQ=16, HK=2, D=256): exact 16,384 B TGP, 0 B spill (opt=0 & opt=1),
    // hoisted runtime stride/alignment guards (s3==1, (s1|s2)&3==0, 8B ptr) with scalar
    // fallback inside ld4 so broadcast/strided views (e.g. queryFree) stay exact.
    // Replaces 4x128 composed matmul/softmax/matmul + concat + gate (18 -> 1 launch/layer).
    private static let sdpaMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_PREFILL_SDPA"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(r) { return "off" }
        return r == "force" ? "force" : "race"
    }()
    nonisolated(unsafe) private static var sdpaSelected = false

    private static func sdpaCovers(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray
    ) -> Bool {
        guard q.ndim == 4, k.ndim == 4, v.ndim == 4, g.ndim == 4,
            q.dim(0) == 1, k.dim(0) == 1, v.dim(0) == 1, g.dim(0) == 1,
            q.dim(1) == 16, k.dim(1) == 2, v.dim(1) == 2, g.dim(2) == 16,
            q.dim(3) == 256, k.dim(3) == 256, v.dim(3) == 256, g.dim(3) == 256,
            q.dtype == .bfloat16, k.dtype == .bfloat16, v.dtype == .bfloat16, g.dtype == .bfloat16
        else { return false }
        let l = q.dim(2)
        return l >= 128 && l <= 512 && l % 128 == 0
            && k.dim(2) == l && v.dim(2) == l && g.dim(1) == l
    }

    private static func launchSDPA(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, scale: Float
    ) -> MLXArray {
        let l = q.dim(2), hq = q.dim(1)
        let sc = MLXArray([scale]).asType(.bfloat16)
        return sdpaNAXKernel(
            [q, k, v, g, sc],
            grid: ((l / 16) * 32, hq * 4, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[1, l, hq, 256]],
            outputDTypes: [.bfloat16])[0]
    }

    static func attendAndGate(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float,
        paged: PagedLayerCache
    ) -> MLXArray? {
        guard sdpaMode != "off", lock.withLock({ sdpaSelected }),
            sdpaCovers(q: queries, k: keys, v: values, g: gate),
            paged.qwen4WritePromptKVForFusedSDPA(queries: queries, keys: keys, values: values)
        else { return nil }
        return launchSDPA(q: queries, k: keys, v: values, g: gate, scale: scale)
    }

    private static func refSDPA(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, scale: Float, useGate: Bool
    ) -> MLXArray? {
        let l = q.dim(2)
        var parts = [MLXArray]()
        for off in stride(from: 0, to: l, by: 128) {
            let end = min(off + 128, l)
            guard let b = CBv2Qwen4CausalSoftmax.attend(
                queries: q[0..., 0..., off ..< end, 0...],
                keys: k[0..., 0..., 0 ..< end, 0...],
                values: v[0..., 0..., 0 ..< end, 0...],
                scale: scale, prescaled: false)
            else { return nil }
            parts.append(b)
        }
        let attT = (parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)).transposed(0, 2, 1, 3)
        return useGate ? (apply(attT, gate: g) ?? Qwen35DecodeFusions.sigmoidGate(attT, g))
            : Qwen35DecodeFusions.sigmoidGate(attT, g)
    }

    static func preCheckSDPA(heads: Int, kvHeads: Int) {
        lock.withLock { sdpaSelected = false }
        guard sdpaMode != "off", Qwen4ExpHCPrefillNax.available,
            Device.defaultDevice().deviceType == .gpu, CBv2Qwen4CausalSoftmax.isVerified,
            heads == 16, kvHeads == 2
        else { return }
        let scale = 1.0 / Float(256).squareRoot()
        var note = "mismatch"
        let won: Bool = (try? withError { fault -> Bool in
            for (i, (l, mag)) in [(128, Float(1)), (256, Float(1.5)), (512, Float(0.05)), (512, Float(1)), (512, Float(4))].enumerated() {
                let s = UInt64(16_000 + i * 16)
                let q = qwen4Shot4Noise([1, heads, l, 256], seed: s, scale: mag)
                let k = qwen4Shot4Noise([1, kvHeads, l, 256], seed: s + 1, scale: mag)
                let v = qwen4Shot4Noise([1, l, kvHeads, 256], seed: s + 2, scale: mag).transposed(0, 2, 1, 3)
                let g = qwen4Shot4Noise([1, l, heads, 512], seed: s + 3, scale: mag).split(parts: 2, axis: -1)[1]
                guard let want = refSDPA(q: q, k: k, v: v, g: g, scale: scale, useGate: false) else {
                    note = "ref-nil"; return false
                }
                let got = launchSDPA(q: q, k: k, v: v, g: g, scale: scale)
                try fault.check()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(got, want)
                let mm = qwen4Shot4Mismatches(got, want)
                if mm != 0 { note = "mismatch(\(mm)@L\(l))"; return false }
            }
            // Also verify stride-0 broadcast Q (queryFree) takes the safe scalar path identically.
            let bq = broadcast(MLXArray(Float(0)).asType(.bfloat16), to: [1, heads, 128, 256])
            let bk = qwen4Shot4Noise([1, kvHeads, 128, 256], seed: 16_200, scale: 1)
            let bv = qwen4Shot4Noise([1, 128, kvHeads, 256], seed: 16_201, scale: 1).transposed(0, 2, 1, 3)
            let bg = qwen4Shot4Noise([1, 128, heads, 512], seed: 16_202, scale: 1).split(parts: 2, axis: -1)[1]
            guard let bw = refSDPA(q: bq, k: bk, v: bv, g: bg, scale: scale, useGate: false) else {
                note = "ref-nil"; return false
            }
            let bgt = launchSDPA(q: bq, k: bk, v: bv, g: bg, scale: scale)
            try fault.check(); try checkedEval(bgt, bw)
            if qwen4Shot4Mismatches(bgt, bw) != 0 { note = "mismatch(bcast)"; return false }
            if sdpaMode == "force" { note = "forced"; return true }
            let bufs = (0 ..< 10).map { i -> (MLXArray, MLXArray, MLXArray, MLXArray) in
                let s = UInt64(17_000 + i * 16)
                return (
                    qwen4Shot4Noise([1, heads, 512, 256], seed: s, scale: 1),
                    qwen4Shot4Noise([1, kvHeads, 512, 256], seed: s + 1, scale: 1),
                    qwen4Shot4Noise([1, 512, kvHeads, 256], seed: s + 2, scale: 1).transposed(0, 2, 1, 3),
                    qwen4Shot4Noise([1, 512, heads, 512], seed: s + 3, scale: 2).split(parts: 2, axis: -1)[1]
                )
            }
            for b in bufs { try checkedEval(b.0, b.1, b.2, b.3) }
            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                bufs.map { alt ? launchSDPA(q: $0.0, k: $0.1, v: $0.2, g: $0.3, scale: scale)
                    : refSDPA(q: $0.0, k: $0.1, v: $0.2, g: $0.3, scale: scale, useGate: true)! }
            }
            note = String(format: "cold10 ratio=%.4f", r.ratio)
            return r.won
        }) ?? false
        lock.withLock { sdpaSelected = won }
        qwen4Shot4Log("qsa-prefill-sdpa: \(won ? "nax" : "composed") (\(note))")
    }

    private static let sdpaHeader = #"""
        inline vec<bfloat,4> qsa_ld4(const device bfloat* base,int col,int64_t s3,bool fast){
          if(fast)return *(const device vec<bfloat,4>*)(base+col);
          const device bfloat* p=base+int64_t(col)*s3;
          return vec<bfloat,4>(p[0],p[s3],p[2*s3],p[3*s3]);
        }
        """#

    private static let sdpaNAXKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_prefill_composed_nax",
        inputNames: ["q", "k", "v", "g", "sc"],
        outputNames: ["out"],
        source: #"""
            threadgroup bfloat Ss[16*512];
            const int HQ=int(q_shape[1]),HK=int(k_shape[1]),L=int(q_shape[2]);
            const int q0=int(threadgroup_position_in_grid.x)*16,h=int(threadgroup_position_in_grid.y),kh=h/(HQ/HK);
            const int KL=min(((q0>>7)+1)*128,L),SIMDS=(KL+127)>>7;
            const uint sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
            const short qid=short(lane>>2);
            const short2 cr=short2(((qid&2)|short(lane&1))*4,(qid&4)|(short(lane>>1)&3));
            const bfloat sb=sc[0],msk=as_type<bfloat>(ushort(0xFF7F));
            const int64_t qs1=q_strides[1],qs2=q_strides[2],qs3=q_strides[3];
            const int64_t ks1=k_strides[1],ks2=k_strides[2],ks3=k_strides[3];
            const int64_t vs1=v_strides[1],vs2=v_strides[2],vs3=v_strides[3];
            const int64_t gs1=g_strides[1],gs2=g_strides[2],gs3=g_strides[3];
            const bool fq=qs3==1&&((qs1|qs2)&3)==0&&((ulong(q)&7ul)==0);
            const bool fk=ks3==1&&((ks1|ks2)&3)==0&&((ulong(k)&7ul)==0);
            const bool fv=vs3==1&&((vs1|vs2)&3)==0&&((ulong(v)&7ul)==0);
            const bool fg=gs3==1&&((gs1|gs2)&3)==0&&((ulong(g)&7ul)==0);
            {
              constexpr auto desc=mpp::tensor_ops::matmul2d_descriptor(16,32,16,false,true,true,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
              mpp::tensor_ops::matmul2d<desc,metal::execution_simdgroup> op;
              auto a=op.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
              auto b=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
              using ca=metal::remove_addrspace_t<decltype(a)>;
              using cb=metal::remove_addrspace_t<decltype(b)>;
              auto c=op.template get_destination_cooperative_tensor<ca,cb,float>();
              const device bfloat* qp=q+int64_t(h)*qs1,*kp=k+int64_t(kh)*ks1;
              _Pragma("clang loop unroll(disable)")
              for(int kt=int(sg)*32;kt<KL;kt+=128){
                const bool skip=kt>q0+15;
                if(!skip){
                  _Pragma("clang loop unroll(full)") for(short e=0;e<16;++e)c[e]=0.f;
                  _Pragma("clang loop unroll(disable)")
                  for(int d=0;d<256;d+=16){
                    _Pragma("clang loop unroll(full)") for(short r=0;r<2;++r){
                      const vec<bfloat,4> av=qsa_ld4(qp+int64_t(q0+cr.y+r*8)*qs2,d+cr.x,qs3,fq);
                      _Pragma("clang loop unroll(full)") for(short i=0;i<4;++i)a[r*4+i]=sb*av[i];}
                    _Pragma("clang loop unroll(full)") for(short t=0;t<4;++t){
                      const vec<bfloat,4> bv=qsa_ld4(kp+int64_t(kt+(t>>1)*16+(t&1)*8+cr.y)*ks2,d+cr.x,ks3,fk);
                      _Pragma("clang loop unroll(full)") for(short i=0;i<4;++i)b[t*4+i]=bv[i];}
                    op.run(a,b,c);}}
                _Pragma("clang loop unroll(full)") for(short r=0;r<2;++r){
                  const int qr=q0+cr.y+r*8;
                  _Pragma("clang loop unroll(full)") for(short nh=0;nh<2;++nh){
                    const int col=kt+nh*16+cr.x;
                    vec<bfloat,4> s4;
                    if(skip){s4=vec<bfloat,4>(msk);}
                    else{_Pragma("clang loop unroll(full)") for(short i=0;i<4;++i)s4[i]=(qr>=col+i)?bfloat(c[nh*8+r*4+i]):msk;}
                    *(threadgroup vec<bfloat,4>*)(Ss+int(cr.y+r*8)*KL+col)=s4;}}}
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(disable)")
            for(int r=int(sg);r<16;r+=4){
              threadgroup bfloat* sr=Ss+r*KL;
              float e0=0.f,e1=0.f,e2=0.f,e3=0.f;
              float mv=-metal::numeric_limits<float>::max();
              float sn0=0.f,sn1=0.f,sn2=0.f,sn3=0.f;
              vec<float,4> v0,v1,v2,v3;
              _Pragma("clang loop unroll(full)")
              for(int s=0;s<4;++s){
                if(s<SIMDS){
                  const vec<bfloat,4> v4=*(const threadgroup vec<bfloat,4>*)(sr+s*128+int(lane)*4);
                  vec<float,4> f4;
                  _Pragma("clang loop unroll(full)") for(int i=0;i<4;++i){f4[i]=float(v4[i]);mv=mv<f4[i]?f4[i]:mv;}
                  if(s==0)v0=f4;else if(s==1)v1=f4;else if(s==2)v2=f4;else v3=f4;}}
              mv=simd_max(mv);
              if(0<SIMDS){_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i){v0[i]=metal::fast::exp(v0[i]-mv);e0+=v0[i];}sn0=simd_sum(e0);}
              if(1<SIMDS){_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i){v1[i]=metal::fast::exp(v1[i]-mv);e1+=v1[i];}sn1=simd_sum(e1);}
              if(2<SIMDS){_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i){v2[i]=metal::fast::exp(v2[i]-mv);e2+=v2[i];}sn2=simd_sum(e2);}
              if(3<SIMDS){_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i){v3[i]=metal::fast::exp(v3[i]-mv);e3+=v3[i];}sn3=simd_sum(e3);}
              const float inv=1.f/simd_sum(lane==0u?sn0:(lane==1u?sn1:(lane==2u?sn2:(lane==3u?sn3:0.f))));
              if(0<SIMDS){vec<bfloat,4> o4;_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i)o4[i]=bfloat(v0[i]*inv);*(threadgroup vec<bfloat,4>*)(sr+int(lane)*4)=o4;}
              if(1<SIMDS){vec<bfloat,4> o4;_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i)o4[i]=bfloat(v1[i]*inv);*(threadgroup vec<bfloat,4>*)(sr+128+int(lane)*4)=o4;}
              if(2<SIMDS){vec<bfloat,4> o4;_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i)o4[i]=bfloat(v2[i]*inv);*(threadgroup vec<bfloat,4>*)(sr+256+int(lane)*4)=o4;}
              if(3<SIMDS){vec<bfloat,4> o4;_Pragma("clang loop unroll(full)") for(int i=0;i<4;++i)o4[i]=bfloat(v3[i]*inv);*(threadgroup vec<bfloat,4>*)(sr+384+int(lane)*4)=o4;}}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
              constexpr auto desc=mpp::tensor_ops::matmul2d_descriptor(16,32,16,false,false,true,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
              mpp::tensor_ops::matmul2d<desc,metal::execution_simdgroup> op;
              auto a=op.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
              auto b=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
              using ca=metal::remove_addrspace_t<decltype(a)>;
              using cb=metal::remove_addrspace_t<decltype(b)>;
              auto c0=op.template get_destination_cooperative_tensor<ca,cb,float>();
              auto c1=op.template get_destination_cooperative_tensor<ca,cb,float>();
              _Pragma("clang loop unroll(full)") for(short e=0;e<16;++e){c0[e]=0.f;c1[e]=0.f;}
              const device bfloat* vp=v+int64_t(kh)*vs1;
              const int d0=int(sg)*64,kend=min(KL,q0+16);
              _Pragma("clang loop unroll(disable)")
              for(int k0=0;k0<kend;k0+=16){
                _Pragma("clang loop unroll(full)") for(short r=0;r<2;++r){
                  const vec<bfloat,4> av=*(const threadgroup vec<bfloat,4>*)(Ss+int(cr.y+r*8)*KL+k0+cr.x);
                  _Pragma("clang loop unroll(full)") for(short i=0;i<4;++i)a[r*4+i]=av[i];}
                auto ld_run=[&](int db,thread decltype(c0)& cv){
                  _Pragma("clang loop unroll(full)") for(short t=0;t<4;++t){
                    const vec<bfloat,4> bv=qsa_ld4(vp+int64_t(k0+(t&1)*8+cr.y)*vs2,db+(t>>1)*16+cr.x,vs3,fv);
                    _Pragma("clang loop unroll(full)") for(short i=0;i<4;++i)b[t*4+i]=bv[i];}
                  op.run(a,b,cv);};
                ld_run(d0,c0);ld_run(d0+32,c1);}
              auto st=[&](int db,thread const decltype(c0)& cv){
                _Pragma("clang loop unroll(full)") for(short r=0;r<2;++r){
                  const int qr=q0+cr.y+r*8;
                  _Pragma("clang loop unroll(full)") for(short nh=0;nh<2;++nh){
                    const int col=db+nh*16+cr.x;
                    const vec<bfloat,4> gv=qsa_ld4(g+int64_t(qr)*gs1+int64_t(h)*gs2,col,gs3,fg);
                    vec<bfloat,4> ov;
                    _Pragma("clang loop unroll(full)") for(short i=0;i<4;++i)
                      ov[i]=bfloat(cv[nh*8+r*4+i])*Qwen4PrefillCombineSigmoid()(gv[i]);
                    *(device vec<bfloat,4>*)(out+(int64_t(qr)*HQ+h)*256+col)=ov;}}};
              st(d0,c0);st(d0+32,c1);}
            """#,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + Qwen4ExpMoEPrefillCombine.sigmoidHeader + "\n" + sdpaHeader,
        ensureRowContiguous: false, mathMode: .safe)
}
