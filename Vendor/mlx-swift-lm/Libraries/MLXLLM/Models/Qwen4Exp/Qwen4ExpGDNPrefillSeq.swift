// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// The Qwen4 GDN prompt-window recurrence (`gatedDeltaBlockedSeq` of
// MLXLMCommon/Qwen4ExpGDNBlocked.swift) with the value block as a parameter.
// The kernel sources are that file's `gdnBlockedSeqSource` and
// `gdnDeferredSource`, unchanged except for the kernel names.

import Foundation
import MLX
import MLXLMCommon

/// The stepper's prompt windows (one request, T >= 64, Dk == 128, no mask)
/// can run the blocked sequential recurrence with 8 or 16 value rows per
/// threadgroup (one or two rows per SIMD group) instead of 32 (four rows per
/// SIMD group, walked one after another), optionally with each step's y
/// reduction deferred into the next step (`deferY`, the same lane values
/// reduced). Each value row keeps its own 32 lanes, its four contiguous Dk
/// values a lane, the same Kahan dot, the same `simd_sum`s and the same
/// per-step order; only the number of threadgroups over the value rows
/// changes, so y and the state are the DB=32 kernel's bits. That kernel is
/// the stock `gated_delta_step`'s arithmetic, as is the packed prompt kernel
/// (probe-checked against it), so a recurrent state is the same whichever of
/// them ran a window.
///
/// At model load, on this GPU (`prepare`): every variant runs random windows
/// against DB=32, y and state compared bit for bit, and a mismatching variant
/// is dropped. The passing variants and the shared prompt path
/// (`gatedDeltaUpdate`: the packed kernel where its probe passed, else
/// DB=32) are then timed on a 512-token window of the layer geometry and
/// the fastest serves. Every candidate produces the same bits, so the choice
/// changes only time. Kill: DARKBLOOM_QWEN4_GDN_PREFILL_SEQ=0.
/// The winner also faces a register-only paired schedule on full four-step
/// tiles. DARKBLOOM_QWEN4_GDN_PREFILL_PAIR=0 keeps the first choice.
enum Qwen4ExpGDNPrefillSeq {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_SEQ"
    static let threads = 256
    static let minT = 64
    static let keyHeadDim = 128

    struct Variant: Hashable, CustomStringConvertible {
        let valueBlock: Int
        let deferY: Bool
        var description: String { "db\(valueBlock)" + (deferY ? "-dy" : "") }
    }

    static let variants: [Variant] = [
        Variant(valueBlock: 8, deferY: false), Variant(valueBlock: 16, deferY: false),
        Variant(valueBlock: 8, deferY: true), Variant(valueBlock: 16, deferY: true),
    ]

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    struct Geometry: Hashable {
        let dtype: String
        let keyHeads: Int
        let valueHeads: Int
        let valueHeadDim: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected:
        [Geometry: (variant: Variant?, paired: Bool, prepared: Prepared?)] = [:]
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]

    private static func geometry(q: MLXArray, v: MLXArray) -> Geometry {
        Geometry(
            dtype: String(describing: q.dtype), keyHeads: q.dim(2), valueHeads: v.dim(2),
            valueHeadDim: v.dim(3))
    }

    static func blockT(for dtype: DType) -> Int {
        dtype == .float32 ? 16 : 32
    }

    private static func kernel(blockT: Int, valueBlock: Int, deferY: Bool) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        let key = blockT * 1000 + valueBlock + (deferY ? 100_000 : 0)
        if let existing = kernels[key] { return existing }
        let name =
            "darkbloom_qwen4_gdn_prefill_seq_tb\(blockT)_db\(valueBlock)" + (deferY ? "_dy" : "")
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
            outputNames: ["y", "state_out"],
            source: deferY
                ? gdnPrefillSeqDeferredSource(blockT: blockT, valueBlock: valueBlock)
                : gdnPrefillSeqSource(blockT: blockT, valueBlock: valueBlock),
            header: gdnPrefillSeqHeader)
        kernels[key] = built
        return built
    }

    /// The recurrence over `[B, T, H, D]` windows with `valueBlock` rows per
    /// threadgroup; grid `(threads * Dv / valueBlock, Hv, B)`.
    static func run(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray,
        valueBlock: Int, deferY: Bool
    ) -> (MLXArray, MLXArray) {
        let B = q.dim(0)
        let T = q.dim(1)
        let Hv = v.dim(2)
        let Dv = v.dim(3)
        let built = kernel(blockT: blockT(for: q.dtype), valueBlock: valueBlock, deferY: deferY)
        let outputs = built(
            [q, k, v, g, beta, state, MLXArray(T)],
            template: [
                ("InT", q.dtype),
                ("Dk", q.dim(3)),
                ("Dv", Dv),
                ("Hk", q.dim(2)),
                ("Hv", Hv),
            ],
            grid: (threads * (Dv / valueBlock), Hv, B),
            threadGroup: (threads, 1, 1),
            outputShapes: [[B, T, Hv, Dv], state.shape],
            outputDTypes: [q.dtype, .float32])
        return (outputs[0], outputs[1])
    }

    private static func covers(q: MLXArray, v: MLXArray, valueBlock: Int) -> Bool {
        q.ndim == 4 && v.ndim == 4 && q.dim(1) >= minT && q.dim(3) == keyHeadDim
            && v.dim(3) % 32 == 0 && v.dim(3) % valueBlock == 0 && q.dim(2) > 0
            && v.dim(2) % q.dim(2) == 0
    }

    /// The shared prompt path's choice for these flags (the pipelined
    /// kernel is an inexact opt-in; with it on, or the blocked kernels off,
    /// this module stays out).
    private static var sharedPathIsExactBlocked: Bool {
        Qwen4ExpFusions.isEnabled && Qwen4ExpGDNBlockedSeq.isEnabled()
            && !Qwen4ExpGDNPipelined.isEnabled()
    }

    /// `gatedDeltaUpdate(q:k:v:a:b:aLog:dtBias:state:mask: nil,
    /// useBlockedSeq: true)` for a prompt window, or nil where not covered
    /// (kill switch, flags, geometry, or the shared path selected).
    static func update(
        q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray, aLog: MLXArray,
        dtBias: MLXArray, state: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard enabledInProcess, sharedPathIsExactBlocked, q.ndim == 4, v.ndim == 4,
            let plan = lock.withLock({ selected[geometry(q: q, v: v)] }),
            covers(q: q, v: v, valueBlock: plan.variant?.valueBlock ?? 32)
        else { return nil }
        let paired = plan.paired && q.dim(1).isMultiple(of: 4)
            && Device.defaultDevice().deviceType == .gpu
        guard paired || plan.variant != nil else { return nil }
        let (g, beta) = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: aLog, dtBias: dtBias)
        let state = state.dtype == .float32 ? state : state.asType(.float32)
        if let plan = plan.prepared, plan.steps == q.dim(1), Qwen4ExpGDNPromptPlan.enabled,
            let result = plan.apply(q: q, k: k, v: v, g: g, beta: beta, state: state)
        {
            return result
        }
        if paired {
            let outputs = pair(Window(q: q, k: k, v: v, g: g, beta: beta, state: state))
            if outputs.count == 2 { return (outputs[0], outputs[1]) }
        }
        guard let variant = plan.variant else { return nil }
        return run(
            q: q, k: k, v: v, g: g, beta: beta, state: state, valueBlock: variant.valueBlock,
            deferY: variant.deferY)
    }

    private struct Window {
        let q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray
    }

    private static let pairEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_PAIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let pairKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_pair4",
        inputNames: ["q", "k", "v", "g", "beta", "state_in"],
        outputNames: ["y", "state_out"], source: gdnPrefillPairSource,
        header: gdnPrefillSeqHeader)

    private static func pair(_ w: Window) -> [MLXArray] {
        let t = w.q.dim(1)
        guard t >= minT, t.isMultiple(of: 4), w.q.shape == [1, t, 16, 128],
            w.k.shape == w.q.shape, w.v.shape == [1, t, 32, 128],
            w.q.dtype == .bfloat16, w.k.dtype == .bfloat16, w.v.dtype == .bfloat16,
            w.g.shape == [1, t, 32], w.beta.shape == w.g.shape,
            w.g.dtype == .float32, w.beta.dtype == .float32,
            w.state.shape == [1, 32, 128, 128], w.state.dtype == .float32
        else { return [] }
        let outputs = pairKernel(
            [w.q, w.k, w.v, w.g, w.beta, w.state],
            template: [("InT", DType.bfloat16), ("Dk", 128), ("Dv", 128), ("Hk", 16), ("Hv", 32)],
            grid: (32, 64, 32), threadGroup: (32, 4, 1),
            outputShapes: [w.v.shape, w.state.shape], outputDTypes: [.bfloat16, .float32])
        guard outputs.count == 2, outputs[0].shape == w.v.shape, outputs[0].dtype == .bfloat16,
            outputs[1].shape == w.state.shape, outputs[1].dtype == .float32
        else { return [] }
        return outputs
    }

    /// Qualify the paired schedule separately. Misaligned tails and a lost
    /// comparison retain the original tournament's winner, including shared.
    private static func choosePair(
        _ first: Window, incumbent: (Window) -> (MLXArray, MLXArray)
    ) -> Bool {
        guard pairEnabled, Qwen4ExpGDNPrefill.isEnabled, first.q.dtype == .bfloat16,
            first.q.dim(2) == 16, first.v.dim(2) == 32, first.v.dim(3) == 128,
            Device.defaultDevice().deviceType == .gpu
        else { return false }
        return (try? withError { error -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let length = first.q.dim(1)
            var inputs = [Window]()
            for (i, t) in [length, length, length, minT, 76].enumerated() {
                var w = i == 0 ? first : randomWindow(
                    seed: UInt64(9200 + i), T: t, keyHeads: 16, valueHeads: 32, keyDim: 128,
                    valueDim: 128, dtype: .bfloat16)
                if i == 1 {
                    w = Window(q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta,
                        state: MLXArray.zeros(w.state.shape, dtype: .float32))
                }
                try error.check()
                let result = pair(w)
                try error.check()
                guard result.count == 2 else { return false }
                let ref = run(
                    q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state,
                    valueBlock: 32, deferY: false)
                try error.check()
                guard try Qwen4ExpGDNPrefill.sameBits(result, [ref.0, ref.1]) else { return false }
                let (y, state) = incumbent(w)
                try error.check()
                guard try Qwen4ExpGDNPrefill.sameBits(result, [y, state]) else { return false }
                if i < 3 { inputs.append(w) }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "GDN paired prefill", outputs: 2
            ) { alternative, i in
                if alternative {
                    let result = pair(inputs[i])
                    try error.check()
                    return result
                }
                let (y, state) = incumbent(inputs[i])
                try error.check()
                return [y, state]
            }
            try error.check()
            return faster
        }) ?? false
    }

    private static func randomWindow(
        seed: UInt64, T: Int, keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int,
        dtype: DType
    ) -> Window {
        let key = MLXRandom.split(key: MLXRandom.key(seed), into: 6)
        let rawQ = MLXRandom.normal([1, T, keyHeads, keyDim], key: key[0])
        let rawK = MLXRandom.normal([1, T, keyHeads, keyDim], key: key[1])
        // L2-normalised q and k, as the layer's prework writes them.
        let q = (rawQ * rsqrt((rawQ * rawQ).sum(axis: -1, keepDims: true))
            * pow(Float(keyDim), -0.5)).asType(dtype)
        let k = (rawK * rsqrt((rawK * rawK).sum(axis: -1, keepDims: true))).asType(dtype)
        let v = MLXRandom.normal([1, T, valueHeads, valueDim], key: key[2]).asType(dtype)
        let g = MLXRandom.uniform(low: Float(0.5), high: Float(1.0), [1, T, valueHeads], key: key[3])
        let beta = MLXRandom.uniform(low: Float(0), high: Float(1), [1, T, valueHeads], key: key[4])
        let state = MLXRandom.normal([1, valueHeads, valueDim, keyDim], key: key[5]) * 0.1
        eval(q, k, v, g, beta, state)
        return Window(q: q, k: k, v: v, g: g, beta: beta, state: state)
    }

    /// Load-time check and choice for one layer geometry (see the type).
    static func prepare(
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int, dtype: DType = .bfloat16
    ) {
        guard enabledInProcess, sharedPathIsExactBlocked, keyDim == keyHeadDim,
            valueDim % 32 == 0, keyHeads > 0, valueHeads % keyHeads == 0
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // Bit check: several lengths, a partial last block included.
        var passing = variants.filter { valueDim % $0.valueBlock == 0 }
        for (seed, T) in [(0, 512), (1, 77), (2, 160)] where !passing.isEmpty {
            let w = randomWindow(
                seed: UInt64(9100 + seed), T: T, keyHeads: keyHeads, valueHeads: valueHeads,
                keyDim: keyDim, valueDim: valueDim, dtype: dtype)
            let reference = run(
                q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state, valueBlock: 32,
                deferY: false)
            eval(reference.0, reference.1)
            passing = passing.filter { variant in
                let candidate = run(
                    q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state,
                    valueBlock: variant.valueBlock, deferY: variant.deferY)
                let same =
                    arrayEqual(reference.0.view(dtype: .uint16), candidate.0.view(dtype: .uint16))
                    .item(Bool.self)
                    && arrayEqual(
                        reference.1.view(dtype: .uint32), candidate.1.view(dtype: .uint32)
                    ).item(Bool.self)
                return same
            }
        }
        // Timing: the shared path and each passing variant, interleaved,
        // best of several rounds of back-to-back windows.
        let w = randomWindow(
            seed: 9200, T: 512, keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim,
            valueDim: valueDim, dtype: dtype)
        let shared: (Window) -> (MLXArray, MLXArray) = { w in
            Qwen4ExpGDNPacked.update(
                q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state)
                ?? gatedDeltaBlockedSeq(
                    q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state)
        }
        var candidates: [(name: String, variant: Variant?, body: (Window) -> (MLXArray, MLXArray))] = [
            ("shared", nil, shared)
        ]
        for variant in passing {
            candidates.append(
                (
                    variant.description, variant,
                    { w in
                        run(
                            q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state,
                            valueBlock: variant.valueBlock, deferY: variant.deferY)
                    }
                ))
        }
        var best = [Double](repeating: .infinity, count: candidates.count)
        let chain = 6
        for round in 0 ..< 6 {
            for (index, candidate) in candidates.enumerated() {
                Stream().synchronize()
                let t0 = DispatchTime.now().uptimeNanoseconds
                var outputs: [MLXArray] = []
                for _ in 0 ..< chain {
                    let (y, s) = candidate.body(w)
                    outputs.append(y)
                    outputs.append(s)
                }
                eval(outputs)
                Stream().synchronize()
                let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 / Double(chain)
                // Round 0 compiles the pipelines.
                if round > 0 { best[index] = min(best[index], ms) }
            }
        }
        let winner = best.indices.min(by: { best[$0] < best[$1] }) ?? 0
        let chosen = candidates[winner].variant
        let geometry = Geometry(
            dtype: String(describing: dtype), keyHeads: keyHeads, valueHeads: valueHeads,
            valueHeadDim: valueDim)
        let paired = choosePair(w, incumbent: candidates[winner].body)
        let prepared = choosePrepared(w, variant: chosen, paired: paired)
        lock.withLock { selected[geometry] = (chosen, paired, prepared) }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let timings = candidates.indices.map {
            "\(candidates[$0].name)=\(String(format: "%.3f", best[$0]))ms"
        }.joined(separator: " ")
        let message =
            "[qwen4-gdn-prefill-seq] load-time self-check: \(passing.count)/"
            + "\(variants.count) variants exact; T=512 \(timings); "
            + "fallback=\(candidates[winner].name), paired tiles=\(paired), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpGDNPrefillSeq`'s load-time check and choice (one GDN layer's
    /// geometry covers every GDN layer), so serving never syncs on it.
    func prepareGDNPrefillSeqSelfCheck() {
        guard let gdn = model.layers.first(where: { $0.linearAttn != nil })?.linearAttn else {
            return
        }
        Qwen4ExpGDNPrefillSeq.prepare(
            keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, keyDim: gdn.headKDim,
            valueDim: gdn.headVDim)
        Qwen4ExpGDNPrefillPrework.prepareSliding(gdn)
    }
}

private let gdnPrefillSeqHeader = """
    #include <metal_stdlib>
    using namespace metal;
    """

private func gdnPrefillSeqSource(blockT: Int, valueBlock: Int) -> String {
    """
        constexpr int TB = \(blockT);
        constexpr int DB = \(valueBlock);
        const int tid = thread_position_in_threadgroup.x;
        const int blk = threadgroup_position_in_grid.x;
        const int hv  = threadgroup_position_in_grid.y;
        const int b   = threadgroup_position_in_grid.z;
        const int hk  = hv / (Hv / Hk);
        const int dv0 = blk * DB;

        // Preserve the canonical gated_delta_step reduction exactly: one
        // 32-lane SIMD group per value row, with each lane owning four
        // contiguous Dk values. Eight SIMD groups cover DB / 8 value rows
        // each.
        constexpr int SIMD_GROUPS = 8;
        constexpr int DV_PER_SIMD = DB / SIMD_GROUPS;
        const int simd = tid / 32;
        const int lane = tid % 32;
        const int d0 = lane * 4;

        threadgroup InT k_s[TB][Dk + 8];
        threadgroup InT q_s[TB][Dk + 8];
        threadgroup InT v_s[TB][DB + 8];
        threadgroup float g_s[TB];
        threadgroup float b_s[TB];

        const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        const size_t krow = (size_t)Hk * Dk;

        float st[DV_PER_SIMD][4];
        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            const device float* S_in =
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) st[j][i] = S_in[i];
        }

        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int p = tid; p < tt * Dk; p += 256) {
                const int r = p / Dk, d = p % Dk;
                k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
                q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
            }
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, d = p % DB;
                v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
            }
            for (int p = tid; p < tt; p += 256) {
                g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
                b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int t = 0; t < tt; ++t) {
                const float gt = g_s[t];
                const float bt = b_s[t];
                for (int j = 0; j < DV_PER_SIMD; ++j) {
                    const int dv = simd * DV_PER_SIMD + j;
                    float kv_mem = 0.0f;
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        float kv_compensation = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            st[j][i] = st[j][i] * gt;
                            const float product =
                                st[j][i] * (float)k_s[t][d0 + i];
                            const float corrected = product - kv_compensation;
                            const float next_sum = kv_mem + corrected;
                            kv_compensation = (next_sum - kv_mem) - corrected;
                            kv_mem = next_sum;
                        }
                    }
                    kv_mem = simd_sum(kv_mem);
                    const float delta =
                        ((float)v_s[t][dv] - kv_mem) * bt;

                    float out = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        st[j][i] =
                            st[j][i] + (float)k_s[t][d0 + i] * delta;
                        out += st[j][i] * (float)q_s[t][d0 + i];
                    }
                    out = simd_sum(out);
                    if (lane == 0) {
                        y_base[(size_t)(t0 + t) * Hv * Dv + dv] =
                            (InT)out;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            device float* S_out =
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) S_out[i] = st[j][i];
        }
    """
}

private func gdnPrefillSeqDeferredSource(blockT: Int, valueBlock: Int) -> String {
    """
        constexpr int TB = \(blockT);
        constexpr int DB = \(valueBlock);
        const int tid = thread_position_in_threadgroup.x;
        const int blk = threadgroup_position_in_grid.x;
        const int hv  = threadgroup_position_in_grid.y;
        const int b   = threadgroup_position_in_grid.z;
        const int hk  = hv / (Hv / Hk);
        const int dv0 = blk * DB;

        constexpr int SIMD_GROUPS = 8;
        constexpr int DV_PER_SIMD = DB / SIMD_GROUPS;
        const int simd = tid / 32;
        const int lane = tid % 32;
        const int d0 = lane * 4;

        threadgroup InT k_s[TB][Dk + 8];
        threadgroup InT q_s[TB][Dk + 8];
        threadgroup InT v_s[TB][DB + 8];
        threadgroup float g_s[TB];
        threadgroup float b_s[TB];
        threadgroup InT y_s[TB][DB];

        const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        const size_t krow = (size_t)Hk * Dk;

        float st[DV_PER_SIMD][4];
        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            const device float* S_in =
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) st[j][i] = S_in[i];
        }

        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int p = tid; p < tt * Dk; p += 256) {
                const int r = p / Dk, d = p % Dk;
                k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
                q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
            }
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, d = p % DB;
                v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
            }
            for (int p = tid; p < tt; p += 256) {
                g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
                b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float pend[DV_PER_SIMD];
            for (int t = 0; t < tt; ++t) {
                const float gt = g_s[t];
                const float bt = b_s[t];
                for (int j = 0; j < DV_PER_SIMD; ++j) {
                    const int dv = simd * DV_PER_SIMD + j;
                    float kv_mem = 0.0f;
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        float kv_compensation = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            st[j][i] = st[j][i] * gt;
                            const float product =
                                st[j][i] * (float)k_s[t][d0 + i];
                            const float corrected = product - kv_compensation;
                            const float next_sum = kv_mem + corrected;
                            kv_compensation = (next_sum - kv_mem) - corrected;
                            kv_mem = next_sum;
                        }
                    }
                    // The previous step's y reduction, off the recurrence's
                    // critical path (the same lane values, so the same sum).
                    if (t > 0) {
                        const float yprev = simd_sum(pend[j]);
                        if (lane == 0) {
                            y_s[t - 1][dv] = (InT)yprev;
                        }
                    }
                    kv_mem = simd_sum(kv_mem);
                    const float delta =
                        ((float)v_s[t][dv] - kv_mem) * bt;

                    float out = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        st[j][i] =
                            st[j][i] + (float)k_s[t][d0 + i] * delta;
                        out += st[j][i] * (float)q_s[t][d0 + i];
                    }
                    pend[j] = out;
                }
            }
            for (int j = 0; j < DV_PER_SIMD; ++j) {
                const float ylast = simd_sum(pend[j]);
                if (lane == 0) {
                    y_s[tt - 1][simd * DV_PER_SIMD + j] = (InT)ylast;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, c = p % DB;
                y_base[(size_t)(t0 + r) * Hv * Dv + c] = y_s[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            device float* S_out =
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) S_out[i] = st[j][i];
        }
    """
}

/// Each SIMD group owns two adjacent value rows. A four-step tile delays
/// only the independent y reductions. There is no threadgroup exchange.
private let gdnPrefillPairSource = gdnPrefillRegisterSource(rows: 2, steps: 4)

/// Keep eight deferred partials in either schedule. Four adjacent value
/// rows share each Q/K fragment, with twice the state per lane. Rows are
/// independent. A step never crosses its own row's update or Kahan chain.
private func gdnPrefillRegisterSource(rows: Int, steps: Int) -> String {
    """
    using Four = metal::vec<InT, 4>;
    using Two = metal::vec<InT, \(rows)>;
    const int lane = thread_index_in_simdgroup;
    const int dv = \(rows) * thread_position_in_grid.y;
    const int hv = thread_position_in_grid.z;
    const int hk = hv / (Hv / Hk);
    const int T = q_shape[1];
    const int d0 = lane * 4;
    const size_t base = (hv * Dv + dv) * Dk + d0;
    const bool wide = ((reinterpret_cast<ulong>(q) | reinterpret_cast<ulong>(k)) & 7ul) == 0;
    float st[\(rows)][4];
    for (int j = 0; j < \(rows); ++j) {
        for (int i = 0; i < 4; ++i) st[j][i] = state_in[base + j * Dk + i];
    }
    for (int t0 = 0; t0 < T; t0 += \(steps)) {
        float pending[\(steps)][\(rows)];
        #pragma clang loop unroll(full)
        for (int r = 0; r < \(steps); ++r) {
            const size_t t = size_t(t0 + r);
            const size_t off = (t * Hk + hk) * Dk + d0;
            const size_t h = t * Hv + hv;
            const float gt = g[h], bt = beta[h];
            Four kt, qt;
            if (wide) {
                kt = *(const device Four*)(k + off);
                qt = *(const device Four*)(q + off);
            } else {
                for (int i = 0; i < 4; ++i) {
                    kt[i] = k[off + i];
                    qt[i] = q[off + i];
                }
            }

            float kv[\(rows)];
            for (int j = 0; j < \(rows); ++j) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float sum = 0.0f;
                float compensation = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[j][i] = st[j][i] * gt;
                    const float product = st[j][i] * (float)kt[i];
                    const float corrected = product - compensation;
                    const float next = sum + corrected;
                    compensation = (next - sum) - corrected;
                    sum = next;
                }
                kv[j] = sum;
            }
            for (int j = 0; j < \(rows); ++j) {
                const float mem = simd_sum(kv[j]);
                const float delta = ((float)v[h * Dv + dv + j] - mem) * bt;
                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[j][i] = st[j][i] + (float)kt[i] * delta;
                    out += st[j][i] * (float)qt[i];
                }
                pending[r][j] = out;
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < \(steps); ++r) {
            Two pair;
            for (int j = 0; j < \(rows); ++j) pair[j] = (InT)simd_sum(pending[r][j]);
            if (lane == 0) {
                const size_t off = (size_t(t0 + r) * Hv + hv) * Dv + dv;
                *(device Two*)(y + off) = pair;
            }
        }
    }
    for (int j = 0; j < \(rows); ++j) {
        for (int i = 0; i < 4; ++i) state_out[base + j * Dk + i] = st[j][i];
    }
    """
}

extension Qwen4ExpGDNPrefillSeq {
    private static let fourKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_four2",
        inputNames: ["q", "k", "v", "g", "beta", "state_in"],
        outputNames: ["y", "state_out"], source: gdnPrefillRegisterSource(rows: 4, steps: 2),
        header: gdnPrefillSeqHeader)

    /// Bind the current winner or its cold four-row challenger. Never
    /// reuse a launch for a different length or tournament result.
    private struct Prepared {
        let stream = StreamOrDevice.default
        let length: MaterializedArray?
        let launch: MLXFast.MLXFastKernel.Launch
        let steps: Int

        func apply(
            q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray
        ) -> (MLXArray, MLXArray)? {
            guard stream == .default, Device.defaultDevice().deviceType == .gpu,
                q.shape == [1, steps, 16, 128], k.shape == q.shape,
                v.shape == [1, steps, 32, 128],
                q.dtype == .bfloat16, k.dtype == .bfloat16, v.dtype == .bfloat16,
                g.shape == [1, steps, 32], beta.shape == g.shape,
                g.dtype == .float32, beta.dtype == .float32,
                state.shape == [1, 32, 128, 128], state.dtype == .float32
            else { return nil }
            var args = [q, k, v, g, beta, state]
            if let length { args.append(length) }
            let out =
                (try? withError { fault -> [MLXArray] in
                    let result = launch(args)
                    try fault.check()
                    return result
                }) ?? []
            guard out.count == 2, out[0].shape == v.shape, out[0].dtype == .bfloat16,
                out[1].shape == state.shape, out[1].dtype == .float32
            else { return nil }
            return (out[0], out[1])
        }
    }

    private static func makePrepared(
        steps: Int, variant: Variant?, paired: Bool, four: Bool, fault: ErrorBox
    ) throws -> Prepared? {
        let built: MLXFast.MLXFastKernel
        let grid: (Int, Int, Int)
        let group: (Int, Int, Int)
        let scalar: MaterializedArray?
        if four || paired {
            built = four ? fourKernel : pairKernel
            grid = (32, four ? 32 : 64, 32)
            group = (32, 4, 1)
            scalar = nil
        } else if let variant {
            built = kernel(
                blockT: blockT(for: .bfloat16), valueBlock: variant.valueBlock,
                deferY: variant.deferY)
            grid = (threads * (128 / variant.valueBlock), 32, 1)
            group = (threads, 1, 1)
            let value = MLXArray(steps)
            try fault.check()
            try checkedEval(value)
            let constant = value.materialized()
            try fault.check()
            guard constant.ndim == 0, constant.dtype == .int32,
                constant.item(Int32.self) == Int32(steps)
            else { return nil }
            scalar = constant
        } else {
            return nil
        }
        try fault.check()
        let launch = built.prepare(
            template: [("InT", DType.bfloat16), ("Dk", 128), ("Dv", 128), ("Hk", 16), ("Hv", 32)],
            grid: grid, threadGroup: group,
            outputShapes: [[1, steps, 32, 128], [1, 32, 128, 128]],
            outputDTypes: [.bfloat16, .float32])
        try fault.check()
        return Prepared(length: scalar, launch: launch, steps: steps)
    }

    // Reuse a launch only for the shape qualified in prepare. The first
    // arm is the current blocked or paired winner with identical arguments.
    // The four-row challenger uses the same Kahan dot and sequential state.
    private static func choosePrepared(_ first: Window, variant: Variant?, paired: Bool) -> Prepared? {
        let steps = first.q.dim(1)
        guard Qwen4ExpGDNPromptPlan.enabled, paired || variant != nil, steps >= minT,
            steps.isMultiple(of: 4), Device.defaultDevice().deviceType == .gpu,
            first.q.dtype == .bfloat16, first.q.shape == [1, steps, 16, 128],
            first.v.shape == [1, steps, 32, 128]
        else { return nil }
        return try? withError { fault -> Prepared? in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            guard let baseline = try makePrepared(
                steps: steps, variant: variant, paired: paired, four: false, fault: fault)
            else { return nil }
            func outputs(_ plan: Prepared, _ w: Window) -> [MLXArray] {
                guard let y = plan.apply(q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state)
                else { return [] }
                return [y.0, y.1]
            }
            // Compare the prepared descriptor to the exact same grid used by
            // the selected kernel. A short launch cannot qualify this route.
            let expected: [MLXArray]
            if paired {
                expected = pair(first)
            } else if let variant {
                let built = kernel(
                    blockT: blockT(for: .bfloat16), valueBlock: variant.valueBlock,
                    deferY: variant.deferY)
                let n = MLXArray(steps)
                try fault.check()
                expected = built(
                    [first.q, first.k, first.v, first.g, first.beta, first.state, n],
                    template: [("InT", DType.bfloat16), ("Dk", 128), ("Dv", 128), ("Hk", 16), ("Hv", 32)],
                    grid: (threads * (128 / variant.valueBlock), 32, 1),
                    threadGroup: (threads, 1, 1), outputShapes: [first.v.shape, first.state.shape],
                    outputDTypes: [.bfloat16, .float32])
            } else { return nil }
            try fault.check()
            let actual = outputs(baseline, first)
            guard expected.count == 2, actual.count == 2,
                try Qwen4ExpGDNPrefill.sameBits(expected, actual)
            else { return nil }
            guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PREFILL_FOUR") else { return baseline }
            let faster = try? withError { challenge -> Prepared? in
                guard let next = try makePrepared(
                    steps: steps, variant: variant, paired: paired, four: true, fault: challenge)
                else { return nil }
                var cases = [first]
                for i in 1 ... 2 {
                    var w = randomWindow(
                        seed: UInt64(9_230 + i), T: steps, keyHeads: 16, valueHeads: 32,
                        keyDim: 128, valueDim: 128, dtype: .bfloat16)
                    try challenge.check()
                    if i == 1 {
                        let zeros = MLXArray.zeros(w.state.shape, dtype: .float32)
                        try challenge.check()
                        try checkedEval(zeros)
                        w = Window(q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: zeros)
                    }
                    cases.append(w)
                }
                for w in cases {
                    let reference = outputs(baseline, w)
                    let alternative = outputs(next, w)
                    try challenge.check()
                    guard reference.count == 2, alternative.count == 2,
                        try Qwen4ExpGDNPrefill.sameBits(reference, alternative)
                    else { return nil }
                }
                let wins = try Qwen4ExpKernelChoice.preferAlternative(
                    "GDN four value rows and prepared state", outputs: 2
                ) { useNew, i in
                    outputs(useNew ? next : baseline, cases[i])
                }
                try challenge.check()
                return wins ? next : nil
            }
            return faster ?? baseline
        }
    }
}
