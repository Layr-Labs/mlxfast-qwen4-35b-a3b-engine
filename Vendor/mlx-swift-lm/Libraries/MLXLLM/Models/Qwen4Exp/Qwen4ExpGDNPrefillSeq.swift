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

    private struct PreparedKey: Hashable {
        let batch: Int
        let tokens: Int
        let dtype: String
        let keyDim: Int
        let valueDim: Int
        let keyHeads: Int
        let valueHeads: Int
        let valueBlock: Int
        let deferY: Bool
    }

    private struct PreparedLaunch {
        let launch: MLXFast.MLXFastKernel.Launch
        let tokensScalar: MLXArray
    }

    enum FastKind: String, CaseIterable, Sendable {
        case p8v, p8g1, p8g2, p8g8, p8g16, p8d2, p8d4, p4v
        case p8zv, p8zg1, p8zg2, p8zd2
        var rowsPerSG: Int { self == .p4v ? 8 : 4 }
        var isZeroSpill: Bool {
            switch self {
            case .p8zv, .p8zg1, .p8zg2, .p8zd2: true
            default: false
            }
        }
        var tgSG: Int {
            switch self {
            case .p8g1, .p8zg1: 1
            case .p8g2, .p8zg2: 2
            case .p8g8: 8
            case .p8g16: 16
            default: 4
            }
        }
    }

    private static let fusedGatesEnabled: Bool = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_FUSED_GATES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(r ?? "")
    }()

    private static let fastMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_FAST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(r) { return "off" }
        return FastKind(rawValue: r)?.rawValue ?? "race"
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected:
        [Geometry: (variant: Variant?, paired: Bool)] = [:]
    nonisolated(unsafe) private static var selectedFast: [Geometry: FastKind] = [:]
    nonisolated(unsafe) private static var selectedFusedFast: [Geometry: FastKind] = [:]
    nonisolated(unsafe) private static var fastLaunches: [String: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var fastKernels: [FastKind: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var fusedFastLaunches: [String: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var fusedFastKernels: [FastKind: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]
    /// Launches bound once per shape (`MLXFastKernel.prepare`): the same
    /// kernel, template, grid and outputs, so the same bits; only the
    /// per-call config rebuild drops. Bounded.
    nonisolated(unsafe) private static var preparedLaunches: [PreparedKey: PreparedLaunch] = [:]
    nonisolated(unsafe) private static var pairLaunches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
    private static let preparedLaunchLimit = 64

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

    private static func cachedPreparedLaunch(
        B: Int, T: Int, dtype: DType, Dk: Int, Dv: Int, Hk: Int, Hv: Int,
        stateShape: [Int], valueBlock: Int, deferY: Bool
    ) -> PreparedLaunch {
        let key = PreparedKey(
            batch: B, tokens: T, dtype: String(describing: dtype), keyDim: Dk, valueDim: Dv,
            keyHeads: Hk, valueHeads: Hv, valueBlock: valueBlock, deferY: deferY)
        if let existing = lock.withLock({ preparedLaunches[key] }) {
            return existing
        }
        let built = kernel(blockT: blockT(for: dtype), valueBlock: valueBlock, deferY: deferY)
        let template: [(String, any KernelTemplateArg)] = [
            ("InT", dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ]
        let grid: (Int, Int, Int) = (threads * (Dv / valueBlock), Hv, B)
        let threadGroup: (Int, Int, Int) = (threads, 1, 1)
        let outputShapes: [[Int]] = [[B, T, Hv, Dv], stateShape]
        let outputDTypes: [DType] = [dtype, .float32]
        let launch: MLXFast.MLXFastKernel.Launch = built.prepare(
            template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: outputShapes, outputDTypes: outputDTypes)
        let tokensScalar = MLXArray(T)
        eval(tokensScalar)
        let entry = PreparedLaunch(launch: launch, tokensScalar: tokensScalar)
        lock.withLock {
            if preparedLaunches.count >= preparedLaunchLimit {
                preparedLaunches.removeAll(keepingCapacity: true)
            }
            preparedLaunches[key] = entry
        }
        return entry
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
        if Qwen4ExpGDNPromptPlan.enabled {
            let prepared = cachedPreparedLaunch(
                B: B, T: T, dtype: q.dtype, Dk: q.dim(3), Dv: Dv, Hk: q.dim(2), Hv: Hv,
                stateShape: state.shape, valueBlock: valueBlock, deferY: deferY)
            let inputs: [MLXArray] = [q, k, v, g, beta, state, prepared.tokensScalar]
            let outputs = prepared.launch(inputs)
            return (outputs[0], outputs[1])
        }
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
        guard enabledInProcess, sharedPathIsExactBlocked, q.ndim == 4, v.ndim == 4 else {
            return nil
        }
        let geom = geometry(q: q, v: v)
        let (fusedFast, fast, plan) = lock.withLock {
            (selectedFusedFast[geom], selectedFast[geom], selected[geom])
        }
        guard fusedFast != nil || fast != nil || plan != nil else { return nil }
        if let fusedFast, fusedGatesEnabled, q.dtype == .bfloat16, q.dim(1) >= minT,
            q.dim(3) == keyHeadDim, v.dim(3) == keyHeadDim, q.dim(2) > 0, v.dim(2) % q.dim(2) == 0,
            a.dtype == .bfloat16, b.dtype == .bfloat16, aLog.dtype == .bfloat16, dtBias.dtype == .bfloat16,
            Device.defaultDevice().deviceType == .gpu
        {
            let st = state.dtype == .float32 ? state : state.asType(.float32)
            let out = runFusedFast(
                fusedFast, q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: st)
            if out.count == 2 { return (out[0], out[1]) }
        }
        if let fast, q.dtype == .bfloat16, q.dim(1) >= minT, q.dim(3) == keyHeadDim,
            v.dim(3) == keyHeadDim, q.dim(2) > 0, v.dim(2) % q.dim(2) == 0,
            Device.defaultDevice().deviceType == .gpu
        {
            let (g, beta) = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: aLog, dtBias: dtBias)
            let st = state.dtype == .float32 ? state : state.asType(.float32)
            let out = runFast(fast, q: q, k: k, v: v, g: g, beta: beta, state: st)
            if out.count == 2 { return (out[0], out[1]) }
        }
        guard let plan, covers(q: q, v: v, valueBlock: plan.variant?.valueBlock ?? 32)
        else { return nil }
        let paired = plan.paired && q.dim(1).isMultiple(of: 4)
            && Device.defaultDevice().deviceType == .gpu
        guard paired || plan.variant != nil else { return nil }
        let (g, beta) = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: aLog, dtBias: dtBias)
        let state = state.dtype == .float32 ? state : state.asType(.float32)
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

    /// `pairKernel`'s launch for `t` tokens, bound once (see `preparedLaunches`).
    private static func pairLaunch(tokens t: Int) -> MLXFast.MLXFastKernel.Launch {
        if let existing = lock.withLock({ pairLaunches[t] }) {
            return existing
        }
        let template: [(String, any KernelTemplateArg)] = [
            ("InT", DType.bfloat16), ("Dk", 128), ("Dv", 128), ("Hk", 16), ("Hv", 32),
        ]
        let grid: (Int, Int, Int) = (32, 64, 32)
        let threadGroup: (Int, Int, Int) = (32, 4, 1)
        let outputShapes: [[Int]] = [[1, t, 32, 128], [1, 32, 128, 128]]
        let outputDTypes: [DType] = [.bfloat16, .float32]
        let launch: MLXFast.MLXFastKernel.Launch = pairKernel.prepare(
            template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: outputShapes, outputDTypes: outputDTypes)
        lock.withLock {
            if pairLaunches.count >= preparedLaunchLimit {
                pairLaunches.removeAll(keepingCapacity: true)
            }
            pairLaunches[t] = launch
        }
        return launch
    }

    private static func pair(_ w: Window) -> [MLXArray] {
        let t = w.q.dim(1)
        guard t >= minT, t.isMultiple(of: 4), w.q.shape == [1, t, 16, 128],
            w.k.shape == w.q.shape, w.v.shape == [1, t, 32, 128],
            w.q.dtype == .bfloat16, w.k.dtype == .bfloat16, w.v.dtype == .bfloat16,
            w.g.shape == [1, t, 32], w.beta.shape == w.g.shape,
            w.g.dtype == .float32, w.beta.dtype == .float32,
            w.state.shape == [1, 32, 128, 128], w.state.dtype == .float32
        else { return [] }
        // The guard fixes the shapes `pairLaunch` binds: y = v's, state's.
        let inputs: [MLXArray] = [w.q, w.k, w.v, w.g, w.beta, w.state]
        let launch: MLXFast.MLXFastKernel.Launch = pairLaunch(tokens: t)
        let outputs = launch(inputs)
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
        let chosenFast = chooseFast(
            geometry: geometry, keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim,
            valueDim: valueDim, dtype: dtype, incumbent: candidates[winner].body)
        let chosenFusedFast = chooseFusedFast(
            geometry: geometry, keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim,
            valueDim: valueDim, dtype: dtype, baselineFast: chosenFast,
            incumbent: candidates[winner].body)
        lock.withLock {
            selected[geometry] = (chosen, paired)
            selectedFast[geometry] = chosenFast
            selectedFusedFast[geometry] = chosenFusedFast
        }
        // Bind the serving launches now: the split prompt's 256-token halves
        // (`Qwen4ExpGDNPrefill`) and whole 512-token windows.
        for t in [256, 512] {
            if let chosenFusedFast {
                _ = cachedFusedFastLaunch(
                    chosenFusedFast, B: 1, T: t, Hk: keyHeads, Hv: valueHeads, Dk: keyDim,
                    Dv: valueDim, dtype: dtype)
            }
            if let chosenFast {
                _ = cachedFastLaunch(
                    chosenFast, B: 1, T: t, Hk: keyHeads, Hv: valueHeads, Dk: keyDim,
                    Dv: valueDim, dtype: dtype)
            }
            if paired { _ = pairLaunch(tokens: t) }
            if Qwen4ExpGDNPromptPlan.enabled, let chosen {
                _ = cachedPreparedLaunch(
                    B: 1, T: t, dtype: dtype, Dk: keyDim, Dv: valueDim, Hk: keyHeads,
                    Hv: valueHeads, stateShape: [1, valueHeads, valueDim, keyDim],
                    valueBlock: chosen.valueBlock, deferY: chosen.deferY)
            }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let timings = candidates.indices.map {
            "\(candidates[$0].name)=\(String(format: "%.3f", best[$0]))ms"
        }.joined(separator: " ")
        let message =
            "[qwen4-gdn-prefill-seq] load-time self-check: \(passing.count)/"
            + "\(variants.count) variants exact; T=512 \(timings); "
            + "fallback=\(candidates[winner].name), paired tiles=\(paired), "
            + "fast=\(chosenFast?.rawValue ?? "off"), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    private static func cachedFastLaunch(
        _ kind: FastKind, B: Int, T: Int, Hk: Int, Hv: Int, Dk: Int, Dv: Int, dtype: DType
    ) -> MLXFast.MLXFastKernel.Launch {
        let key = "\(kind.rawValue)_\(B)_\(T)_\(Hk)_\(Hv)_\(Dk)_\(Dv)_\(dtype)"
        return lock.withLock {
            if let l = fastLaunches[key] { return l }
            let k = fastKernels[kind] ?? {
                let built = MLXFast.metalKernel(
                    name: "darkbloom_qwen4_gdn_prefill_\(kind.rawValue)",
                    inputNames: ["q", "k", "v", "g", "beta", "state_in"],
                    outputNames: ["y", "state_out"],
                    source: gdnPrefillFastSource(kind),
                    header: kind.isZeroSpill ? gdnPrefillZeroSpillHeader : gdnPrefillSeqHeader,
                    ensureRowContiguous: true)
                fastKernels[kind] = built
                return built
            }()
            let l = k.prepare(
                template: [("InT", dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
                grid: (32, Dv / kind.rowsPerSG, Hv * B),
                threadGroup: (32, kind.tgSG, 1),
                outputShapes: [[B, T, Hv, Dv], [B, Hv, Dv, Dk]],
                outputDTypes: [dtype, .float32])
            if fastLaunches.count >= preparedLaunchLimit { fastLaunches.removeAll() }
            fastLaunches[key] = l
            return l
        }
    }

    private static func runFast(
        _ kind: FastKind, q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray,
        state: MLXArray
    ) -> [MLXArray] {
        cachedFastLaunch(
            kind, B: q.dim(0), T: q.dim(1), Hk: q.dim(2), Hv: v.dim(2), Dk: q.dim(3),
            Dv: v.dim(3), dtype: q.dtype
        )([q, k, v, g, beta, state])
    }

    /// 0-ULP check against both DB=32 and `incumbent`, then cold-DRAM race across
    /// 10 independent `T=512` windows (`~100 MB >> 48 MB` M5 Max SLC, `cutoff=0.985`).
    private static func chooseFast(
        geometry: Geometry, keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int,
        dtype: DType, incumbent: (Window) -> (MLXArray, MLXArray)
    ) -> FastKind? {
        guard fastMode != "off", dtype == .bfloat16, keyDim == 128, valueDim == 128,
            Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let cands =
            fastMode == "race"
            ? FastKind.allCases
            : FastKind.allCases.filter { $0.rawValue == fastMode }
        guard !cands.isEmpty else { return nil }
        var testWins = [Window]()
        for (i, t) in [512, 256, 77, 160].enumerated() {
            testWins.append(
                randomWindow(
                    seed: UInt64(9500 + i), T: t, keyHeads: keyHeads, valueHeads: valueHeads,
                    keyDim: keyDim, valueDim: valueDim, dtype: dtype))
        }
        var ok = [FastKind]()
        for kind in cands {
            var pass = true
            for w in testWins where pass {
                let got = runFast(kind, q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state)
                guard got.count == 2 else { pass = false; break }
                let ref = run(
                    q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state, valueBlock: 32,
                    deferY: false)
                let inc = incumbent(w)
                pass =
                    ((try? Qwen4ExpGDNPrefill.sameBits(got, [ref.0, ref.1])) ?? false)
                    && ((try? Qwen4ExpGDNPrefill.sameBits(got, [inc.0, inc.1])) ?? false)
            }
            if pass { ok.append(kind) }
        }
        guard !ok.isEmpty else {
            FileHandle.standardError.write(
                Data("[qwen4-gdn-prefill-fast] 0/\(cands.count) passed 0-ULP check\n".utf8))
            return nil
        }
        if fastMode != "race" {
            FileHandle.standardError.write(
                Data("[qwen4-gdn-prefill-fast] forced \(ok[0].rawValue)\n".utf8))
            return ok[0]
        }
        // 10 independent T=512 windows (~100 MB >> 48 MB SLC).
        let raceWins = (0 ..< 10).map { i in
            randomWindow(
                seed: UInt64(9600 + i), T: 512, keyHeads: keyHeads, valueHeads: valueHeads,
                keyDim: keyDim, valueDim: valueDim, dtype: dtype)
        }
        func smp(_ kind: FastKind?) -> Double? {
            var outs = [MLXArray]()
            outs.reserveCapacity(raceWins.count * 2)
            for w in raceWins {
                if let kind {
                    outs += runFast(kind, q: w.q, k: w.k, v: w.v, g: w.g, beta: w.beta, state: w.state)
                } else {
                    let (y, s) = incumbent(w)
                    outs.append(y)
                    outs.append(s)
                }
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            eval(outs)
            let dt = DispatchTime.now().uptimeNanoseconds - t0
            return dt == 0 ? nil : Double(dt)
        }
        var best: FastKind? = nil
        var notes = [String]()
        for cand in ok {
            guard smp(best) != nil, smp(cand) != nil else { continue }
            var rs = [Double]()
            let trials = 12
            var valid = true
            for t in 0 ..< trials {
                let af = t % 2 == 1
                guard let a = smp(af ? cand : best), let b = smp(af ? best : cand) else {
                    valid = false; break
                }
                rs.append(af ? a / b : b / a)
            }
            if valid, rs.count == trials {
                let med = rs.sorted()[trials / 2]
                notes.append(String(format: "%@=%.4f", cand.rawValue, med))
                if med < 0.985 { best = cand }
            }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-gdn-prefill-fast] 10 cold T=512: winner=\(best?.rawValue ?? "incumbent") [\(notes.joined(separator: ", "))]\n"
                    .utf8))
        return best
    }

    private static func cachedFusedFastLaunch(
        _ kind: FastKind, B: Int, T: Int, Hk: Int, Hv: Int, Dk: Int, Dv: Int, dtype: DType
    ) -> MLXFast.MLXFastKernel.Launch {
        let key = "fg_\(kind.rawValue)_\(B)_\(T)_\(Hk)_\(Hv)_\(Dk)_\(Dv)_\(dtype)"
        return lock.withLock {
            if let l = fusedFastLaunches[key] { return l }
            let k = fusedFastKernels[kind] ?? {
                let built = MLXFast.metalKernel(
                    name: "darkbloom_qwen4_gdn_prefill_fg_\(kind.rawValue)",
                    inputNames: ["q", "k", "v", "a", "b", "a_log", "dt_bias", "state_in"],
                    outputNames: ["y", "state_out"],
                    source: gdnPrefillZeroSpillSource(kind, fusedGates: true),
                    header: gdnPrefillZeroSpillHeader, ensureRowContiguous: true)
                fusedFastKernels[kind] = built
                return built
            }()
            let l = k.prepare(
                template: [("InT", dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
                grid: (32, Dv / kind.rowsPerSG, Hv * B),
                threadGroup: (32, kind.tgSG, 1),
                outputShapes: [[B, T, Hv, Dv], [B, Hv, Dv, Dk]],
                outputDTypes: [dtype, .float32])
            if fusedFastLaunches.count >= preparedLaunchLimit { fusedFastLaunches.removeAll() }
            fusedFastLaunches[key] = l
            return l
        }
    }

    private static func runFusedFast(
        _ kind: FastKind, q: MLXArray, k: MLXArray, v: MLXArray,
        a: MLXArray, b: MLXArray, aLog: MLXArray, dtBias: MLXArray, state: MLXArray
    ) -> [MLXArray] {
        cachedFusedFastLaunch(
            kind, B: q.dim(0), T: q.dim(1), Hk: q.dim(2), Hv: v.dim(2), Dk: q.dim(3),
            Dv: v.dim(3), dtype: q.dtype
        )([q, k, v, a, b, aLog, dtBias, state])
    }

    private struct FusedWindow {
        let q, k, v, a, b, aLog, dtBias, state: MLXArray
    }

    private static func randomFusedWindow(
        seed: UInt64, T: Int, keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int,
        dtype: DType
    ) -> FusedWindow {
        let key = MLXRandom.split(key: MLXRandom.key(seed), into: 8)
        let rawQ = MLXRandom.normal([1, T, keyHeads, keyDim], key: key[0])
        let rawK = MLXRandom.normal([1, T, keyHeads, keyDim], key: key[1])
        let q = (rawQ * rsqrt((rawQ * rawQ).sum(axis: -1, keepDims: true))
            * pow(Float(keyDim), -0.5)).asType(dtype)
        let k = (rawK * rsqrt((rawK * rawK).sum(axis: -1, keepDims: true))).asType(dtype)
        let v = MLXRandom.normal([1, T, valueHeads, valueDim], key: key[2]).asType(dtype)
        let a = (MLXRandom.normal([1, T, valueHeads], key: key[3]) * 2.0).asType(dtype)
        let b = (MLXRandom.normal([1, T, valueHeads], key: key[4]) * 2.0).asType(dtype)
        let aLog = (MLXRandom.normal([valueHeads], key: key[5]) * 0.5 - 1.5).asType(dtype)
        let dtBias = (MLXRandom.normal([valueHeads], key: key[6]) * 0.5).asType(dtype)
        let state = MLXRandom.normal([1, valueHeads, valueDim, keyDim], key: key[7]) * 0.1
        eval(q, k, v, a, b, aLog, dtBias, state)
        return FusedWindow(q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: state)
    }

    /// 0-ULP bit-check against `Qwen4ExpFusions.gdnGates` + DB=32, then end-to-end
    /// cold-DRAM race across 10 independent `T=512` windows (`cutoff=0.985`).
    private static func chooseFusedFast(
        geometry: Geometry, keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int,
        dtype: DType, baselineFast: FastKind?, incumbent: (Window) -> (MLXArray, MLXArray)
    ) -> FastKind? {
        guard fusedGatesEnabled, fastMode != "off", dtype == .bfloat16, keyDim == 128, valueDim == 128,
            Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let cands: [FastKind] = [.p8zg1, .p8zg2, .p8zv, .p8zd2]
        var testWins = [FusedWindow]()
        for (i, t) in [512, 256, 77, 160].enumerated() {
            testWins.append(
                randomFusedWindow(
                    seed: UInt64(9700 + i), T: t, keyHeads: keyHeads, valueHeads: valueHeads,
                    keyDim: keyDim, valueDim: valueDim, dtype: dtype))
        }
        var ok = [FastKind]()
        for kind in cands {
            var pass = true
            for fw in testWins where pass {
                let got = runFusedFast(
                    kind, q: fw.q, k: fw.k, v: fw.v, a: fw.a, b: fw.b,
                    aLog: fw.aLog, dtBias: fw.dtBias, state: fw.state)
                guard got.count == 2 else { pass = false; break }
                let (g, beta) = Qwen4ExpFusions.gdnGates(
                    a: fw.a, b: fw.b, aLog: fw.aLog, dtBias: fw.dtBias)
                let ref = run(
                    q: fw.q, k: fw.k, v: fw.v, g: g, beta: beta, state: fw.state,
                    valueBlock: 32, deferY: false)
                pass = (try? Qwen4ExpGDNPrefill.sameBits(got, [ref.0, ref.1])) ?? false
            }
            if pass { ok.append(kind) }
        }
        guard !ok.isEmpty else {
            FileHandle.standardError.write(
                Data("[qwen4-gdn-prefill-fg] 0/\(cands.count) passed 0-ULP check\n".utf8))
            return nil
        }
        let raceWins = (0 ..< 10).map { i in
            randomFusedWindow(
                seed: UInt64(9800 + i), T: 512, keyHeads: keyHeads, valueHeads: valueHeads,
                keyDim: keyDim, valueDim: valueDim, dtype: dtype)
        }
        func smp(_ fused: FastKind?) -> Double? {
            var outs = [MLXArray]()
            outs.reserveCapacity(raceWins.count * 2)
            for fw in raceWins {
                if let fused {
                    outs += runFusedFast(
                        fused, q: fw.q, k: fw.k, v: fw.v, a: fw.a, b: fw.b,
                        aLog: fw.aLog, dtBias: fw.dtBias, state: fw.state)
                } else {
                    let (g, beta) = Qwen4ExpFusions.gdnGates(
                        a: fw.a, b: fw.b, aLog: fw.aLog, dtBias: fw.dtBias)
                    if let baselineFast {
                        outs += runFast(
                            baselineFast, q: fw.q, k: fw.k, v: fw.v, g: g, beta: beta,
                            state: fw.state)
                    } else {
                        let (y, st) = incumbent(
                            Window(q: fw.q, k: fw.k, v: fw.v, g: g, beta: beta, state: fw.state))
                        outs.append(y); outs.append(st)
                    }
                }
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            eval(outs)
            let dt = DispatchTime.now().uptimeNanoseconds - t0
            return dt == 0 ? nil : Double(dt)
        }
        var best: FastKind? = nil
        var notes = [String]()
        for cand in ok {
            guard smp(best) != nil, smp(cand) != nil else { continue }
            var rs = [Double]()
            let trials = 12
            var valid = true
            for t in 0 ..< trials {
                let af = t % 2 == 1
                guard let a = smp(af ? cand : best), let b = smp(af ? best : cand) else {
                    valid = false; break
                }
                rs.append(af ? a / b : b / a)
            }
            if valid, rs.count == trials {
                let med = rs.sorted()[trials / 2]
                notes.append(String(format: "%@=%.4f", cand.rawValue, med))
                if med < 0.985 { best = cand }
            }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-gdn-prefill-fg] 10 cold T=512 (incl gdnGates): winner=\(best?.rawValue ?? "unfused") [\(notes.joined(separator: ", "))]\n"
                    .utf8))
        return best
    }
}

private func gdnPrefillFastSource(_ kind: Qwen4ExpGDNPrefillSeq.FastKind) -> String {
    if kind.isZeroSpill { return gdnPrefillZeroSpillSource(kind, fusedGates: false) }
    if kind == .p4v {
        return """
            const int T = q_shape[1];
            const uint n = threadgroup_position_in_grid.z, hv = n % Hv, hk = hv / (Hv / Hk), b_idx = n / Hv;
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const uint lr = lane & 3u, rg = lane >> 2u;
            const uint dv = (threadgroup_position_in_grid.y * 4u + sg) * 8u + rg;
            const uint dk0 = lr * 32u;
            const device InT* q_ = q + (size_t(b_idx) * T * Hk + hk) * Dk + dk0;
            const device InT* k_ = k + (size_t(b_idx) * T * Hk + hk) * Dk + dk0;
            const device InT* v_ = v + (size_t(b_idx) * T * Hv + hv) * Dv + dv;
            device InT* y_ = y + (size_t(b_idx) * T * Hv + hv) * Dv + dv;
            const device float* g_ = g + size_t(b_idx) * T * Hv + hv;
            const device float* b_ = beta + size_t(b_idx) * T * Hv + hv;
            const size_t sb = (size_t(n) * Dv + dv) * Dk + dk0;
            float4 st[8];
            #pragma clang loop unroll(full)
            for (int c = 0; c < 8; ++c) st[c] = *(const device float4*)(state_in + sb + c * 4);
            for (int t = 0; t < T; ++t) {
              const float gt = *g_, bt = *b_, vt = float(*v_);
              float kv_mem;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kc[8];
                #pragma clang loop unroll(full)
                for (int c = 0; c < 8; ++c) {
                  const float4 kf = float4(*(const device vec<InT,4>*)(k_ + c * 4));
                  float cs = 0.0f, cp = 0.0f;
                  #pragma clang loop unroll(full)
                  for (int i = 0; i < 4; ++i) { st[c][i]*=gt; float pr=st[c][i]*kf[i],cr=pr-cp,ns=cs+cr; cp=(ns-cs)-cr; cs=ns; }
                  kc[c] = cs;
                }
                kv_mem = ((kc[0]+kc[1])+(kc[2]+kc[3])) + ((kc[4]+kc[5])+(kc[6]+kc[7]));
              }
              kv_mem += simd_shuffle_xor(kv_mem, 1); kv_mem += simd_shuffle_xor(kv_mem, 2);
              const float delta = (vt - kv_mem) * bt;
              float oc[8];
              #pragma clang loop unroll(full)
              for (int c = 0; c < 8; ++c) {
                const float4 kf = float4(*(const device vec<InT,4>*)(k_ + c * 4));
                const float4 qf = float4(*(const device vec<InT,4>*)(q_ + c * 4));
                float co = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) { st[c][i]+=kf[i]*delta; co+=st[c][i]*qf[i]; }
                oc[c] = co;
              }
              float out; {
                #pragma clang fp reassociate(off)
                out = ((oc[0]+oc[1])+(oc[2]+oc[3])) + ((oc[4]+oc[5])+(oc[6]+oc[7]));
              }
              out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2);
              if (lr == 0) *y_ = InT(out);
              q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y_ += Hv * Dv; g_ += Hv; b_ += Hv;
            }
            #pragma clang loop unroll(full)
            for (int c = 0; c < 8; ++c) *(device float4*)(state_out + sb + c * 4) = st[c];
            """
    }
    let stepBody = """
              const size_t tk = size_t(ts) * (Hk * Dk);
              const size_t tv = size_t(ts) * (Hv * Dv);
              const size_t tg = size_t(ts) * Hv;
              const uint4 kr0 = *(const device uint4*)(k + qk_off + tk);
              const uint4 kr1 = *(const device uint4*)(k + qk_off + tk + 8);
              const float gt = g[gb_off + tg], bt = beta[gb_off + tg], vt = float(v[vy_off + tv]);
              float kv_mem = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kc[4];
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                  const uint2 kw = (c==0)?kr0.xy:(c==1)?kr0.zw:(c==2)?kr1.xy:kr1.zw;
                  const float4 kf = float4(as_type<vec<InT,4>>(kw));
                  float cs = 0.0f, cp = 0.0f;
                  #pragma clang loop unroll(full)
                  for (int i = 0; i < 4; ++i) { st[c][i]*=gt; float pr=st[c][i]*kf[i],cr=pr-cp,ns=cs+cr; cp=(ns-cs)-cr; cs=ns; }
                  kc[c] = cs;
                }
                kv_mem = (kc[0]+kc[1])+(kc[2]+kc[3]);
              }
              kv_mem += simd_shuffle_xor(kv_mem, 1); kv_mem += simd_shuffle_xor(kv_mem, 2); kv_mem += simd_shuffle_xor(kv_mem, 4);
              const float delta = (vt - kv_mem) * bt;
              const uint4 qr0 = *(const device uint4*)(q + qk_off + tk);
              const uint4 qr1 = *(const device uint4*)(q + qk_off + tk + 8);
              float oc[4];
              #pragma clang loop unroll(full)
              for (int c = 0; c < 4; ++c) {
                const uint2 kw = (c==0)?kr0.xy:(c==1)?kr0.zw:(c==2)?kr1.xy:kr1.zw;
                const uint2 qw = (c==0)?qr0.xy:(c==1)?qr0.zw:(c==2)?qr1.xy:qr1.zw;
                const float4 kf = float4(as_type<vec<InT,4>>(kw));
                const float4 qf = float4(as_type<vec<InT,4>>(qw));
                float co = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) { st[c][i]+=kf[i]*delta; co+=st[c][i]*qf[i]; }
                oc[c] = co;
              }
        """
    let delay = kind == .p8d4 ? 4 : (kind == .p8d2 ? 2 : 1)
    let tgSG = kind.tgSG
    let dvExpr = tgSG > 1 ? "(threadgroup_position_in_grid.y * \(tgSG)u + sg) * 4u + rg" : "threadgroup_position_in_grid.y * 4u + rg"
    let loopSrc: String
    if delay == 1 {
        loopSrc = """
            for (int t0 = 0; t0 < T; ++t0) {
              const int ts = t0;
              \(stepBody)
              float out; {
                #pragma clang fp reassociate(off)
                out = (oc[0]+oc[1])+(oc[2]+oc[3]);
              }
              out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2); out += simd_shuffle_xor(out, 4);
              if (lr == 0) y[vy_off + tv] = InT(out);
            }
            """
    } else {
        loopSrc = """
            int t0 = 0;
            for (; t0 + \(delay - 1) < T; t0 += \(delay)) {
              float pend[\(delay)];
              #pragma clang loop unroll(full)
              for (int r = 0; r < \(delay); ++r) {
                const int ts = t0 + r;
                \(stepBody)
                {
                  #pragma clang fp reassociate(off)
                  pend[r] = (oc[0]+oc[1])+(oc[2]+oc[3]);
                }
              }
              #pragma clang loop unroll(full)
              for (int r = 0; r < \(delay); ++r) {
                float out = pend[r];
                out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2); out += simd_shuffle_xor(out, 4);
                if (lr == 0) y[vy_off + size_t(t0 + r) * (Hv * Dv)] = InT(out);
              }
            }
            for (; t0 < T; ++t0) {
              const int ts = t0;
              \(stepBody)
              float out; {
                #pragma clang fp reassociate(off)
                out = (oc[0]+oc[1])+(oc[2]+oc[3]);
              }
              out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2); out += simd_shuffle_xor(out, 4);
              if (lr == 0) y[vy_off + tv] = InT(out);
            }
            """
    }
    return """
        const int T = q_shape[1];
        const uint n = threadgroup_position_in_grid.z, hv = n % Hv, hk = hv / (Hv / Hk), b_idx = n / Hv;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint lr = lane & 7u, rg = lane >> 3u;
        const uint dv = \(dvExpr);
        const uint dk0 = lr * 16u;
        const size_t qk_off = (size_t(b_idx) * T * Hk + hk) * Dk + dk0;
        const size_t vy_off = (size_t(b_idx) * T * Hv + hv) * Dv + dv;
        const size_t gb_off = size_t(b_idx) * T * Hv + hv;
        const size_t sb = (size_t(n) * Dv + dv) * Dk + dk0;
        float4 st[4];
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) st[c] = *(const device float4*)(state_in + sb + c * 4);
        \(loopSrc)
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) *(device float4*)(state_out + sb + c * 4) = st[c];
        """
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
        Qwen4ExpGDNPrefill.preCheckSplit(gdn)
    }
}

private let gdnPrefillSeqHeader = """
    #include <metal_stdlib>
    using namespace metal;
    """

private let gdnPrefillZeroSpillHeader = """
    #include <metal_stdlib>
    using namespace metal;
    struct Qwen4PrefillGatesSigmoid {
      template <typename U>
      U operator()(U x) thread {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
      }
    };
    struct Qwen4PrefillGatesLogAddExp {
      template <typename U>
      U operator()(U x, U y) thread {
        if (metal::isnan(x) || metal::isnan(y)) {
          return metal::numeric_limits<U>::quiet_NaN();
        }
        constexpr U inf = metal::numeric_limits<U>::infinity();
        U maxval = metal::max(x, y);
        U minval = metal::min(x, y);
        return (minval == -inf || maxval == inf)
            ? maxval
            : (maxval + log1p(metal::exp(minval - maxval)));
      }
    };
    inline float qwen4_gdn_kahan4(thread float4& st, float4 kf, float gt) {
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      float cs = 0.0f, cp = 0.0f;
      st.x *= gt; { float pr=st.x*kf.x, cr=pr-cp, ns=cs+cr; cp=(ns-cs)-cr; cs=ns; }
      st.y *= gt; { float pr=st.y*kf.y, cr=pr-cp, ns=cs+cr; cp=(ns-cs)-cr; cs=ns; }
      st.z *= gt; { float pr=st.z*kf.z, cr=pr-cp, ns=cs+cr; cp=(ns-cs)-cr; cs=ns; }
      st.w *= gt; { float pr=st.w*kf.w, cr=pr-cp, ns=cs+cr; cp=(ns-cs)-cr; cs=ns; }
      return cs;
    }
    inline float qwen4_gdn_upd4(thread float4& st, float4 kf, float4 qf, float delta) {
      st += kf * delta;
      float co = 0.0f;
      co += st.x * qf.x;
      co += st.y * qf.y;
      co += st.z * qf.z;
      co += st.w * qf.w;
      return co;
    }
    """

/// Zero-spill scalar-state (`85-90` GPRs, `0 B` private alloca vs `114-122` GPRs / `48-80 B`
/// spill) exact GDN prefill kernel with optional 32-token SIMD-batched `gdnGates` fusion
/// (`-60` launches/prefill, `32x` fewer transcendentals via `simd_shuffle`).
private func gdnPrefillZeroSpillSource(
    _ kind: Qwen4ExpGDNPrefillSeq.FastKind, fusedGates: Bool
) -> String {
    let tgSG = kind.tgSG
    let dvExpr = tgSG > 1
        ? "(threadgroup_position_in_grid.y * \(tgSG)u + sg) * 4u + rg"
        : "threadgroup_position_in_grid.y * 4u + rg"
    let headInit = fusedGates
        ? "const float decay_head = -metal::precise::exp(static_cast<float>(a_log[hv]));\n        const InT dtb_head = dt_bias[hv];"
        : ""
    func stepBody(_ gateExpr: String) -> String {
        """
              const size_t tk = size_t(ts) * (Hk * Dk);
              const size_t tv = size_t(ts) * (Hv * Dv);
              \(gateExpr)
              const uint4 kr0 = *(const device uint4*)(k + qk_off + tk);
              const uint4 kr1 = *(const device uint4*)(k + qk_off + tk + 8);
              const float vt = float(v[vy_off + tv]);
              float kv_mem;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                const float c0 = qwen4_gdn_kahan4(s0, float4(as_type<vec<InT,4>>(kr0.xy)), gt);
                const float c1 = qwen4_gdn_kahan4(s1, float4(as_type<vec<InT,4>>(kr0.zw)), gt);
                const float c2 = qwen4_gdn_kahan4(s2, float4(as_type<vec<InT,4>>(kr1.xy)), gt);
                const float c3 = qwen4_gdn_kahan4(s3, float4(as_type<vec<InT,4>>(kr1.zw)), gt);
                kv_mem = (c0 + c1) + (c2 + c3);
              }
              kv_mem += simd_shuffle_xor(kv_mem, 1); kv_mem += simd_shuffle_xor(kv_mem, 2); kv_mem += simd_shuffle_xor(kv_mem, 4);
              const float delta = (vt - kv_mem) * bt;
              const uint4 qr0 = *(const device uint4*)(q + qk_off + tk);
              const uint4 qr1 = *(const device uint4*)(q + qk_off + tk + 8);
              const float o0 = qwen4_gdn_upd4(s0, float4(as_type<vec<InT,4>>(kr0.xy)), float4(as_type<vec<InT,4>>(qr0.xy)), delta);
              const float o1 = qwen4_gdn_upd4(s1, float4(as_type<vec<InT,4>>(kr0.zw)), float4(as_type<vec<InT,4>>(qr0.zw)), delta);
              const float o2 = qwen4_gdn_upd4(s2, float4(as_type<vec<InT,4>>(kr1.xy)), float4(as_type<vec<InT,4>>(qr1.xy)), delta);
              const float o3 = qwen4_gdn_upd4(s3, float4(as_type<vec<InT,4>>(kr1.zw)), float4(as_type<vec<InT,4>>(qr1.zw)), delta);
        """
    }
    let loopSrc: String
    if fusedGates {
        let gate0 = "const float gt = simd_shuffle(gt_lane, ushort(u)); const float bt = simd_shuffle(bt_lane, ushort(u));"
        let gate1 = "const float gt = simd_shuffle(gt_lane, ushort(u + 1)); const float bt = simd_shuffle(bt_lane, ushort(u + 1));"
        let body0 = stepBody(gate0)
        let body1 = stepBody(gate1)
        let inner = kind == .p8zd2
            ? """
              int u = 0;
              for (; u + 1 < n_blk; u += 2) {
                float p0, p1;
                {
                  const int ts = t_blk + u;
                  \(body0)
                  #pragma clang fp reassociate(off)
                  p0 = (o0 + o1) + (o2 + o3);
                }
                {
                  const int ts = t_blk + u + 1;
                  \(body1)
                  #pragma clang fp reassociate(off)
                  p1 = (o0 + o1) + (o2 + o3);
                }
                p0 += simd_shuffle_xor(p0, 1); p0 += simd_shuffle_xor(p0, 2); p0 += simd_shuffle_xor(p0, 4);
                p1 += simd_shuffle_xor(p1, 1); p1 += simd_shuffle_xor(p1, 2); p1 += simd_shuffle_xor(p1, 4);
                if (lr == 0) {
                  y[vy_off + size_t(t_blk + u) * (Hv * Dv)] = InT(p0);
                  y[vy_off + size_t(t_blk + u + 1) * (Hv * Dv)] = InT(p1);
                }
              }
              if (u < n_blk) {
                const int ts = t_blk + u;
                \(body0)
                float out;
                {
                  #pragma clang fp reassociate(off)
                  out = (o0 + o1) + (o2 + o3);
                }
                out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2); out += simd_shuffle_xor(out, 4);
                if (lr == 0) y[vy_off + tv] = InT(out);
              }
            """
            : """
              for (int u = 0; u < n_blk; ++u) {
                const int ts = t_blk + u;
                \(body0)
                float out;
                {
                  #pragma clang fp reassociate(off)
                  out = (o0 + o1) + (o2 + o3);
                }
                out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2); out += simd_shuffle_xor(out, 4);
                if (lr == 0) y[vy_off + tv] = InT(out);
              }
            """
        loopSrc = """
            for (int t_blk = 0; t_blk < T; t_blk += 32) {
              const int n_blk = metal::min(32, T - t_blk);
              float gt_lane = 0.0f, bt_lane = 0.0f;
              if (int(lane) < n_blk) {
                const size_t tgl = size_t(t_blk + int(lane)) * Hv;
                const InT sum_a = a[gb_off + tgl] + dtb_head;
                const InT sp = Qwen4PrefillGatesLogAddExp()(sum_a, static_cast<InT>(0));
                gt_lane = metal::precise::exp(decay_head * static_cast<float>(sp));
                bt_lane = static_cast<float>(Qwen4PrefillGatesSigmoid()(b[gb_off + tgl]));
              }
              \(inner)
            }
            """
    } else {
        let unfusedBody = stepBody("const size_t tg = size_t(ts) * Hv; const float gt = g[gb_off + tg], bt = beta[gb_off + tg];")
        if kind == .p8zd2 {
            loopSrc = """
                int t0 = 0;
                for (; t0 + 1 < T; t0 += 2) {
                  float p0, p1;
                  {
                    const int ts = t0;
                    \(unfusedBody)
                    #pragma clang fp reassociate(off)
                    p0 = (o0 + o1) + (o2 + o3);
                  }
                  {
                    const int ts = t0 + 1;
                    \(unfusedBody)
                    #pragma clang fp reassociate(off)
                    p1 = (o0 + o1) + (o2 + o3);
                  }
                  p0 += simd_shuffle_xor(p0, 1); p0 += simd_shuffle_xor(p0, 2); p0 += simd_shuffle_xor(p0, 4);
                  p1 += simd_shuffle_xor(p1, 1); p1 += simd_shuffle_xor(p1, 2); p1 += simd_shuffle_xor(p1, 4);
                  if (lr == 0) {
                    y[vy_off + size_t(t0) * (Hv * Dv)] = InT(p0);
                    y[vy_off + size_t(t0 + 1) * (Hv * Dv)] = InT(p1);
                  }
                }
                if (t0 < T) {
                  const int ts = t0;
                  \(unfusedBody)
                  float out;
                  {
                    #pragma clang fp reassociate(off)
                    out = (o0 + o1) + (o2 + o3);
                  }
                  out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2); out += simd_shuffle_xor(out, 4);
                  if (lr == 0) y[vy_off + tv] = InT(out);
                }
                """
        } else {
            loopSrc = """
                for (int t0 = 0; t0 < T; ++t0) {
                  const int ts = t0;
                  \(unfusedBody)
                  float out;
                  {
                    #pragma clang fp reassociate(off)
                    out = (o0 + o1) + (o2 + o3);
                  }
                  out += simd_shuffle_xor(out, 1); out += simd_shuffle_xor(out, 2); out += simd_shuffle_xor(out, 4);
                  if (lr == 0) y[vy_off + tv] = InT(out);
                }
                """
        }
    }
    return """
        const int T = q_shape[1];
        const uint n = threadgroup_position_in_grid.z, hv = n % Hv, hk = hv / (Hv / Hk), b_idx = n / Hv;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint lr = lane & 7u, rg = lane >> 3u;
        const uint dv = \(dvExpr);
        const uint dk0 = lr * 16u;
        const size_t qk_off = (size_t(b_idx) * T * Hk + hk) * Dk + dk0;
        const size_t vy_off = (size_t(b_idx) * T * Hv + hv) * Dv + dv;
        const size_t gb_off = size_t(b_idx) * T * Hv + hv;
        const size_t sb = (size_t(n) * Dv + dv) * Dk + dk0;
        \(headInit)
        float4 s0 = *(const device float4*)(state_in + sb + 0);
        float4 s1 = *(const device float4*)(state_in + sb + 4);
        float4 s2 = *(const device float4*)(state_in + sb + 8);
        float4 s3 = *(const device float4*)(state_in + sb + 12);
        \(loopSrc)
        *(device float4*)(state_out + sb + 0) = s0;
        *(device float4*)(state_out + sb + 4) = s1;
        *(device float4*)(state_out + sb + 8) = s2;
        *(device float4*)(state_out + sb + 12) = s3;
        """
}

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
private let gdnPrefillPairSource = """
    using Four = metal::vec<InT, 4>;
    using Two = metal::vec<InT, 2>;
    const int lane = thread_index_in_simdgroup;
    const int dv = 2 * thread_position_in_grid.y;
    const int hv = thread_position_in_grid.z;
    const int hk = hv / (Hv / Hk);
    const int T = q_shape[1];
    const int d0 = lane * 4;
    const size_t base = (hv * Dv + dv) * Dk + d0;
    const bool wide = ((reinterpret_cast<ulong>(q) | reinterpret_cast<ulong>(k)) & 7ul) == 0;
    float st[2][4];
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 4; ++i) st[j][i] = state_in[base + j * Dk + i];
    }
    for (int t0 = 0; t0 < T; t0 += 4) {
        float pending[4][2];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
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

            float kv[2];
            for (int j = 0; j < 2; ++j) {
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
            for (int j = 0; j < 2; ++j) {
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
        for (int r = 0; r < 4; ++r) {
            Two pair;
            for (int j = 0; j < 2; ++j) pair[j] = (InT)simd_sum(pending[r][j]);
            if (lane == 0) {
                const size_t off = (size_t(t0 + r) * Hv + hv) * Dv + dv;
                *(device Two*)(y + off) = pair;
            }
        }
    }
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 4; ++i) state_out[base + j * Dk + i] = st[j][i];
    }
    """
