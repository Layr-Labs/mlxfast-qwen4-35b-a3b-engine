// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 (`qwen4_moe` / `qwen4_exp`, `qwen4L2`) Gated DeltaNet prompt windows.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// The prompt-window chain of a Qwen4 Gated DeltaNet layer, owned by Qwen4
/// and dispatched from `Qwen4ExpDecoderLayer` for one-request prompt chunks
/// (more than the 16 rows of any MTP verification window). It reads the
/// layer's weights from `Qwen35GatedDeltaNet` (the module Qwen4 loads them
/// into) and computes what `Qwen35GatedDeltaNet.cbv2Recurrent` computes for
/// such a window, op for op: the input projections, the causal depthwise
/// conv and SiLU, the L2 q/k norm, the gated delta recurrence (the
/// packed/blocked prompt kernels), the gated output norm and the output
/// projection, with the same output and recurrent states, and it drops the
/// layer's multirow batched states as that path does. Decode steps,
/// verification windows and multirow rows keep `Qwen35GatedDeltaNet`.
/// Kill: DARKBLOOM_QWEN4_GDN_PREFILL_MODULE=0.
enum Qwen4ExpGDNPrefill {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_MODULE"
    /// Wider than any MTP verification window (at most 16 rows).
    static let minimumTokens = 17

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// A prompt window's staged recurrent states are computed with their
    /// layer: the layer's output `depends` on them (`tie`). Staged, they stay
    /// lazy until the chunk's transaction evaluates them at its end, and until
    /// then the conv state (`contiguous(qkv[.., S-3..., ..])`) keeps the
    /// layer's whole qkv: 32 MiB a GDN layer for A3B at a 2,048-token chunk,
    /// about 0.94 GiB by the last of its 30 GDN layers (PROVIDER's census:
    /// +0.15 GiB per QSA interval, freed at the next chunk). The same kernels
    /// in another order: the same output and state bits, and no sync. The
    /// PLE layer's staged state is tied the same way
    /// (`Qwen4ExpPLELayer.cbv2Forward(tieState:)`). `qwen4_moe` by default;
    /// an on word extends it to Flash-Next.
    /// Kill: DARKBLOOM_QWEN4_PREFILL_STATE_TIE=0.
    static let stateTieEnvFlag = "DARKBLOOM_QWEN4_PREFILL_STATE_TIE"

    /// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    static func stateTieApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[stateTieEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// `output`, evaluated only with `states` (see `stateTieEnvFlag`): the
    /// same buffer.
    static func tie(_ output: MLXArray, to states: [MLXArray]) -> MLXArray {
        states.isEmpty ? output : depends(input: output, dependencies: states)
    }

    /// Evaluate bit comparisons together. Rounded y alone can hide a state error.
    static func sameBits(_ values: [MLXArray], _ reference: [MLXArray]) throws -> Bool {
        guard !values.isEmpty, values.count == reference.count else { return false }
        var flags = [MLXArray]()
        for (a, b) in zip(values, reference) {
            guard a.shape == b.shape, a.dtype == b.dtype,
                a.dtype == .bfloat16 || a.dtype == .float32
            else { return false }
            let bits: DType = a.dtype == .bfloat16 ? .uint16 : .uint32
            let flag = arrayEqual(a.view(dtype: bits), b.view(dtype: bits))
            guard flag.size == 1, flag.dtype == .bool else { return false }
            flags.append(flag)
        }
        try checkedEval(flags)
        return flags.allSatisfy { $0.item(Bool.self) }
    }

    static func applies(_ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray) -> Bool {
        isEnabled && gdn.qkNormalization == .qwen4L2 && inputs.ndim == 3
            && inputs.dim(0) == 1 && inputs.dim(1) >= minimumTokens
            && !(gdn.inProjQKV is HadamardQuantizedLinear)
    }

    /// `gdn.cbv2Recurrent(inputs, states:)` for a one-request prompt window;
    /// nil where `applies` does not hold.
    static func recurrent(
        _ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, states: [CBv2RecurrentLayerState?],
        tieStates: Bool = false
    ) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
        guard applies(gdn, inputs), states.count == 1 else { return nil }
        typealias P = Qwen4ExpDecodeProfile
        let S = inputs.dim(1)
        let keep = { (x: MLXArray) in Qwen4ExpActivation.keep(x) }
        if splitOverride ?? (splitRows && splitVerified),
            let split = splitRecurrent(gdn, inputs, states: states, tieStates: tieStates)
        {
            return split
        }

        let (qkv, z, b, a) = P.substage(
            "gdn.proj", { gdn.projectInputs(inputs, B: 1, S: S) },
            arrays: { [$0.0, $0.1, $0.2, $0.3] })
        // GDNPromptPlan (918cc1fa-7de2-4204-9525-f7de9d1df4ed): shared zeros on cold windows.
        let coldStates = Qwen4ExpGDNPromptPlan.coldStates(for: gdn, dtype: inputs.dtype)
        let convState =
            states[0]?.conv
            ?? coldStates?.conv
            ?? MLXArray.zeros([1, gdn.convKernelSize - 1, gdn.convDim], dtype: inputs.dtype)
        let ssmState =
            states[0]?.ssm
            ?? coldStates?.ssm
            ?? MLXArray.zeros([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], dtype: .float32)

        let nKeep = gdn.convKernelSize - 1
        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        let gates: (MLXArray, MLXArray)?
        let newConvState: MLXArray
        if let prework = P.substage(
            "gdn.qk",
            {
                Qwen4ExpGDNPrefillPrework.applyWithConvState(
                    convState: convState, qkv: qkv, weight: gdn.conv1d.weight,
                    bias: gdn.conv1d.bias, keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads,
                    keyDim: gdn.headKDim, valueDim: gdn.headVDim,
                    gateInputs: (a, b, gdn.aLog, gdn.dtBias))
            },
            arrays: { (p: Qwen4ExpGDNPrefillPrework.Result?) -> [MLXArray] in
                guard let p else { return [] }
                var arrays: [MLXArray] = [p.q, p.k, p.v]
                if let cs = p.convState { arrays.append(cs) }
                if let g = p.gates { arrays.append(contentsOf: [g.0, g.1]) }
                return arrays
            })
        {
            gates = prework.gates
            (q, k, v) = (prework.q, prework.k, prework.v)
            // The last K-1 rows of [conv state; window]: the window's own.
            newConvState = prework.convState ?? contiguous(qkv[0..., (S - nKeep)..., 0...])
        } else {
            gates = nil
            // Causal depthwise conv over [conv state; window], then SiLU.
            let convInput = concatenated([keep(convState), keep(qkv)], axis: 1)
            newConvState = keep(convInput[0..., (convInput.dim(1) - nKeep)...])
            let conv = gdn.conv1d(convInput)
            let convOut = keep(
                Qwen4ExpFusions.isEnabled ? Qwen4ExpFusions.silu(conv) : silu(conv))
            let convSplit = MLX.split(convOut, indices: [gdn.keyDim, 2 * gdn.keyDim], axis: -1)
            v = keep(convSplit[2].reshaped(1, S, gdn.numVHeads, gdn.headVDim))
            (q, k) = P.substage(
                "gdn.qk",
                {
                    l2QK(
                        q: convSplit[0].reshaped(1, S, gdn.numKHeads, gdn.headKDim),
                        k: convSplit[1].reshaped(1, S, gdn.numKHeads, gdn.headKDim),
                        headDim: gdn.headKDim)
                }, arrays: { [$0.0, $0.1, v] })
        }

        let (out, newSsmState) = P.substage(
            "gdn.recur",
            {
                Qwen4ExpGDNPrefillSeq.update(
                    q: q, k: k, v: v, a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias,
                    state: ssmState, gates: gates)
                    ?? gatedDeltaUpdate(
                        q: q, k: k, v: v, a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias,
                        state: ssmState, mask: nil, useBlockedSeq: true)
            }, arrays: { [$0.0, $0.1] })
        // As the shared prompt path: a one-request window drops the last
        // multirow step's batched states (they would stay resident).
        gdn.qwen4ClearRowBatch()

        let normedOut = P.substage("gdn.norm") { () -> MLXArray in
            if case .sigmoid = gdn.norm.gateActivation,
                let fused = Qwen4ExpGDNGatedNorm.applyPrompt(
                    out: out, gate: z, weight: gdn.norm.weight, eps: gdn.norm.eps)
            {
                return fused
            }
            return gdn.gatedOutputNorm(out, gate: z)
        }
        let output = P.substage("gdn.out_proj") {
            Qwen4ExpAffineQMM.apply(gdn.outProj, normedOut.reshaped(1, S, -1))
        }
        return (
            tieStates ? tie(output, to: [newConvState, newSsmState]) : output,
            [CBv2RecurrentLayerState(conv: newConvState, ssm: newSsmState)]
        )
    }

    /// SPLIT_ROWS: rows 0 ..< S/2 (A) and S/2 ..< S (B) of one prompt window.
    /// in(A); prework(A); rec(A) with in(B) encoded right after it (no buffer
    /// shared, so MLX puts them in one barrier epoch); prework(B) with A's last
    /// three qkv rows as its conv history; rec(B) from A's state; the gated norm
    /// per half (row-wise), one concatenation, the whole-window out-projection.
    /// Same arithmetic per row and per step, checked at load
    /// (`preCheckSplit`). `DARKBLOOM_QWEN4_GDN_SPLIT_ROWS` -> `splitRows`, read
    /// per window.
    nonisolated(unsafe) static var splitRows: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_SPLIT_ROWS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var splitVerified = false
    @TaskLocal static var splitOverride: Bool?
    /// Full form: out(A) on `Qwen4ExpGDNHalfOut` beside rec(B), norm(A) beside
    /// prework(B). `DARKBLOOM_QWEN4_GDN_SPLIT_FULL` -> `splitFull`, read per
    /// window; needs `Qwen4ExpGDNHalfOut.verified`.
    nonisolated(unsafe) static var splitFull: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_SPLIT_FULL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var splitFullOverride: Bool?

    private static func splitRecurrent(
        _ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, states: [CBv2RecurrentLayerState?],
        tieStates: Bool
    ) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
        let S = inputs.dim(1)
        let h = S / 2
        let nKeep = gdn.convKernelSize - 1
        guard S >= 256, S % 8 == 0, h >= Qwen4ExpGDNPrefillSeq.minT, h > nKeep else { return nil }
        let coldStates = Qwen4ExpGDNPromptPlan.coldStates(for: gdn, dtype: inputs.dtype)
        let convState =
            states[0]?.conv
            ?? coldStates?.conv
            ?? MLXArray.zeros([1, nKeep, gdn.convDim], dtype: inputs.dtype)
        let ssmState =
            states[0]?.ssm
            ?? coldStates?.ssm
            ?? MLXArray.zeros([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], dtype: .float32)
        func prework(_ conv: MLXArray, _ qkv: MLXArray, _ a: MLXArray, _ b: MLXArray)
            -> Qwen4ExpGDNPrefillPrework.Result?
        {
            Qwen4ExpGDNPrefillPrework.applyWithConvState(
                convState: conv, qkv: qkv, weight: gdn.conv1d.weight, bias: gdn.conv1d.bias,
                keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, keyDim: gdn.headKDim,
                valueDim: gdn.headVDim, gateInputs: (a, b, gdn.aLog, gdn.dtBias))
        }
        func recur(_ p: (q: MLXArray, k: MLXArray, v: MLXArray), a: MLXArray, b: MLXArray,
            state: MLXArray, gates: (MLXArray, MLXArray)?
        ) -> (MLXArray, MLXArray)? {
            Qwen4ExpGDNPrefillSeq.update(
                q: p.q, k: p.k, v: p.v, a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias,
                state: state, gates: gates)
                ?? gatedDeltaUpdate(
                    q: p.q, k: p.k, v: p.v, a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias,
                    state: state, mask: nil, useBlockedSeq: true)
        }
        // The whole-window path's own choice, per half (row-wise).
        func norm(_ out: MLXArray, _ z: MLXArray) -> MLXArray? {
            if case .sigmoid = gdn.norm.gateActivation,
                let fused = Qwen4ExpGDNGatedNorm.applyPrompt(
                    out: out, gate: z, weight: gdn.norm.weight, eps: gdn.norm.eps)
            {
                return fused
            }
            return gdn.gatedOutputNorm(out, gate: z)
        }
        let a0 = gdn.projectInputs(inputs[0..., ..<h, 0...], B: 1, S: h)
        guard let preA = prework(convState, a0.qkv, a0.a, a0.b),
            let recA = recur((preA.q, preA.k, preA.v), a: a0.a, b: a0.b, state: ssmState, gates: preA.gates)
        else { return nil }
        // Encode in(B) after rec(A): an order-only dependency, no shared buffer.
        // Full form: A's gate rows are made contiguous here (the copy the gated
        // norm makes anyway), so norm(A) needs no barrier of its own later.
        let fullForm =
            (splitFullOverride ?? (splitFull && Qwen4ExpGDNHalfOut.verified))
            && Qwen4ExpGDNHalfOut.supports(gdn.outProj) != nil
        // With the strided-gate norm (dadon's 2df37386) there is no copy to place.
        let zCopy = fullForm && !Qwen4ExpGDNGatedNorm.promptZStridedEnabled
        let zA = zCopy ? contiguous(a0.z) : a0.z
        let b0 = gdn.projectInputs(
            depends(
                input: inputs[0..., h..., 0...], dependencies: zCopy ? [recA.0, zA] : [recA.0]),
            B: 1, S: h)
        guard let preB = prework(contiguous(a0.qkv[0..., (h - nKeep)..., 0...]), b0.qkv, b0.a, b0.b)
        else { return nil }
        let output: MLXArray
        let recB: (MLXArray, MLXArray)
        if fullForm, let half = Qwen4ExpGDNHalfOut.supports(gdn.outProj) {
            // [prework(B), norm(A)] then [rec(B), out(A)]: order-only dependencies.
            guard let normA = norm(depends(input: recA.0, dependencies: [preB.q]), zA),
                let rB = recur(
                    (depends(input: preB.q, dependencies: [normA]), preB.k, preB.v), a: b0.a,
                    b: b0.b, state: recA.1, gates: preB.gates),
                let outA = Qwen4ExpGDNHalfOut.launch(
                    depends(input: normA.reshaped([h, -1]), dependencies: [rB.0]), half),
                let normB = norm(depends(input: rB.0, dependencies: [outA]), b0.z)
            else { return nil }
            recB = rB
            guard let outB = Qwen4ExpGDNHalfOut.launch(normB.reshaped([h, -1]), half)
            else { return nil }
            output = concatenated([outA, outB], axis: 0).reshaped(1, S, -1)
        } else {
            guard let rB = recur((preB.q, preB.k, preB.v), a: b0.a, b: b0.b, state: recA.1, gates: preB.gates),
                let normA = norm(recA.0, a0.z), let normB = norm(rB.0, b0.z)
            else { return nil }
            recB = rB
            let normed = concatenated([normA, normB], axis: 1)
            output = Qwen4ExpAffineQMM.apply(gdn.outProj, normed.reshaped(1, S, -1))
        }
        gdn.qwen4ClearRowBatch()
        let newConvState = preB.convState ?? contiguous(b0.qkv[0..., (h - nKeep)..., 0...])
        let newSsmState = recB.1
        return (
            tieStates ? tie(output, to: [newConvState, newSsmState]) : output,
            [CBv2RecurrentLayerState(conv: newConvState, ssm: newSsmState)]
        )
    }

    /// Load check of SPLIT_ROWS on the first GDN layer: output and both
    /// states, split against whole, bit for bit, cold and warm states.
    static func preCheckSplit(_ gdn: Qwen35GatedDeltaNet?) {
        guard let gdn else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        Qwen4ExpGDNHalfOut.preCheck(gdn.outProj)
        var lines = [String]()
        let ok = (try? withError { error -> Bool in
            for (i, warm) in [false, true].enumerated() {
                let x = (MLXRandom.normal([1, 512, gdn.hiddenSize], key: MLXRandom.key(UInt64(6100 + i))) * 0.5)
                    .asType(.bfloat16)
                var states: [CBv2RecurrentLayerState?] = [nil]
                if warm {
                    let conv = (MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim], key: MLXRandom.key(6200)) * 0.5).asType(.bfloat16)
                    let ssm = MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], key: MLXRandom.key(6201)) * 0.1
                    states = [CBv2RecurrentLayerState(conv: conv, ssm: ssm)]
                }
                guard let whole = $splitOverride.withValue(false, operation: { recurrent(gdn, x, states: states) }),
                    let wc = whole.states.first?.conv, let ws = whole.states.first?.ssm
                else { lines.append("warm=\(warm): unavailable"); return false }
                // In-only form, and the full form where its out kernel passed.
                for full in Qwen4ExpGDNHalfOut.verified ? [false, true] : [false] {
                    guard
                        let split = $splitFullOverride.withValue(full, operation: {
                            splitRecurrent(gdn, x, states: states, tieStates: false)
                        }),
                        let sc = split.states.first?.conv, let ss = split.states.first?.ssm
                    else { lines.append("warm=\(warm) full=\(full): unavailable"); return false }
                    try error.check()
                    let same = try sameBits([split.output, sc, ss], [whole.output, wc, ws])
                    lines.append("warm=\(warm) full=\(full): " + (same ? "same" : "DIFFERENT"))
                    if !same {
                        if full { Qwen4ExpGDNHalfOut.verified = false; continue }
                        return false
                    }
                }
            }
            return true
        }) ?? false
        splitVerified = ok
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(("[qwen4-gdn-split-rows] load-time check against the whole window: "
                + (ok ? "ok" : "failed, off") + "; " + lines.joined(separator: "; ")
                + "; full form \(Qwen4ExpGDNHalfOut.verified ? "on" : "off")"
                + String(format: "; %.0f ms", ms)
                + "; switches \(splitRows ? "on" : "off")/\(splitFull ? "on" : "off")\n").utf8))
    }

    /// The `qwen4L2` q/k normalization of `Qwen35GatedDeltaNet.normalizedQK`.
    private static func l2QK(q: MLXArray, k: MLXArray, headDim: Int) -> (MLXArray, MLXArray) {
        let dtype = q.dtype
        let scale = MLXArray(pow(Float(headDim), -0.5)).asType(dtype)
        if Qwen4ExpFusions.isEnabled {
            let (qNormed, kNormed) = Qwen4ExpFusions.l2QK(q: q, k: k, scale: scale)
            return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
        }
        let qNormed = q * rsqrt(q.square().sum(axis: -1, keepDims: true) + 1e-6) * scale
        let kNormed = k * rsqrt(k.square().sum(axis: -1, keepDims: true) + 1e-6)
        return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
    }
}

/// The prompt-window prework of a Qwen4 GDN layer in one launch: the causal
/// depthwise conv over [conv state; window], SiLU, the L2 norm of every q and
/// k head and the q scale, writing contiguous q, k and v. One simdgroup per
/// (row, 128-channel head), four channels a lane. Each channel's conv is the
/// unfused ops' arithmetic (`GatedDeltaConvolution`: the four taps
/// accumulated in fp32 in order, rounded once, then SiLU with MLX's precise
/// `Sigmoid` at the activation dtype); each head's norm is MLX's per-row
/// reduction order (`Qwen4ExpGDNL2QK`: the squares at the activation dtype,
/// four consecutive values a lane added in order, `simd_sum` widened to fp32
/// and rounded once, then the compiled elementwise tail). Both are the
/// launches the decode path already folds and the earlier prefill fold
/// proved bit-identical at prompt widths, here in one launch with no conv
/// input or conv output materialized. Kill: DARKBLOOM_QWEN4_GDN_PREFILL_PREWORK=0.
enum Qwen4ExpGDNPrefillPrework {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_PREWORK"
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Emit `newConvState` `[1, 3, C]` in the same prework launch, eliminating
    /// 30 separate copy kernels per prefill. Kill: `DARKBLOOM_QWEN4_GDN_PREFILL_CS=0`.
    static let fuseConvStateEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_CS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct LaunchKey: Hashable {
        let steps: Int
        let keyHeads: Int
        let valueHeads: Int
        let channels: Int
        let sliding: Bool
    }
    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var scale128Cached: MLXArray?

    private static func scale128() -> MLXArray {
        launchLock.withLock {
            if let s = scale128Cached { return s }
            let s = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
            eval(s)
            scale128Cached = s
            return s
        }
    }

    typealias Result = (q: MLXArray, k: MLXArray, v: MLXArray, convState: MLXArray?,
        gates: (MLXArray, MLXArray)?)
    typealias GateInputs = (a: MLXArray, b: MLXArray, log: MLXArray, bias: MLXArray)

    /// Q/K/V plus optional raw convolution history and FP32 recurrence gates.
    static func applyWithConvState(
        convState: MLXArray, qkv: MLXArray, weight: MLXArray, bias: MLXArray?,
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int,
        gateInputs: GateInputs? = nil
    ) -> Result? {
        if fuseConvStateEnabled, qkv.ndim == 3, qkv.dim(1) >= 3 {
            let channels = 2 * keyHeads * keyDim + valueHeads * valueDim
            guard isEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
                GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
                ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
                bias == nil, keyDim == 128, valueDim == 128,
                qkv.dim(0) == 1, qkv.dim(2) == channels, qkv.dtype == .bfloat16,
                convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
                convState.dim(2) == channels, convState.dtype == .bfloat16,
                weight.ndim == 3, weight.dim(0) == channels, weight.dim(1) == 4,
                weight.dim(2) == 1, weight.dtype == .bfloat16
            else { return nil }
            let args: [MLXArray] = [convState, qkv, weight, scale128()]
            if keyHeads == 16, valueHeads == 32, let gateInputs,
                let fused = gatedSlide(args, gateInputs)
            {
                return (fused[0], fused[1], fused[2], fused[3], (fused[4], fused[5]))
            }
            let outputs = csOutputs(args, keyHeads: keyHeads, valueHeads: valueHeads)
            guard outputs.count == 4 else { return nil }
            return (outputs[0], outputs[1], outputs[2], outputs[3], nil)
        }
        guard let base = apply(
            convState: convState, qkv: qkv, weight: weight, bias: bias,
            keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim, valueDim: valueDim)
        else { return nil }
        return (base.q, base.k, base.v, nil, nil)
    }

    /// DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE=0 keeps one output row per SIMD group.
    private static let slideEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var useSliding = false

    /// Check all four outputs, including raw conv history, on strided fused
    /// projection views. The timing samples use distinct, evaluated inputs.
    static func prepareSliding(_ gdn: Qwen35GatedDeltaNet) {
        guard slideEnabled, isEnabled, fuseConvStateEnabled, Qwen4ExpGDNPrefill.isEnabled,
            Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
            GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            gdn.numKHeads == 16, gdn.numVHeads == 32, gdn.headKDim == 128, gdn.headVDim == 128,
            gdn.conv1d.bias == nil, gdn.conv1d.weight.shape == [8192, 4, 1],
            gdn.conv1d.weight.dtype == .bfloat16
        else { return }
        let passed = (try? withError { error -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let scale = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
            var inputs = [[MLXArray]]()
            for (i, t) in [512, 512, 512, 68].enumerated() {
                let key = MLXRandom.split(key: MLXRandom.key(UInt64(9320 + i)), into: 2)
                let fused = MLXRandom.normal([1, t, 12_352], key: key[0]).asType(.bfloat16)
                let st = i == 0 ? MLXArray.zeros([1, 3, 8192], dtype: .bfloat16)
                    : MLXRandom.normal([1, 3, 8192], key: key[1]).asType(.bfloat16)
                let args = [st, fused[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, scale]
                try error.check()
                try checkedEval(args)
                let ref = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: false)
                let got = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: true)
                try error.check()
                guard ref.count == 4, try Qwen4ExpGDNPrefill.sameBits(got, ref) else {
                    return false
                }
                if t == 512 { inputs.append(args) }
            }
            try error.check()
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "GDN sliding prework", outputs: 4
            ) { sliding, i in
                let result = csOutputs(inputs[i], keyHeads: 16, valueHeads: 32, probe: sliding)
                try error.check()
                return result
            }
            try error.check()
            return faster
        }) ?? false
        let checked = passed && checkGatedSlide(gdn)
        let parallel = checked && parallelGateEnabled && preferParallelGates(gdn)
        launchLock.withLock {
            useSliding = passed
            useGatedSlide = checked
            useParallelGates = parallel
        }
    }

    private static let gateEnabled: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_GATES"] != "0"
    nonisolated(unsafe) private static var useGatedSlide = false
    private static let parallelGateEnabled: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_PARALLEL_GATES"] != "0"
    nonisolated(unsafe) private static var useParallelGates = false
    private struct GateKey: Hashable {
        let steps: Int
        let parallel: Bool
    }
    nonisolated(unsafe) private static var gateLaunches: [GateKey: MLXFast.MLXFastKernel.Launch] = [:]

    // Test the new grid independently. A failed probe leaves verified serial gates available.
    private static func preferParallelGates(_ gdn: Qwen35GatedDeltaNet) -> Bool {
        (try? withError { (error: ErrorBox) throws -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let scale = scale128()
            var samples: [([MLXArray], GateInputs)] = []
            for (i, t) in [64, 68, 512, 256, 256, 256].enumerated() {
                let keys = MLXRandom.split(key: MLXRandom.key(UInt64(9630 + i)), into: 2)
                let x = MLXRandom.normal([1, t, 12352], key: keys[0]).asType(.bfloat16)
                let st = MLXRandom.normal([1, 3, 8192], key: keys[1]).asType(.bfloat16)
                let args: [MLXArray] = [st, x[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, scale]
                var a = x[0..., 0..., 12320 ..< 12352]
                var b = x[0..., 0..., 12288 ..< 12320]
                if t == 64 {
                    a = contiguous(a)
                    b = contiguous(b)
                }
                let inputs: GateInputs = (a, b, gdn.aLog, gdn.dtBias)
                try error.check()
                try checkedEval(args + [a, b, inputs.log, inputs.bias])
                let ref = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: false)
                let gates = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: inputs.log, dtBias: inputs.bias)
                guard let got = gatedSlide(args, inputs, probe: true, parallelProbe: true)
                else { return false }
                try error.check()
                guard try Qwen4ExpGDNPrefill.sameBits(got, ref + [gates.g, gates.beta])
                else { return false }
                try error.check()
                if t == 256 { samples.append((args, inputs)) }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "GDN parallel gate rows", outputs: 6, timeGraphConstruction: false
            ) { (parallel: Bool, i: Int) throws -> [MLXArray] in
                let (args, inputs) = samples[i]
                let out = gatedSlide(args, inputs, probe: true, parallelProbe: parallel)
                try error.check()
                return out ?? []
            }
            try error.check()
            return faster
        }) ?? false
    }

    private static func checkGatedSlide(_ gdn: Qwen35GatedDeltaNet) -> Bool {
        guard gateEnabled, Qwen4ExpGDNPrefillSeq.enabledInProcess else { return false }
        let ok: Bool = (try? withError { error -> Bool in
            for t in [68, 256, 512] {
                let keys = MLXRandom.split(key: MLXRandom.key(UInt64(8010 + t)), into: 2)
                let x = MLXRandom.normal([1, t, 12352], key: keys[0]).asType(.bfloat16)
                let st = MLXRandom.normal([1, 3, 8192], key: keys[1]).asType(.bfloat16)
                let args: [MLXArray] = [st, x[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, scale128()]
                var a = x[0..., 0..., 12320 ..< 12352]
                var b = x[0..., 0..., 12288 ..< 12320]
                if t == 68 {
                    a = contiguous(a)
                    b = contiguous(b)
                }
                try error.check()
                try checkedEval(args + [a, b])
                let ref = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: true)
                let gates = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: gdn.aLog, dtBias: gdn.dtBias)
                guard let got = gatedSlide(args, (a, b, gdn.aLog, gdn.dtBias), probe: true)
                else { return false }
                try error.check()
                guard try Qwen4ExpGDNPrefill.sameBits(got, ref + [gates.g, gates.beta])
                else { return false }
                try error.check()
            }
            return true
        }) ?? false
        FileHandle.standardError.write(Data("[qwen4-gdn-slide-gates] verified=\(ok)\n".utf8))
        return ok
    }

    private static func gatedSlide(
        _ args: [MLXArray], _ inputs: GateInputs, probe: Bool = false, parallelProbe: Bool = false
    )
        -> [MLXArray]?
    {
        let t = args[1].dim(1)
        guard gateEnabled, t >= 64, t.isMultiple(of: 4),
            inputs.a.shape == [1, t, 32], inputs.b.shape == inputs.a.shape,
            inputs.log.shape == [32], inputs.bias.shape == [32],
            inputs.a.dtype == .bfloat16, inputs.b.dtype == .bfloat16,
            inputs.log.dtype == .bfloat16, inputs.bias.dtype == .bfloat16
        else { return nil }
        let launch: MLXFast.MLXFastKernel.Launch
        let (enabled, key, cached) = launchLock.withLock {
            () -> (Bool, GateKey, MLXFast.MLXFastKernel.Launch?) in
            let parallel: Bool = probe ? parallelProbe : useParallelGates
            let key = GateKey(steps: t, parallel: parallel)
            return (probe || useGatedSlide, key, gateLaunches[key])
        }
        guard enabled else { return nil }
        if let cached {
            launch = cached
        } else {
            let kernel: MLXFast.MLXFastKernel = key.parallel ? parallelGateKernel : gateKernel
            let planes: Int = key.parallel ? 68 : 65
            launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("HK", 16), ("HV", 32)],
                grid: (32, t / 4, planes), threadGroup: (32, 1, 1),
                outputShapes: [[1, t, 16, 128], [1, t, 16, 128], [1, t, 32, 128],
                    [1, 3, 8192], [1, t, 32], [1, t, 32]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16, .float32, .float32])
            launchLock.withLock {
                if gateLaunches.count < 64 { gateLaunches[key] = launch }
            }
        }
        return try? withError { fault -> [MLXArray]? in
            let outputs = launch(args + [inputs.a, inputs.b, inputs.log, inputs.bias])
            try fault.check()
            guard outputs.count == 6 else { return nil }
            return outputs
        }
    }

    // Planes 0...63 retain the exact slide4 body. The gate planes cover four
    // rows either together or independently, one lane per value head.
    private static let gateKernel = makeGateKernel(parallel: false)
    private static let parallelGateKernel = makeGateKernel(parallel: true)

    private static func makeGateKernel(parallel: Bool) -> MLXFast.MLXFastKernel {
        let name: String = parallel ? "darkbloom_qwen4_gdn_slide4_parallel_gates"
            : "darkbloom_qwen4_gdn_slide4_gates"
        let rows: Int = parallel ? 1 : 4
        let condition: String = parallel ? ">= 64" : "== 64"
        let offset: String = parallel ? " + (threadgroup_position_in_grid.z - 64)" : ""
        let body: String = slidingVecEnabled ? (vectorSource ?? slidingSource) : slidingSource
        return MLXFast.metalKernel(
            name: name,
            inputNames: ["st", "xin", "w", "qs", "ga", "gb", "alog", "dtb"],
            outputNames: ["qn", "kn", "vn", "cs", "decays", "betas"],
            source: """
                if (threadgroup_position_in_grid.z \(condition)) {
                    const uint h = thread_index_in_simdgroup;
                    const uint first = 4 * threadgroup_position_in_grid.y\(offset);
                    const float decay = -metal::precise::exp(static_cast<float>(alog[h * alog_strides[0]]));
                    for (uint r = first; r < first + \(rows); ++r) {
                        const T av = ga[r * ga_strides[1] + h * ga_strides[2]];
                        const T bv = gb[r * gb_strides[1] + h * gb_strides[2]];
                        const T sum = av + dtb[h * dtb_strides[0]];
                        const T sp = SlideLogAddExp()(sum, static_cast<T>(0));
                        const float scaled = decay * static_cast<float>(sp);
                        decays[r * HV + h] = metal::precise::exp(scaled);
                        betas[r * HV + h] = static_cast<float>(Qwen4PreworkSigmoid()(bv));
                    }
                    return;
                }
                """ + body,
            header: csHeader + """
                struct SlideLogAddExp {
                    template <typename U>
                    U operator()(U x, U y) thread {
                        if (metal::isnan(x) || metal::isnan(y))
                            return metal::numeric_limits<U>::quiet_NaN();
                        constexpr U inf = metal::numeric_limits<U>::infinity();
                        U hi = metal::max(x, y);
                        U lo = metal::min(x, y);
                        if (lo == -inf || hi == inf) return hi;
                        return hi + log1p(metal::exp(lo - hi));
                    }
                };
                """, ensureRowContiguous: false)
    }

    private static func csOutputs(
        _ args: [MLXArray], keyHeads: Int, valueHeads: Int, probe: Bool? = nil
    ) -> [MLXArray] {
        let steps = args[1].dim(1)
        let channels = args[1].dim(2)
        let eligible = keyHeads == 16 && valueHeads == 32 && steps >= 64 && steps.isMultiple(of: 4)
        guard probe != true || eligible else { return [] }
        let (launch, sliding) = launchLock.withLock { () -> (MLXFast.MLXFastKernel.Launch, Bool) in
            let sliding = eligible && (probe ?? useSliding)
            let key = LaunchKey(
                steps: steps, keyHeads: keyHeads, valueHeads: valueHeads, channels: channels,
                sliding: sliding)
            if let cached = launchCache[key] { return (cached, sliding) }
            let built = (sliding ? slidingKernel : csKernel).prepare(
                template: [("T", DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads)],
                grid: (32, sliding ? steps / 4 : steps, 2 * keyHeads + valueHeads),
                threadGroup: (32, 1, 1),
                outputShapes: [
                    [1, steps, keyHeads, 128], [1, steps, keyHeads, 128],
                    [1, steps, valueHeads, 128], [1, 3, channels],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
            if launchCache.count < 64 { launchCache[key] = built }
            return (built, sliding)
        }
        let outputs = launch(args)
        guard outputs.count == 4, outputs.allSatisfy({ $0.dtype == .bfloat16 }),
            outputs[0].shape == [1, steps, keyHeads, 128], outputs[1].shape == outputs[0].shape,
            outputs[2].shape == [1, steps, valueHeads, 128], outputs[3].shape == [1, 3, channels]
        else {
            guard probe == nil, sliding else { return [] }
            return csOutputs(args, keyHeads: keyHeads, valueHeads: valueHeads, probe: false)
        }
        return outputs
    }

    private static let csKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_prework_cs",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn", "cs"],
        source: """
            constexpr int D = 128;
            constexpr int KEPT = 3;
            const uint lane = thread_index_in_simdgroup;
            const uint t = threadgroup_position_in_grid.y;
            const uint head = threadgroup_position_in_grid.z;
            const uint S = uint(xin_shape[1]);
            const uint C = uint(2 * HK + HV) * D;
            if (t >= S || head >= uint(2 * HK + HV)) { return; }
            const uint c0 = head * D + lane * 4;
            const bool write_cs = (t + KEPT >= S);
            const size_t cs_row = write_cs ? size_t(t + KEPT - S) : 0;
            T x[4];
            for (int i = 0; i < 4; i++) {
                const uint c = c0 + uint(i);
                float acc = 0.0;
                for (int j = 0; j < KEPT + 1; ++j) {
                    const int r = int(t) + j;
                    const T value = r < KEPT
                        ? st[r * st_strides[1] + c * st_strides[2]]
                        : xin[(r - KEPT) * xin_strides[1] + c * xin_strides[2]];
                    if (write_cs && j == KEPT) {
                        cs[cs_row * C + c] = value;
                    }
                    acc += static_cast<float>(value) * w[c * w_strides[0] + j * w_strides[1]];
                }
                const T conv = static_cast<T>(acc);
                const T sig = Qwen4PreworkSigmoid()(conv);
                x[i] = conv * sig;
            }
            const size_t row = size_t(t);
            if (head >= uint(2 * HK)) {
                device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
                for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
                return;
            }
            \(qkStore)
            """,
        header: csHeader, ensureRowContiguous: false)

    // Four consecutive outputs share seven input rows and four weights.
    // The final tile saves raw QKV rows 4, 5 and 6 of its seven-row window.
    // `slidingVecEnabled` swaps in `slidingVecKernel`.
    private static let slidingKernel =
        (slidingVecEnabled ? slidingVecKernel : nil) ?? slidingScalarKernel

    private static let slidingScalarKernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_slide4",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn", "cs"],
        source: slidingSource,
        header: csHeader, ensureRowContiguous: false)

    private static let slidingSource = """
            constexpr int D = 128;
            const uint lane = thread_index_in_simdgroup;
            const uint t0 = 4 * threadgroup_position_in_grid.y;
            const uint head = threadgroup_position_in_grid.z;
            const uint S = uint(xin_shape[1]);
            const uint C = uint(2 * HK + HV) * D;
            const uint c0 = head * D + lane * 4;
            T tile[4][4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint c = c0 + uint(i);
                T rows[7], taps[4];
                for (int j = 0; j < 4; ++j) {
                    taps[j] = w[c * w_strides[0] + j * w_strides[1]];
                }
                for (int j = 0; j < 7; ++j) {
                    const uint r = t0 + uint(j);
                    rows[j] = r < 3
                        ? st[r * st_strides[1] + c * st_strides[2]]
                        : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
                }
                if (t0 + 4 == S) {
                    for (int j = 0; j < 3; ++j) cs[j * C + c] = rows[4 + j];
                }
                for (int u = 0; u < 4; ++u) {
                    float acc = 0.0;
                    for (int j = 0; j < 4; ++j) {
                        acc += static_cast<float>(rows[u + j]) * taps[j];
                    }
                    const T conv = static_cast<T>(acc);
                    const T sig = Qwen4PreworkSigmoid()(conv);
                    tile[u][i] = conv * sig;
                }
            }
            #pragma clang loop unroll(full)
            for (int u = 0; u < 4; ++u) {
                const size_t row = size_t(t0 + uint(u));
                const thread T* x = tile[u];
                if (head >= uint(2 * HK)) {
                    device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
                    for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
                    continue;
                }
                \(qkStore)
            }
            """

    /// VEC: tiles past the first (the only one that reads the conv state)
    /// load each window row's four channels and each channel's four taps as
    /// one vector where the views are unit-stride, instead of 28 + 16 scalar
    /// loads; the stride test runs once per tile, not per load. The same
    /// values reach the same fp32 conv sums, so the bits are the scalar
    /// kernel's (`prepareSliding` checks them against the unfused prework).
    /// M5 Max bench, 512 rows: 42.6 -> 30.1 us.
    /// `DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_VEC=0` keeps the scalar loads.
    private static let slidingVecEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_VEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let vectorSource: String? = {
        let loads = """
            T tile[4][4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint c = c0 + uint(i);
                T rows[7], taps[4];
                for (int j = 0; j < 4; ++j) {
                    taps[j] = w[c * w_strides[0] + j * w_strides[1]];
                }
                for (int j = 0; j < 7; ++j) {
                    const uint r = t0 + uint(j);
                    rows[j] = r < 3
                        ? st[r * st_strides[1] + c * st_strides[2]]
                        : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
                }
            """
        let vecLoads = """
            T tile[4][4];
            T rows4[4][7], taps4[4][4];
            if (t0 != 0 && xin_strides[2] == 1 && w_strides[1] == 1
                && (xin_strides[1] & 3) == 0 && (w_strides[0] & 3) == 0) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 7; ++j) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(
                        xin + (t0 + uint(j) - 3) * xin_strides[1] + c0);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) rows4[i][j] = v[i];
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    const vec<T, 4> v =
                        *(const device vec<T, 4>*)(w + (c0 + uint(i)) * w_strides[0]);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) taps4[i][j] = v[j];
                }
            } else {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    const uint c = c0 + uint(i);
                    for (int j = 0; j < 4; ++j) {
                        taps4[i][j] = w[c * w_strides[0] + j * w_strides[1]];
                    }
                    for (int j = 0; j < 7; ++j) {
                        const uint r = t0 + uint(j);
                        rows4[i][j] = r < 3
                            ? st[r * st_strides[1] + c * st_strides[2]]
                            : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint c = c0 + uint(i);
                thread const T* rows = rows4[i];
                thread const T* taps = taps4[i];
            """
        guard slidingSource.components(separatedBy: loads).count == 2 else { return nil }
        return slidingSource.replacingOccurrences(of: loads, with: vecLoads)
    }()

    private static let slidingVecKernel: MLXFast.MLXFastKernel? = {
        guard let vectorSource else { return nil }
        return MLXFast.metalKernel(
            name: "darkbloom_qwen4_gdn_prefill_slide4_vec",
            inputNames: ["st", "xin", "w", "qs"],
            outputNames: ["qn", "kn", "vn", "cs"],
            source: vectorSource,
            header: csHeader, ensureRowContiguous: false)
    }()

    private static let csHeader = """
        struct Qwen4PreworkSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    private static let qkStore = """
        T total = static_cast<T>(0);
        for (int i = 0; i < 4; i++) {
            const T squared = x[i] * x[i];
            total = squared + total;
        }
        total = static_cast<T>(simd_sum(static_cast<float>(total)));
        total = static_cast<T>(0) + total;
        const T shifted = total + static_cast<T>(1e-6f);
        const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
        const bool is_q = head < uint(HK);
        const T scale = qs[0];
        device T* dst = (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
        for (int i = 0; i < 4; i++) {
            T y = x[i] * inv;
            if (is_q) { y = y * scale; }
            dst[i] = y;
        }
        """

    /// `(q, k, v)` `[1, S, H, 128]` from `qkv` `[1, S, 2·Hk·128 + Hv·128]`
    /// and the conv state `[1, K-1, C]`; nil where not covered.
    static func apply(
        convState: MLXArray, qkv: MLXArray, weight: MLXArray, bias: MLXArray?,
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray)? {
        let channels = 2 * keyHeads * keyDim + valueHeads * valueDim
        guard isEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
            GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            bias == nil, keyDim == 128, valueDim == 128,
            qkv.ndim == 3, qkv.dim(0) == 1, qkv.dim(2) == channels, qkv.dtype == .bfloat16,
            convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
            convState.dim(2) == channels, convState.dtype == .bfloat16,
            weight.ndim == 3, weight.dim(0) == channels, weight.dim(1) == 4, weight.dim(2) == 1,
            weight.dtype == .bfloat16
        else { return nil }
        let steps = qkv.dim(1)
        let scale = MLXArray(pow(Float(keyDim), -0.5)).asType(.bfloat16).reshaped([1])
        let outputs = kernel(
            [convState, qkv, weight, scale],
            template: [("T", qkv.dtype), ("HK", keyHeads), ("HV", valueHeads)],
            grid: (32, steps, 2 * keyHeads + valueHeads), threadGroup: (32, 1, 1),
            outputShapes: [
                [1, steps, keyHeads, keyDim], [1, steps, keyHeads, keyDim],
                [1, steps, valueHeads, valueDim],
            ],
            outputDTypes: [qkv.dtype, qkv.dtype, qkv.dtype])
        return (outputs[0], outputs[1], outputs[2])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_prework",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn"],
        source: """
            constexpr int D = 128;
            constexpr int KEPT = 3;
            const uint lane = thread_index_in_simdgroup;
            const uint t = threadgroup_position_in_grid.y;
            const uint head = threadgroup_position_in_grid.z;
            const uint S = uint(xin_shape[1]);
            if (t >= S || head >= uint(2 * HK + HV)) { return; }
            // Channels of this head: q heads, then k heads, then v heads.
            const uint c0 = head * D + lane * 4;
            T x[4];
            for (int i = 0; i < 4; i++) {
                const uint c = c0 + uint(i);
                // `GatedDeltaConvolution`: rows t ..< t + 4 of [state; window].
                float acc = 0.0;
                for (int j = 0; j < KEPT + 1; ++j) {
                    const int r = int(t) + j;
                    const T value = r < KEPT
                        ? st[r * st_strides[1] + c * st_strides[2]]
                        : xin[(r - KEPT) * xin_strides[1] + c * xin_strides[2]];
                    acc += static_cast<float>(value) * w[c * w_strides[0] + j * w_strides[1]];
                }
                const T conv = static_cast<T>(acc);
                const T sig = Qwen4PreworkSigmoid()(conv);
                x[i] = conv * sig;
            }
            const size_t row = size_t(t);
            if (head >= uint(2 * HK)) {
                device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
                for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
                return;
            }
            // `Qwen4ExpGDNL2QK`: `Square` at T, the lane total in order, then
            // `Sum::simd_reduce` over bfloat16_t and the compiled tail.
            T total = static_cast<T>(0);
            for (int i = 0; i < 4; i++) {
                const T squared = x[i] * x[i];
                total = squared + total;
            }
            total = static_cast<T>(simd_sum(static_cast<float>(total)));
            total = static_cast<T>(0) + total;
            const T shifted = total + static_cast<T>(1e-6f);
            const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
            const bool is_q = head < uint(HK);
            const T scale = qs[0];
            device T* dst = (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
            for (int i = 0; i < 4; i++) {
                T y = x[i] * inv;
                if (is_q) { y = y * scale; }
                dst[i] = y;
            }
            """,
        header: """
            // MLX's `Sigmoid` functor exactly (`metal::precise::exp`).
            struct Qwen4PreworkSigmoid {
              template <typename U>
              U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            """,
        ensureRowContiguous: false)
}
