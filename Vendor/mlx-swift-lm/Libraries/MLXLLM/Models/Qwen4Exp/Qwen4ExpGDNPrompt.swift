// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Model-owned prompt resources. The zero-state idea and launch reuse follow
/// dadon (89f94a85 / 0e8c97c1). Keep the selected sliding and paired schedules.
/// No projected, recurrent, or request data survives a load-time trial.
struct Qwen4ExpGDNPrompt {
    let stream: StreamOrDevice
    let cold: Cold?
    let norm: Norm?

    private static let coldEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_GDN_PROMPT_PLAN")
    private static let fourEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_GDN_PREFILL_FOUR")
    private static let normEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_GDN_PREFILL_NORM")

    private static func supports(_ gdn: Qwen35GatedDeltaNet) -> Bool {
        gdn.qkNormalization == .qwen4L2 && gdn.numKHeads == 16 && gdn.numVHeads == 32
            && gdn.headKDim == 128 && gdn.headVDim == 128
            && gdn.convKernelSize == 4 && gdn.convDim == 8192
            && Qwen4ExpGDNPrefill.isEnabled && Qwen4ExpFusions.isEnabled
            && Device.defaultDevice().deviceType == .gpu
            && ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family())
    }

    func matches(_ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray) -> Bool {
        inputs.ndim == 3 && inputs.dim(0) == 1 && inputs.dtype == .bfloat16
            && inputs.dim(1) >= Qwen4ExpGDNPrefillSeq.minT
            && stream == .default && Self.supports(gdn)
    }

    static func prepare(_ gdn: Qwen35GatedDeltaNet) -> Self? {
        guard supports(gdn), !Qwen4ExpDecodeProfile.evaluatingHooksArmed,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            Qwen4ExpStageRepeat.spec == nil
        else { return nil }
        let stream = StreamOrDevice.default
        // Bind the cold launch only for the existing tournament's span.
        // The norm also checks an odd length and supports shorter windows.
        let steps = 512
        let cold = coldEnabled ? (try? Cold.qualify(gdn, steps: steps)) : nil
        let norm = normEnabled ? (try? Norm.qualify(gdn, steps: steps)) : nil
        guard cold != nil || norm != nil else { return nil }
        return Self(stream: stream, cold: cold, norm: norm)
    }

    struct Cold {
        let conv: MaterializedArray
        let ssm: MaterializedArray
        let prepared: Qwen4ExpGDNPrefillSeq.Prepared?
        let steps: Int

        private enum ProbeFailure: Error { case missingOutput }

        // Use the ordinary Qwen4ExpFusions gate expressions, but keep the
        // raw list in the probe so a failed compile can decline before indexing.
        private static let probeGates: @Sendable ([MLXArray]) -> [MLXArray] = compile(
            shapeless: true
        ) { args in
            let a = args[0]
            let b = args[1]
            let aLog = args[2]
            let dtBias = args[3]
            let beta = sigmoid(b).asType(.float32)
            let g = exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
            return [g, beta]
        }

        static func qualify(_ gdn: Qwen35GatedDeltaNet, steps: Int) throws -> Self? {
            guard Qwen4ExpGDNPrefillPrework.isEnabled,
                Qwen4ExpGDNPrefillPrework.fuseConvStateEnabled,
                Qwen4ExpGDNPrefillSeq.enabledInProcess, Qwen4ExpGDNBlockedSeq.isEnabled(),
                !Qwen4ExpGDNPipelined.isEnabled(), gdn.conv1d.bias == nil,
                gdn.conv1d.weight.shape == [8192, 4, 1], gdn.conv1d.weight.dtype == .bfloat16,
                gdn.aLog.shape == [32], gdn.dtBias.shape == [32]
            else { return nil }
            return try withError { fault -> Self? in
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                func zeros() -> (MLXArray, MLXArray) {
                    (
                        MLXArray.zeros([1, 3, 8192], dtype: .bfloat16),
                        MLXArray.zeros([1, 32, 128, 128], dtype: .float32)
                    )
                }
                let (conv, ssm) = zeros()
                try fault.check()
                try checkedEval(conv, ssm)
                let history = conv.materialized()
                let state = ssm.materialized()
                try fault.check()
                guard history.shape == [1, 3, 8192], history.dtype == .bfloat16,
                    state.shape == [1, 32, 128, 128], state.dtype == .float32
                else { return nil }
                // Only compare with a checked implementation of the actual
                // winner. Leave the shared recurrence alone when it won.
                guard let baseline = try Qwen4ExpGDNPrefillSeq.prepareWinner(
                    steps: steps, fault: fault)
                else { return nil }
                let plan = Self(conv: history, ssm: state, prepared: baseline, steps: steps)
                try fault.check()
                var inputs = [(qkv: MLXArray, a: MLXArray, b: MLXArray)]()
                func run(_ candidate: Self?, _ index: Int, _ fault: ErrorBox) throws -> [MLXArray] {
                    let (history, state): (MLXArray, MLXArray) =
                        candidate.map { ($0.conv, $0.ssm) } ?? zeros()
                    try fault.check()
                    let x = inputs[index]
                    guard
                        let view = Qwen4ExpGDNPrefillPrework.applyWithConvState(
                            convState: history, qkv: x.qkv, weight: gdn.conv1d.weight, bias: nil,
                            keyHeads: 16, valueHeads: 32, keyDim: 128, valueDim: 128),
                        let next = view.convState
                    else { throw ProbeFailure.missingOutput }
                    try fault.check()
                    let gates = probeGates([x.a, x.b, gdn.aLog, gdn.dtBias])
                    try fault.check()
                    guard gates.count == 2, gates[0].shape == [1, steps, 32],
                        gates[1].shape == gates[0].shape, gates[0].dtype == .float32,
                        gates[1].dtype == .float32
                    else { throw ProbeFailure.missingOutput }
                    let launch = candidate?.prepared ?? baseline
                    guard let result = launch.apply(
                        q: view.q, k: view.k, v: view.v, g: gates[0], beta: gates[1], state: state)
                    else { throw ProbeFailure.missingOutput }
                    try fault.check()
                    return [result.0, result.1, next]
                }
                func wins(_ candidate: Self, over original: Self?, label: String, fault: ErrorBox)
                    throws -> Bool
                {
                    for i in inputs.indices {
                        let ref = try run(original, i, fault)
                        let got = try run(candidate, i, fault)
                        guard ref.count == 3, try Qwen4ExpGDNPrefill.sameBits(got, ref) else {
                            return false
                        }
                    }
                    return try Qwen4ExpKernelChoice.preferAlternative(label, outputs: 3) { alt, i in
                        try run(alt ? candidate : original, i, fault)
                    }
                }
                for i in 0 ..< 3 {
                    let x = MLXRandom.normal(
                        [1, steps, 12_352], key: MLXRandom.key(UInt64(0x4744_4E00 + i))
                    )
                    .asType(.bfloat16)
                    try fault.check()
                    inputs.append(
                        (
                            x[0..., 0..., 0 ..< 8192], x[0..., 0..., 12_320 ..< 12_352],
                            x[0..., 0..., 12_288 ..< 12_320]
                        ))
                    try fault.check()
                    try checkedEval(inputs[i].qkv, inputs[i].a, inputs[i].b)
                }
                let prefer = try wins(
                    plan, over: nil, label: "GDN cold prework and selected recurrence", fault: fault
                )
                try fault.check()
                let base = prefer ? plan : nil
                let four =
                    fourEnabled
                    ? try? withError { check -> Self? in
                        guard
                            let launch = try Qwen4ExpGDNPrefillSeq.prepareWinner(
                                steps: steps, four: true, fault: check)
                        else { return nil }
                        let candidate = Self(
                            conv: plan.conv, ssm: plan.ssm, prepared: launch, steps: steps)
                        let better = try wins(
                            candidate, over: base, label: "GDN four value rows", fault: check)
                        return better ? candidate : nil
                    } : nil
                guard let chosen = four ?? base else { return nil }
                // Compare both buffers after all consumers, including the timed ones.
                let (c, s) = zeros()
                try fault.check()
                guard try Qwen4ExpGDNPrefill.sameBits([plan.conv, plan.ssm], [c, s]) else {
                    return nil
                }
                return chosen
            }
        }
    }

    struct Norm {
        let eps: Float
        let epsilon: MaterializedArray
        let steps: Int
        let launch: MLXFast.MLXFastKernel.Launch

        private static func bind(_ tokens: Int) -> MLXFast.MLXFastKernel.Launch {
            kernel.prepare(
                template: [("T", DType.bfloat16)], grid: (32, tokens * 32, 1),
                threadGroup: (32, 4, 1), outputShapes: [[1, tokens, 32, 128]],
                outputDTypes: [.bfloat16])
        }

        func apply(_ gdn: Qwen35GatedDeltaNet, _ x: MLXArray, _ gate: MLXArray) -> MLXArray? {
            guard Qwen4ExpGDNGatedNorm.isEnabled, case .sigmoid = gdn.norm.gateActivation,
                gdn.norm.eps.bitPattern == eps.bitPattern,
                gdn.norm.weight.dtype == .bfloat16, gdn.norm.weight.shape == [128],
                x.ndim == 4, x.dim(0) == 1, x.dim(2) == 32, x.dim(3) == 128,
                x.dtype == .bfloat16, gate.shape == x.shape, gate.dtype == x.dtype,
                (Qwen4ExpGDNPrefillSeq.minT ... steps).contains(x.dim(1))
            else { return nil }
            return try? withError { fault -> MLXArray? in
                let call = x.dim(1) == steps ? launch : Self.bind(x.dim(1))
                try fault.check()
                let result = call([x, gate, gdn.norm.weight, epsilon])
                try fault.check()
                guard result.count == 1, result[0].shape == x.shape, result[0].dtype == x.dtype
                else { return nil }
                return result[0]
            }
        }

        // A NaN in two operands can expose different payloads even with
        // identical arithmetic. Check the actual two-launch chain on the
        // same strided view and compare uint16 bits, including those NaNs.
        private func matchesSpecialValues(_ fault: ErrorBox) throws -> Bool {
            let t = 65
            var raw = [UInt16](repeating: 0x3f80, count: t * 4096)
            var bank = [UInt16](repeating: 0x4000, count: t * 12_352)
            var w = [UInt16](repeating: 0x3f80, count: 128)
            raw[5 * 128] = 0x7f80
            raw[6 * 128] = 0xff80
            raw[7 * 128] = 0x7fc4
            raw[8 * 128 + 7] = 0xffa4
            raw[9 * 128] = 0x7fc4
            w[5] = 0x7fc1
            for i in (5 * 128) ..< (9 * 128) {
                bank[8192 + i] = i.isMultiple(of: 2) ? 0x7fc1 : 0xffc7
            }
            let x = MLXArray(raw, [1, t, 32, 128]).view(dtype: .bfloat16)
            let fused = MLXArray(bank, [1, t, 12_352]).view(dtype: .bfloat16)
            let weight = MLXArray(w).view(dtype: .bfloat16)
            try fault.check()
            let gate = fused[0..., 0..., 8192 ..< 12_288].reshaped(1, t, 32, 128)
            let call = Self.bind(t)
            try fault.check()
            let result = call([x, gate, weight, epsilon])
            try fault.check()
            let normalized = MLXFast.rmsNorm(x, weight: weight, eps: eps)
            try fault.check()
            let reference = Qwen4ExpFusions.gatedNormFinish(normalized, gate)
            try fault.check()
            return try Qwen4ExpGDNPrefill.sameBits(result, [reference])
        }

        static func qualify(_ gdn: Qwen35GatedDeltaNet, steps: Int) throws -> Self? {
            guard (65 ... 512).contains(steps), Qwen4ExpGDNGatedNorm.isEnabled,
                Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
                    "DARKBLOOM_QWEN4_GDN_PROMPT_FUSED_NORM"),
                case .sigmoid = gdn.norm.gateActivation,
                gdn.norm.weight.dtype == .bfloat16, gdn.norm.weight.shape == [128],
                gdn.norm.eps.isFinite, gdn.norm.eps > 0
            else { return nil }
            return try withError { fault -> Self? in
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                let epsilon = MLXArray([gdn.norm.eps])
                try fault.check()
                try checkedEval(epsilon)
                let constant = epsilon.materialized()
                try fault.check()
                guard constant.shape == [1], constant.dtype == .float32 else { return nil }
                let plan = Self(
                    eps: gdn.norm.eps, epsilon: constant, steps: steps, launch: bind(steps))
                try fault.check()
                guard try plan.matchesSpecialValues(fault) else {
                    FileHandle.standardError.write(
                        Data("[qwen4-gdn-prompt-norm] special values differed, kept MLX\n".utf8))
                    return nil
                }
                var inputs = [(MLXArray, MLXArray)]()
                func run(_ fused: Bool, _ i: Int) throws -> [MLXArray] {
                    let (x, gate) = inputs[i]
                    if fused {
                        guard let y = plan.apply(gdn, x, gate) else { return [] }
                        return [y]
                    }
                    let ref = gdn.gatedOutputNorm(x, gate: gate)
                    try fault.check()
                    return [ref]
                }
                for (i, t) in [steps, steps, steps, 65].enumerated() {
                    let keys = MLXRandom.split(key: MLXRandom.key(UInt64(0x4E52_4D00 + i)), into: 2)
                    try fault.check()
                    guard keys.count == 2 else { return nil }
                    let x =
                        (MLXRandom.normal([1, t, 32, 128], key: keys[0])
                        * [Float(0.001), 0.1, 1, 10][i]).asType(.bfloat16)
                    let offset = i == 3 ? 1 : 8192
                    let bank = MLXRandom.normal([1, t, 12_352], key: keys[1]).asType(.bfloat16)
                    try fault.check()
                    let gate = bank[0..., 0..., offset ..< (offset + 4096)].reshaped(1, t, 32, 128)
                    try fault.check()
                    try checkedEval(x, gate)
                    inputs.append((x, gate))
                    let ref = try run(false, i)
                    let got = try run(true, i)
                    guard try Qwen4ExpGDNPrefill.sameBits(got, ref) else { return nil }
                }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "GDN prompt gated norm", outputs: 1, run: run)
                try fault.check()
                return faster ? plan : nil
            }
        }

        // Same four consecutive values and both reductions as RMS_N_READS=4,
        // rms_single_row(D=128). The strided z view can start at any BF16.
        private static let kernel = MLXFast.metalKernel(
            name: "qwen4_prompt_gdn_norm_gate", inputNames: ["x", "gate", "w", "eps"],
            outputNames: ["y"], source: source, header: Qwen4ExpGDNGatedNorm.header,
            ensureRowContiguous: false)

        static let source = """
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.y;
            const uint t = row / 32, h = row % 32, d = lane * 4;
            const int64_t ox = t * x_strides[1] + h * x_strides[2] + d * x_strides[3];
            const int64_t og = t * gate_strides[1] + h * gate_strides[2] + d * gate_strides[3];
            float u[4];
            float acc = 0;
            for (int i = 0; i < 4; ++i) {
                u[i] = x[ox + i * x_strides[3]];
                acc += u[i] * u[i];
            }
            acc = simd_sum(acc);
            acc = simd_sum(lane == 0 ? acc : 0.0f);
            const float inv = metal::precise::rsqrt(acc / 128 + eps[0]);
            for (int i = 0; i < 4; ++i) {
                const T normed = w[(d + i) * w_strides[0]] * static_cast<T>(u[i] * inv);
                const float g = Qwen4NormSigmoid()(static_cast<float>(gate[og + i * gate_strides[3]]));
                y[size_t(row) * 128 + d + i] = static_cast<T>(g * static_cast<float>(normed));
            }
            """
    }
}
