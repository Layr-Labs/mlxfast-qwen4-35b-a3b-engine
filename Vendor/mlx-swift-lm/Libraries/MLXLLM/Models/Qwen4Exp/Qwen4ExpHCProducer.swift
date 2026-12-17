// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Reuse Qwen4ExpWeightWarm's sparse reads (akki-rock05, bf716081),
// prepared views (9f6d3888) and joint mixer read (8a98ec89) inside the
// selected residual HC producer. The checksum stays a separate output.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Qwen4ExpHCProducer {
    typealias Warm = Qwen4ExpWeightWarm
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Result = (MLXArray, MLXArray, MLXArray)

    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PRODUCER_WARM"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
            && !Warm.windows.isEmpty && !Qwen4ExpDecodeProfile.evaluatingHooksArmed
            && !Qwen4ExpDecodeProfile.coarseEnabled() && Qwen4ExpDecodeProfile.dumpDirectory == nil
            && Qwen4ExpStageRepeat.spec == nil
    }()

    struct Choices: Sendable {
        let recurrent: Choice?
        let attention: Choice?
        let mixer: Choice?
        let limits: GPU.CommandBufferLimits

        func input(linear: Bool) -> Choice? { linear ? recurrent : attention }
    }
    @TaskLocal static var current: Choices?

    // Only the immutable Choice survives calibration. No inputs, weights
    // or sinks are kept across calls.
    struct Choice: Sendable {
        let tokens: Int
        let weightType: DType
        let span: Warm.Span
        let launch: Launch
        let project: Launch?
        var upmix: Launch?

        func row(_ value: MLXArray, _ columns: Int) -> Bool {
            value.ndim == 3 && value.shape3 == (1, tokens, columns) && value.dtype == .bfloat16
        }

        func sink(_ value: MLXArray) -> Bool {
            value.ndim == 1 && value.dim(0) == 128 && value.dtype == .uint32
        }

        func apply(
            _ layer: Qwen4ExpDecoderLayer, branch: MLXArray, hyper: MLXArray,
            injection: MLXArray, separate: Bool = false, probe: Probe? = nil
        ) -> Result? {
            let mixer = span.mixer ? layer.mlpHyperConnection : layer.attnHyperConnection
            guard row(branch, 2048), row(injection, 4),
                let plan = mixer.fusedPlan(hyper), plan.hidden == 2048, plan.rows == 256,
                hyper.dim(1) == tokens, plan.up.bits == 8, plan.up.groupSize == 64,
                plan.packsPerThread == 2, mixer.hcNorm.weight.dtype == weightType,
                mixer.hcNorm.weight.size == 8192, let block = mixer.blockInjectWeight,
                let read = Self.read(layer, branch: branch, mixer: span.mixer, up: plan.up.weight),
                read.span == span
            else { return nil }
            let request = Qwen4ExpHCProducer(
                choice: self, read: read, separate: separate, probe: probe)
            func run() -> Result? {
                Qwen4ExpHCFused.apply(
                    plan, hyper: hyper, pending: (branch, injection), norm: mixer.hcNorm,
                    down: mixer.inputMixWeightDown, injection: block, producer: request)
            }
            // Suppress the separate read only after the selected upmix
            // returns both outputs. A failed trial has no live graph roots.
            if !separate {
                return try? withError { fault -> Result? in
                    guard let result = run() else { return nil }
                    try fault.check()
                    return row(result.1, 2048) && row(result.2, 4) ? result : nil
                }
            }
            guard let (hidden, mixed, injected) = run() else { return nil }
            let touch = read.touch(branch)
            guard touch.count == 1, sink(touch[0]) else { return nil }
            probe?.sink = touch[0]
            let ordered = depends(inputs: [mixed], dependencies: touch)
            guard ordered.count == 1 else { return nil }
            return (hidden, ordered[0], injected)
        }

        // At this point the pending branch is the separate read's actual
        // anchor and has exactly the mixed output's shape and dtype.
        static func read(
            _ layer: Qwen4ExpDecoderLayer, branch: MLXArray, mixer: Bool, up: MLXArray
        ) -> Warm.Read? {
            if mixer {
                let shared = layer.mlp.sharedExpert
                return Warm.mixerRead(
                    branch, mixerUp: up, weights: [shared.gateProj.weight, shared.upProj.weight],
                    anchor: branch)
            }
            let weight = layer.isLinear
                ? layer.linearAttn?.inProjQKV.weight : layer.selfAttn?.qProj.weight
            guard let bank = weight, bank.ndim == 2, bank.shape2 == (8192, 512)
            else { return nil }
            return Warm.read(branch, .inProjection, weights: [bank])
        }
    }

    final class Probe {
        var stage = [MLXArray]()
        var upmix: Launch?
        var sink: MLXArray?
    }

    let choice: Choice
    let read: Warm.Read
    let separate: Bool
    let probe: Probe?

    // A live normed/combined result keeps every output of this custom
    // primitive live, including sink. The upmix and next projection are
    // downstream of that same primitive. No extra depends node is needed.
    func stage(_ inputs: [MLXArray]) -> (MLXArray, MLXArray, MLXArray, MLXArray?)? {
        if let project = choice.project {
            let n = choice.launch(Array(inputs.prefix(6)) + read.banks)
            guard n.count == 3, choice.sink(n[2]), choice.row(n[0], 8192), choice.row(n[1], 8192)
            else { return nil }
            let p = project([n[1], inputs[6], inputs[7], inputs[8], inputs[9], inputs[10], inputs[11]])
            guard p.count == 2, choice.row(p[0], 260), choice.row(p[1], 256) else { return nil }
            probe?.sink = n[2]
            return (n[0], n[1], p[0], p[1])
        }
        let y = choice.launch(inputs + read.banks)
        guard y.count == 5, choice.sink(y[4]), choice.row(y[0], 8192), choice.row(y[1], 8192),
            choice.row(y[2], 260), choice.row(y[3], 256)
        else { return nil }
        probe?.sink = y[4]
        return (y[0], y[1], y[2], y[3])
    }
}

extension Qwen4ExpHCProducer {
    static func choose(
        _ layers: [Qwen4ExpDecoderLayer], tokens: Int, window: Qwen4ExpHCWindow.Window?,
        tiles: Qwen4ExpVerifyTile8, experts: Qwen4ExpExpertBlocks
    ) -> Choices? {
        guard layers.count >= 3, (2 ... 4).contains(tokens),
            let limits = Qwen4ExpDecodeCommandBuffers.currentMTP
        else { return nil }
        let mask = tokens == 4 ? Warm.fourRowWindows : Warm.windows
        guard mask.contains(.inProjection) || mask.contains(.mixerUp) else { return nil }
        guard let shape = try? withError({ _ in MLXArray.zeros([1, tokens], dtype: .int32) })
        else { return nil }
        func compare() -> Choices? {
            // The input opportunity belongs to a pending residual, so the first
            // layer and layers with their own PLE injection are never sampled.
            let ready = experts.window(shape, count: layers.count)
            func select(_ mixer: Bool, linear: Bool = false) -> Choice? {
                guard mask.contains(mixer ? .mixerUp : .inProjection) else { return nil }
                let eligible = layers.indices.filter { i in
                    let layer = layers[i]
                    if mixer { return true }
                    guard i != 0, !layer.hasPLE, layer.isLinear == linear else { return false }
                    return linear
                        ? layer.vecGDNState && layer.linearAttn?.hasFusedInputProjection == true
                        : layer.selfAttn != nil
                }
                guard eligible.count >= 3 else { return nil }
                let ids = [eligible[0], eligible[eligible.count / 2], eligible[eligible.count - 1]]
                let banks = ids.map { layers[$0] }
                let programs = ids.map { ready?[$0] }
                return try? withError { fault in
                    try qualify(banks, tokens: tokens, mixer: mixer, window: window,
                        programs: programs, fault: fault)
                }
            }
            let recurrent = select(false, linear: true)
            let attention = select(false)
            let mixer = select(true)
            guard recurrent != nil || attention != nil || mixer != nil else { return nil }
            return Choices(recurrent: recurrent, attention: attention, mixer: mixer, limits: limits)
        }
        return Qwen4ExpHCWindow.$current.withValue(window) {
            tiles.withWindow(shape) {
                CBv2SpeculativeCommandBuffers.$current.withValue(limits) {
                    GPU.withCommandBufferLimits(limits, compare)
                }
            }
        }
    }

    private static func qualify(
        _ layers: [Qwen4ExpDecoderLayer], tokens: Int, mixer: Bool,
        window: Qwen4ExpHCWindow.Window?, programs: [Qwen4ExpExpertBlocks.Layer?], fault: ErrorBox
    ) throws -> Choice? {
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let first = mixer ? layers[0].mlpHyperConnection : layers[0].attnHyperConnection
        let wt = first.hcNorm.weight.dtype
        let recurrent = !mixer && layers[0].isLinear
        let roots = recurrent ? 5 : 1
        var states = [(MLXArray, MLXArray)]()
        if recurrent {
            for i in layers.indices {
                let key = UInt64(0x4843_6100 + 2 * i)
                let conv = MLXRandom.normal([1, 3, 8192], key: MLXRandom.key(key)).asType(.bfloat16)
                let state = MLXRandom.normal([1, 32, 128, 128], key: MLXRandom.key(key + 1))
                try fault.check()
                try checkedEval(conv, state)
                states.append((conv, state))
            }
        }
        func consume(_ x: MLXArray, _ i: Int) -> [MLXArray]? {
            let layer = layers[i]
            if mixer {
                if let program = programs[i] {
                    guard let output = program.apply(layer.mlp, x) else { return nil }
                    return [output]
                }
                return [layer.routedMLP(x)]
            }
            if recurrent {
                guard let gdn = layer.linearAttn else { return nil }
                return Qwen4ExpGDNVerifyTrace.probeConsumer(gdn, x, states[i].0, states[i].1)
            }
            guard let a = layer.selfAttn, a.tileProjectionFold, Qwen4ExpDenseIndexKeyOnly.isEnabled,
                let key = a.indexer.denseKeyOnlyLinear()
            else { return nil }
            let banks = [a.qProj, a.kProj, a.vProj, key]
            let outputs = tokens == 2 ? Qwen4ExpQSAProjectionFold.project(x, banks, tile: true)
                : Qwen4ExpLocalTileFold.project(x, banks, tile: true)
            guard let outputs, outputs.count == 4 else { return nil }
            return [outputs[0]]
        }
        let samples = try layers.indices.map { index in
            let seed = UInt64(0x4843_5700 + tokens * 16 + index * 4)
            func sample(_ n: Int, _ offset: UInt64) -> MLXArray {
                MLXRandom.normal([1, tokens, n], key: MLXRandom.key(seed + offset)).asType(.bfloat16)
            }
            let x = (sample(8192, 0), sample(2048, 1), (sigmoid(sample(4, 2)) * 2).asType(.bfloat16))
            try fault.check()
            return x
        }
        guard let plan = first.fusedPlan(samples[0].0),
            let read = Choice.read(layers[0], branch: samples[0].1, mixer: mixer, up: plan.up.weight),
            let launch = try makeLaunch(
                tokens: tokens, weightType: wt, folded: window == nil, span: read.span)
        else { return nil }
        var choice = Choice(
            tokens: tokens, weightType: wt, span: read.span, launch: launch, project: window?.project)
        func run(
            _ joined: Bool, _ i: Int, after: [MLXArray], probe: Probe? = nil, edge: MLXArray? = nil
        ) throws -> [MLXArray] {
            let (hyper, x, gate) = samples[i]
            // Force a real data dependency between samples. A depends
            // alias alone would let independent GPU work overlap here.
            let input: MLXArray
            if let prior = after.first {
                let branch = prior.dim(2) == 2048 ? prior : prior[0..., 0..., 0 ..< 2048]
                input = x + branch
            } else {
                input = x
            }
            try fault.check()
            guard let y = choice.apply(
                layers[i], branch: input, hyper: edge ?? hyper, injection: gate,
                separate: !joined, probe: probe)
            else { return [] }
            try fault.check()
            guard choice.row(y.1, 2048) else { return [] }
            var result = [MLXArray]()
            if let probe {
                guard probe.stage.count == 4, let upmix = probe.upmix, let sink = probe.sink,
                    choice.sink(sink)
                else { return [] }
                choice.upmix = upmix
                result = probe.stage + [y.1, y.2]
                for (a, n) in zip(result, [8192, 8192, 260, 256, 2048, 4]) {
                    guard choice.row(a, n) else { return [] }
                }
                result.append(sink)
                if edge != nil { return result }
            }
            guard let next = consume(y.1, i), next.count == roots else { return [] }
            try fault.check()
            guard choice.row(next[0], mixer || recurrent ? 2048 : 8192) else { return [] }
            result.append(contentsOf: next)
            return result
        }
        // Keep nonfinite sentinels out of the router and timing inputs.
        var bits = [UInt16](repeating: 0x8000, count: tokens * 8192)
        for i in 0 ..< 4 { bits[i * 2048 + i] = UInt16(0x7fc1 + i) }
        let raw = MLXArray(bits, [1, tokens, 8192])
        try fault.check()
        let edge = raw.view(dtype: .bfloat16)
        try fault.check()
        for i in 0 ... 3 {
            let extra = i == 3 ? edge : nil
            let ref = try run(false, i % 3, after: [], probe: Probe(), edge: extra)
            let got = try run(true, i % 3, after: [], probe: Probe(), edge: extra)
            guard ref.count == (extra == nil ? roots + 7 : 7), got.count == ref.count else { return nil }
            try checkedEval(ref, got)
            guard Qwen4ExpGDNDeferred.bitEqual(ref, got) else { return nil }
            try fault.check()
        }

        let route = mixer ? "mixer" : (recurrent ? "recurrent" : "attention")
        let name = "HC read \(route) \(window == nil ? "fold" : "window")"
        var previous = [MLXArray]()
        let faster = try Qwen4ExpKernelChoice.preferAlternative(
            "\(name) rows=\(tokens)", outputs: roots
        ) { joined, i in
            previous = try run(joined, i, after: i == 0 ? [] : previous)
            return previous
        }
        try fault.check()
        return faster ? choice : nil
    }
}
