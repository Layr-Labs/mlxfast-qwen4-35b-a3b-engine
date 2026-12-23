// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Prompt launches that join or overlap work MLX runs as separate, dependent
// launches. Every one returns the bits of the launches it replaces, is compared
// with them at load on this checkpoint's weights, and stays off when a value
// differs or a launch fails.

/// Qualify all probe shapes before publishing. A newer reset always wins
/// over an in-progress comparison. No input arrays survive preparation.
private final class Qwen4ExpPromptLaunchCheck: @unchecked Sendable {
    private let lock = NSLock()
    private var generation: UInt = 0
    private var stream: StreamOrDevice?

    var enabled: Bool { lock.withLock { stream == StreamOrDevice.default } }

    func qualify(_ name: String, _ compare: (ErrorBox) throws -> Bool) {
        let current = lock.withLock {
            generation &+= 1
            stream = nil
            return generation
        }
        let active = StreamOrDevice.default
        let ok = (try? withError { fault -> Bool in
            let passed = try compare(fault)
            try fault.check()
            return passed
        }) ?? false
        let published = lock.withLock { () -> Bool in
            guard generation == current else { return false }
            if ok { stream = active }
            return true
        }
        if published {
            FileHandle.standardError.write(
                Data("[\(name)] load-time comparison \(ok ? "passed" : "declined")\n".utf8))
        }
    }
}

/// The mixer's raw inject rows on `CBv2Qwen4HCInjectDirect`. Kill:
/// `DARKBLOOM_QWEN4_HC_INJECT_DIRECT=0`.
enum Qwen4ExpHCPrefillInject {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_INJECT_DIRECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    private static let check = Qwen4ExpPromptLaunchCheck()

    private static func bank(_ linear: Linear) -> QuantizedLinear? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.groupSize == 64, q.bits == 8,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            q.globalScale == nil, biases.dtype == .bfloat16, q.weight.shape == [4, 2048],
            q.scales.shape == [4, 128], biases.shape == q.scales.shape
        else { return nil }
        return q
    }

    private static func launch(_ x: MLXArray, _ q: QuantizedLinear, width: Int) -> MLXArray? {
        // An explicitly lowered affine floor can select an unsplit K
        // reduction. Keep that implementation for its entire range.
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: width, inputDim: 8192, outputDim: 4, bits: 8, groupSize: 64)
        { return nil }
        return CBv2Qwen4HCInjectDirect.launch(
            x: x.reshaped([-1, 8192]), weight: q.weight, scales: q.scales, biases: q.biases!,
            partitions: CBv2Qwen4HCInjectDirect.partitions(rows: width, inputs: 8192)
        )?.reshaped([1, -1, 4])
    }

    static func raw(_ normed: MLXArray, injection: Linear) -> MLXArray? {
        guard enabled, normed.ndim == 3, normed.dim(2) == 8192,
            (481 ... 512).contains(normed.dim(1)), check.enabled
        else { return nil }
        let width = normed.dim(1)
        // 8 SIMD groups share 32 partitions: MLX's split at 481 to 512 rows.
        guard normed.dim(0) == 1, normed.dtype == .bfloat16,
            CBv2Qwen4HCInjectDirect.partitions(rows: width, inputs: 8192) == 32,
            let q = bank(injection)
        else { return nil }
        return launch(normed, q, width: width)
    }

    static func preCheck(_ injection: Linear) {
        guard enabled else { return }
        check.qualify("qwen4-hc-inject-direct") { fault in
            guard let q = bank(injection), Qwen4ExpHCPrefillNax.available else { return false }
            for (seed, width) in [481, 496, 512, 512].enumerated() {
                let x = MLXRandom.normal([1, width, 8192], key: MLXRandom.key(UInt64(91 + seed)))
                    .asType(.bfloat16)
                let want = Qwen4ExpAffineQMM.apply(q, x)
                try fault.check()
                guard let got = launch(x, q, width: width) else { return false }
                try fault.check()
                try checkedEval(got, want)
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            return true
        }
    }
}

/// The shared expert of a prompt window. `fuses`: its gate and up projections
/// with their SwiGLU in one launch (`CBv2Qwen4SharedGateUp`, checked at load; kill
/// DARKBLOOM_QWEN4_SHARED_GATE_UP_DIRECT=0). `runsEarly`: the whole expert is
/// encoded among the router's launches (order only; kill
/// DARKBLOOM_QWEN4_SHARED_EARLY=0).
enum Qwen4ExpPrefillShared {
    private static func on(_ key: String) -> Bool {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }
    static let fuses = on("DARKBLOOM_QWEN4_SHARED_GATE_UP_DIRECT")
    static let runsEarly = on("DARKBLOOM_QWEN4_SHARED_EARLY")
    /// 64-row tiles for the fused gate/up instead of 32 (same per-element
    /// arithmetic; checked at load). Opt in: DARKBLOOM_QWEN4_SHARED_GATE_UP_TM4=1.
    static let tileRows = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SHARED_GATE_UP_TM4"] == "1" ? 64 : 32
    /// The early shared expert encoded beside the routed gate/up and down
    /// instead of the router (same kernels and bits). Read per window.
    /// `DARKBLOOM_QWEN4_SHARED_BESIDE_EXPERTS`.
    nonisolated(unsafe) static var besideExperts = on("DARKBLOOM_QWEN4_SHARED_BESIDE_EXPERTS")
    /// SIMD groups that share a tile of weights in the fused gate/up of 512 rows, each with all of K; nil: `launch`, whose four
    /// SIMD groups split K. Set at load, where 4 and 8 are compared bit for bit on every layer and raced.
    /// Off: `DARKBLOOM_QWEN4_SHARED_GATE_UP_GROUPS=0`.
    nonisolated(unsafe) private static var groups: Int? = nil
    private static let check = Qwen4ExpPromptLaunchCheck()

    private struct RaceAbort: Error {}

    private static func minRace(
        pairs: Int = 8, warmup: Int = 2, cutoff: Double = 0.99,
        run: (Bool) throws -> [MLXArray]
    ) throws -> (won: Bool, ratio: Double, minOldNs: UInt64, minNewNs: UInt64) {
        for _ in 0 ..< warmup {
            try checkedEval(try run(false))
            try checkedEval(try run(true))
        }
        var minOld: UInt64 = .max
        var minNew: UInt64 = .max
        var ratios: [Double] = []
        ratios.reserveCapacity(pairs)
        for i in 0 ..< pairs {
            let firstAlt: Bool = (i & 1) == 1
            let t0: UInt64 = DispatchTime.now().uptimeNanoseconds
            try checkedEval(try run(firstAlt))
            let t1: UInt64 = DispatchTime.now().uptimeNanoseconds
            try checkedEval(try run(!firstAlt))
            let t2: UInt64 = DispatchTime.now().uptimeNanoseconds
            let dtFirst: UInt64 = t1 &- t0
            let dtSecond: UInt64 = t2 &- t1
            let baseline = firstAlt ? dtSecond : dtFirst
            let candidate = firstAlt ? dtFirst : dtSecond
            guard baseline > 0, candidate > 0 else { throw RaceAbort() }
            ratios.append(Double(candidate) / Double(baseline))
            if firstAlt {
                if dtFirst < minNew { minNew = dtFirst }
                if dtSecond < minOld { minOld = dtSecond }
            } else {
                if dtFirst < minOld { minOld = dtFirst }
                if dtSecond < minNew { minNew = dtSecond }
            }
        }
        guard minOld > 0, minNew < .max else { return (false, 1.0, minOld, minNew) }
        // A transient slowdown in the reference must not enable the
        // candidate. Require both a lower best time and a lower upper median.
        guard ratios.count == pairs, pairs > 0 else { throw RaceAbort() }
        let ratio = max(Double(minNew) / Double(minOld), ratios.sorted()[pairs / 2])
        return (ratio <= cutoff, ratio, minOld, minNew)
    }

    private static func bank(_ linear: Linear, inputs: Int) -> CBv2Qwen4SharedGateUp.Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 128,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.weight.ndim == 2, q.weight.dim(1) * 4 == inputs,
            q.globalScale == nil, q.weight.dim(0) == 512,
            q.scales.shape == [512, inputs / 128], biases.shape == q.scales.shape
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    private static func fused(_ mlp: Qwen3NextMLP, _ x: MLXArray, groups: Int? = nil) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16 else { return nil }
        let (rows, inputs) = (x.dim(1), x.dim(2))
        guard (257 ... 512).contains(rows), inputs == 2048, Qwen4ExpHCPrefillNax.available,
            let gate = bank(mlp.gateProj, inputs: inputs), let up = bank(mlp.upProj, inputs: inputs),
            gate.weight.shape == up.weight.shape
        else { return nil }
        let outputs = gate.weight.dim(0)
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: rows, inputDim: inputs, outputDim: outputs, bits: 8, groupSize: 128)
        { return nil }
        let parts = CBv2Qwen4SharedGateUp.partitions(
            rows: rows, outputs: outputs, inputs: inputs, groupSize: 128)
        if let groups, rows == 512 {
            return CBv2Qwen4SharedGateUp.launchGrouped(
                x: x.reshaped([rows, inputs]), gate: gate, up: up, groupSize: 128,
                partitions: parts, groups: groups
            )?.reshaped([1, rows, outputs])
        }
        return CBv2Qwen4SharedGateUp.launch(
            x: x.reshaped([rows, inputs]), gate: gate, up: up, groupSize: 128,
            partitions: parts, tileRows: tileRows
        )?.reshaped([1, rows, outputs])
    }

    private static func graph(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        Qwen35DecodeFusions.siluMultiply(
            Qwen4ExpAffineQMM.apply(mlp.gateProj, x), Qwen4ExpAffineQMM.apply(mlp.upProj, x))
    }

    private static func act(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return nil }
        return (fuses && check.enabled ? fused(mlp, x, groups: groups) : nil) ?? graph(mlp, x)
    }

    static func output(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        act(mlp, x).map { down(mlp, $0) } ?? mlp.qwen4AffinePrefill(x)
    }

    /// The second half of `output`: the shared down projection of `act`.
    static func down(_ mlp: Qwen3NextMLP, _ act: MLXArray) -> MLXArray {
        Qwen4ExpAffineQMM.apply(mlp.downProj, act)
    }

    static func early(_ block: Qwen35SparseMoeBlock, _ x: MLXArray)
        -> (act: MLXArray, output: MLXArray, gate: MLXArray)?
    {
        guard runsEarly else { return nil }
        guard let actVal = act(block.sharedExpert, x) else { return nil }
        return (
            actVal, down(block.sharedExpert, actVal),
            Qwen4ExpPromptOneLaunch.apply(block.sharedExpertGate, x)
                ?? Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
        )
    }

    /// `groups` for the prompts of this load.
    static func prepareGroups(_ layers: [Qwen4ExpDecoderLayer]) {
        groups = nil
        guard fuses, on("DARKBLOOM_QWEN4_SHARED_GATE_UP_GROUPS"), check.enabled, Qwen4ExpHCPrefillNax.available,
            Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled(), !layers.isEmpty
        else { return }
        let mlps = layers.map(\.mlp.sharedExpert)
        let inputs = [1, 2].map {
            Qwen4ExpHCPrefillNax.residentProbe([1, 512, 2048], seed: UInt64(9300 + $0), scale: Float($0))
        }
        var notes: [String] = []
        var best: (groups: Int, ratio: Double)? = nil
        for next in [4, 8] {
            let result = try? withError { fault -> (won: Bool, ratio: Double)? in
                for x in inputs {
                    for mlp in mlps {
                        guard let got = fused(mlp, x, groups: next), let want = fused(mlp, x) else { return nil }
                        try fault.check()
                        try checkedEval(got, want)
                        try fault.check()
                        guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return nil }
                    }
                }
                // All layers in one run, as the prompt reads every bank from memory and not from the cache.
                let r = try minRace(pairs: 10, warmup: 2, cutoff: 0.97) { alt in
                    let outs = mlps.compactMap { fused($0, inputs[0], groups: alt ? next : nil) }
                    guard outs.count == mlps.count else { throw RaceAbort() }
                    return outs
                }
                try fault.check()
                return (r.won, r.ratio)
            }
            guard let r = result else {
                notes.append("\(next): not served")
                continue
            }
            notes.append(String(format: "%d: %.3f", next, r.ratio))
            if r.won, r.ratio < best?.ratio ?? 1 { best = (next, r.ratio) }
        }
        groups = best?.groups
        FileHandle.standardError.write(
            Data("[qwen4-shared-prefill] gate/up in groups: \(notes.joined(separator: ", ")); \(best.map { "\($0.groups) serve" } ?? "K split as before")\n".utf8))
    }

    static func preCheck(_ mlp: Qwen3NextMLP) {
        guard fuses else { return }
        check.qualify("qwen4-shared-gate-up") { fault in
            guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return false }
            for (seed, rows) in [257, 320, 384, 448, 512].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(301 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                try fault.check()
                guard let got = fused(mlp, x) else { return false }
                try fault.check()
                let want = graph(mlp, x)
                try fault.check()
                try checkedEval(got, want)
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            return true
        }
    }
}
