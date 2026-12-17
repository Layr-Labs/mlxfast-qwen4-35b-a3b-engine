// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Prompt launches that join or overlap work MLX runs as separate, dependent
// launches. Every one returns the bits of the launches it replaces, is compared
// with them at load on this checkpoint's weights, and stays off when a value
// differs or a launch fails.

/// Runs a load-time comparison; a launch error counts as a difference.
func qwen4PromptLaunchMatches(_ name: String, _ compare: () throws -> Int) -> Bool {
    let differing = (try? withError { error -> Int in
        let count = try compare()
        try error.check()
        return count
    }) ?? -1
    FileHandle.standardError.write(
        Data("[\(name)] load-time self-check: \(differing < 0 ? "launch failed" : "\(differing) differ")\n".utf8))
    return differing == 0
}

/// The mixer's raw inject rows on `CBv2Qwen4HCInjectDirect`. Kill:
/// `DARKBLOOM_QWEN4_HC_INJECT_DIRECT=0`.
enum Qwen4ExpHCPrefillInject {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_INJECT_DIRECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var verified: Bool?

    private static func bank(_ linear: Linear) -> QuantizedLinear? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.groupSize == 64, q.bits == 8,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.weight.shape == [4, 2048], q.scales.shape == [4, 128]
        else { return nil }
        return q
    }

    private static func launch(_ x: MLXArray, _ q: QuantizedLinear, width: Int) -> MLXArray {
        CBv2Qwen4HCInjectDirect.launch(
            x: x.reshaped([-1, 8192]), weight: q.weight, scales: q.scales, biases: q.biases!,
            partitions: CBv2Qwen4HCInjectDirect.partitions(rows: width, inputs: 8192)
        ).reshaped([1, -1, 4])
    }

    static func raw(_ normed: MLXArray, injection: Linear) -> MLXArray? {
        let width = normed.dim(1)
        // 8 SIMD groups share 32 partitions: MLX's split at 481 to 512 rows.
        guard enabled, verified == true, normed.dim(0) == 1, normed.dtype == .bfloat16,
            CBv2Qwen4HCInjectDirect.partitions(rows: width, inputs: 8192) == 32,
            let q = bank(injection)
        else { return nil }
        return launch(normed, q, width: width)
    }

    static func preCheck(_ injection: Linear) {
        guard let q = bank(injection), Qwen4ExpHCPrefillNax.available else { return }
        verified = qwen4PromptLaunchMatches("qwen4-hc-inject-direct") {
            var differing = 0
            for seed in 0 ..< 3 {
                let x = MLXRandom.normal([1, 512, 8192], key: MLXRandom.key(UInt64(91 + seed)))
                    .asType(.bfloat16)
                let want = Qwen4ExpAffineQMM.apply(q, x)
                let got = launch(x, q, width: 512)
                differing += notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
            }
            return differing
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
    nonisolated(unsafe) private static var verified = false

    private static func bank(_ linear: Linear, inputs: Int) -> CBv2Qwen4SharedGateUp.Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 128,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.weight.ndim == 2, q.weight.dim(1) * 4 == inputs,
            q.weight.dim(0) % 64 == 0
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    private static func fused(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        let (rows, inputs) = (x.dim(1), x.dim(2))
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16, (257 ... 512).contains(rows),
            inputs % 512 == 0, Qwen4ExpHCPrefillNax.available,
            let gate = bank(mlp.gateProj, inputs: inputs), let up = bank(mlp.upProj, inputs: inputs),
            gate.weight.shape == up.weight.shape
        else { return nil }
        let outputs = gate.weight.dim(0)
        return CBv2Qwen4SharedGateUp.launch(
            x: x.reshaped([rows, inputs]), gate: gate, up: up, groupSize: 128,
            partitions: CBv2Qwen4SharedGateUp.partitions(
                rows: rows, outputs: outputs, inputs: inputs, groupSize: 128),
            tileRows: 32
        ).reshaped([1, rows, outputs])
    }

    private static func graph(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        Qwen35DecodeFusions.siluMultiply(
            Qwen4ExpAffineQMM.apply(mlp.gateProj, x), Qwen4ExpAffineQMM.apply(mlp.upProj, x))
    }

    private static func act(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return nil }
        return (fuses && verified ? fused(mlp, x) : nil) ?? graph(mlp, x)
    }

    static func output(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        act(mlp, x).map { Qwen4ExpAffineQMM.apply(mlp.downProj, $0) } ?? mlp.qwen4AffinePrefill(x)
    }

    static func early(_ block: Qwen35SparseMoeBlock, _ x: MLXArray)
        -> (act: MLXArray, output: MLXArray, gate: MLXArray)?
    {
        guard runsEarly, let act = act(block.sharedExpert, x) else { return nil }
        return (
            act, Qwen4ExpAffineQMM.apply(block.sharedExpert.downProj, act),
            Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
        )
    }

    static func preCheck(_ mlp: Qwen3NextMLP) {
        guard fuses else { return }
        verified = qwen4PromptLaunchMatches("qwen4-shared-gate-up") {
            var differing = -1
            for (seed, rows) in [320, 512, 512].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(301 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                guard let got = fused(mlp, x) else { break }
                differing =
                    max(0, differing)
                    + notEqual(got.view(dtype: .uint16), graph(mlp, x).view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
            }
            return differing
        }
    }
}
