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
    /// The early shared expert encoded beside the routed gate/up and down
    /// instead of the router (same kernels and bits). Read per window.
    /// `DARKBLOOM_QWEN4_SHARED_BESIDE_EXPERTS`.
    nonisolated(unsafe) static var besideExperts = on("DARKBLOOM_QWEN4_SHARED_BESIDE_EXPERTS")
    private static let check = Qwen4ExpPromptLaunchCheck()

    private enum DB16Mode { case off, race, force64, force128, force256 }
    private static let db16Mode: DB16Mode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SGU_DB16"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force256" || raw == "forcebm256" { return .force256 }
        if raw == "force64" || raw == "forcebm64" { return .force64 }
        if raw == "force" || raw == "force128" || raw == "forcebm128" { return .force128 }
        if ["0", "false", "no", "off"].contains(raw ?? "") { return .off }
        return .race
    }()
    private static let db16Lock = NSLock()
    nonisolated(unsafe) private static var db16TileRows = 0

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

    private static func fused(
        _ mlp: Qwen3NextMLP, _ x: MLXArray, tileRowsOverride: Int? = nil,
        banksOverride: (gate: CBv2Qwen4SharedGateUp.Bank, up: CBv2Qwen4SharedGateUp.Bank)? = nil
    ) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16 else { return nil }
        let (rows, inputs) = (x.dim(1), x.dim(2))
        guard (257 ... 512).contains(rows), inputs == 2048, Qwen4ExpHCPrefillNax.available,
            let gate = banksOverride?.gate ?? bank(mlp.gateProj, inputs: inputs),
            let up = banksOverride?.up ?? bank(mlp.upProj, inputs: inputs),
            gate.weight.shape == up.weight.shape
        else { return nil }
        let outputs = gate.weight.dim(0)
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: rows, inputDim: inputs, outputDim: outputs, bits: 8, groupSize: 128)
        { return nil }
        let parts = CBv2Qwen4SharedGateUp.partitions(
            rows: rows, outputs: outputs, inputs: inputs, groupSize: 128)
        let dbTile = tileRowsOverride ?? db16Lock.withLock { db16TileRows }
        if dbTile == 64 || dbTile == 128 || dbTile == 256,
            let out = CBv2Qwen4SharedGateUp.launchDB16(
                x: x.reshaped([rows, inputs]), gate: gate, up: up, groupSize: 128,
                partitions: parts, tileRows: dbTile)
        {
            return out.reshaped([1, rows, outputs])
        }
        return CBv2Qwen4SharedGateUp.launch(
            x: x.reshaped([rows, inputs]), gate: gate, up: up, groupSize: 128,
            partitions: parts, tileRows: 32
        )?.reshaped([1, rows, outputs])
    }

    private static func graph(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        Qwen35DecodeFusions.siluMultiply(
            Qwen4ExpAffineQMM.apply(mlp.gateProj, x), Qwen4ExpAffineQMM.apply(mlp.upProj, x))
    }

    private static func act(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return nil }
        return (fuses && check.enabled ? fused(mlp, x) : nil) ?? graph(mlp, x)
    }

    static func output(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        act(mlp, x).map { Qwen4ExpAffineQMM.apply(mlp.downProj, $0) } ?? mlp.qwen4AffinePrefill(x)
    }

    /// The second half of `output`: the shared down projection of `act`.
    static func down(_ mlp: Qwen3NextMLP, _ act: MLXArray) -> MLXArray {
        Qwen4ExpAffineQMM.apply(mlp.downProj, act)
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
        check.qualify("qwen4-shared-gate-up") { fault in
            guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return false }
            for (seed, rows) in [257, 320, 384, 448, 512].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(301 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                try fault.check()
                guard let got = fused(mlp, x, tileRowsOverride: 32) else { return false }
                try fault.check()
                let want = graph(mlp, x)
                try fault.check()
                try checkedEval(got, want)
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            return true
        }
        guard check.enabled, db16Mode != .off, Qwen4ExpHCPrefillNax.available,
            let gB = bank(mlp.gateProj, inputs: 2048), let uB = bank(mlp.upProj, inputs: 2048)
        else { return }
        defer { Memory.clearCache() }
        var note = "mismatch"
        let picked: Int = (try? withError { fault -> Int in
            var ok: [Int: Bool] = [64: true, 128: true, 256: true]
            for (seed, rows) in [257, 320, 384, 448, 512].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(341 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                let want = graph(mlp, x)
                try fault.check(); try checkedEval(want)
                for bm in [64, 128, 256] where ok[bm] == true {
                    guard let got = fused(mlp, x, tileRowsOverride: bm) else { ok[bm] = false; continue }
                    try fault.check(); try checkedEval(got)
                    if !Qwen4ExpPrefillMoE.sameBits(got, want) { ok[bm] = false }
                }
            }
            switch db16Mode {
            case .force64: note = ok[64] == true ? "forced bm64" : "mismatch"; return ok[64] == true ? 64 : 0
            case .force128: note = ok[128] == true ? "forced bm128" : "mismatch"; return ok[128] == true ? 128 : 0
            case .force256: note = ok[256] == true ? "forced bm256" : "mismatch"; return ok[256] == true ? 256 : 0
            case .off: return 0
            case .race: break
            }
            guard ok[64] == true || ok[128] == true || ok[256] == true else { return 0 }
            let n = 24, zU = MLXArray(UInt32(0)), zB = MLXArray(Float(0)).asType(.bfloat16)
            try checkedEval(zU, zB)
            var cX: [MLXArray] = []
            var cBanks: [(gate: CBv2Qwen4SharedGateUp.Bank, up: CBv2Qwen4SharedGateUp.Bank)] = []
            for idx in 0 ..< n {
                let xC = (MLXRandom.normal([1, 512, 2048], key: MLXRandom.key(UInt64(360 + idx)))
                    * Float(1 + 3 * (idx % 2))).asType(.bfloat16)
                try checkedEval(xC); cX.append(xC)
                let gC = try Qwen4ExpHCPrefillNax.cloneBank(gB.weight, gB.scales, gB.biases, zeroU: zU, zeroB: zB)
                let uC = try Qwen4ExpHCPrefillNax.cloneBank(uB.weight, uB.scales, uB.biases, zeroU: zU, zeroB: zB)
                cBanks.append((gate: gC, up: uC))
            }
            var best = 0, parts: [String] = []
            for bm in [64, 128, 256] where ok[bm] == true {
                let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                    let tr = alt ? bm : (best == 0 ? 32 : best)
                    var outs: [MLXArray] = []
                    for idx in 0 ..< n {
                        if let o = fused(mlp, cX[idx], tileRowsOverride: tr, banksOverride: cBanks[idx]) {
                            outs.append(o)
                        }
                    }
                    return outs
                }
                parts.append(String(format: "bm%d=%.4f", bm, r.ratio))
                if r.won { best = bm }
            }
            try fault.check()
            note = "selected \(best == 0 ? "tm2" : "bm\(best)") (cold24: \(parts.joined(separator: ", ")))"
            return best
        }) ?? 0
        db16Lock.withLock { db16TileRows = picked }
        FileHandle.standardError.write(Data("[qwen4-shared-gate-up-db16] load-time cold-check: \(note)\n".utf8))
    }
}
