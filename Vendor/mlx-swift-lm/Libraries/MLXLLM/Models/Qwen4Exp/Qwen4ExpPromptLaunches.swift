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
    private static let check = Qwen4ExpPromptLaunchCheck()

    private enum BF16Mode { case off, race, force }
    private static let bf16Mode: BF16Mode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SHARED_BF16"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "off"].contains(raw) { return .off }
        if raw == "force" { return .force }
        return .race
    }()
    private static let bf16Lock = NSLock()
    nonisolated(unsafe) private static var bf16GateUp:
        [ObjectIdentifier: (owner: Qwen3NextMLP, gate: MLXArray, up: MLXArray)] = [:]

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

    private static func fused(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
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
        if let pair = bf16Lock.withLock({ bf16GateUp[ObjectIdentifier(mlp)] }) {
            return CBv2Qwen4SharedGateUp.launchBF16(
                x: x.reshaped([rows, inputs]), gateBF16: pair.gate, upBF16: pair.up,
                partitions: CBv2Qwen4SharedGateUp.partitions(
                    rows: rows, outputs: outputs, inputs: inputs, groupSize: 128),
                tileRows: tileRows
            )?.reshaped([1, rows, outputs])
        }
        return CBv2Qwen4SharedGateUp.launch(
            x: x.reshaped([rows, inputs]), gate: gate, up: up, groupSize: 128,
            partitions: CBv2Qwen4SharedGateUp.partitions(
                rows: rows, outputs: outputs, inputs: inputs, groupSize: 128),
            tileRows: tileRows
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
        bf16Lock.withLock { bf16GateUp = [:] }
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

    /// Pre-decode 8-bit g128 shared expert `gateProj` + `upProj` weights to
    /// resident BF16 (~160 MB across 40 layers) when 0-ULP bit-exact and faster
    /// in a cold multi-layer race on this GPU. Kill: `DARKBLOOM_QWEN4_SHARED_BF16=0`.
    static func prepareResident(_ layers: [Qwen4ExpDecoderLayer]) {
        bf16Lock.withLock { bf16GateUp = [:] }
        guard bf16Mode != .off, fuses, check.enabled, Qwen4ExpHCPrefillNax.available,
            Device.defaultDevice().deviceType == .gpu,
            let first = layers.first?.mlp.sharedExpert,
            let gb = bank(first.gateProj, inputs: 2048),
            let ub = bank(first.upProj, inputs: 2048)
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let ramCap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (160 << 20) + (16 << 30) < ramCap else { return }

        func expandG128(_ b: CBv2Qwen4SharedGateUp.Bank, n: Int, k: Int) throws -> MLXArray {
            let arr = expandU8G128(
                [b.weight, b.scales, b.biases], template: [("T", DType.bfloat16)],
                grid: (n * k / 4, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[n, k]], outputDTypes: [.bfloat16])[0]
            try checkedEval(arr)
            return arr
        }

        var guNote = "mismatch"
        var preExpanded: [ObjectIdentifier: (owner: Qwen3NextMLP, gate: MLXArray, up: MLXArray)] = [:]
        let guWon: Bool = (try? withError { fault -> Bool in
            let gBF = try expandG128(gb, n: 512, k: 2048)
            let uBF = try expandG128(ub, n: 512, k: 2048)
            preExpanded[ObjectIdentifier(first)] = (first, gBF, uBF)
            for (seed, rows) in [257, 320, 384, 448, 512].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(340 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                let parts = CBv2Qwen4SharedGateUp.partitions(rows: rows, outputs: 512, inputs: 2048, groupSize: 128)
                guard let got = CBv2Qwen4SharedGateUp.launchBF16(
                    x: x.reshaped([rows, 2048]), gateBF16: gBF, upBF16: uBF,
                    partitions: parts, tileRows: tileRows)?.reshaped([1, rows, 512])
                else { return false }
                let want = graph(first, x)
                try fault.check(); try checkedEval(got, want)
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            if bf16Mode == .force { guNote = "forced"; return true }
            let n = 32
            let x512 = MLXRandom.normal([512, 2048], key: MLXRandom.key(360)).asType(.bfloat16)
            try checkedEval(x512)
            var cG: [CBv2Qwen4SharedGateUp.Bank] = [], cU: [CBv2Qwen4SharedGateUp.Bank] = []
            var cGBF: [MLXArray] = [], cUBF: [MLXArray] = []
            for layer in layers {
                if cG.count >= n { break }
                let mlp = layer.mlp.sharedExpert
                guard let cg = bank(mlp.gateProj, inputs: 2048), let cu = bank(mlp.upProj, inputs: 2048) else { continue }
                let id = ObjectIdentifier(mlp)
                let pair: (owner: Qwen3NextMLP, gate: MLXArray, up: MLXArray)
                if let existing = preExpanded[id] {
                    pair = existing
                } else {
                    pair = (mlp, try expandG128(cg, n: 512, k: 2048), try expandG128(cu, n: 512, k: 2048))
                    preExpanded[id] = pair
                }
                cG.append(cg); cU.append(cu); cGBF.append(pair.gate); cUBF.append(pair.up)
            }
            if cG.count < n {
                let zU = MLXArray(UInt32(0)), zB = MLXArray(Float(0)).asType(.bfloat16)
                try checkedEval(zU, zB)
                while cG.count < n {
                    let cg = try Qwen4ExpHCPrefillNax.cloneBank(gb.weight, gb.scales, gb.biases, zeroU: zU, zeroB: zB)
                    let cu = try Qwen4ExpHCPrefillNax.cloneBank(ub.weight, ub.scales, ub.biases, zeroU: zU, zeroB: zB)
                    cG.append(cg); cU.append(cu)
                    cGBF.append(try expandG128(cg, n: 512, k: 2048))
                    cUBF.append(try expandG128(cu, n: 512, k: 2048))
                }
            }
            let parts = CBv2Qwen4SharedGateUp.partitions(rows: 512, outputs: 512, inputs: 2048, groupSize: 128)
            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                var outs: [MLXArray] = []
                for idx in cG.indices {
                    let o = alt
                        ? CBv2Qwen4SharedGateUp.launchBF16(x: x512, gateBF16: cGBF[idx], upBF16: cUBF[idx], partitions: parts, tileRows: tileRows)!
                        : CBv2Qwen4SharedGateUp.launch(x: x512, gate: cG[idx], up: cU[idx], groupSize: 128, partitions: parts, tileRows: tileRows)!
                    outs.append(o)
                }
                return outs
            }
            try fault.check()
            guNote = String(format: "cold%d=%.4f(%@)", cG.count, r.ratio, r.won ? "win" : "kept")
            return r.won
        }) ?? false

        var guTable: [ObjectIdentifier: (owner: Qwen3NextMLP, gate: MLXArray, up: MLXArray)] = [:]
        if guWon {
            for layer in layers {
                let mlp = layer.mlp.sharedExpert
                let id = ObjectIdentifier(mlp)
                if let cached = preExpanded[id] {
                    guTable[id] = cached
                    continue
                }
                guard let g = bank(mlp.gateProj, inputs: 2048), let u = bank(mlp.upProj, inputs: 2048),
                    Memory.activeMemory + (4 << 20) + (16 << 30) < ramCap,
                    let pair = try? withError({ fault -> (MLXArray, MLXArray) in
                        let gp = try expandG128(g, n: 512, k: 2048)
                        let up = try expandG128(u, n: 512, k: 2048)
                        try fault.check()
                        return (gp, up)
                    })
                else { continue }
                guTable[id] = (mlp, pair.0, pair.1)
            }
        }
        bf16Lock.withLock { bf16GateUp = guTable }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(Data(
            String(format: "[qwen4-shared-bf16] gu=%@(%d/%d); %.0f ms\n",
                   guNote, guTable.count, layers.count, ms).utf8))
    }

    private static let expandU8G128 = MLXFast.metalKernel(
        name: "qwen4_shared_expand_u8_g128",
        inputNames: ["w", "s", "b"], outputNames: ["d"],
        source: """
            const uint i = thread_position_in_grid.x;
            const float sc = float(s[i >> 5]), bi = float(b[i >> 5]);
            const uchar4 bytes = as_type<uchar4>(w[i]);
            for (int j = 0; j < 4; ++j) d[4u * i + j] = T(sc * float(bytes[j]) + bi);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)
}
