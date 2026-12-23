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
    /// Resident BF16 shared-expert prefill weights (fused gate/up+SwiGLU+sgate
    /// and direct BF16 down). Kill: `DARKBLOOM_QWEN4_SHARED_PREFILL_RESIDENT=0`.
    static let residentEnabled = on("DARKBLOOM_QWEN4_SHARED_PREFILL_RESIDENT")
    /// The gate's launch beside the route sort (`Qwen4ExpSparseMoePrefill`), from `70c6dd6c` (benbuschmann) by way of `9fea0fb0` (iwantaname21).
    /// `DARKBLOOM_QWEN4_SHARED_GATE_BESIDE_SORT=0`: beside the routed gate/up.
    static let gateBesideSort = on("DARKBLOOM_QWEN4_SHARED_GATE_BESIDE_SORT")
    private static let check = Qwen4ExpPromptLaunchCheck()

    private static let residentRows: [Int] = [320, 512]
    private static let residentLock = NSLock()

    private struct ResidentGateUpEntry {
        let block: Qwen35SparseMoeBlock
        let mlp: Qwen3NextMLP
        let gateBF16: MLXArray
        let upBF16: MLXArray
        let sgateBF16: MLXArray
    }

    private struct ResidentDownEntry {
        let mlp: Qwen3NextMLP
        let downBF16: MLXArray
    }

    nonisolated(unsafe) private static var gateUpByBlock: [ObjectIdentifier: ResidentGateUpEntry] = [:]
    nonisolated(unsafe) private static var gateUpByMLP: [ObjectIdentifier: ResidentGateUpEntry] = [:]
    nonisolated(unsafe) private static var downByMLP: [ObjectIdentifier: ResidentDownEntry] = [:]

    private static func residentMemoryFits(bytes: Int) -> Bool {
        let limit: Int = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        return Memory.activeMemory + bytes + (16 << 30) < limit
    }

    private struct ResidentRaceAbort: Error {}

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
            guard baseline > 0, candidate > 0 else { throw ResidentRaceAbort() }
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
        // A transient slowdown in the reference must not enable new
        // weights. Require both a lower best time and a lower upper median.
        guard ratios.count == pairs, pairs > 0 else { throw ResidentRaceAbort() }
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

    private static func downBank(_ linear: Linear) -> CBv2Qwen4SharedGateUp.Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 128,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.globalScale == nil,
            q.weight.shape == [2048, 128], q.scales.shape == [2048, 4],
            biases.shape == q.scales.shape
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    private static func sgateBank(_ linear: Linear) -> CBv2Qwen4SharedGateUp.Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 64,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.globalScale == nil,
            q.weight.shape == [1, 512], q.scales.shape == [1, 32],
            biases.shape == q.scales.shape
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    private static func launchResidentGateUpWithSGate(
        _ entry: ResidentGateUpEntry, _ x: MLXArray
    ) -> (act: MLXArray, gate: MLXArray)? {
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16 else { return nil }
        let rows: Int = x.dim(1)
        let inputs: Int = x.dim(2)
        guard residentRows.contains(rows), inputs == 2048 else { return nil }
        let parts: Int = CBv2Qwen4SharedGateUp.partitions(
            rows: rows, outputs: 512, inputs: inputs, groupSize: 128)
        let sgParts: Int = CBv2Qwen4HCInjectDirect.partitions(rows: rows, inputs: inputs)
        guard parts == 4, sgParts == 32 else { return nil }
        if Qwen4ExpAffineQMM.isEnabled() {
            let matchGateUp: Bool = Qwen4ExpAffineQMM.matchesGeometry(
                tokens: rows, inputDim: inputs, outputDim: 512, bits: 8, groupSize: 128)
            let matchSGate: Bool = Qwen4ExpAffineQMM.matchesGeometry(
                tokens: rows, inputDim: inputs, outputDim: 1, bits: 8, groupSize: 64)
            if matchGateUp || matchSGate { return nil }
        }
        let flat: MLXArray = x.reshaped([rows, inputs])
        guard let res = CBv2Qwen4SharedGateUp.launchBF16WithSGate(
            x: flat, gateBF16: entry.gateBF16, upBF16: entry.upBF16,
            sgateBF16: entry.sgateBF16, partitions: parts, tileRows: tileRows)
        else { return nil }
        return (res.act.reshaped([1, rows, 512]), res.gate.reshaped([1, rows, 1]))
    }

    private static func launchResidentGateUp(_ entry: ResidentGateUpEntry, _ x: MLXArray)
        -> MLXArray?
    {
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16 else { return nil }
        let rows: Int = x.dim(1)
        let inputs: Int = x.dim(2)
        guard residentRows.contains(rows), inputs == 2048 else { return nil }
        let parts: Int = CBv2Qwen4SharedGateUp.partitions(
            rows: rows, outputs: 512, inputs: inputs, groupSize: 128)
        guard parts == 4 else { return nil }
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: rows, inputDim: inputs, outputDim: 512, bits: 8, groupSize: 128)
        { return nil }
        let flat: MLXArray = x.reshaped([rows, inputs])
        return CBv2Qwen4SharedGateUp.launchBF16(
            x: flat, gateBF16: entry.gateBF16, upBF16: entry.upBF16,
            partitions: parts, tileRows: tileRows
        )?.reshaped([1, rows, 512])
    }

    private static func launchResidentDown(_ entry: ResidentDownEntry, _ act: MLXArray)
        -> MLXArray?
    {
        guard act.ndim == 3, act.dim(0) == 1, act.dtype == .bfloat16 else { return nil }
        let rows: Int = act.dim(1)
        let inputs: Int = act.dim(2)
        guard residentRows.contains(rows), inputs == 512 else { return nil }
        let parts: Int = CBv2Qwen4SharedGateUp.partitions(
            rows: rows, outputs: 2048, inputs: inputs, groupSize: 128)
        guard parts == 1 else { return nil }
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: rows, inputDim: inputs, outputDim: 2048, bits: 8, groupSize: 128)
        { return nil }
        let flat: MLXArray = act.reshaped([rows, inputs])
        return CBv2Qwen4SharedGateUp.launchBF16Down(x: flat, downBF16: entry.downBF16)?
            .reshaped([1, rows, 2048])
    }

    private static func residentGateUpWithSGate(_ block: Qwen35SparseMoeBlock, _ x: MLXArray)
        -> (act: MLXArray, gate: MLXArray)?
    {
        guard residentEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else {
            return nil
        }
        let key: ObjectIdentifier = ObjectIdentifier(block)
        guard let entry = residentLock.withLock({ gateUpByBlock[key] }) else { return nil }
        return launchResidentGateUpWithSGate(entry, x)
    }

    private static func residentGateUp(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard residentEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else {
            return nil
        }
        let key: ObjectIdentifier = ObjectIdentifier(mlp)
        guard let entry = residentLock.withLock({ gateUpByMLP[key] }) else { return nil }
        return launchResidentGateUp(entry, x)
    }

    private static func residentDown(_ mlp: Qwen3NextMLP, _ act: MLXArray) -> MLXArray? {
        guard residentEnabled else { return nil }
        let key: ObjectIdentifier = ObjectIdentifier(mlp)
        guard let entry = residentLock.withLock({ downByMLP[key] }) else { return nil }
        return launchResidentDown(entry, act)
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
        if rows == 512, outputs == 512, tileRows == 32, Qwen4ExpPromptLayout.sharedUp.requested {
            let args: [MLXArray] = [x.reshaped([rows, inputs]), gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases]
            let act: [MLXArray] = Qwen4ExpPromptLayout.apply(Qwen4ExpPromptLayout.sharedUp, args) {
                [CBv2Qwen4SharedGateUp.launch(
                    x: args[0], gate: gate, up: up, groupSize: 128, partitions: 4, tileRows: tileRows)].compactMap { $0 }
            }
            return act.first?.reshaped([1, rows, outputs])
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

    private static func stockAct(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return nil }
        return (fuses && check.enabled ? fused(mlp, x) : nil) ?? graph(mlp, x)
    }

    private static func act(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray? {
        guard Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled() else { return nil }
        if let fast = residentGateUp(mlp, x) { return fast }
        return stockAct(mlp, x)
    }

    static func output(_ mlp: Qwen3NextMLP, _ x: MLXArray) -> MLXArray {
        act(mlp, x).map { down(mlp, $0) } ?? mlp.qwen4AffinePrefill(x)
    }

    /// The second half of `output`: the shared down projection of `act`.
    static func down(_ mlp: Qwen3NextMLP, _ act: MLXArray) -> MLXArray {
        residentDown(mlp, act) ?? Qwen4ExpAffineQMM.apply(mlp.downProj, act)
    }

    /// `gate`: the shared expert's gate where it has been launched already.
    static func early(_ block: Qwen35SparseMoeBlock, _ x: MLXArray, gate: MLXArray? = nil)
        -> (act: MLXArray, output: MLXArray, gate: MLXArray)?
    {
        guard runsEarly else { return nil }
        if gate == nil, let pair = residentGateUpWithSGate(block, x) {
            let outVal: MLXArray = down(block.sharedExpert, pair.act)
            return (pair.act, outVal, pair.gate)
        }
        guard let actVal = act(block.sharedExpert, x) else { return nil }
        return (
            actVal, down(block.sharedExpert, actVal),
            gate ?? Qwen4ExpPromptOneLaunch.apply(block.sharedExpertGate, x)
                ?? Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
        )
    }

    private static func expandGateUp(_ block: Qwen35SparseMoeBlock) -> ResidentGateUpEntry? {
        let mlp: Qwen3NextMLP = block.sharedExpert
        let bytes: Int = (512 * 2048 + 512 * 2048 + 1 * 2048) * 2
        guard residentMemoryFits(bytes: bytes),
            let g = bank(mlp.gateProj, inputs: 2048),
            let u = bank(mlp.upProj, inputs: 2048),
            let sg = sgateBank(block.sharedExpertGate)
        else { return nil }
        return try? withError { fault -> ResidentGateUpEntry? in
            guard let gBF16 = CBv2Qwen4SharedGateUp.expandBytes(
                weight: g.weight, scales: g.scales, biases: g.biases,
                rows: 512, cols: 2048, groupSize: 128),
                let uBF16 = CBv2Qwen4SharedGateUp.expandBytes(
                    weight: u.weight, scales: u.scales, biases: u.biases,
                    rows: 512, cols: 2048, groupSize: 128),
                let sgBF16 = CBv2Qwen4SharedGateUp.expandBytes(
                    weight: sg.weight, scales: sg.scales, biases: sg.biases,
                    rows: 1, cols: 2048, groupSize: 64)
            else { return nil }
            try checkedEval(gBF16, uBF16, sgBF16)
            try fault.check()
            return ResidentGateUpEntry(
                block: block, mlp: mlp, gateBF16: gBF16, upBF16: uBF16, sgateBF16: sgBF16)
        }
    }

    private static func expandDown(_ mlp: Qwen3NextMLP) -> ResidentDownEntry? {
        let bytes: Int = 2048 * 512 * 2
        guard residentMemoryFits(bytes: bytes),
            let d = downBank(mlp.downProj)
        else { return nil }
        return try? withError { fault -> ResidentDownEntry? in
            guard let dBF16 = CBv2Qwen4SharedGateUp.expandBytes(
                weight: d.weight, scales: d.scales, biases: d.biases,
                rows: 2048, cols: 512, groupSize: 128)
            else { return nil }
            try checkedEval(dBF16)
            try fault.check()
            return ResidentDownEntry(mlp: mlp, downBF16: dBF16)
        }
    }

    private static func verifyGateUp(
        _ entry: ResidentGateUpEntry, probes: [MLXArray], alsoGraph: Bool
    ) -> Bool {
        (try? withError { fault -> Bool in
            for x in probes {
                guard let wantAct = stockAct(entry.mlp, x),
                    let gotPair = launchResidentGateUpWithSGate(entry, x),
                    let gotSolo = launchResidentGateUp(entry, x)
                else { return false }
                let wantGate: MLXArray = Qwen4ExpAffineQMM.apply(entry.block.sharedExpertGate, x)
                try fault.check()
                try checkedEval(gotPair.act, gotPair.gate, gotSolo, wantAct, wantGate)
                try fault.check()
                guard Qwen4ExpPrefillMoE.sameBits(gotPair.act, wantAct),
                    Qwen4ExpPrefillMoE.sameBits(gotPair.gate, wantGate),
                    Qwen4ExpPrefillMoE.sameBits(gotSolo, wantAct)
                else { return false }
                if alsoGraph {
                    let refAct: MLXArray = graph(entry.mlp, x)
                    try checkedEval(refAct)
                    try fault.check()
                    guard Qwen4ExpPrefillMoE.sameBits(gotPair.act, refAct) else { return false }
                }
            }
            return true
        }) ?? false
    }

    private static func verifyDown(_ entry: ResidentDownEntry, probes: [MLXArray]) -> Bool {
        (try? withError { fault -> Bool in
            for actIn in probes {
                let want: MLXArray = Qwen4ExpAffineQMM.apply(entry.mlp.downProj, actIn)
                guard let got = launchResidentDown(entry, actIn) else { return false }
                try fault.check()
                try checkedEval(got, want)
                try fault.check()
                guard Qwen4ExpPrefillMoE.sameBits(got, want) else { return false }
            }
            return true
        }) ?? false
    }

    /// Pre-decode, bit-verify on every accepted row count (`320`, `512`), and
    /// compare both paired times and minima across the complete resident bank at load.
    static func prepareResident(_ layers: [Qwen4ExpDecoderLayer]) {
        guard residentEnabled else { return }
        let startNs: UInt64 = DispatchTime.now().uptimeNanoseconds
        let blocks: [Qwen35SparseMoeBlock] = layers.map(\.mlp)
        guard Qwen4ExpHCPrefillNax.available, Qwen4ExpFusions.isEnabled,
            Qwen4ExpSharedSwiGLU.enabled(), !blocks.isEmpty
        else {
            residentLock.withLock {
                gateUpByBlock = [:]
                gateUpByMLP = [:]
                downByMLP = [:]
            }
            let reason: String = Qwen4ExpHCPrefillNax.available ? "disabled" : "no NAX"
            FileHandle.standardError.write(
                Data("[qwen4-shared-prefill] resident BF16 gate_up+sgate 0/\(blocks.count), down 0/\(blocks.count) (\(reason))\n".utf8))
            return
        }

        var gateProbes: [MLXArray] = []
        var downProbes: [MLXArray] = []
        for (idx, rows) in residentRows.enumerated() {
            let scale: Float = Float(idx + 1)
            let gateSeed: UInt64 = UInt64(9300 + idx)
            let downSeed: UInt64 = UInt64(9400 + idx)
            let gx: MLXArray = Qwen4ExpHCPrefillNax.residentProbe(
                [1, rows, 2048], seed: gateSeed, scale: scale)
            let dx: MLXArray = Qwen4ExpHCPrefillNax.residentProbe(
                [1, rows, 512], seed: downSeed, scale: scale)
            gateProbes.append(gx)
            downProbes.append(dx)
        }
        guard (try? checkedEval(gateProbes + downProbes)) != nil else { return }

        let raceX512: MLXArray = gateProbes[gateProbes.count - 1]
        let raceAct512: MLXArray = downProbes[downProbes.count - 1]

        // Phase A: fused gate/up + SwiGLU + shared_expert_gate.
        var nextGateUpBlock: [ObjectIdentifier: ResidentGateUpEntry] = [:]
        var nextGateUpMLP: [ObjectIdentifier: ResidentGateUpEntry] = [:]
        var gateUpNote: String = "skipped"
        // Every layer: the prompt pass reads all banks from memory, not the cache.
        // One mismatch means the kernel is not exact: install nothing.
        var gateMismatch: Bool = false
        var gateSample: [ResidentGateUpEntry] = []
        for (s, block) in blocks.enumerated() {
            if let entry = expandGateUp(block)
            {
                guard verifyGateUp(entry, probes: gateProbes, alsoGraph: s == 0 || gateSample.isEmpty) else {
                    gateMismatch = true
                    break
                }
                gateSample.append(entry)
            }
        }
        if gateMismatch { gateSample = [] }
        if !gateSample.isEmpty {
            let raceResult = try? withError { fault -> (Bool, Double) in
                let r = try minRace(pairs: 10, warmup: 2, cutoff: 0.99) { alt in
                    var outs: [MLXArray] = []
                    outs.reserveCapacity(gateSample.count * 2)
                    for e in gateSample {
                        if alt {
                            guard let pair = launchResidentGateUpWithSGate(e, raceX512) else {
                                throw ResidentRaceAbort()
                            }
                            outs.append(pair.act)
                            outs.append(pair.gate)
                        } else {
                            guard let a = stockAct(e.mlp, raceX512) else {
                                throw ResidentRaceAbort()
                            }
                            let g: MLXArray = Qwen4ExpAffineQMM.apply(
                                e.block.sharedExpertGate, raceX512)
                            outs.append(a)
                            outs.append(g)
                        }
                    }
                    return outs
                }
                try fault.check()
                return (r.won, r.ratio)
            }
            if let (won, ratio) = raceResult {
                gateUpNote = String(format: "ratio=%.4f %@", ratio, won ? "won" : "lost")
                if won {
                    for e in gateSample {
                        nextGateUpBlock[ObjectIdentifier(e.block)] = e
                        nextGateUpMLP[ObjectIdentifier(e.mlp)] = e
                    }
                }
            } else {
                gateUpNote = "race-error"
            }
        } else {
            gateUpNote = "verify-failed"
        }
        gateSample = []

        // Phase B: direct BF16 shared-expert down projection.
        var nextDownMLP: [ObjectIdentifier: ResidentDownEntry] = [:]
        var downNote: String = "skipped"
        var downMismatch: Bool = false
        var downSample: [ResidentDownEntry] = []
        for block in blocks {
            let mlp = block.sharedExpert
            if let entry = expandDown(mlp)
            {
                guard verifyDown(entry, probes: downProbes) else {
                    downMismatch = true
                    break
                }
                downSample.append(entry)
            }
        }
        if downMismatch { downSample = [] }
        if !downSample.isEmpty {
            let raceResult = try? withError { fault -> (Bool, Double) in
                let r = try minRace(pairs: 10, warmup: 2, cutoff: 0.99) { alt in
                    var outs: [MLXArray] = []
                    outs.reserveCapacity(downSample.count)
                    for e in downSample {
                        if alt {
                            guard let y = launchResidentDown(e, raceAct512) else {
                                throw ResidentRaceAbort()
                            }
                            outs.append(y)
                        } else {
                            outs.append(Qwen4ExpAffineQMM.apply(e.mlp.downProj, raceAct512))
                        }
                    }
                    return outs
                }
                try fault.check()
                return (r.won, r.ratio)
            }
            if let (won, ratio) = raceResult {
                downNote = String(format: "ratio=%.4f %@", ratio, won ? "won" : "lost")
                if won {
                    for e in downSample {
                        nextDownMLP[ObjectIdentifier(e.mlp)] = e
                    }
                }
            } else {
                downNote = "race-error"
            }
        } else {
            downNote = "verify-failed"
        }
        downSample = []

        residentLock.withLock {
            gateUpByBlock = nextGateUpBlock
            gateUpByMLP = nextGateUpMLP
            downByMLP = nextDownMLP
        }
        let elapsedMs: Double = Double(DispatchTime.now().uptimeNanoseconds &- startNs) / 1e6
        let msg: String = String(
            format: "[qwen4-shared-prefill] resident BF16 gate_up+sgate %d/%d (%@), down %d/%d (%@); %.0f ms\n",
            nextGateUpBlock.count, blocks.count, gateUpNote,
            nextDownMLP.count, blocks.count, downNote, elapsedMs)
        FileHandle.standardError.write(Data(msg.utf8))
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
