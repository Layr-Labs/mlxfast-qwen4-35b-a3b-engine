// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// The hyper-connection mixer's low-rank down rows and raw inject rows of a
// prompt window (481 to 512 rows) in one launch, then the partition sum and
// silu(x / 4) in a second.
//
// MLX runs the down bank (8,192 -> 256, 8-bit g64) as its NAX split-K
// matmul: four K partitions of 64 x 64 output tiles (`qmm_t_nax_staged_impl`,
// 16 rows per SIMD group, 16x32x16 tensor ops over 16-deep K slices in
// ascending order, fp32), then a launch that sums the partitions in order
// and rounds once. The first launch here runs those tiles with the same
// loads, dequantization and multiply order, and after them, in the same
// grid, the inject row groups of `CBv2Qwen4HCInjectDirect` (the same 8 x 8
// matrix chains per partition, with each partition's operands loaded before
// its chain). The second launch sums the partitions in order from zero in
// fp32, rounds once, and applies `scaledSilu`'s ops on bfloat16. The tile
// loop is transcribed from Apple MLX (`quantized_nax.h`; MIT, Copyright ©
// 2023-2025 Apple Inc.).
//
// Both outputs are compared bit for bit with MLX and `scaledSilu` at load
// on the checkpoint's banks; a difference keeps the original launches.
// Kill: DARKBLOOM_QWEN4_HC_DOWN_INJECT=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpHCPrefillDown {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_INJECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// The stock joint launch stages one weight tile instead of two (9 KiB
    /// TGP; same loads and multiply order). Opt in: DARKBLOOM_QWEN4_HC_DOWN_SINGLE=1.
    static let singleBuffer: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_SINGLE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw == "1"
    }()

    private enum Mode16K { case off, race, force16k, forcePref, force8k }

    private static let mode16K: Mode16K = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_16K"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "forcepref" { return .forcePref }
        if raw == "force8k" { return .force8k }
        if raw == "force" || raw == "force16k" { return .force16k }
        if ["0", "false", "no", "off"].contains(raw ?? "") { return .off }
        return .race
    }()

    /// Single-launch 8-bit BCF `down + exact 4-part sum + scaledSilu + inject`
    /// (`BM=32, BN=64, WM=2, WN=2`), eliminating `[4, M, 256]` FP32 `part`
    /// DRAM traffic and the `sumSilu` launch. Kill: `DARKBLOOM_QWEN4_HC_DOWN_FUSED=0`.
    private static let fusedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_FUSED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    nonisolated(unsafe) private static var jointMode = 0
    nonisolated(unsafe) private static var useVecSilu = false
    nonisolated(unsafe) private static var fusedMode = 0

    private struct ResidentEntry {
        let down: QuantizedLinear
        let inject: QuantizedLinear
        let downBF16: MLXArray
        let injectBF16: MLXArray
        let packed: Bool
    }
    nonisolated(unsafe) private static var residentTable: [ObjectIdentifier: ResidentEntry] = [:]

    private static func residentEntry(down: Linear, inject: Linear) -> ResidentEntry? {
        lock.withLock {
            guard let entry = residentTable[ObjectIdentifier(down)],
                entry.down === down, entry.inject === inject
            else { return nil }
            return entry
        }
    }

    private typealias Bank = (weight: MLXArray, scales: MLXArray, biases: MLXArray)

    private static func bank(_ linear: Linear, outputs: Int) -> Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.groupSize == 64, q.bits == 8,
            q.globalScale == nil, let biases = q.biases, q.weight.dtype == .uint32,
            q.scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            q.weight.shape == [outputs, 2048], q.scales.shape == [outputs, 128],
            biases.shape == q.scales.shape
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    /// `qmm_nax_k_partitions` (`quantized.cpp`) for `rows` x 256 x 8,192, g64.
    static func partitions(rows: Int) -> Int {
        let tiles = (256 / 64) * ((rows + 63) / 64)
        let align = 64
        var split = 1
        while split < 4, tiles * split * 2 <= 256, 8192 % (split * 2 * align) == 0,
            8192 / (split * 2) >= 256
        {
            split *= 2
        }
        return split
    }

    /// `(act, raw)`: silu(down(normed) / 4) `[1, T, 256]` and the raw inject
    /// rows `[1, T, 4]`, or nil when the launch does not serve this window.
    static func project(_ normed: MLXArray, down: Linear, inject: Linear) -> (MLXArray, MLXArray)? {
        guard enabled else { return nil }
        if Qwen4ExpHCPrefillNax.residentEnabled,
            normed.ndim == 3, normed.dim(0) == 1, normed.dim(1) == 512, normed.dim(2) == 8192,
            normed.dtype == .bfloat16, Qwen4ExpHCPrefillNax.available,
            let entry = residentEntry(down: down, inject: inject)
        {
            if !Qwen4ExpAffineQMM.isEnabled()
                || !Qwen4ExpAffineQMM.matchesGeometry(
                    tokens: 512, inputDim: 8192, outputDim: 256, bits: 8, groupSize: 64)
            {
                let out = runDirect(
                    normed.reshaped([512, 8192]),
                    downBF16: entry.downBF16, injectBF16: entry.injectBF16, packed: entry.packed)
                if out.count == 2 {
                    return (out[0].reshaped([1, 512, 256]), out[1].reshaped([1, 512, 4]))
                }
            }
        }
        let state = lock.withLock { (verified, jointMode, useVecSilu, fusedMode) }
        guard state.0 else { return nil }
        return launch(
            normed, down: down, inject: inject, mode: state.1, vecSilu: state.2, fused: state.3)
    }

    // The M dimension moves fastest in the new dispatch. Each group
    // reads 64 weight rows in SIMD order as 4 fragments per K slice.
    private static func packDown(_ w: MLXArray) -> MLXArray {
        contiguous(
            w.reshaped([4, 4, 2, 2, 4, 512, 2, 2, 4])
                .transposed(0, 5, 1, 3, 6, 4, 7, 2, 8)
        ).reshaped(256, 8192)
    }

    private static func runDirect(
        _ x2d: MLXArray, downBF16: MLXArray, injectBF16: MLXArray, packed: Bool = false
    ) -> [MLXArray] {
        let rows: Int = x2d.dim(0)
        let tiles: Int = (256 / 64) * (rows / 16)
        let groups: Int = (rows + 7) / 8
        let tpl: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192),
        ]
        let kernel = packed ? packedJoint : directJoint
        return kernel(
            [x2d, downBF16, injectBF16],
            template: tpl,
            grid: ((tiles + groups) * 128, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, 256], [rows, 4]],
            outputDTypes: [.bfloat16, .bfloat16])
    }

    private static func runJoint(
        _ x2d: MLXArray, down d: Bank, inject i: Bank, rows: Int, mode: Int
    ) -> [MLXArray] {
        let tiles = (256 / 64) * ((rows + 63) / 64) * 4, groups = (rows + 7) / 8
        let inputs = [x2d, d.weight, d.scales, d.biases, i.weight, i.scales, i.biases]
        let baseTpl: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192),
        ]
        let tpl = mode == 0 ? baseTpl + [("SB", singleBuffer)] : baseTpl + [("DB", mode != 3), ("PREF_A", mode == 2)]
        return (mode == 0 ? joint : jointBCF)(
            inputs, template: tpl, grid: ((tiles + groups) * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[4, rows, 256], [rows, 4]], outputDTypes: [.float32, .bfloat16])
    }

    private static func runFusedBCF(
        _ x2d: MLXArray, down d: Bank, inject i: Bank, rows: Int, mode: Int
    ) -> [MLXArray] {
        let inputs = [x2d, d.weight, d.scales, d.biases, i.weight, i.scales, i.biases]
        let groups = (rows + 7) / 8
        if mode == 1 {
            let tiles = (256 / 64) * ((rows + 63) / 64)
            let tpl: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192),
            ]
            return fusedJointBCF64(
                inputs, template: tpl, grid: ((tiles + groups) * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[rows, 256], [rows, 4]], outputDTypes: [.bfloat16, .bfloat16])
        }
        let tiles = (256 / 64) * ((rows + 31) / 32)
        let tpl: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192), ("DB", mode == 2),
        ]
        return fusedJointBCF(
            inputs, template: tpl, grid: ((tiles + groups) * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[rows, 256], [rows, 4]], outputDTypes: [.bfloat16, .bfloat16])
    }

    private static func runSumSilu(_ part: MLXArray, rows: Int, vecSilu: Bool) -> [MLXArray] {
        (vecSilu ? sumSiluVec4 : sumSilu)(
            [part], template: [("T", DType.bfloat16)],
            grid: (rows * (vecSilu ? 64 : 256), 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, 256]], outputDTypes: [.bfloat16])
    }

    private static func launch(
        _ normed: MLXArray, down: Linear, inject: Linear, mode: Int = 0, vecSilu: Bool = false,
        fused: Int = 0
    ) -> (MLXArray, MLXArray)? {
        guard normed.ndim == 3, normed.dim(0) == 1, normed.dim(2) == 8192,
            normed.dtype == .bfloat16, (481 ... 512).contains(normed.dim(1)),
            Qwen4ExpHCPrefillNax.available,
            CBv2Qwen4HCInjectDirect.partitions(rows: normed.dim(1), inputs: 8192) == 32,
            partitions(rows: normed.dim(1)) == 4,
            let d = bank(down, outputs: 256), let i = bank(inject, outputs: 4)
        else { return nil }
        // MLX's floor for its own affine tile would take the down bank instead.
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: normed.dim(1), inputDim: 8192, outputDim: 256, bits: 8, groupSize: 64)
        {
            return nil
        }
        let rows = normed.dim(1)
        if fused != 0 {
            let out = runFusedBCF(
                normed.reshaped([rows, 8192]), down: d, inject: i, rows: rows, mode: fused)
            guard out.count == 2 else { return nil }
            return (out[0].reshaped([1, rows, 256]), out[1].reshaped([1, rows, 4]))
        }
        let first = runJoint(normed.reshaped([rows, 8192]), down: d, inject: i, rows: rows, mode: mode)
        guard first.count == 2 else { return nil }
        let second = runSumSilu(first[0], rows: rows, vecSilu: vecSilu)
        guard let act = second.first else { return nil }
        return (act.reshaped([1, rows, 256]), first[1].reshaped([1, rows, 4]))
    }

    /// Load-time comparison vs MLX + cold multi-layer races (`> 200 MB >> SLC`, cutoff `0.985`).
    static func preCheck(_ mixer: Qwen4ExpGatedResidual?) {
        guard enabled, let mixer, let inject = mixer.blockInjectWeight, mixer.hcCount == 4 else { return }
        let down = mixer.inputMixWeightDown
        var pickMode = 0, pickVecSilu = false, pickFused = 0, raceInfo = ""
        let labels = ["stock", "bcf16k", "bcf16k_pref", "bcf8k"]
        let fusedLabels = ["off", "fused64", "fused32_16k", "fused32_8k"]
        let ok = (try? withError { fault -> Bool in
            var xs: [MLXArray] = [], wantActs: [MLXArray] = [], wantRaws: [MLXArray] = []
            for (seed, rows) in [481, 496, 512, 512].enumerated() {
                let x = (MLXRandom.normal([1, rows, 8192], key: MLXRandom.key(UInt64(8700 + seed)))
                    * Float(1 + 7 * (seed % 2))).asType(.bfloat16)
                guard let got = launch(x, down: down, inject: inject) else { return false }
                let wa = Qwen4ExpHCPrefillNax.scaledSilu(Qwen4ExpAffineQMM.apply(down, x), hcCount: 4)
                let wr = Qwen4ExpAffineQMM.apply(inject, x)
                try fault.check(); try checkedEval(got.0, got.1, wa, wr)
                guard Qwen4ExpPrefillMoE.sameBits(got.0, wa), Qwen4ExpPrefillMoE.sameBits(got.1, wr)
                else { return false }
                xs.append(x); wantActs.append(wa); wantRaws.append(wr)
            }
            if let dB = bank(down, outputs: 256), let iB = bank(inject, outputs: 4) {
                var mOK: [Bool] = [true, false, false, false], siluOK = false
                if mode16K != .off {
                    mOK = [true, true, true, true]
                    siluOK = true
                    for m in 1 ... 3 {
                        for idx in 0 ..< xs.count {
                            guard let g = launch(xs[idx], down: down, inject: inject, mode: m) else { mOK[m] = false; break }
                            try fault.check(); try checkedEval(g.0, g.1)
                            if !Qwen4ExpPrefillMoE.sameBits(g.0, wantActs[idx]) || !Qwen4ExpPrefillMoE.sameBits(g.1, wantRaws[idx]) {
                                mOK[m] = false; break
                            }
                        }
                    }
                    for idx in 0 ..< xs.count {
                        guard let g = launch(xs[idx], down: down, inject: inject, vecSilu: true) else { siluOK = false; break }
                        try fault.check(); try checkedEval(g.0)
                        if !Qwen4ExpPrefillMoE.sameBits(g.0, wantActs[idx]) { siluOK = false; break }
                    }
                }
                var notes: [String] = []
                var cX: [MLXArray] = [], cD: [Bank] = [], cI: [Bank] = []
                func ensureColdBanks() throws {
                    guard cX.isEmpty else { return }
                    let n = 16, zU = MLXArray(UInt32(0)), zB = MLXArray(Float(0)).asType(.bfloat16)
                    try checkedEval(zU, zB)
                    for idx in 0 ..< n {
                        let xC = (MLXRandom.normal([512, 8192], key: MLXRandom.key(UInt64(8720 + idx)))
                            * Float(1 + 3 * (idx % 2))).asType(.bfloat16)
                        try checkedEval(xC); cX.append(xC)
                        cD.append(try Qwen4ExpHCPrefillNax.cloneBank(dB.weight, dB.scales, dB.biases, zeroU: zU, zeroB: zB))
                        cI.append(try Qwen4ExpHCPrefillNax.cloneBank(iB.weight, iB.scales, iB.biases, zeroU: zU, zeroB: zB))
                    }
                }
                switch mode16K {
                case .force16k: pickMode = mOK[1] ? 1 : 0; pickVecSilu = siluOK; notes.append("forced=16k")
                case .forcePref: pickMode = mOK[2] ? 2 : 0; pickVecSilu = siluOK; notes.append("forced=16k_pref")
                case .force8k: pickMode = mOK[3] ? 3 : 0; pickVecSilu = siluOK; notes.append("forced=8k")
                case .off: break
                case .race:
                    if mOK[1] || mOK[2] || mOK[3] {
                        try ensureColdBanks()
                        for m in 1 ... 3 where mOK[m] {
                            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                                var outs: [MLXArray] = []
                                for idx in 0 ..< cX.count {
                                    outs.append(contentsOf: runJoint(cX[idx], down: cD[idx], inject: cI[idx], rows: 512, mode: alt ? m : pickMode))
                                }
                                return outs
                            }
                            notes.append(String(format: "%@=%.4f", labels[m], r.ratio))
                            if r.won { pickMode = m }
                        }
                    }
                    if siluOK {
                        let baseP = runJoint(xs[3].reshaped([512, 8192]), down: dB, inject: iB, rows: 512, mode: pickMode)[0]
                        try checkedEval(baseP)
                        var cP: [MLXArray] = []
                        for idx in 0 ..< 32 {
                            let pC = baseP + MLXArray(Float(idx) * 0.001)
                            try checkedEval(pC); cP.append(pC)
                        }
                        let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                            var outs: [MLXArray] = []
                            for p in cP { outs.append(contentsOf: runSumSilu(p, rows: 512, vecSilu: alt)) }
                            return outs
                        }
                        notes.append(String(format: "silu4=%.4f", r.ratio))
                        if r.won { pickVecSilu = true }
                    }
                }
                // Error-isolated fused 1-launch candidates: any compile/eval fault keeps
                // verified=true and the incumbent (pickMode, pickVecSilu) completely intact.
                if fusedEnabled {
                    var fOK: [Bool] = [false, false, false, false]
                    for f in 1 ... 3 {
                        let passed: Bool = (try? withError { fFault -> Bool in
                            for idx in 0 ..< xs.count {
                                guard let g = launch(xs[idx], down: down, inject: inject, fused: f) else { return false }
                                try fFault.check(); try checkedEval(g.0, g.1)
                                if !Qwen4ExpPrefillMoE.sameBits(g.0, wantActs[idx])
                                    || !Qwen4ExpPrefillMoE.sameBits(g.1, wantRaws[idx])
                                {
                                    return false
                                }
                            }
                            return true
                        }) ?? false
                        fOK[f] = passed
                        if !passed { notes.append("\(fusedLabels[f])=bad") }
                    }
                    if fOK[1] || fOK[2] || fOK[3] {
                        let coldReady: Bool = (try? withError { fFault -> Bool in
                            try ensureColdBanks()
                            try fFault.check()
                            return !cX.isEmpty
                        }) ?? false
                        if coldReady {
                            func runBase2Launch(_ idx: Int) -> [MLXArray] {
                                let first = runJoint(cX[idx], down: cD[idx], inject: cI[idx], rows: 512, mode: pickMode)
                                guard first.count == 2 else { return [] }
                                let second = runSumSilu(first[0], rows: 512, vecSilu: pickVecSilu)
                                guard let act = second.first else { return [] }
                                return [act, first[1]]
                            }
                            for f in 1 ... 3 where fOK[f] {
                                let raced: (Bool, Double)? = try? withError { fFault -> (Bool, Double) in
                                    let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                                        var outs: [MLXArray] = []
                                        for idx in 0 ..< cX.count {
                                            if alt {
                                                outs.append(contentsOf: runFusedBCF(cX[idx], down: cD[idx], inject: cI[idx], rows: 512, mode: f))
                                            } else if pickFused != 0 {
                                                outs.append(contentsOf: runFusedBCF(cX[idx], down: cD[idx], inject: cI[idx], rows: 512, mode: pickFused))
                                            } else {
                                                outs.append(contentsOf: runBase2Launch(idx))
                                            }
                                        }
                                        return outs
                                    }
                                    try fFault.check()
                                    return r
                                }
                                if let (won, ratio) = raced {
                                    notes.append("\(fusedLabels[f])=" + String(format: "%.4f", ratio))
                                    if won { pickFused = f }
                                } else {
                                    notes.append("\(fusedLabels[f])=err")
                                }
                            }
                        }
                    }
                }
                raceInfo = notes.joined(separator: ", ")
            }
            return true
        }) ?? false
        lock.withLock {
            verified = ok
            jointMode = ok ? pickMode : 0
            useVecSilu = ok && pickVecSilu
            fusedMode = ok ? pickFused : 0
        }
        FileHandle.standardError.write(Data(
            ("[qwen4-hc-down-inject] load-time comparison \(ok ? "passed" : "declined")"
                + (ok ? " (joint=\(labels[pickMode]), vecSilu=\(pickVecSilu ? "on" : "off"), fused=\(fusedLabels[pickFused])\(raceInfo.isEmpty ? "" : "; \(raceInfo)"))" : "")
                + "\n").utf8))
    }

    /// Pre-decode immutable 8-bit `down` (`[256, 8192]`) and `inject`
    /// (`[4, 8192]`) weights into resident BF16 at model load, verify 0-ULP bit
    /// equality at `rows = 512` (the only row count served), and install only
    /// if a warmed multi-bank min-time race beats today's 2-launch path by >= 1%.
    static func prepareResident(_ layers: [Qwen4ExpDecoderLayer]) {
        lock.withLock { residentTable = [:] }
        let state = lock.withLock { (verified, jointMode, useVecSilu, fusedMode) }
        guard enabled, Qwen4ExpHCPrefillNax.residentEnabled, state.0,
            Qwen4ExpHCPrefillNax.available, Device.defaultDevice().deviceType == .gpu
        else { return }
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: 512, inputDim: 8192, outputDim: 256, bits: 8, groupSize: 64)
        {
            return
        }

        struct Candidate {
            let down: QuantizedLinear
            let inject: QuantizedLinear
            let downBank: Bank
            let injectBank: Bank
        }
        var candidates: [Candidate] = []
        candidates.reserveCapacity(layers.count * 2)
        for layer in layers {
            for mixer in [layer.attnHyperConnection, layer.mlpHyperConnection] {
                guard mixer.hcCount == 4,
                    let injectLin = mixer.blockInjectWeight,
                    let downQ = mixer.inputMixWeightDown as? QuantizedLinear,
                    let injectQ = injectLin as? QuantizedLinear,
                    let dB = bank(downQ, outputs: 256),
                    let iB = bank(injectQ, outputs: 4)
                else { continue }
                candidates.append(Candidate(
                    down: downQ, inject: injectQ, downBank: dB, injectBank: iB))
            }
        }
        guard !candidates.isEmpty else { return }

        let bankBytes: Int = (256 + 4) * 8192 * 2
        // Every bank, so that the weights come from memory as in the prompt pass.
        let raceCount: Int = candidates.count
        let curMode: Int = state.1
        let curVecSilu: Bool = state.2
        let curFused: Int = state.3

        var installed: [ObjectIdentifier: ResidentEntry] = [:]
        var raceSummary: String = "declined"
        let ok: Bool = (try? withError { fault -> Bool in
            let x3: MLXArray = Qwen4ExpHCPrefillNax.residentProbe(
                [1, 512, 8192], seed: 8791, scale: 1.5)
            let x2: MLXArray = x3.reshaped([512, 8192])
            try checkedEval(x3, x2)

            func expandCandidate(_ c: Candidate) throws -> (MLXArray, MLXArray)? {
                guard Qwen4ExpHCPrefillNax.residentMemoryFits(bytes: bankBytes),
                    let dBF = Qwen4ExpHCPrefillNax.expandBytesG64(
                        weight: c.downBank.weight, scales: c.downBank.scales,
                        biases: c.downBank.biases, rows: 256, cols: 8192),
                    let iBF = Qwen4ExpHCPrefillNax.expandBytesG64(
                        weight: c.injectBank.weight, scales: c.injectBank.scales,
                        biases: c.injectBank.biases, rows: 4, cols: 8192)
                else { return nil }
                try checkedEval(dBF, iBF)
                try fault.check()
                return (dBF, iBF)
            }

            func runOld(_ c: Candidate) -> [MLXArray] {
                if curFused != 0 {
                    return runFusedBCF(
                        x2, down: c.downBank, inject: c.injectBank, rows: 512, mode: curFused)
                }
                let first = runJoint(x2, down: c.downBank, inject: c.injectBank, rows: 512, mode: curMode)
                guard first.count == 2 else { return [] }
                let second = runSumSilu(first[0], rows: 512, vecSilu: curVecSilu)
                guard let act = second.first else { return [] }
                return [act, first[1]]
            }

            func verifyCandidate(
                _ c: Candidate, dBF: MLXArray, iBF: MLXArray, alsoMLX: Bool, packed: Bool = false
            ) throws -> Bool {
                let got = runDirect(x2, downBF16: dBF, injectBF16: iBF, packed: packed)
                let ref = runOld(c)
                try fault.check()
                guard got.count == 2, ref.count == 2 else { return false }
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(got + ref)
                if !Qwen4ExpPrefillMoE.sameBits(got[0], ref[0])
                    || !Qwen4ExpPrefillMoE.sameBits(got[1], ref[1])
                {
                    return false
                }
                if alsoMLX {
                    let wa = Qwen4ExpHCPrefillNax.scaledSilu(
                        Qwen4ExpAffineQMM.apply(c.down, x3), hcCount: 4
                    ).reshaped([512, 256])
                    let wr = Qwen4ExpAffineQMM.apply(c.inject, x3).reshaped([512, 4])
                    try fault.check()
                    try checkedEval(wa, wr)
                    if !Qwen4ExpPrefillMoE.sameBits(got[0], wa)
                        || !Qwen4ExpPrefillMoE.sameBits(got[1], wr)
                    {
                        return false
                    }
                }
                return true
            }

            var raceItems: [(Candidate, MLXArray, MLXArray)] = []
            raceItems.reserveCapacity(raceCount)
            for idx in 0 ..< raceCount {
                let c = candidates[idx]
                guard let (dBF, iBF) = try expandCandidate(c) else { break }
                // One mismatch means the kernel is not exact: install nothing.
                guard try verifyCandidate(c, dBF: dBF, iBF: iBF, alsoMLX: idx == 0) else {
                    raceSummary = "bit-mismatch on bank \(idx)"
                    return false
                }
                raceItems.append((c, dBF, iBF))
            }
            guard !raceItems.isEmpty else {
                raceSummary = "memory guard"
                return false
            }

            let r = try Qwen4ExpHCPrefillNax.minRace(pairs: 8, warmup: 2, cutoff: 0.99) { alt in
                var outs: [MLXArray] = []
                outs.reserveCapacity(raceItems.count * 2)
                for (c, dBF, iBF) in raceItems {
                    let pair: [MLXArray] = alt
                        ? runDirect(x2, downBF16: dBF, injectBF16: iBF)
                        : runOld(c)
                    guard pair.count == 2 else { throw Qwen4ExpHCPrefillNax.ResidentRaceAbort() }
                    outs.append(contentsOf: pair)
                }
                try fault.check()
                return outs
            }
            let oldUs: Double = Double(r.minOldNs) / 1e3
            let newUs: Double = Double(r.minNewNs) / 1e3
            raceSummary = String(
                format: "race min ratio=%.4f (old=%.0fus new=%.0fus across %d banks)",
                r.ratio, oldUs, newUs, raceItems.count)
            // Measure the rearranged layout against whichever original
            // path won. Keep only the winner's weights after this race.
            var packed: [MLXArray] = []
            var usePacked = false
            if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_DOWN_PACKED") {
                for (idx, item) in raceItems.enumerated() {
                    guard Qwen4ExpHCPrefillNax.residentMemoryFits(bytes: bankBytes) else { break }
                    let w = packDown(item.1)
                    try checkedEval(w)
                    try fault.check()
                    guard try verifyCandidate(item.0, dBF: w, iBF: item.2, alsoMLX: idx == 0, packed: true)
                    else { break }
                    packed.append(w)
                }
                if packed.count == raceItems.count {
                    let p = try Qwen4ExpHCPrefillNax.minRace(pairs: 10, warmup: 2, cutoff: 0.988) { alt in
                        var outs: [MLXArray] = []
                        outs.reserveCapacity(raceItems.count * 2)
                        for (idx, item) in raceItems.enumerated() {
                            let pair: [MLXArray]
                            if alt {
                                pair = runDirect(x2, downBF16: packed[idx], injectBF16: item.2, packed: true)
                            } else if r.won {
                                pair = runDirect(x2, downBF16: item.1, injectBF16: item.2)
                            } else {
                                pair = runOld(item.0)
                            }
                            guard pair.count == 2 else { throw Qwen4ExpHCPrefillNax.ResidentRaceAbort() }
                            outs.append(contentsOf: pair)
                        }
                        try fault.check()
                        return outs
                    }
                    usePacked = p.won
                    raceSummary += String(format: " packed=%.4f", p.ratio)
                }
            }
            guard usePacked || r.won else { return false }
            for (idx, item) in raceItems.enumerated() {
                let (c, dBF, iBF) = item
                installed[ObjectIdentifier(c.down)] = ResidentEntry(
                    down: c.down, inject: c.inject, downBF16: usePacked ? packed[idx] : dBF,
                    injectBF16: iBF, packed: usePacked)
            }
            return !installed.isEmpty
        }) ?? false

        if ok {
            lock.withLock { residentTable = installed }
        }
        let count: Int = ok ? installed.count : 0
        FileHandle.standardError.write(
            Data("[qwen4-hc-down-inject] resident BF16 \(count)/\(candidates.count) (\(raceSummary))\n".utf8))
    }

    // MLX quantized_nax.h, QuantizedBlockLoaderStaged for 8-bit 64 x 64 tiles
    // and 128 threads (Apple, MIT): 32 bytes of one weight row per thread.
    private static let loaderHeader = """
        #include <metal_simdgroup_matrix>

        template <typename T>
        struct HcdLoad8 {
          uint32_t raw[8];
          T scale;
          T bias;
          void fetch(const device uint8_t* src, const device T* sc, const device T* bs, int k) thread {
            auto p = (const device uint32_t*)(src + k);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) raw[i] = p[i];
            const int g = k / 64;
            scale = sc[g];
            bias = bs[g];
          }
          void store(threadgroup T* dst) const thread {
            T v[32];
            uint8_t b[32];
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 32; i++) b[i] = uint8_t(raw[i / 4] >> (8 * (i % 4)));
            const float s = float(scale);
            const float bb = float(bias);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 32; i++) v[i] = static_cast<T>(s * b[i] + bb);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 32; i += 8) {
              *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
            }
          }
        };

        """

    // Resident BF16 down + fused in-TG 4-partition sum+SiLU + BF16 inject tail.
    // Down branch: ~60 live 32-bit GPRs, 6 KiB TGP, 0 K-loop barriers, eliminates sum_silu.
    // Inject branch: ~28 live 32-bit GPRs, shares the same 6 KiB TGP (4 KiB used).
    private static let packedJoint = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject_packed",
        inputNames: ["x", "dw", "iw"],
        outputNames: ["act", "raw"],
        source: packedJointSource,
        header: Qwen4ExpHCPrefillNax.header + "#include <metal_simdgroup_matrix>\n",
        ensureRowContiguous: true)

    private static let packedJointSource = #"""
static_assert(P == 4 && IP == 32 && S == 4 && KI == 8192 && sizeof(T) == 2, "HC down direct");
threadgroup float park[4096];
const int M = int(x_shape[0]);
const int N = int(dw_shape[0]);
const int mt = M / 16;
const int nt = N / 64;
const int tiles = nt * mt;
const int tg = int(threadgroup_position_in_grid.x);
const uint sg = simdgroup_index_in_threadgroup;
if (tg < tiles) {
  constexpr int KP = KI / P;
  const int y_row = (tg % mt) * 16;
  const int y_col = (tg / mt) * 64;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const short2 sc = hcn_frag_coord(lane);
  const int k0 = int(sg) * KP;
  hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
  static_assert(alignof(packed_ushort4) == 2, "packed_ushort4 needs only 2-byte alignment");
  #pragma clang loop unroll_count(2)
  for (int k = 0; k < KP; k += 16) {
    const device T* xr = x + (y_row + int(sc.y)) * KI + k0 + k + int(sc.x);
    const vec<T, 4> lo = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)xr));
    const vec<T, 4> hi = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xr + 8 * KI)));
    const vec<T, 8> a0(lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]);
    const device vec<T, 8>* tile = ((const device vec<T, 8>*)dw) + y_col * (KI / 8) + (k0 + k) * 8 + lane;
    const vec<T, 8> b0 = tile[0], b1 = tile[32], b2 = tile[64], b3 = tile[96];
    hcn_mma<T>(D[0], D[1], a0, b0, b1);
    hcn_mma<T>(D[2], D[3], a0, b2, b3);
  }
  // Transpose the four K partitions. Each group now owns one
  // 16-column output fragment. Add the four pieces in K order.
  threadgroup float4* parts = (threadgroup float4*)park;
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 4; ++j) {
    const uint dst = (j * 4u + sg) * 64u + lane;
    parts[dst] = float4(D[j][0], D[j][1], D[j][2], D[j][3]);
    parts[dst+32u] = float4(D[j][4], D[j][5], D[j][6], D[j][7]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < 2; ++r) {
    const uint idx = (sg * 8u + r) * 32u + lane;
    float4 sum = 0.0f;
    {
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      sum = sum + parts[idx];
      sum = sum + parts[idx + 64u];
      sum = sum + parts[idx + 128u];
      sum = sum + parts[idx + 192u];
    }
    vec<T,4> out;
    _Pragma("clang loop unroll(full)")
    for (short c=0; c<4; ++c) {
      const T v = static_cast<T>(sum[c]) / T(4.0f);
      out[c] = v * hcn_sigmoid(v);
    }
    const int ry = y_row + int(r) * 8 + int(sc.y);
    const int cx = y_col + int(sg) * 16 + int(sc.x);
    *(device vec<T,4>*)(act + ry * N + cx) = out;
  }
"""# + "\n" + jointInjection

    private static let directJoint = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject_direct",
        inputNames: ["x", "dw", "iw"],
        outputNames: ["act", "raw"],
        source: directJointSource,
        header: Qwen4ExpHCPrefillNax.header + "#include <metal_simdgroup_matrix>\n",
        ensureRowContiguous: true)

    private static let directJointSource = #"""
static_assert(P == 4 && IP == 32 && S == 4 && KI == 8192 && sizeof(T) == 2, "HC down direct");
threadgroup float park[1536];
const int M = int(x_shape[0]);
const int N = int(dw_shape[0]);
const int mt = M / 16;
const int nt = N / 64;
const int tiles = nt * mt;
const int tg = int(threadgroup_position_in_grid.x);
const uint sg = simdgroup_index_in_threadgroup;
if (tg < tiles) {
  constexpr int KP = KI / P;
  const int y_row = (tg / nt) * 16;
  const int y_col = (tg % nt) * 64;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const short2 sc = hcn_frag_coord(lane);
  const int k0 = int(sg) * KP;
  const device T* x0 = x + size_t(y_row + int(sc.y)) * size_t(KI) + size_t(k0) + int(sc.x);
  const device T* x1 = x + size_t(y_row + int(sc.y) + 8) * size_t(KI) + size_t(k0) + int(sc.x);
  const device T* wb = dw + size_t(y_col + int(sc.y)) * size_t(KI) + size_t(k0) + int(sc.x);
  hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
  static_assert(alignof(packed_ushort4) == 2, "packed_ushort4 needs only 2-byte alignment");
  #pragma clang loop unroll_count(4)
  for (int k = 0; k < KP; k += 16) {
    const vec<T, 4> a0 = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(x0 + k)));
    const vec<T, 4> a1 = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(x1 + k)));
    const vec<T, 8> av(a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
    vec<T, 8> b0, b1;
    {
      const device T* p0 = wb + k;
      const device T* p1 = wb + size_t(16) * size_t(KI) + k;
      const vec<T, 4> u00 = *(const device vec<T, 4>*)(p0);
      const vec<T, 4> u01 = *(const device vec<T, 4>*)(p0 + size_t(8) * size_t(KI));
      const vec<T, 4> u10 = *(const device vec<T, 4>*)(p1);
      const vec<T, 4> u11 = *(const device vec<T, 4>*)(p1 + size_t(8) * size_t(KI));
      b0 = vec<T, 8>(u00[0], u00[1], u00[2], u00[3], u01[0], u01[1], u01[2], u01[3]);
      b1 = vec<T, 8>(u10[0], u10[1], u10[2], u10[3], u11[0], u11[1], u11[2], u11[3]);
    }
    hcn_mma<T>(D[0], D[1], av, b0, b1);
    {
      const device T* p2 = wb + size_t(32) * size_t(KI) + k;
      const device T* p3 = wb + size_t(48) * size_t(KI) + k;
      const vec<T, 4> u20 = *(const device vec<T, 4>*)(p2);
      const vec<T, 4> u21 = *(const device vec<T, 4>*)(p2 + size_t(8) * size_t(KI));
      const vec<T, 4> u30 = *(const device vec<T, 4>*)(p3);
      const vec<T, 4> u31 = *(const device vec<T, 4>*)(p3 + size_t(8) * size_t(KI));
      b0 = vec<T, 8>(u20[0], u20[1], u20[2], u20[3], u21[0], u21[1], u21[2], u21[3]);
      b1 = vec<T, 8>(u30[0], u30[1], u30[2], u30[3], u31[0], u31[1], u31[2], u31[3]);
    }
    hcn_mma<T>(D[2], D[3], av, b0, b1);
  }
  _Pragma("clang loop unroll(full)")
  for (short hh = 0; hh < 2; hh++) {
    if (sg > 0u) {
      threadgroup float* dstp = park + (sg - 1u) * 512u + uint(lane) * 16u;
      _Pragma("clang loop unroll(full)")
      for (short e = 0; e < 8; e++) {
        dstp[e] = D[hh * 2][e];
        dstp[8 + e] = D[hh * 2 + 1][e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      device T* y0 = act + size_t(y_row + int(sc.y)) * size_t(N) + y_col;
      device T* y1 = act + size_t(y_row + int(sc.y) + 8) * size_t(N) + y_col;
      _Pragma("clang loop unroll(full)")
      for (short j = 0; j < 2; j++) {
        const short jj = hh * 2 + j;
        const uint pbase = uint(lane) * 16u + uint(j) * 8u;
        vec<T, 4> out0, out1;
        _Pragma("clang loop unroll(full)")
        for (short c = 0; c < 4; c++) {
          float o0, o1;
          {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            o0 = 0.0f;
            o0 = o0 + D[jj][c];
            o0 = o0 + park[0u * 512u + pbase + uint(c)];
            o0 = o0 + park[1u * 512u + pbase + uint(c)];
            o0 = o0 + park[2u * 512u + pbase + uint(c)];
            o1 = 0.0f;
            o1 = o1 + D[jj][4 + c];
            o1 = o1 + park[0u * 512u + pbase + 4u + uint(c)];
            o1 = o1 + park[1u * 512u + pbase + 4u + uint(c)];
            o1 = o1 + park[2u * 512u + pbase + 4u + uint(c)];
          }
          T s0 = static_cast<T>(o0) / T(4.0f);
          out0[c] = s0 * hcn_sigmoid(s0);
          T s1 = static_cast<T>(o1) / T(4.0f);
          out1[c] = s1 * hcn_sigmoid(s1);
        }
        const int col = int(jj) * 16 + int(sc.x);
        *(device vec<T, 4>*)(y0 + col) = out0;
        *(device vec<T, 4>*)(y1 + col) = out1;
      }
    }
    if (hh == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""# + "\n" + jointInjection

    private static let jointInjection = #"""
} else {
  typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
  const int row0 = (tg - tiles) * 8;
  const short lane = short(thread_index_in_simdgroup), qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  constexpr int KP = KI / IP, EACH = IP / S, NB = KP / 8;
  threadgroup float (*ipark)[32] = (threadgroup float (*)[32])(park);
  const int row = row0 + fm;
  const bool live = row < M;
  const device T* xr = x + size_t(live ? row : 0) * size_t(KI) + fn;
  for (int e = 0; e < EACH; e++) {
    const int ip = int(sg) * EACH + e;
    const int k0 = ip * KP;
    float2 C = float2(0.0f);
    _Pragma("clang loop unroll(disable)")
    for (int bi = 0; bi < NB; bi++) {
      const int k = k0 + 8 * bi;
      float2 A = float2(0.0f);
      if (live) {
        A = float2(float(xr[k]), float(xr[k + 1]));
      }
      float2 B(0.0f);
      if (fn < 4) {
        B[0] = float(iw[size_t(fn) * size_t(KI) + size_t(k + fm)]);
        if (fn + 1 < 4) B[1] = float(iw[size_t(fn + 1) * size_t(KI) + size_t(k + fm)]);
      }
      mat_t Am, Bm, Cm, Dm;
      reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
      reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
      reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
      simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
      C = reinterpret_cast<thread float2&>(Dm.thread_elements());
    }
    if (fn < 4) {
      ipark[ip][fm * 4 + fn] = C[0];
      ipark[ip][fm * 4 + fn + 1] = C[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int r = row0 + int(lane) / 4;
    if (r < M) {
      float tot = 0.0f;
      {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        for (int p = 0; p < IP; p++) tot += ipark[p][lane];
      }
      raw[r * 4 + int(lane) % 4] = static_cast<T>(tot);
    }
  }
}
"""#

    private static let joint = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject",
        inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"],
        outputNames: ["part", "raw"],
        source: jointSource,
        header: Qwen4ExpHCPrefillNax.header + loaderHeader,
        ensureRowContiguous: true)

    private static let jointBCF = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject_bcf",
        inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"],
        outputNames: ["part", "raw"],
        source: jointBCFSource,
        header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillNax.stagedHeader
            + "#include <metal_simdgroup_matrix>\n",
        ensureRowContiguous: true)

    private static let fusedJointBCF64 = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject_bcf_fused64",
        inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"],
        outputNames: ["act", "raw"],
        source: fusedJointBCF64Source,
        header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillNax.stagedHeader
            + "#include <metal_simdgroup_matrix>\n",
        ensureRowContiguous: true)

    // Single-launch 8-bit BCF BM=64 BN=64 WM=4 WN=1: 1.0x logical weights (17 MiB),
    // 1.0x X reads (32 MiB), 1.0x aggregate K-steps (4096), 32 down TGs + 64 inject TGs
    // (fits 1 wave on 40 cores with 8 cores hiding inject), 24 KiB TGP (8 KiB Ws + 16 KiB
    // bank-conflict-free partition sum), 32 FP32 regs (same as jointBCF), 0 part DRAM.
    private static let fusedJointBCF64Source = #"""
static_assert(P == 4 && IP == 32 && S == 4 && KI == 8192 && sizeof(T) == 2, "HC down fused64 BCF");
constexpr int TS = 64 * 64;
threadgroup T Ws[TS];
threadgroup float T_sum_tgp[4 * 32 * 32];
const int M = int(x_shape[0]), K = int(x_shape[1]), N = int(scales_shape[0]);
const int mt = (M + 63) / 64, tiles = (N / 64) * mt, tg = int(threadgroup_position_in_grid.x);
const uint sg = simdgroup_index_in_threadgroup;
if (tg < tiles) {
  const int y_row = (tg / (N / 64)) * 64, y_col = (tg % (N / 64)) * 64;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int tix = int(sg) * 32 + int(lane), bi = tix >> 1, bj = tix & 1;
  const device uint32_t* lsrc = w + size_t(y_col + bi) * (K / 4) + bj * 8;
  const device T* lsc = scales + size_t(y_col + bi) * (K / 64);
  const device T* lbs = biases + size_t(y_col + bi) * (K / 64);
  const int off0 = ((bi >> 2) & 1) * 32, off1 = off0 ^ 32;
  threadgroup T* ldst = Ws + bj * 2048 + (bi >> 2) * 64 + (bi & 3) * 8;
  HcnStage8BCF ld;
  const int tile_rows = min(64, M - y_row), sm = 16 * int(sg), rows = min(16, tile_rows - sm);
  const short2 sc = hcn_frag_coord(lane);
  const int lane_off = hcn_bcf_lane_off(sc);
  const int r0 = rows > 0 ? min(sm + int(sc.y), tile_rows - 1) : 0;
  const int r1 = rows > 0 ? min(sm + int(sc.y) + 8, tile_rows - 1) : 0;
  const device T* x0 = x + size_t(y_row + r0) * K + int(sc.x);
  const device T* x1 = x + size_t(y_row + r1) * K + int(sc.x);
  auto ldA = [&](int off) -> vec<T, 8> {
    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0 + off);
    const vec<T, 4> a1 = *(const device vec<T, 4>*)(x1 + off);
    return vec<T, 8>(a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
  };
  hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
  constexpr int total_steps = KI / 64;
  constexpr int part_steps = total_steps / P;
  const int tgp_base = int(sg) * 1024 + int(lane);
  ld.fetch(lsrc, float(lsc[0]), float(lbs[0]));
  _Pragma("clang loop unroll(disable)")
  for (int step = 0; step < total_steps; step++) {
    ld.store(ldst, off0, off1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool more = step + 1 < total_steps;
    if (more) ld.fetch(lsrc + (step + 1) * 16, float(lsc[step + 1]), float(lbs[step + 1]));
    if (rows > 0) {
      const threadgroup T* ws = Ws + lane_off;
      const int k_base = step * 64;
      _Pragma("clang loop unroll(disable)")
      for (short s = 0; s < 4; s++) {
        const vec<T, 8> a = ldA(k_base + int(s) * 16);
        const threadgroup T* ps = ws + int(s) * 1024;
        hcn_mma<T>(D[0], D[1], a, hcn_load_b_bcf<T>(ps), hcn_load_b_bcf<T>(ps + 256));
        hcn_mma<T>(D[2], D[3], a, hcn_load_b_bcf<T>(ps + 512), hcn_load_b_bcf<T>(ps + 768));
      }
      if ((step % part_steps) == (part_steps - 1) && more) {
        const bool first_part = (step == part_steps - 1);
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          _Pragma("clang loop unroll(full)")
          for (short j = 0; j < 4; j++) {
            _Pragma("clang loop unroll(full)")
            for (short e = 0; e < 8; e++) {
              const int idx = tgp_base + (int(j) * 8 + int(e)) * 32;
              const float prev = first_part ? 0.0f : T_sum_tgp[idx];
              T_sum_tgp[idx] = prev + D[j][e];
            }
            D[j] = hcn_acc(0);
          }
        }
      }
    }
    if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (rows > 0) {
    device T* ya = act + size_t(y_row + sm) * N + y_col;
    const bool ok0 = int(sc.y) < rows, ok1 = int(sc.y) + 8 < rows;
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; j++) {
      const int c = int(j) * 16 + int(sc.x);
      if (ok0) {
        vec<T, 4> out0;
        _Pragma("clang loop unroll(full)")
        for (short e = 0; e < 4; e++) {
          float acc;
          {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            acc = T_sum_tgp[tgp_base + (int(j) * 8 + int(e)) * 32] + D[j][e];
          }
          const T sv = static_cast<T>(acc) / T(4.0f);
          out0[e] = sv * hcn_sigmoid(sv);
        }
        *(device vec<T, 4>*)(ya + size_t(sc.y) * N + c) = out0;
      }
      if (ok1) {
        vec<T, 4> out1;
        _Pragma("clang loop unroll(full)")
        for (short e = 0; e < 4; e++) {
          float acc;
          {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            acc = T_sum_tgp[tgp_base + (int(j) * 8 + 4 + int(e)) * 32] + D[j][4 + e];
          }
          const T sv = static_cast<T>(acc) / T(4.0f);
          out1[e] = sv * hcn_sigmoid(sv);
        }
        *(device vec<T, 4>*)(ya + size_t(int(sc.y) + 8) * N + c) = out1;
      }
    }
  }
} else {
  typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
  const int row0 = (tg - tiles) * 8;
  const short lane = short(thread_index_in_simdgroup), qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  constexpr int KP = KI / IP, EACH = IP / S, NG = KP / 64;
  threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
  const int row = row0 + fm; const bool live = row < M;
  const device T* xr = x + size_t(live ? row : 0) * size_t(KI) + fn;
  const device uint8_t* wb = (const device uint8_t*)iw;
  for (int e = 0; e < EACH; e++) {
    const int ip = int(sg) * EACH + e, k0 = ip * KP;
    float2 C = float2(0.0f);
    _Pragma("clang loop unroll(disable)")
    for (int g = 0; g < NG; g++) {
      const int kg = k0 + g * 64, gi = k0 / 64 + g;
      float sv0 = fn < 4 ? float(iscales[fn * (KI / 64) + gi]) : 0.0f;
      float bv0 = fn < 4 ? float(ibiases[fn * (KI / 64) + gi]) : 0.0f;
      float sv1 = fn + 1 < 4 ? float(iscales[(fn + 1) * (KI / 64) + gi]) : 0.0f;
      float bv1 = fn + 1 < 4 ? float(ibiases[(fn + 1) * (KI / 64) + gi]) : 0.0f;
      _Pragma("clang loop unroll(full)")
      for (int bi = 0; bi < 8; bi++) {
        const uint pr = live ? *(const device uint*)(xr + kg + 8 * bi) : 0u;
        float2 A(float(as_type<T>(ushort(pr & 0xffffu))), float(as_type<T>(ushort(pr >> 16)))), B(0.0f);
        if (fn < 4) {
          B[0] = float(static_cast<T>(sv0 * float(wb[fn * KI + kg + 8 * bi + fm]) + bv0));
          if (fn + 1 < 4) B[1] = float(static_cast<T>(sv1 * float(wb[(fn + 1) * KI + kg + 8 * bi + fm]) + bv1));
        }
        mat_t Am, Bm, Cm, Dm;
        reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
        reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
        reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
        simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
        C = reinterpret_cast<thread float2&>(Dm.thread_elements());
      }
    }
    if (fn < 4) { park[ip][fm * 4 + fn] = C[0]; park[ip][fm * 4 + fn + 1] = C[1]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const int r = row0 + lane / 4;
    if (r < M) {
      float tot = 0;
      {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        for (int p = 0; p < IP; p++) tot += park[p][lane];
      }
      raw[r * 4 + lane % 4] = static_cast<T>(tot);
    }
  }
}
"""#

    private static let fusedJointBCF = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject_bcf_fused",
        inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"],
        outputNames: ["act", "raw"],
        source: fusedJointBCFSource,
        header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillNax.stagedHeader
            + "#include <metal_simdgroup_matrix>\n",
        ensureRowContiguous: true)

    // Single-launch 8-bit BCF down + exact 4-partition FP32 sum + scaledSilu + inject.
    // BM=32, BN=64, WM=2 (16 rows/SG) x WN=2 (32 cols/SG): D[2] + T_sum[2] = 32 FP32 regs
    // (same register footprint as jointBCF's D[4]), 0 part DRAM traffic, 0 sumSilu launch.
    private static let fusedJointBCFSource = #"""
static_assert(P == 4 && IP == 32 && S == 4 && KI == 8192 && sizeof(T) == 2, "HC down fused BCF");
constexpr int TS = 64 * 64;
threadgroup T Ws[(DB ? 2 : 1) * TS];
const int M = int(x_shape[0]), K = int(x_shape[1]), N = int(scales_shape[0]);
const int mt = (M + 31) / 32, tiles = (N / 64) * mt, tg = int(threadgroup_position_in_grid.x);
const uint sg = simdgroup_index_in_threadgroup;
if (tg < tiles) {
  const int y_row = (tg / (N / 64)) * 32, y_col = (tg % (N / 64)) * 64;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int tix = int(sg) * 32 + int(lane), bi = tix >> 1, bj = tix & 1;
  const device uint32_t* lsrc = w + size_t(y_col + bi) * (K / 4) + bj * 8;
  const device T* lsc = scales + size_t(y_col + bi) * (K / 64);
  const device T* lbs = biases + size_t(y_col + bi) * (K / 64);
  const int off0 = ((bi >> 2) & 1) * 32, off1 = off0 ^ 32;
  threadgroup T* ldst = Ws + bj * 2048 + (bi >> 2) * 64 + (bi & 3) * 8;
  HcnStage8BCF ld;
  const int sg_m = int(sg >> 1), sg_n = int(sg & 1u);
  const int tile_rows = min(32, M - y_row), sm = 16 * sg_m, rows = min(16, tile_rows - sm);
  const short2 sc = hcn_frag_coord(lane);
  const int lane_off = hcn_bcf_lane_off(sc) + sg_n * 512;
  const int r0 = rows > 0 ? min(sm + int(sc.y), tile_rows - 1) : 0;
  const int r1 = rows > 0 ? min(sm + int(sc.y) + 8, tile_rows - 1) : 0;
  const device T* x0 = x + size_t(y_row + r0) * K + int(sc.x);
  const device T* x1 = x + size_t(y_row + r1) * K + int(sc.x);
  auto ldA = [&](int off) -> vec<T, 8> {
    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0 + off);
    const vec<T, 4> a1 = *(const device vec<T, 4>*)(x1 + off);
    return vec<T, 8>(a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
  };
  hcn_acc D[2] = {hcn_acc(0), hcn_acc(0)};
  hcn_acc T_sum[2] = {hcn_acc(0), hcn_acc(0)};
  constexpr int total_steps = KI / 64;
  constexpr int part_steps = total_steps / P;
  ld.fetch(lsrc, float(lsc[0]), float(lbs[0]));
  if (DB) {
    ld.store(ldst, off0, off1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(disable)")
  for (int step = 0; step < total_steps; step++) {
    if (!DB) {
      ld.store(ldst, off0, off1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool more = step + 1 < total_steps;
    if (more) ld.fetch(lsrc + (step + 1) * 16, float(lsc[step + 1]), float(lbs[step + 1]));
    if (rows > 0) {
      const threadgroup T* ws = Ws + (DB ? (step & 1) * TS : 0) + lane_off;
      const int k_base = step * 64;
      _Pragma("clang loop unroll(disable)")
      for (short s = 0; s < 4; s++) {
        const vec<T, 8> a = ldA(k_base + int(s) * 16);
        const threadgroup T* ps = ws + int(s) * 1024;
        hcn_mma<T>(D[0], D[1], a, hcn_load_b_bcf<T>(ps), hcn_load_b_bcf<T>(ps + 256));
      }
      if ((step % part_steps) == (part_steps - 1)) {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        _Pragma("clang loop unroll(full)")
        for (short e = 0; e < 8; e++) {
          T_sum[0][e] = T_sum[0][e] + D[0][e];
          T_sum[1][e] = T_sum[1][e] + D[1][e];
        }
        D[0] = hcn_acc(0);
        D[1] = hcn_acc(0);
      }
    }
    if (more) {
      if (DB) ld.store(ldst + ((step + 1) & 1) * TS, off0, off1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (rows > 0) {
    device T* ya = act + size_t(y_row + sm) * N + y_col + sg_n * 32;
    const bool ok0 = int(sc.y) < rows, ok1 = int(sc.y) + 8 < rows;
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 2; j++) {
      const int c = int(j) * 16 + int(sc.x);
      if (ok0) {
        vec<T, 4> out0;
        _Pragma("clang loop unroll(full)")
        for (short e = 0; e < 4; e++) {
          const T sv = static_cast<T>(T_sum[j][e]) / T(4.0f);
          out0[e] = sv * hcn_sigmoid(sv);
        }
        *(device vec<T, 4>*)(ya + size_t(sc.y) * N + c) = out0;
      }
      if (ok1) {
        vec<T, 4> out1;
        _Pragma("clang loop unroll(full)")
        for (short e = 0; e < 4; e++) {
          const T sv = static_cast<T>(T_sum[j][4 + e]) / T(4.0f);
          out1[e] = sv * hcn_sigmoid(sv);
        }
        *(device vec<T, 4>*)(ya + size_t(int(sc.y) + 8) * N + c) = out1;
      }
    }
  }
} else {
  typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
  const int row0 = (tg - tiles) * 8;
  const short lane = short(thread_index_in_simdgroup), qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  constexpr int KP = KI / IP, EACH = IP / S, NG = KP / 64;
  threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
  const int row = row0 + fm; const bool live = row < M;
  const device T* xr = x + size_t(live ? row : 0) * size_t(KI) + fn;
  const device uint8_t* wb = (const device uint8_t*)iw;
  for (int e = 0; e < EACH; e++) {
    const int ip = int(sg) * EACH + e, k0 = ip * KP;
    float2 C = float2(0.0f);
    _Pragma("clang loop unroll(disable)")
    for (int g = 0; g < NG; g++) {
      const int kg = k0 + g * 64, gi = k0 / 64 + g;
      float sv0 = fn < 4 ? float(iscales[fn * (KI / 64) + gi]) : 0.0f;
      float bv0 = fn < 4 ? float(ibiases[fn * (KI / 64) + gi]) : 0.0f;
      float sv1 = fn + 1 < 4 ? float(iscales[(fn + 1) * (KI / 64) + gi]) : 0.0f;
      float bv1 = fn + 1 < 4 ? float(ibiases[(fn + 1) * (KI / 64) + gi]) : 0.0f;
      _Pragma("clang loop unroll(full)")
      for (int bi = 0; bi < 8; bi++) {
        const uint pr = live ? *(const device uint*)(xr + kg + 8 * bi) : 0u;
        float2 A(float(as_type<T>(ushort(pr & 0xffffu))), float(as_type<T>(ushort(pr >> 16)))), B(0.0f);
        if (fn < 4) {
          B[0] = float(static_cast<T>(sv0 * float(wb[fn * KI + kg + 8 * bi + fm]) + bv0));
          if (fn + 1 < 4) B[1] = float(static_cast<T>(sv1 * float(wb[(fn + 1) * KI + kg + 8 * bi + fm]) + bv1));
        }
        mat_t Am, Bm, Cm, Dm;
        reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
        reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
        reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
        simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
        C = reinterpret_cast<thread float2&>(Dm.thread_elements());
      }
    }
    if (fn < 4) { park[ip][fm * 4 + fn] = C[0]; park[ip][fm * 4 + fn + 1] = C[1]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const int r = row0 + lane / 4;
    if (r < M) {
      float tot = 0;
      {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        for (int p = 0; p < IP; p++) tot += park[p][lane];
      }
      raw[r * 4 + lane % 4] = static_cast<T>(tot);
    }
  }
}
"""#

    private static let sumSilu = MLXFast.metalKernel(
        name: "qwen4_hc_down_sum_silu",
        inputNames: ["part"],
        outputNames: ["act"],
        source: """
            const uint i = thread_position_in_grid.x;
            const int MN = int(part_shape[1]) * int(part_shape[2]);
            if (int(i) < MN) {
                float o = 0;
                for (int p = 0; p < int(part_shape[0]); p++) {
                    o += part[size_t(p) * MN + i];
                }
                T d = static_cast<T>(o);
                T s = d / T(4.0f);
                T g = hcn_sigmoid(s);
                act[i] = s * g;
            }
            """,
        header: Qwen4ExpHCPrefillNax.header,
        ensureRowContiguous: true)

    private static let sumSiluVec4 = MLXFast.metalKernel(
        name: "qwen4_hc_down_sum_silu_vec4",
        inputNames: ["part"],
        outputNames: ["act"],
        source: """
const uint i = thread_position_in_grid.x;
const int MN4 = (int(part_shape[1]) * int(part_shape[2])) >> 2;
if (int(i) < MN4) {
  const int P = int(part_shape[0]);
  const device float4* p4 = (const device float4*)part;
  float4 o = float4(0.0f);
  for (int p = 0; p < P; p++) o += p4[size_t(p)*size_t(MN4) + i];
  vec<T, 4> out;
  _Pragma("clang loop unroll(full)")
  for (short c = 0; c < 4; c++) { T s = static_cast<T>(o[c]) / T(4.0f); out[c] = s * hcn_sigmoid(s); }
  ((device vec<T, 4>*)act)[i] = out;
}
""",
        header: Qwen4ExpHCPrefillNax.header,
        ensureRowContiguous: true)

    // BCF `r4_xor` staging + tight group-streamed inject tail (0 B spill, 85-89 GPR, <=16KiB TGP).
    private static let jointBCFSource = """
constexpr int TS = 64*64;
threadgroup T Ws[(DB ? 2 : 1)*TS];
const int M = int(x_shape[0]), K = int(x_shape[1]), N = int(scales_shape[0]);
const int mt = (M+63)/64, tiles = (N/64)*mt*P, tg = int(threadgroup_position_in_grid.x);
const uint sg = simdgroup_index_in_threadgroup;
if (tg < tiles) {
  const int KP = K/P, pz = tg/((N/64)*mt), y_row = ((tg/(N/64))%mt)*64, y_col = (tg%(N/64))*64;
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int k0 = pz*KP, tix = int(sg)*32+int(lane), bi = tix>>1, bj = tix&1;
  const device uint32_t* lsrc = w + size_t(y_col+bi)*(K/4) + (k0/4) + bj*8;
  const device T* lsc = scales + size_t(y_col+bi)*(K/64) + k0/64;
  const device T* lbs = biases + size_t(y_col+bi)*(K/64) + k0/64;
  const int off0 = ((bi>>2)&1)*32, off1 = off0^32;
  threadgroup T* ldst = Ws + bj*2048 + (bi>>2)*64 + (bi&3)*8;
  HcnStage8BCF ld;
  const int tile_rows = min(64, M-y_row), sm = 16*int(sg), rows = min(16, tile_rows-sm);
  const short2 sc = hcn_frag_coord(lane);
  const int lane_off = hcn_bcf_lane_off(sc);
  const int r0 = min(sm+int(sc.y), tile_rows-1), r1 = min(sm+int(sc.y)+8, tile_rows-1);
  const device T* x0 = x + size_t(y_row+r0)*K + k0 + sc.x;
  const device T* x1 = x + size_t(y_row+r1)*K + k0 + sc.x;
  auto ldA = [&](int off) -> vec<T, 8> {
    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0+off), a1 = *(const device vec<T, 4>*)(x1+off);
    return vec<T, 8>(a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
  };
  hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
  ld.fetch(lsrc, float(lsc[0]), float(lbs[0]));
  if (DB) ld.store(ldst, off0, off1);
  vec<T, 8> a_next;
  if (PREF_A && rows > 0) a_next = ldA(0);
  if (DB) threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(disable)")
  for (int k = 0, it = 0; k < KP; k += 64, it++) {
    if (!DB) { ld.store(ldst, off0, off1); threadgroup_barrier(mem_flags::mem_threadgroup); }
    const bool more = k+64 < KP;
    if (more) ld.fetch(lsrc+(it+1)*16, float(lsc[it+1]), float(lbs[it+1]));
    if (rows > 0) {
      const threadgroup T* ws = Ws + (DB ? (it&1)*TS : 0) + lane_off;
      _Pragma("clang loop unroll(disable)")
      for (short s = 0; s < 4; s++) {
        vec<T, 8> a;
        if (PREF_A) { a = a_next; const int nk = k+(s+1)*16; if (nk < KP) a_next = ldA(nk); }
        else { a = ldA(k+s*16); }
        const threadgroup T* ps = ws + s*1024;
        hcn_mma<T>(D[0], D[1], a, hcn_load_b_bcf<T>(ps), hcn_load_b_bcf<T>(ps+256));
        hcn_mma<T>(D[2], D[3], a, hcn_load_b_bcf<T>(ps+512), hcn_load_b_bcf<T>(ps+768));
      }
    }
    if (more) { if (DB) ld.store(ldst+((it+1)&1)*TS, off0, off1); threadgroup_barrier(mem_flags::mem_threadgroup); }
  }
  if (rows > 0) {
    device float* yp = part + size_t(pz)*M*N + size_t(y_row+sm)*N + y_col;
    const bool ok0 = int(sc.y) < rows, ok1 = int(sc.y)+8 < rows;
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; j++) {
      const int c = j*16+int(sc.x);
      if (ok0) *(device float4*)(yp+int(sc.y)*N+c) = float4(D[j][0], D[j][1], D[j][2], D[j][3]);
      if (ok1) *(device float4*)(yp+(int(sc.y)+8)*N+c) = float4(D[j][4], D[j][5], D[j][6], D[j][7]);
    }
  }
} else {
  typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
  const int row0 = (tg-tiles)*8;
  const short lane = short(thread_index_in_simdgroup), qid = lane/4;
  const short fm = (qid&4)+((lane/2)%4), fn = (qid&2)*2+(lane%2)*2;
  constexpr int KP = KI/IP, EACH = IP/S, NG = KP/64;
  threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
  const int row = row0+fm; const bool live = row < M;
  const device T* xr = x + size_t(live ? row : 0)*size_t(KI) + fn;
  const device uint8_t* wb = (const device uint8_t*)iw;
  for (int e = 0; e < EACH; e++) {
    const int ip = int(sg)*EACH+e, k0 = ip*KP;
    float2 C = float2(0.0f);
    _Pragma("clang loop unroll(disable)")
    for (int g = 0; g < NG; g++) {
      const int kg = k0+g*64, gi = k0/64+g;
      float sv0 = fn<4 ? float(iscales[fn*(KI/64)+gi]) : 0.0f, bv0 = fn<4 ? float(ibiases[fn*(KI/64)+gi]) : 0.0f;
      float sv1 = fn+1<4 ? float(iscales[(fn+1)*(KI/64)+gi]) : 0.0f, bv1 = fn+1<4 ? float(ibiases[(fn+1)*(KI/64)+gi]) : 0.0f;
      _Pragma("clang loop unroll(full)")
      for (int bi = 0; bi < 8; bi++) {
        const uint pr = live ? *(const device uint*)(xr+kg+8*bi) : 0u;
        float2 A(float(as_type<T>(ushort(pr&0xffffu))), float(as_type<T>(ushort(pr>>16)))), B(0.0f);
        if (fn < 4) {
          B[0] = float(static_cast<T>(sv0*float(wb[fn*KI+kg+8*bi+fm])+bv0));
          if (fn+1 < 4) B[1] = float(static_cast<T>(sv1*float(wb[(fn+1)*KI+kg+8*bi+fm])+bv1));
        }
        mat_t Am, Bm, Cm, Dm;
        reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
        reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
        reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
        simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
        C = reinterpret_cast<thread float2&>(Dm.thread_elements());
      }
    }
    if (fn < 4) { park[ip][fm*4+fn] = C[0]; park[ip][fm*4+fn+1] = C[1]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const int r = row0+lane/4;
    if (r < M) { float tot = 0; for (int p = 0; p < IP; p++) tot += park[p][lane]; raw[r*4+lane%4] = static_cast<T>(tot); }
  }
}
"""

    // Threadgroups [0, tiles): MLX's split-K tiles in its grid order (64-column
    // tile, then 64-row tile, then partition). Threadgroups [tiles, ...): the
    // inject row groups, 8 rows each, four SIMD groups of 8 partitions.
    private static let jointSource = """
        constexpr int BKP = 64 + 8;
        constexpr int TS = 64 * BKP;
        threadgroup T Ws[(SB ? 1 : 2) * TS];
        const int M = int(x_shape[0]);
        const int K = int(x_shape[1]);
        const int N = int(scales_shape[0]);
        const int mt = (M + 63) / 64;
        const int tiles = (N / 64) * mt * P;
        const int tg = int(threadgroup_position_in_grid.x);
        const uint sg = simdgroup_index_in_threadgroup;
        if (tg < tiles) {
            const int KP = K / P;
            const int pz = tg / ((N / 64) * mt);
            const int y_row = ((tg / (N / 64)) % mt) * 64;
            const int y_col = (tg % (N / 64)) * 64;
            const ushort lane = ushort(thread_index_in_simdgroup);
            const int k0 = pz * KP;
            const int tix = int(sg) * 32 + int(lane);
            const int bi = (32 * tix) / 64;
            const int bj = (32 * tix) % 64;
            const device uint8_t* lsrc = (const device uint8_t*)w + size_t(y_col + bi) * K + k0 + bj;
            const device T* lsc = scales + size_t(y_col + bi) * (K / 64) + k0 / 64;
            const device T* lbs = biases + size_t(y_col + bi) * (K / 64) + k0 / 64;
            HcdLoad8<T> ld;
            threadgroup T* ldst = Ws + bi * BKP + bj;
            const int tile_rows = min(64, M - y_row);
            const int sm = 16 * int(sg);
            const int rows = min(16, tile_rows - sm);
            const short2 sc = hcn_frag_coord(lane);
            const int r0 = min(sm + int(sc.y), tile_rows - 1);
            const int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
            const device T* x0 = x + size_t(y_row + r0) * K + k0 + sc.x;
            const device T* x1 = x + size_t(y_row + r1) * K + k0 + sc.x;
            hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
            vec<T, 4> a_cur[4][2];
            vec<T, 4> a_next[4][2];
            ld.fetch(lsrc, lsc, lbs, 0);
            ld.store(ldst);
            if (rows > 0) {
                for (short s = 0; s < 4; s++) {
                    a_cur[s][0] = *(const device vec<T, 4>*)(x0 + s * 16);
                    a_cur[s][1] = *(const device vec<T, 4>*)(x1 + s * 16);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0, it = 0; k < KP; k += 64, it++) {
                const bool more = k + 64 < KP;
                if (more) ld.fetch(lsrc, lsc, lbs, k + 64);
                if (rows > 0) {
                    const int kn = more ? k + 64 : k;
                    _Pragma("clang loop unroll(full)")
                    for (short s = 0; s < 4; s++) {
                        a_next[s][0] = *(const device vec<T, 4>*)(x0 + kn + s * 16);
                        a_next[s][1] = *(const device vec<T, 4>*)(x1 + kn + s * 16);
                    }
                    const threadgroup T* ws = Ws + (SB ? 0 : (it & 1) * TS) + sc.y * BKP + sc.x;
                    _Pragma("clang loop unroll(full)")
                    for (short s = 0; s < 4; s++) {
                        _Pragma("clang loop unroll(full)")
                        for (short j = 0; j < 4; j += 2) {
                            const threadgroup T* p0 = ws + (j * 16) * BKP + s * 16;
                            const threadgroup T* p1 = p0 + 16 * BKP;
                            vec<T, 8> b0, b1, a;
                            _Pragma("clang loop unroll(full)")
                            for (short h = 0; h < 2; h++) {
                                const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BKP);
                                const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BKP);
                                for (short c = 0; c < 4; c++) {
                                    b0[h * 4 + c] = u0[c];
                                    b1[h * 4 + c] = u1[c];
                                }
                            }
                            for (short c = 0; c < 4; c++) {
                                a[c] = a_cur[s][0][c];
                                a[4 + c] = a_cur[s][1][c];
                            }
                            hcn_mma<T>(D[j], D[j + 1], a, b0, b1);
                        }
                    }
                    for (short s = 0; s < 4; s++) {
                        a_cur[s][0] = a_next[s][0];
                        a_cur[s][1] = a_next[s][1];
                    }
                }
                if (SB) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (more) ld.store(ldst);
                } else if (more) {
                    ld.store(ldst + ((it + 1) & 1) * TS);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (rows > 0) {
                device float* yp = part + size_t(pz) * M * N + size_t(y_row + sm) * N + y_col;
                for (short j = 0; j < 4; j++) {
                    for (short i = 0; i < 8; i++) {
                        const int r = sc.y + (i / 4) * 8;
                        const int c = j * 16 + sc.x + (i % 4);
                        if (r < rows) yp[r * N + c] = D[j][i];
                    }
                }
            }
        } else {
            typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
            const int row0 = (tg - tiles) * 8;
            const short lane = short(thread_index_in_simdgroup);
            const short qid = lane / 4;
            const short fm = (qid & 4) + ((lane / 2) % 4);
            const short fn = (qid & 2) * 2 + (lane % 2) * 2;
            constexpr int KP = KI / IP;
            constexpr int EACH = IP / S;
            constexpr int NB = KP / 8;
            threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
            const int row = row0 + fm;
            const bool live = row < M;
            const device T* xr = x + size_t(live ? row : 0) * size_t(KI) + fn;
            const device uint8_t* wb = (const device uint8_t*)iw;
            for (int e = 0; e < EACH; e++) {
                const int ip = int(sg) * EACH + e;
                const int k0 = ip * KP;
                uint xa[NB];
                uchar wq[2][NB];
                float sv[2][KP / 64];
                float bv[2][KP / 64];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NB; i++) {
                    xa[i] = live ? *(const device uint*)(xr + k0 + 8 * i) : 0u;
                }
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) {
                    const bool on = fn + j < 4;
                    const int wr = on ? fn + j : 0;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < NB; i++) {
                        wq[j][i] = on ? wb[wr * KI + k0 + 8 * i + fm] : uchar(0);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int g = 0; g < KP / 64; g++) {
                        sv[j][g] = on ? float(iscales[wr * (KI / 64) + k0 / 64 + g]) : 0.0f;
                        bv[j][g] = on ? float(ibiases[wr * (KI / 64) + k0 / 64 + g]) : 0.0f;
                    }
                }
                float2 C = float2(0.0f);
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NB; i++) {
                    const int g = i / 8;
                    const uint pr = xa[i];
                    float2 A = float2(
                        float(as_type<T>(ushort(pr & 0xffffu))), float(as_type<T>(ushort(pr >> 16))));
                    float2 B = float2(0.0f);
                    if (fn < 4) {
                        for (short j = 0; j < 2; j++) {
                            B[j] = float(static_cast<T>(sv[j][g] * float(wq[j][i]) + bv[j][g]));
                        }
                    }
                    mat_t Am, Bm, Cm, Dm;
                    reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
                    reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
                    reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
                    simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
                    C = reinterpret_cast<thread float2&>(Dm.thread_elements());
                }
                if (fn < 4) {
                    park[ip][fm * 4 + fn] = C[0];
                    park[ip][fm * 4 + fn + 1] = C[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const int r = row0 + lane / 4;
                if (r < M) {
                    float total = 0;
                    for (int p = 0; p < IP; p++) {
                        total += park[p][lane];
                    }
                    raw[r * 4 + lane % 4] = static_cast<T>(total);
                }
            }
        }
        """
}
