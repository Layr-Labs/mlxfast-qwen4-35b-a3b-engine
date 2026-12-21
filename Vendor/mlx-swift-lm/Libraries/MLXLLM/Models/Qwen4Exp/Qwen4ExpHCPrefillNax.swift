// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Hyper-connection prefill on the tensor units (Neural Accelerators): the up
// projection and the stream mix in one launch, after oMLX `hc_prefill_nax.py`
// (jundot/omlx, Apache-2.0). Where the mixer's canonical graph runs MLX's NAX
// quantized matmul for the up projection (`qmm_t_nax`, T >= 64 rows, below
// the Fusion tile's floor), this kernel repeats that matmul's arithmetic per
// output element (the weight dequantized as MLX does it, `T(float(scale) * q
// + float(bias))`; 16x32x16 tensor ops over 16-deep K slices in ascending
// order, accumulated in fp32 and rounded once to T) on column tiles that hold
// 16 hidden columns of all four streams. Its epilogue is `qwen4_hc_tail`'s:
// sigmoid of the rounded up value times the normed stream in T, MLX's
// col_reduce_small order, times 1/hc, so the [T, hc*H] gate never reaches
// memory and the outputs keep the canonical bits.
//
// The tile loop and the fragment helpers are transcribed from Apple MLX
// (`steel/gemm/nax.h`, `quantized_nax.h`; MIT, Copyright © 2023-2025 Apple
// Inc.) by way of oMLX. Kill: DARKBLOOM_QWEN4_HC_PREFILL_NAX=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum Qwen4ExpHCPrefillNaxInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    static func record() { lock.withLock { calls += 1 } }
    public static func snapshot() -> Int { lock.withLock { calls } }
}

enum Qwen4ExpHCPrefillNax {
    static let envFlag = "DARKBLOOM_QWEN4_HC_PREFILL_NAX"
    /// MLX takes its NAX qmm for the up projection from here on (below,
    /// qmv and the split-K variants serve the rows).
    static let minimumRows = 64

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard let raw = environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    /// Neural Accelerators (MLX's NAX probe: OS, architecture and build).
    static let available: Bool = {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return GPU.gemma4ExpertQMMDiagnostics().naxAvailable
        #else
        return false
        #endif
    }()

    /// The up bank when the canonical graph would run MLX's NAX qmm on
    /// `[tokens, rows]` activations; nil otherwise.
    static func bank(_ up: Linear, tokens: Int, rows: Int, hidden: Int, hcCount: Int)
        -> QuantizedLinear?
    {
        guard isEnabled(), available, hcCount == 4, tokens >= minimumRows,
            rows % 64 == 0, hidden % 16 == 0,
            let bank = up as? QuantizedLinear,
            ObjectIdentifier(type(of: bank)) == ObjectIdentifier(QuantizedLinear.self),
            bank.bias == nil, bank.mode == .affine, bank.groupSize == 64,
            [4, 5, 6, 8].contains(bank.bits), let biases = bank.biases,
            bank.weight.dtype == .uint32, bank.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16,
            bank.weight.shape == [hcCount * hidden, rows * bank.bits / 32],
            bank.scales.shape == [hcCount * hidden, rows / 64]
        else { return nil }
        // The Fusion tile serves this projection from its row floor on.
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: tokens, inputDim: rows, outputDim: hcCount * hidden, bits: bank.bits,
                groupSize: bank.groupSize)
        {
            return nil
        }
        return bank
    }

    /// Single-launch compiled `silu(x / 4)` for prefill HC down outputs
    /// (`hcCount == 4`), fusing `Divide` + `Sigmoid` + `Multiply` into one
    /// Metal elementwise pass (eliminates 80 launches + ~20 MB DRAM per
    /// 512-token prefill with identical bits). Kill:
    /// `DARKBLOOM_QWEN4_HC_PREFILL_SCALED_SILU=0`.
    static let scaledSiluEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PREFILL_SCALED_SILU"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let scaledSilu4Compiled: @Sendable ([MLXArray]) -> [MLXArray] = compile(
        shapeless: true
    ) { args in
        let scaled = args[0] / Float(4)
        return [scaled * sigmoid(scaled)]
    }

    static func scaledSilu(_ x: MLXArray, hcCount: Int) -> MLXArray {
        if scaledSiluEnabled, hcCount == 4 {
            return scaledSilu4Compiled([x])[0]
        }
        return silu(x / Float(hcCount))
    }

    private struct LaunchKey: Hashable {
        let dtype: DType
        let bits: Int
        let rows: Int
        let hidden: Int
        let inject: Bool
        let tokens: Int
        let stagedMode: Int
        var late = false
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private enum StagedMode { case off, race, force16k, force8k }

    private static let stagedRaceMode: StagedMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PREFILL_NAX_RACE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force8k" { return .force8k }
        // Prefer the checked 64-row staged store for full prompt sweeps.
        // An explicit "race" restores the comparison of both tile sizes.
        if raw == nil || raw == "force" || raw == "force16k" { return .force16k }
        if ["0", "false", "off", "no"].contains(raw ?? "") { return .off }
        return .race
    }()

    private static let stagedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PREFILL_STAGED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var stagedSelected = 0
    /// Staged store as `metal::fma(s, q, b)` (modes 3/4 = 16k/8k), used only where it bit-matches
    /// the reference; else modes 1/2. Kill: `DARKBLOOM_QWEN4_HC_UP_FMA=0`.
    private static let stagedFMAEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_FMA")
    /// The staged race drives its cold banks with one cache-warm activation probe.
    /// Kill: `DARKBLOOM_QWEN4_HC_UP_WARM_RACE=0` restores one cold probe per bank.
    private static let warmProbeRaceEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_WARM_RACE")

    /// Pre-decode immutable 8-bit prefill HC weights (`down`, `inject`, `up`)
    /// into resident BF16 at model load (0-ULP bit-checked + load-raced).
    /// Opt in with DARKBLOOM_QWEN4_HC_PREFILL_RESIDENT=1.
    /// A warm activation race can favor the larger expanded banks while
    /// a complete prompt sweep has to stream them from memory.
    static let residentEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PREFILL_RESIDENT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()

    static func residentMemoryFits(bytes: Int) -> Bool {
        let phys: Int = Int(ProcessInfo.processInfo.physicalMemory)
        let limit: Int = min(Memory.memoryLimit, phys)
        let headroom: Int = 16 << 30
        let needed: Int = Memory.activeMemory + bytes + headroom
        return needed < limit
    }

    static let w8PanelEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_PREFILL_W8_PANEL")

    private struct ResidentUpEntry {
        let bank: QuantizedLinear
        let bf16: MLXArray
        let w8Panel: Bool
    }
    nonisolated(unsafe) private static var residentUpTable: [ObjectIdentifier: ResidentUpEntry] = [:]

    private static func residentUpEntry(for up: QuantizedLinear) -> ResidentUpEntry? {
        launchLock.withLock {
            guard let entry = residentUpTable[ObjectIdentifier(up)], entry.bank === up else {
                return nil
            }
            return entry
        }
    }

    struct ResidentRaceAbort: Error {}

    /// BF16 normal noise times `scale`, in typed steps for older Swift compilers.
    static func residentProbe(_ shape: [Int], seed: UInt64, scale: Float) -> MLXArray {
        let key: MLXArray = MLXRandom.key(seed)
        let noise: MLXArray = MLXRandom.normal(shape, key: key)
        let scaled: MLXArray = noise * scale
        return scaled.asType(.bfloat16)
    }

    /// Warm both sides first, run `pairs` alternating A/B trials, take the
    /// minimum time for each side, and require at least 1% faster (`cutoff`).
    static func minRace(
        pairs: Int = 8, warmup: Int = 2, cutoff: Double = 0.99,
        run: (Bool) throws -> [MLXArray]
    ) throws -> (won: Bool, ratio: Double, minOldNs: UInt64, minNewNs: UInt64) {
        for _ in 0 ..< warmup {
            let a: [MLXArray] = try run(false)
            guard !a.isEmpty else { throw ResidentRaceAbort() }
            try checkedEval(a)
            let b: [MLXArray] = try run(true)
            guard !b.isEmpty else { throw ResidentRaceAbort() }
            try checkedEval(b)
        }
        var ratios: [Double] = []
        var minOld: UInt64 = UInt64.max
        var minNew: UInt64 = UInt64.max
        for p in 0 ..< pairs {
            var oldNs: UInt64 = 0
            var newNs: UInt64 = 0
            let order: [Bool] = (p & 1) == 0 ? [false, true] : [true, false]
            for alt in order {
                let t0: UInt64 = DispatchTime.now().uptimeNanoseconds
                let outs: [MLXArray] = try run(alt)
                guard !outs.isEmpty else { throw ResidentRaceAbort() }
                try checkedEval(outs)
                let dt: UInt64 = DispatchTime.now().uptimeNanoseconds &- t0
                if alt {
                    newNs = dt
                    if dt < minNew { minNew = dt }
                } else {
                    oldNs = dt
                    if dt < minOld { minOld = dt }
                }
            }
            guard oldNs > 0, newNs > 0 else { throw ResidentRaceAbort() }
            ratios.append(Double(newNs) / Double(oldNs))
        }
        guard !ratios.isEmpty, minOld > 0, minNew < UInt64.max else { return (false, 1.0, minOld, minNew) }
        let ratio: Double = Double(minNew) / Double(minOld)
        let upperMedian = ratios.sorted()[ratios.count / 2]
        return (ratio <= cutoff && upperMedian <= cutoff, ratio, minOld, minNew)
    }

    /// Expand an immutable 8-bit `groupSize=64` bank `[N, K/4]` uint32 into
    /// resident BF16 `[N, K]` using the exact `T(float(s)*float(byte)+float(b))`
    /// affine expression of `HcdLoad8` / `HcnStage8BCF`.
    static func expandBytesG64(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, rows n: Int, cols k: Int
    ) -> MLXArray? {
        let totalWords: Int = n * (k / 4)
        guard totalWords > 0, totalWords % 256 == 0 else { return nil }
        let out = expandBytesG64Kernel(
            [weight, scales, biases],
            template: [("T", DType.bfloat16)],
            grid: (totalWords, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[n, k]],
            outputDTypes: [.bfloat16])
        return out.first
    }

    private static func expandUpInterleaved(
        weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> MLXArray? {
        let totalWords: Int = 8192 * 64
        let out = expandUpInterleavedKernel(
            [weight, scales, biases],
            template: [("T", DType.bfloat16)],
            grid: (totalWords, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[8192, 256]],
            outputDTypes: [.bfloat16])
        guard let w = out.first else { return nil }
        // [tile, stream, row8, laneY_hi, laneY_lo, k16, laneX_hi, laneX_lo, k4]
        // Put each 16x16 fragment in SIMD order and the two 4-element
        // slices of a lane next to each other. One 16-byte read per stream.
        return contiguous(
            w.reshaped([128, 4, 2, 2, 4, 16, 2, 2, 4])
                .transposed(0, 5, 1, 3, 6, 4, 7, 2, 8)
        ).reshaped(8192, 256)
    }

    private static func packUpW8(
        weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> MLXArray? {
        packUpW8Kernel(
            [weight, scales, biases],
            template: [("T", DType.bfloat16)],
            grid: (32, 256 * 4, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[256, 4, 544]],
            outputDTypes: [.uint32]).first
    }

    private static func runDirectUp(
        _ act: MLXArray, wBF16: MLXArray, normed: MLXArray, injectRaw: MLXArray,
        tokens: Int, hidden: Int, w8Panel: Bool = false
    ) -> [MLXArray] {
        let gridX: Int = (hidden / 16) * 32
        let gridY: Int = (tokens + 15) / 16
        let tpl: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("R", 256), ("H", hidden), ("INJECT", true),
        ]
        return (w8Panel ? directUpW8Kernel : directUpKernel)(
            [
                act.reshaped([tokens, 256]),
                wBF16,
                normed.reshaped([tokens, 4 * hidden]),
                injectRaw.reshaped([tokens, 4]),
            ],
            template: tpl,
            grid: (gridX, gridY, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[1, tokens, hidden], [1, tokens, 4]],
            outputDTypes: [.bfloat16, .bfloat16])
    }

    /// Load-time pre-decode, 0-ULP bit check on every accepted row count
    /// (`320` and `512`), and cold multi-bank timing race (`>= 1%` faster).
    static func prepareResident(_ layers: [Qwen4ExpDecoderLayer]) {
        launchLock.withLock { residentUpTable = [:] }
        let wantBF16 = residentEnabled
        let wantW8 = !wantBF16 && w8PanelEnabled
        guard (wantBF16 || wantW8), isEnabled(), available, Qwen4ExpHCFused.isPrefillEnabled(),
            Device.defaultDevice().deviceType == .gpu
        else { return }

        var banks: [QuantizedLinear] = []
        banks.reserveCapacity(layers.count * 2)
        for layer in layers {
            for mixer in [layer.attnHyperConnection, layer.mlpHyperConnection] {
                guard mixer.useCombine, mixer.hcCount == 4, mixer.hcLowrank == 256,
                    mixer.hiddenSize == 2048,
                    let up = bank(
                        mixer.inputMixWeightUp, tokens: 512, rows: 256, hidden: 2048, hcCount: 4),
                    up.bits == 8, up.groupSize == 64, up.biases?.shape == up.scales.shape
                else { continue }
                banks.append(up)
            }
        }
        guard !banks.isEmpty else { return }

        let bankBytes: Int = wantW8 ? (256 * 4 * 544 * 4) : (8192 * 256 * 2)
        let acceptedCounts: [Int] = [320, 512]
        // Every bank: the prompt pass reads them all from memory, and a small
        // cohort would stay in the cache, which favours the larger BF16 copy.
        let raceCount: Int = banks.count

        var installed: [ObjectIdentifier: ResidentUpEntry] = [:]
        var raceSummary: String = "declined"
        let ok: Bool = (try? withError { fault -> Bool in
            // Prepare one fixed probe per accepted row count.
            var probes: [(tokens: Int, act: MLXArray, normed: MLXArray, raw: MLXArray)] = []
            for (idx, t) in acceptedCounts.enumerated() {
                let seed: UInt64 = UInt64(8480 + idx * 10)
                let a: MLXArray = residentProbe([1, t, 256], seed: seed, scale: 1.5)
                let xn: MLXArray = residentProbe([1, t, 8192], seed: seed + 1, scale: 1.5)
                let r: MLXArray = residentProbe([1, t, 4], seed: seed + 2, scale: 1.5)
                try checkedEval(a, xn, r)
                probes.append((t, a, xn, r))
            }

            func verifyBank(_ up: QuantizedLinear, _ wBF16: MLXArray, alsoPlain: Bool) throws -> Bool {
                for p in probes {
                    let got = runDirectUp(
                        p.act, wBF16: wBF16, normed: p.normed, injectRaw: p.raw,
                        tokens: p.tokens, hidden: 2048, w8Panel: wantW8)
                    let ref = upTailOutputs(
                        p.act, up: up, normed: p.normed, injectRaw: p.raw, hidden: 2048)
                    try fault.check()
                    guard got.count == 2, ref.count == 2 else { return false }
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(got + ref)
                    if !Qwen4ExpPrefillMoE.sameBits(got[0], ref[0])
                        || !Qwen4ExpPrefillMoE.sameBits(got[1], ref[1])
                    {
                        return false
                    }
                    if alsoPlain {
                        let refPlain = upTailOutputs(
                            p.act, up: up, normed: p.normed, injectRaw: p.raw, hidden: 2048,
                            stagedMode: 0, late: false)
                        try fault.check()
                        guard refPlain.count == 2 else { return false }
                        try checkedEval(refPlain)
                        if !Qwen4ExpPrefillMoE.sameBits(got[0], refPlain[0])
                            || !Qwen4ExpPrefillMoE.sameBits(got[1], refPlain[1])
                        {
                            return false
                        }
                    }
                }
                return true
            }

            // Decode and verify the race cohort first so a losing race frees everything.
            var raceBanks: [(QuantizedLinear, MLXArray)] = []
            raceBanks.reserveCapacity(raceCount)
            for idx in 0 ..< raceCount {
                let up = banks[idx]
                guard residentMemoryFits(bytes: bankBytes), let biases = up.biases,
                    let wBF16 = wantW8
                        ? packUpW8(weight: up.weight, scales: up.scales, biases: biases)
                        : expandUpInterleaved(weight: up.weight, scales: up.scales, biases: biases)
                else { break }
                try checkedEval(wBF16)
                try fault.check()
                // One mismatch means the kernel is not exact: install nothing.
                guard try verifyBank(up, wBF16, alsoPlain: idx == 0) else {
                    raceSummary = "bit-mismatch on bank \(idx)"
                    return false
                }
                raceBanks.append((up, wBF16))
            }
            guard !raceBanks.isEmpty else {
                raceSummary = "memory guard"
                return false
            }

            let p512 = probes[probes.count - 1]
            let r = try minRace(pairs: 8, warmup: 2, cutoff: 0.99) { alt in
                var outs: [MLXArray] = []
                outs.reserveCapacity(raceBanks.count * 2)
                for (up, wBF16) in raceBanks {
                    let pair: [MLXArray]
                    if alt {
                        pair = runDirectUp(
                            p512.act, wBF16: wBF16, normed: p512.normed, injectRaw: p512.raw,
                            tokens: 512, hidden: 2048, w8Panel: wantW8)
                    } else {
                        pair = upTailOutputs(
                            p512.act, up: up, normed: p512.normed, injectRaw: p512.raw,
                            hidden: 2048)
                    }
                    guard pair.count == 2 else { throw ResidentRaceAbort() }
                    outs.append(contentsOf: pair)
                }
                try fault.check()
                return outs
            }
            let oldUs: Double = Double(r.minOldNs) / 1e3
            let newUs: Double = Double(r.minNewNs) / 1e3
            raceSummary = String(
                format: "race min ratio=%.4f (old=%.0fus new=%.0fus across %d banks)",
                r.ratio, oldUs, newUs, raceBanks.count)
            guard r.won else { return false }

            for (up, wBF16) in raceBanks {
                installed[ObjectIdentifier(up)] = ResidentUpEntry(bank: up, bf16: wBF16, w8Panel: wantW8)
            }
            return !installed.isEmpty
        }) ?? false

        if ok {
            launchLock.withLock { residentUpTable = installed }
        }
        let count: Int = ok ? installed.count : 0
        FileHandle.standardError.write(
            Data("[qwen4-hc-up-tail] \(wantW8 ? "W8 panel" : "resident BF16") \(count)/\(banks.count) (\(raceSummary))\n".utf8))
    }

    /// Alternating multi-buffer cold race shared by prefill HC / QSA modules.
    static func coldRace(
        pairs: Int = 10, warmup: Int = 2, cutoff: Double = 0.985,
        run: (Bool) throws -> [MLXArray]
    ) throws -> (won: Bool, ratio: Double) {
        for _ in 0 ..< warmup {
            try checkedEval(try run(false))
            try checkedEval(try run(true))
        }
        var refNs: [UInt64] = []
        var altNs: [UInt64] = []
        refNs.reserveCapacity(pairs)
        altNs.reserveCapacity(pairs)
        for p in 0 ..< pairs {
            let order: [Bool] = (p & 1) == 0 ? [false, true] : [true, false]
            for alt in order {
                let t0 = DispatchTime.now().uptimeNanoseconds
                try checkedEval(try run(alt))
                let dt = DispatchTime.now().uptimeNanoseconds &- t0
                if alt { altNs.append(dt) } else { refNs.append(dt) }
            }
        }
        refNs.sort()
        altNs.sort()
        let refMed = Double(refNs[pairs / 2])
        let ratio = refMed > 0 ? Double(altNs[pairs / 2]) / refMed : 1.0
        return (ratio <= cutoff, ratio)
    }

    static func cloneBank(
        _ w: MLXArray, _ s: MLXArray, _ b: MLXArray, zeroU: MLXArray, zeroB: MLXArray
    ) throws -> (MLXArray, MLXArray, MLXArray) {
        let wc = w + zeroU
        let sc = s + zeroB
        let bc = b + zeroB
        try checkedEval(wc, sc, bc)
        return (wc, sc, bc)
    }

    /// LATE: the plain up-tail kernel with its normed-stream loads moved from
    /// before the up projection to after it. The same loads, products and sums;
    /// fewer registers live through the projection. M5 Max bench, 512 tokens:
    /// 58.5 -> 48.3 us. Checked at load against the plain kernel whatever the
    /// switch says. `DARKBLOOM_QWEN4_HC_UP_TAIL_LATE` -> `lateEnabled`, read per call.
    nonisolated(unsafe) static var lateEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UP_TAIL_LATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var lateVerified = false

    static func preCheckLate(_ mixer: Qwen4ExpGatedResidual?) {
        guard lateKernel != nil, Qwen4ExpHCFused.isPrefillEnabled(), let mixer,
            mixer.useCombine
        else { return }
        var lines = [String]()
        let ok = (try? withError { error -> Bool in
            for (i, tokens) in [512, 500, 64].enumerated() {
                guard
                    let up = bank(
                        mixer.inputMixWeightUp, tokens: tokens, rows: mixer.hcLowrank,
                        hidden: mixer.hiddenSize, hcCount: mixer.hcCount)
                else {
                    lines.append("\(tokens): no bank")
                    return false
                }
                func sample(_ width: Int, _ seed: UInt64) -> MLXArray {
                    MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed))
                        .asType(.bfloat16)
                }
                let act = sample(mixer.hcLowrank, UInt64(8500 + 3 * i))
                let normed = sample(mixer.hcCount * mixer.hiddenSize, UInt64(8501 + 3 * i))
                let raw = sample(mixer.hcCount, UInt64(8502 + 3 * i))
                for inject in [true, false] {
                    func run(_ late: Bool) -> [MLXArray] {
                        upTailOutputs(
                            act, up: up, normed: normed, injectRaw: inject ? raw : nil,
                            hidden: mixer.hiddenSize, stagedMode: 0, late: late)
                    }
                    let ref = run(false)
                    let got = run(true)
                    try error.check()
                    guard ref.count == 2, got.count == 2 else { return false }
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(ref, got)
                    let outputs = inject ? 2 : 1
                    for (a, b) in zip(ref.prefix(outputs), got.prefix(outputs)) {
                        guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16,
                            arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                                .item(Bool.self)
                        else {
                            lines.append("\(tokens) inject=\(inject): DIFFERENT")
                            return false
                        }
                    }
                    lines.append("\(tokens) inject=\(inject): same")
                }
            }
            return true
        }) ?? false
        launchLock.withLock { lateVerified = ok }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-hc-up-tail-late] load-time check against the plain kernel: "
                    + (ok ? "ok" : "failed, off") + "; " + lines.joined(separator: "; ")
                    + "; switch \(lateEnabled ? "on" : "off")\n").utf8))
    }

    /// Full 64-row decoder tiles (`r4_xor` BCF, 0 B spill: 16 KiB / 82 GPR & 8 KiB / 76 GPR).
    /// Bit-checks 0-ULP vs `late`, then cold-races across 16 cloned layers (`> 200 MB >> SLC`).
    static func preCheckStaged(_ mixer: Qwen4ExpGatedResidual?) {
        guard stagedEnabled, stagedRaceMode != .off, Qwen4ExpHCFused.isPrefillEnabled(),
            let mixer, mixer.useCombine, mixer.hcLowrank == 256, mixer.hiddenSize == 2048,
            let up = bank(
                mixer.inputMixWeightUp, tokens: 512, rows: mixer.hcLowrank,
                hidden: mixer.hiddenSize, hcCount: mixer.hcCount),
            up.bits == 8, up.biases?.shape == up.scales.shape
        else { return }
        let useLate = lateEnabled && lateKernel != nil
        var note = "mismatch"
        let picked: Int = (try? withError { error -> Int in
            func makeProbe(_ t: Int, _ sc: Float, _ seed: UInt64) -> (MLXArray, MLXArray, MLXArray) {
                ((MLXRandom.normal([1, t, mixer.hcLowrank], key: MLXRandom.key(seed)) * sc).asType(.bfloat16),
                 (MLXRandom.normal([1, t, mixer.hcCount * mixer.hiddenSize], key: MLXRandom.key(seed + 1)) * sc).asType(.bfloat16),
                 (MLXRandom.normal([1, t, mixer.hcCount], key: MLXRandom.key(seed + 2)) * sc).asType(.bfloat16))
            }
            func run(_ p: (MLXArray, MLXArray, MLXArray), _ mode: Int, _ ov: (MLXArray, MLXArray, MLXArray)? = nil) -> [MLXArray] {
                upTailOutputs(
                    p.0, up: up, normed: p.1, injectRaw: p.2, hidden: mixer.hiddenSize,
                    stagedMode: mode, late: mode == 0 && useLate, bankOverride: ov)
            }
            let withFMA = stagedFMAEnabled && stagedFMAKernel != nil
            var modeOK: [Bool] = [true, true, true, withFMA, withFMA]
            for spec in [(512, Float(1), UInt64(8400)), (512, Float(4), UInt64(8410)), (64, Float(1.5), UInt64(8420))] {
                let p = makeProbe(spec.0, spec.1, spec.2)
                let ref = run(p, 0)
                let modes = withFMA ? [1, 2, 3, 4] : [1, 2]
                let got = modes.map { run(p, $0) }
                try error.check()
                guard ref.count == 2, got.allSatisfy({ $0.count == 2 }) else { return 0 }
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(ref + got.flatMap { $0 })
                for (m, g) in zip(modes, got) {
                    for c in 0 ..< 2 where !arrayEqual(ref[c].view(dtype: .uint16), g[c].view(dtype: .uint16)).item(Bool.self) {
                        modeOK[m] = false
                    }
                }
            }
            // Per tile size: the fused-store variant where it bit-matches, else the plain store.
            let m16 = modeOK[3] ? 3 : 1, m8 = modeOK[4] ? 4 : 2
            let fmaNote = withFMA ? " fma16=\(modeOK[3] ? "ok" : "mismatch") fma8=\(modeOK[4] ? "ok" : "mismatch")" : " fma off"
            if stagedRaceMode == .force16k { note = modeOK[m16] ? "forced bcf16k" + fmaNote : "mismatch"; return modeOK[m16] ? m16 : 0 }
            if stagedRaceMode == .force8k { note = modeOK[m8] ? "forced bcf8k" + fmaNote : "mismatch"; return modeOK[m8] ? m8 : 0 }
            guard modeOK[m16] || modeOK[m8] else { return 0 }
            let coldCount = 16
            let zeroU = MLXArray(UInt32(0)), zeroB = MLXArray(Float(0)).asType(.bfloat16)
            try checkedEval(zeroU, zeroB)
            // Cold weight banks. With `warmProbeRaceEnabled`, one shared activation probe: in
            // prefill `qwen4_hc_norm` writes `normed` just before this kernel, so it is cache-warm
            // while `up.weight` is cold. Off: one cold probe per bank, as before.
            var coldBanks: [(MLXArray, MLXArray, MLXArray)] = [], coldProbes: [(MLXArray, MLXArray, MLXArray)] = []
            for idx in 0 ..< coldCount {
                coldBanks.append(try cloneBank(up.weight, up.scales, up.biases!, zeroU: zeroU, zeroB: zeroB))
                if !warmProbeRaceEnabled {
                    let p = makeProbe(512, idx % 2 == 1 ? 3.0 : 1.0, UInt64(8430 + idx * 3))
                    try checkedEval(p.0, p.1, p.2); coldProbes.append(p)
                }
            }
            if warmProbeRaceEnabled {
                let warmProbe = makeProbe(512, 1.0, UInt64(8430))
                try checkedEval(warmProbe.0, warmProbe.1, warmProbe.2)
                coldProbes = Array(repeating: warmProbe, count: coldCount)
            }
            func runCold(_ m: Int) -> [MLXArray] {
                var outs: [MLXArray] = []
                for idx in 0 ..< coldCount { outs.append(contentsOf: run(coldProbes[idx], m, coldBanks[idx])) }
                return outs
            }
            var best = 0
            var parts: [String] = []
            for (m, lbl) in [(m16, m16 == 3 ? "16k-fma" : "16k"), (m8, m8 == 4 ? "8k-fma" : "8k")] where modeOK[m] {
                let r = try coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in runCold(alt ? m : best) }
                parts.append(String(format: "%@=%.4f", lbl, r.ratio))
                if r.won { best = m }
            }
            try error.check()
            let lbl = [1: "bcf16k", 2: "bcf8k", 3: "bcf16k-fma", 4: "bcf8k-fma"][best] ?? (useLate ? "late" : "plain")
            note = "selected \(lbl) (cold16 warm-normed: \(parts.joined(separator: ", ")))" + fmaNote
            return best
        }) ?? 0
        var confirmed = picked
        if picked == 3, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_STAGE_PAIRS"),
            let race = compareStagedPairs(up)
        {
            note += String(format: " paired16k=%.4f", race.ratio)
            if race.won { confirmed = 5 }
        }
        launchLock.withLock { stagedSelected = confirmed }
        FileHandle.standardError.write(Data("[qwen4-hc-staged] load-time cold-check: \(note)\n".utf8))
    }

    /// Only try the alternate schedule after the fused, double-buffered
    /// store passed its usual checks. Its own probes and cost include
    /// distinct norm tensors and cold banks. Keep mode 3 on any failure.
    private static func compareStagedPairs(_ up: QuantizedLinear) -> (won: Bool, ratio: Double)? {
        guard pairedFMAKernel != nil, let biases = up.biases else { return nil }
        return try? withError { error -> (won: Bool, ratio: Double)? in
            typealias Triple = (MLXArray, MLXArray, MLXArray)
            let zeroU = MLXArray(UInt32(0)), zeroB = MLXArray(Float(0)).asType(.bfloat16)
            var probes: [(Triple, Triple)] = []
            for i in 0 ..< 8 {
                let seed = UInt64(9280 + 3 * i)
                let scale: Float = i.isMultiple(of: 2) ? 1 : 4
                let a = residentProbe([1, 512, 256], seed: seed, scale: scale)
                let x = residentProbe([1, 512, 8192], seed: seed + 1, scale: scale)
                let r = residentProbe([1, 512, 4], seed: seed + 2, scale: scale)
                try checkedEval(a, x, r)
                let bank = try cloneBank(up.weight, up.scales, biases, zeroU: zeroU, zeroB: zeroB)
                probes.append(((a, x, r), bank))
            }
            func run(_ usePairs: Bool) -> [MLXArray] {
                var result: [MLXArray] = []
                for (p, bank) in probes {
                    result.append(contentsOf: upTailOutputs(
                        p.0, up: up, normed: p.1, injectRaw: p.2, hidden: 2048,
                        stagedMode: usePairs ? 5 : 3, bankOverride: bank))
                }
                return result
            }
            let ref = run(false), alt = run(true)
            guard ref.count == 2 * probes.count, alt.count == ref.count else { return nil }
            try error.check()
            try checkedEval(ref + alt)
            for (a, b) in zip(ref, alt) {
                guard arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
                else { return nil }
            }
            let result = try minRace(pairs: 10, warmup: 2, cutoff: 0.985, run: run)
            try error.check()
            return (result.won, result.ratio)
        }
    }

    /// `(mixed, injection)` for `act` = silu(down / hc) `[1, T, rows]`, the
    /// normed streams `[1, T, hc*H]` and the raw inject rows `[1, T, hc]`
    /// (nil: ones, the final mixer's).
    static func upTail(
        _ act: MLXArray, up: QuantizedLinear, normed: MLXArray, injectRaw: MLXArray?, hidden: Int
    ) -> (MLXArray, MLXArray) {
        let outputs = upTailOutputs(
            act, up: up, normed: normed, injectRaw: injectRaw, hidden: hidden)
        Qwen4ExpHCPrefillNaxInvocation.record()
        let injection =
            injectRaw == nil ? MLXArray.ones([1, act.dim(1), 4], dtype: act.dtype) : outputs[1]
        return (outputs[0], injection)
    }

    private static func upTailOutputs(
        _ act: MLXArray, up: QuantizedLinear, normed: MLXArray, injectRaw: MLXArray?, hidden: Int,
        stagedMode probe: Int? = nil, late lateProbe: Bool? = nil,
        bankOverride: (MLXArray, MLXArray, MLXArray)? = nil
    ) -> [MLXArray] {
        let tokens = act.dim(1)
        let rows = act.dim(2)
        let hasInject = injectRaw != nil
        if probe == nil, lateProbe == nil, bankOverride == nil, (residentEnabled || w8PanelEnabled),
            hasInject, rows == 256, hidden == 2048,
            tokens == 512 || tokens == 320,
            act.dtype == .bfloat16, normed.dtype == .bfloat16, injectRaw?.dtype == .bfloat16,
            let entry = residentUpEntry(for: up), let raw = injectRaw
        {
            return runDirectUp(
                act, wBF16: entry.bf16, normed: normed, injectRaw: raw,
                tokens: tokens, hidden: hidden, w8Panel: entry.w8Panel)
        }
        let eligible = stagedEnabled && rows == 256 && hidden == 2048 && up.bits == 8
            && up.groupSize == 64 && tokens >= 64 && tokens.isMultiple(of: 64)
            && act.dtype == .bfloat16 && normed.dtype == .bfloat16 && injectRaw?.dtype == .bfloat16
            && up.biases?.shape == up.scales.shape
        let launch: MLXFast.MLXFastKernel.Launch = launchLock.withLock {
            let selected = probe ?? (eligible ? stagedSelected : 0)
            let sm = selected == 5 && tokens != 512 ? 3 : selected
            let late = sm == 0 && lateKernel != nil
                && (lateProbe ?? (lateEnabled && lateVerified))
            let key = LaunchKey(
                dtype: act.dtype, bits: up.bits, rows: rows, hidden: hidden,
                inject: hasInject, tokens: tokens, stagedMode: sm, late: late)
            if let cached = launchCache[key] { return cached }
            let baseTpl: [(String, any KernelTemplateArg)] = [
                ("T", act.dtype), ("BITS", up.bits), ("R", rows), ("H", hidden), ("INJECT", hasInject),
            ]
            let ordinary = sm >= 3 ? (stagedFMAKernel ?? stagedKernel) : stagedKernel
            let stagedFor = sm == 5 ? (pairedFMAKernel ?? ordinary) : ordinary
            let built = (sm != 0 ? stagedFor : (late ? lateKernel! : kernel)).prepare(
                template: sm != 0 ? baseTpl + [("DB", sm == 1 || sm == 3 || sm == 5)] : baseTpl,
                grid: ((hidden / 16) * 128, (tokens + 63) / 64, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, tokens, hidden], [1, tokens, 4]], outputDTypes: [act.dtype, act.dtype])
            if launchCache.count < 64 {
                launchCache[key] = built
            }
            return built
        }
        let bw = bankOverride?.0 ?? up.weight
        let bs = bankOverride?.1 ?? up.scales
        let bb = bankOverride?.2 ?? up.biases!
        return launch([
            act.reshaped([tokens, rows]), bw, bs, bb,
            normed.reshaped([tokens, 4 * hidden]),
            (injectRaw ?? normed).reshaped([tokens, -1]),
        ])
    }

    private static let expandBytesG64Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_expand_bytes_g64",
        inputNames: ["w", "s", "b"],
        outputNames: ["d"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint total = uint(w_shape[0]) * uint(w_shape[1]);
            if (i >= total) return;
            const float scale = float(s[i >> 4u]);
            const float bias = float(b[i >> 4u]);
            const uchar4 bytes = as_type<uchar4>(w[i]);
            device T* out = d + size_t(i) * 4u;
            out[0] = static_cast<T>(scale * float(bytes[0]) + bias);
            out[1] = static_cast<T>(scale * float(bytes[1]) + bias);
            out[2] = static_cast<T>(scale * float(bytes[2]) + bias);
            out[3] = static_cast<T>(scale * float(bytes[3]) + bias);
            """,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    // Pre-decode `[8192, 64]` uint32 (`[4*H, R]` bytes, H=2048, R=256) into
    // stream-interleaved `[H/16, 4, 16, R]` BF16 so all 4 streams of a 16-col
    // tile sit contiguously in one 32 KiB block (zero 1 MiB aliasing).
    private static let expandUpInterleavedKernel = MLXFast.metalKernel(
        name: "qwen4_hc_expand_up_bf16",
        inputNames: ["w", "s", "b"],
        outputNames: ["d"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= 8192u * 64u) return;
            const uint row = i >> 6u;
            const uint wc = i & 63u;
            const uint stream = row >> 11u;
            const uint col = row & 2047u;
            const uint hb = col >> 4u;
            const uint r16 = col & 15u;
            const uint dst_row = (hb * 4u + stream) * 16u + r16;
            const float scale = float(s[i >> 4u]);
            const float bias = float(b[i >> 4u]);
            const uchar4 bytes = as_type<uchar4>(w[i]);
            device T* out = d + size_t(dst_row) * 256u + size_t(wc) * 4u;
            out[0] = static_cast<T>(scale * float(bytes[0]) + bias);
            out[1] = static_cast<T>(scale * float(bytes[1]) + bias);
            out[2] = static_cast<T>(scale * float(bytes[2]) + bias);
            out[3] = static_cast<T>(scale * float(bytes[3]) + bias);
            """,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    // Direct resident-BF16 up+tail: 0 B TGP, 0 barriers, ~58 live 32-bit GPRs.
    private static let directUpKernel = MLXFast.metalKernel(
        name: "qwen4_hc_up_tail_nax_panel",
        inputNames: ["act", "w", "xn", "raw"],
        outputNames: ["mixed", "inj"],
        source: directUpSource,
        header: header,
        ensureRowContiguous: true)

    private static let packUpW8Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_up_pack_w8_panel",
        inputNames: ["w", "scales", "biases"],
        outputNames: ["panels"],
        source: #"""
            // Pack [4*2048, 256] Q8 g64 into [256, 4, 544] uint32 128B-aligned W8 panels.
            // n32 = htile*2 + half (half=0: streams 0,1; half=1: streams 2,3), kg in 0..3.
            constexpr uint KG = 4u;
            constexpr uint KW = 64u;
            const uint n32 = threadgroup_position_in_grid.y / KG;
            const uint kg = threadgroup_position_in_grid.y % KG;
            const uint htile = n32 >> 1u;
            const uint pair = n32 & 1u;
            const uint lane = thread_index_in_simdgroup;
            device uint32_t* dst = panels + (size_t(n32) * size_t(KG) + size_t(kg)) * 544u;
            const uint sb_stream = pair * 2u + (lane >> 4u);
            const uint sb_row = sb_stream * 2048u + htile * 16u + (lane & 15u);
            const size_t sb_idx = size_t(sb_row) * size_t(KG) + size_t(kg);
            dst[lane] = uint(as_type<ushort>(scales[sb_idx]))
                | (uint(as_type<ushort>(biases[sb_idx])) << 16u);
            const short2 co = hcn_frag_coord(ushort(lane));
            const uint kw_base = kg * 16u + (uint(co.x) >> 2u);
            _Pragma("clang loop unroll(full)")
            for (uint sub = 0u; sub < 2u; ++sub) {
              const uint st = pair * 2u + sub;
              const size_t r0 = size_t(st * 2048u + htile * 16u + uint(co.y)) * size_t(KW);
              const size_t r1 = size_t(st * 2048u + htile * 16u + uint(co.y) + 8u) * size_t(KW);
              *(device uint4*)(dst + 32u + sub * 128u + lane * 4u) = uint4(
                  w[r0 + kw_base + 0u], w[r1 + kw_base + 0u],
                  w[r0 + kw_base + 4u], w[r1 + kw_base + 4u]);
              *(device uint4*)(dst + 288u + sub * 128u + lane * 4u) = uint4(
                  w[r0 + kw_base + 8u], w[r1 + kw_base + 8u],
                  w[r0 + kw_base + 12u], w[r1 + kw_base + 12u]);
            }
            """#,
        header: header,
        ensureRowContiguous: true)

    private static let directUpW8Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_up_tail_nax_panel_w8",
        inputNames: ["act", "w", "xn", "raw"],
        outputNames: ["mixed", "inj"],
        source: #"""
            static_assert(R == 256 && H == 2048 && sizeof(T) == 2 && INJECT, "W8 panel HC up+tail");
            constexpr uint KG = 4u;
            const uint t = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const short2 fc = hcn_frag_coord(ushort(lane));
            const ushort l_r0 = ushort(fc.y), l_r1 = ushort(fc.y + 8);
            const ushort l_r2 = ushort(fc.y + 16), l_r3 = ushort(fc.y + 24);
            const int linear = int(threadgroup_position_in_grid.x) + int(threadgroup_position_in_grid.y) * (H / 16);
            const int span = 2 * (int(act_shape[0]) / 16);
            const int tg_x = linear / span * 2 + linear % 2;
            const int y = (linear % span / 2) * 16;
            const int h = tg_x * 16;
            const int m = y + int(sg) * 16;
            const device T* xa = act + size_t(m) * size_t(R);
            const uint n32_0 = uint(tg_x) * 2u;
            const uint n32_1 = n32_0 + 1u;
            auto unpack8 = [](uint2 pk, float s0, float b0, float s1, float b1) -> vec<T, 8> {
              const uchar4 q0 = as_type<uchar4>(pk.x);
              const uchar4 q1 = as_type<uchar4>(pk.y);
              return vec<T, 8>(
                  static_cast<T>(s0 * float(q0.x) + b0), static_cast<T>(s0 * float(q0.y) + b0),
                  static_cast<T>(s0 * float(q0.z) + b0), static_cast<T>(s0 * float(q0.w) + b0),
                  static_cast<T>(s1 * float(q1.x) + b1), static_cast<T>(s1 * float(q1.y) + b1),
                  static_cast<T>(s1 * float(q1.z) + b1), static_cast<T>(s1 * float(q1.w) + b1));
            };
            hcn_acc C[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
            #pragma clang loop unroll(disable)
            for (uint kg = 0u; kg < KG; ++kg) {
              const device uint32_t* gp0 = w + (size_t(n32_0) * size_t(KG) + size_t(kg)) * 544u;
              const device uint32_t* gp1 = w + (size_t(n32_1) * size_t(KG) + size_t(kg)) * 544u;
              const uint sb_a = gp0[lane], sb_b = gp1[lane];
              const ushort2 u0 = as_type<ushort2>(simd_shuffle(sb_a, l_r0));
              const ushort2 u1 = as_type<ushort2>(simd_shuffle(sb_a, l_r1));
              const ushort2 u2 = as_type<ushort2>(simd_shuffle(sb_a, l_r2));
              const ushort2 u3 = as_type<ushort2>(simd_shuffle(sb_a, l_r3));
              const ushort2 u4 = as_type<ushort2>(simd_shuffle(sb_b, l_r0));
              const ushort2 u5 = as_type<ushort2>(simd_shuffle(sb_b, l_r1));
              const ushort2 u6 = as_type<ushort2>(simd_shuffle(sb_b, l_r2));
              const ushort2 u7 = as_type<ushort2>(simd_shuffle(sb_b, l_r3));
              const float s0 = float(as_type<T>(u0.x)), b0 = float(as_type<T>(u0.y));
              const float s1 = float(as_type<T>(u1.x)), b1 = float(as_type<T>(u1.y));
              const float s2 = float(as_type<T>(u2.x)), b2 = float(as_type<T>(u2.y));
              const float s3 = float(as_type<T>(u3.x)), b3 = float(as_type<T>(u3.y));
              const float s4 = float(as_type<T>(u4.x)), b4 = float(as_type<T>(u4.y));
              const float s5 = float(as_type<T>(u5.x)), b5 = float(as_type<T>(u5.y));
              const float s6 = float(as_type<T>(u6.x)), b6 = float(as_type<T>(u6.y));
              const float s7 = float(as_type<T>(u7.x)), b7 = float(as_type<T>(u7.y));
              const uint4 p0 = *(const device uint4*)(gp0 + 32u + lane * 4u);
              const uint4 p1 = *(const device uint4*)(gp0 + 160u + lane * 4u);
              const uint4 p2 = *(const device uint4*)(gp1 + 32u + lane * 4u);
              const uint4 p3 = *(const device uint4*)(gp1 + 160u + lane * 4u);
              _Pragma("clang loop unroll(full)")
              for (int s = 0; s < 2; ++s) {
                const vec<T, 8> av = hcn_load_a<T, true>(xa + kg * 64u + uint(s) * 16u, R, fc, 16);
                hcn_mma<T>(C[0], C[1], av,
                    unpack8(s == 0 ? p0.xy : p0.zw, s0, b0, s1, b1),
                    unpack8(s == 0 ? p1.xy : p1.zw, s2, b2, s3, b3));
                hcn_mma<T>(C[2], C[3], av,
                    unpack8(s == 0 ? p2.xy : p2.zw, s4, b4, s5, b5),
                    unpack8(s == 0 ? p3.xy : p3.zw, s6, b6, s7, b7));
              }
              const uint4 q0 = *(const device uint4*)(gp0 + 288u + lane * 4u);
              const uint4 q1 = *(const device uint4*)(gp0 + 416u + lane * 4u);
              const uint4 q2 = *(const device uint4*)(gp1 + 288u + lane * 4u);
              const uint4 q3 = *(const device uint4*)(gp1 + 416u + lane * 4u);
              _Pragma("clang loop unroll(full)")
              for (int s = 0; s < 2; ++s) {
                const vec<T, 8> av = hcn_load_a<T, true>(xa + kg * 64u + 32u + uint(s) * 16u, R, fc, 16);
                hcn_mma<T>(C[0], C[1], av,
                    unpack8(s == 0 ? q0.xy : q0.zw, s0, b0, s1, b1),
                    unpack8(s == 0 ? q1.xy : q1.zw, s2, b2, s3, b3));
                hcn_mma<T>(C[2], C[3], av,
                    unpack8(s == 0 ? q2.xy : q2.zw, s4, b4, s5, b5),
                    unpack8(s == 0 ? q3.xy : q3.zw, s6, b6, s7, b7));
              }
            }
            _Pragma("clang loop unroll(full)")
            for (short r = 0; r < 2; r++) {
              const int outRow = m + int(fc.y) + int(r) * 8;
              const device T* xr = xn + size_t(outRow) * size_t(4 * H) + h + int(fc.x);
              vec<T, 4> total;
              _Pragma("clang loop unroll(full)")
              for (short s = 0; s < 4; s++) {
                const vec<T, 4> xq = *(const device vec<T, 4>*)(xr + s * H);
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; c++) {
                  T lifted = (hcn_sigmoid(static_cast<T>(C[s][r * 4 + c])) * xq[c]) + T(0);
                  total[c] = s == 0 ? lifted : lifted + total[c];
                }
              }
              vec<T, 4> out;
              _Pragma("clang loop unroll(full)")
              for (short c = 0; c < 4; c++) out[c] = total[c] * T(0.25f);
              *(device vec<T, 4>*)(mixed + size_t(outRow) * size_t(H) + h + int(fc.x)) = out;
            }
            if (tg_x == 0) {
              for (int i = int(t); i < 16 * 4; i += 32) {
                const size_t idx = size_t(y) * 4u + uint(i);
                inj[idx] = T(2.0f) * hcn_sigmoid(raw[idx] / T(4.0f));
              }
            }
            """#,
        header: header,
        ensureRowContiguous: true)

    private static let directUpSource = #"""
static_assert(R == 256 && H == 2048 && sizeof(T) == 2 && INJECT, "BF16 resident HC up+tail");
const uint t = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const short2 fc = hcn_frag_coord(ushort(thread_index_in_simdgroup));
// Walk two adjacent column tiles across all 16-row blocks.
const int linear = int(threadgroup_position_in_grid.x) + int(threadgroup_position_in_grid.y) * (H / 16);
const int span = 2*(int(act_shape[0])/16);
const int tg_x = linear / span * 2 + linear % 2;
const int y = (linear % span / 2) * 16;
const int h = tg_x * 16;
const int m = y + int(sg) * 16;
const device T* xa = act + size_t(m) * size_t(R);
const device vec<T,8>* wb = (const device vec<T,8>*)(w + size_t(tg_x)*size_t(64 * R)) + thread_index_in_simdgroup;
hcn_acc C[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
#pragma clang loop unroll_count(4)
for (int k = 0; k < R; k += 16) {
  const vec<T, 8> av = hcn_load_a<T, true>(xa + k, R, fc, 16);
  const device vec<T,8>* tile = wb + k * 8;
  const vec<T,8> b0 = tile[0], b1 = tile[32], b2 = tile[64], b3 = tile[96];
  hcn_mma<T>(C[0], C[1], av, b0, b1);
  hcn_mma<T>(C[2], C[3], av, b2, b3);
}
_Pragma("clang loop unroll(full)")
for (short r = 0; r < 2; r++) {
  const int outRow = m + int(fc.y) + int(r) * 8;
  const device T* xr = xn + size_t(outRow) * size_t(4 * H) + h + int(fc.x);
  vec<T, 4> total;
  _Pragma("clang loop unroll(full)")
  for (short s = 0; s < 4; s++) {
    const vec<T, 4> xq = *(const device vec<T, 4>*)(xr + s * H);
    _Pragma("clang loop unroll(full)")
    for (short c = 0; c < 4; c++) {
      T lifted = (hcn_sigmoid(static_cast<T>(C[s][r * 4 + c])) * xq[c]) + T(0);
      total[c] = s == 0 ? lifted : lifted + total[c];
    }
  }
  vec<T, 4> out;
  _Pragma("clang loop unroll(full)")
  for (short c = 0; c < 4; c++) out[c] = total[c] * T(0.25f);
  *(device vec<T, 4>*)(mixed + size_t(outRow) * size_t(H) + h + int(fc.x)) = out;
}
if (tg_x == 0) {
  for (int i = int(t); i < 16 * 4; i += 32) {
    const size_t idx = size_t(y) * 4u + uint(i);
    inj[idx] = T(2.0f) * hcn_sigmoid(raw[idx] / T(4.0f));
  }
}
"""#

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_hc_up_tail_nax",
        inputNames: ["act", "w", "scales", "biases", "xn", "raw"],
        outputNames: ["mixed", "inj"],
        source: source,
        // MLX appends the kernel's template line right after the header:
        // keep its trailing newline.
        header: header,
        ensureRowContiguous: true)

    // The plain kernel's text with the normed-stream loads after the up
    // projection; nil if the text no longer has the expected blocks.
    private static let lateKernel: MLXFast.MLXFastKernel? = {
        let loads = "        vec<T, 4> xq[2][2][2];"
        let gemm = "        hcn_acc C[2][2]"
        let tail = "        // qwen4_hc_tail per element"
        guard source.components(separatedBy: loads).count == 2,
            source.components(separatedBy: gemm).count == 2,
            source.components(separatedBy: tail).count == 2,
            let a = source.range(of: loads), let b = source.range(of: gemm),
            let c = source.range(of: tail), a.lowerBound < b.lowerBound,
            b.lowerBound < c.lowerBound
        else { return nil }
        let late =
            String(source[..<a.lowerBound]) + String(source[b.lowerBound ..< c.lowerBound])
            + String(source[a.lowerBound ..< b.lowerBound]) + String(source[c.lowerBound...])
        return MLXFast.metalKernel(
            name: "qwen4_hc_up_tail_nax_late",
            inputNames: ["act", "w", "scales", "biases", "xn", "raw"],
            outputNames: ["mixed", "inj"],
            source: late, header: header, ensureRowContiguous: true)
    }()

    private static let stagedKernel = MLXFast.metalKernel(
        name: "qwen4_hc_up_tail_nax_staged",
        inputNames: ["act", "w", "scales", "biases", "xn", "raw"],
        outputNames: ["mixed", "inj"],
        source: stagedSource, header: header + stagedHeader, ensureRowContiguous: true)

    // `stagedKernel` with the HcnStage8BCF store as fused multiply-adds; nil if the text moved.
    private static let stagedFMAKernel = makeStagedFMA(paired: false)
    private static let pairedFMAKernel = makeStagedFMA(paired: true)

    private static func makeStagedFMA(paired: Bool) -> MLXFast.MLXFastKernel? {
        let plain = """
                  v[0] = static_cast<T>(s * float(ev.x) + b); v[1] = static_cast<T>(s * float(od.x) + b);
                  v[2] = static_cast<T>(s * float(ev.y) + b); v[3] = static_cast<T>(s * float(od.y) + b);
                  v[4] = static_cast<T>(s * float(ev.z) + b); v[5] = static_cast<T>(s * float(od.z) + b);
                  v[6] = static_cast<T>(s * float(ev.w) + b); v[7] = static_cast<T>(s * float(od.w) + b);
            """
        let fused = """
                  v[0] = static_cast<T>(metal::fma(s, float(ev.x), b)); v[1] = static_cast<T>(metal::fma(s, float(od.x), b));
                  v[2] = static_cast<T>(metal::fma(s, float(ev.y), b)); v[3] = static_cast<T>(metal::fma(s, float(od.y), b));
                  v[4] = static_cast<T>(metal::fma(s, float(ev.z), b)); v[5] = static_cast<T>(metal::fma(s, float(od.z), b));
                  v[6] = static_cast<T>(metal::fma(s, float(ev.w), b)); v[7] = static_cast<T>(metal::fma(s, float(od.w), b));
            """
        guard stagedHeader.components(separatedBy: plain).count == 2 else { return nil }
        var source = stagedSource
        if paired {
            // Keep the four K=16 operations in order. Expose two of the
            // four staging rounds at a time, bounding code growth.
            let disabled = #"_Pragma("clang loop unroll(disable)")"#
            let inner = disabled + "\n  for (short s"
            guard source.components(separatedBy: disabled).count == 3,
                source.components(separatedBy: inner).count == 2
            else { return nil }
            source = source.replacingOccurrences(
                of: inner, with: #"_Pragma("clang loop unroll(full)")"# + "\n  for (short s"
            ).replacingOccurrences(of: disabled, with: #"_Pragma("clang loop unroll_count(2)")"#)
        }
        return MLXFast.metalKernel(
            name: paired ? "qwen4_hc_up_tail_nax_pairs" : "qwen4_hc_up_tail_nax_staged_fma",
            inputNames: ["act", "w", "scales", "biases", "xn", "raw"],
            outputNames: ["mixed", "inj"],
            source: source,
            header: header + stagedHeader.replacingOccurrences(of: plain, with: fused),
            ensureRowContiguous: true)
    }

    // Bank-conflict-free 4-panel `r4_xor` staging helpers (shared by HC / QSAIndexer).
    static let stagedHeader = #"""
struct HcnStage8BCF {
  uint32_t words[8]; float s, b;
  void fetch(const device uint32_t* src, float scale, float bias) thread {
    const packed_uint4 v0 = *(const device packed_uint4*)src;
    const packed_uint4 v1 = *(const device packed_uint4*)(src + 4);
    words[0]=v0.x; words[1]=v0.y; words[2]=v0.z; words[3]=v0.w;
    words[4]=v1.x; words[5]=v1.y; words[6]=v1.z; words[7]=v1.w;
    s = scale; b = bias;
  }
  template <typename T>
  void store(threadgroup T* dst, int off0, int off1) const thread {
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 4; i++) {
      const uint2 pw = uint2(words[2 * i], words[2 * i + 1]);
      const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      vec<T, 8> v;
      v[0] = static_cast<T>(s * float(ev.x) + b); v[1] = static_cast<T>(s * float(od.x) + b);
      v[2] = static_cast<T>(s * float(ev.y) + b); v[3] = static_cast<T>(s * float(od.y) + b);
      v[4] = static_cast<T>(s * float(ev.z) + b); v[5] = static_cast<T>(s * float(od.z) + b);
      v[6] = static_cast<T>(s * float(ev.w) + b); v[7] = static_cast<T>(s * float(od.w) + b);
      *(threadgroup vec<T, 8>*)(dst + (i >> 1) * 1024 + ((i & 1) ? off1 : off0)) = v;
    }
  }
};
inline int hcn_bcf_lane_off(short2 fc) {
  return (int(fc.y)>>2)*64 + (((int(fc.x)>>3)^(int(fc.y)>>2))&1)*32 + (int(fc.y)&3)*8 + (int(fc.x)&7);
}
template <typename T>
inline vec<T, 8> hcn_load_b_bcf(const threadgroup T* p) {
  const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p), u1 = *(const threadgroup vec<T, 4>*)(p + 128);
  return vec<T, 8>(u0[0], u0[1], u0[2], u0[3], u1[0], u1[1], u1[2], u1[3]);
}

"""#

    // DB=true: 16,384 B TGP, 82 GPR, 0 B spill; DB=false: 8,192 B TGP, 76 GPR, 0 B spill.
    private static let stagedSource = #"""
static_assert(BITS == 8 && R == 256 && sizeof(T) == 2 && INJECT, "W8 decoder tiles");
constexpr int tile = 64 * 64;
threadgroup T Ws[(DB ? 2 : 1) * tile];
const uint t = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const short2 fc = hcn_frag_coord(ushort(thread_index_in_simdgroup));
const int lane_off = hcn_bcf_lane_off(fc);
const int y = int(threadgroup_position_in_grid.y)*64, h = int(threadgroup_position_in_grid.x)*16;
const int m = y + int(sg)*16;
const device T* xa = act + size_t(m)*R;
const int bi = int(t)>>1, bj = int(t)&1, row = (bi>>4)*H + h + (bi&15), g = row*(R/64);
const device uint32_t* src = w + row*(R/4) + bj*8;
const int off0 = ((bi>>2)&1)*32, off1 = off0^32;
threadgroup T* dst = Ws + bj*2048 + (bi>>2)*64 + (bi&3)*8;
HcnStage8BCF loader;
loader.fetch(src, float(scales[g]), float(biases[g]));
if (DB) loader.store(dst, off0, off1);
hcn_acc C[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
_Pragma("clang loop unroll(disable)")
for (int step = 0; step < R/64; step++) {
  if (!DB) loader.store(dst, off0, off1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int next = step + 1;
  const bool more = next < R/64;
  if (more) loader.fetch(src + next*16, float(scales[g+next]), float(biases[g+next]));
  const threadgroup T* wcur = Ws + (DB ? (step&1)*tile : 0) + lane_off;
  _Pragma("clang loop unroll(disable)")
  for (short s = 0; s < 4; s++) {
    const vec<T, 8> av = hcn_load_a<T, true>(xa + step*64 + s*16, R, fc, 16);
    const threadgroup T* ps = wcur + s*1024;
    hcn_mma<T>(C[0], C[1], av, hcn_load_b_bcf<T>(ps), hcn_load_b_bcf<T>(ps+256));
    hcn_mma<T>(C[2], C[3], av, hcn_load_b_bcf<T>(ps+512), hcn_load_b_bcf<T>(ps+768));
  }
  if (more) {
    if (DB) loader.store(dst + (next&1)*tile, off0, off1);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
_Pragma("clang loop unroll(full)")
for (short r = 0; r < 2; r++) {
  const int outRow = m + fc.y + r*8;
  const device T* xr = xn + size_t(outRow)*(4*H) + h + fc.x;
  vec<T, 4> total;
  _Pragma("clang loop unroll(full)")
  for (short s = 0; s < 4; s++) {
    const vec<T, 4> xq = *(const device vec<T, 4>*)(xr + s*H);
    _Pragma("clang loop unroll(full)")
    for (short c = 0; c < 4; c++) {
      T lifted = (hcn_sigmoid(static_cast<T>(C[s][r*4+c])) * xq[c]) + T(0);
      total[c] = s == 0 ? lifted : lifted + total[c];
    }
  }
  vec<T, 4> out;
  _Pragma("clang loop unroll(full)")
  for (short c = 0; c < 4; c++) out[c] = total[c] * T(0.25f);
  *(device vec<T, 4>*)(mixed + size_t(outRow)*H + h + fc.x) = out;
}
if (threadgroup_position_in_grid.x == 0) {
  for (int i = int(t); i < 64*4; i += 128) {
    const size_t idx = size_t(y)*4 + i;
    inj[idx] = T(2.0f) * hcn_sigmoid(raw[idx] / T(4.0f));
  }
}
"""#

    static let header = #"""
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

        using namespace metal;

        // MLX quantized_nax.h packing in 8-bit words.
        template <int bits>
        inline constexpr short hcn_pack_factor() {
          return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 8 / bits);
        }

        template <int bits>
        inline constexpr short hcn_bytes_per_pack() {
          constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
          return power_of_2_bits ? 1 : (bits == 5 ? 5 : 3);
        }

        // A 64 x 64 weight tile per 64-deep K step (one quantization group):
        // thread t dequantizes NR packs of tile row t / 2.
        template <int bits>
        struct HcnLoader {
          static constant constexpr short PF = hcn_pack_factor<bits>();
          static constant constexpr short BPP = hcn_bytes_per_pack<bits>();
          static constant constexpr short BCP = 64 / PF;
          static constant constexpr short NR = BCP * 64 / 128;
          static_assert(NR * BPP % 4 == 0, "whole 32-bit words per loader thread");
        };

        inline uint hcn_byte(thread const uint32_t* wv, int k) {
          return (wv[k >> 2] >> ((k & 3) * 8)) & 0xffu;
        }

        // MLX's dequantize() expression on the same integers.
        template <typename T, int bits>
        inline void hcn_load_w(
            const device uint8_t* src, T scale, T bias, threadgroup T* dst) {
          using L = HcnLoader<bits>;
          constexpr int NW = L::NR * L::BPP / 4;
          const float s = float(scale);
          const float b = float(bias);
          uint32_t wv[NW];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < NW; i++) {
            wv[i] = ((const device uint32_t*)src)[i];
          }
          if (bits == 4) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NW; i++) {
              const uint w = wv[i];
              const half2 n0 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 n1 = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 n2 = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 n3 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              vec<T, 8> v;
              v[0] = static_cast<T>(s * float(n0.x) + b); v[1] = static_cast<T>(s * float(n1.x) + b);
              v[2] = static_cast<T>(s * float(n2.x) + b); v[3] = static_cast<T>(s * float(n3.x) + b);
              v[4] = static_cast<T>(s * float(n0.y) + b); v[5] = static_cast<T>(s * float(n1.y) + b);
              v[6] = static_cast<T>(s * float(n2.y) + b); v[7] = static_cast<T>(s * float(n3.y) + b);
              *(threadgroup vec<T, 8>*)(dst + 8 * i) = v;
            }
          } else if (bits == 8) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NW; i++) {
              const uint w = wv[i];
              const half2 ev = as_type<half2>((w & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
              const half2 od = as_type<half2>(((w >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
              vec<T, 4> v;
              v[0] = static_cast<T>(s * float(ev.x) + b); v[1] = static_cast<T>(s * float(od.x) + b);
              v[2] = static_cast<T>(s * float(ev.y) + b); v[3] = static_cast<T>(s * float(od.y) + b);
              *(threadgroup vec<T, 4>*)(dst + 4 * i) = v;
            }
          } else if (bits == 5) {
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < L::NR; p++) {
              const uint w0 = hcn_byte(wv, 5 * p);
              const uint w1 = hcn_byte(wv, 5 * p + 1);
              const uint w2 = hcn_byte(wv, 5 * p + 2);
              const uint w3 = hcn_byte(wv, 5 * p + 3);
              const uint w4 = hcn_byte(wv, 5 * p + 4);
              vec<T, 8> v;
              v[0] = static_cast<T>(float(w0 & 0x1f) * s + b);
              v[1] = static_cast<T>(float(((w0 & 0xe0) >> 5) + ((w1 & 0x3) << 3)) * s + b);
              v[2] = static_cast<T>(float((w1 & 0x7c) >> 2) * s + b);
              v[3] = static_cast<T>(float(((w1 & 0x80) >> 7) + ((w2 & 0xf) << 1)) * s + b);
              v[4] = static_cast<T>(float(((w2 & 0xf0) >> 4) + ((w3 & 0x1) << 4)) * s + b);
              v[5] = static_cast<T>(float((w3 & 0x3e) >> 1) * s + b);
              v[6] = static_cast<T>(float(((w3 & 0xc0) >> 6) + ((w4 & 0x7) << 2)) * s + b);
              v[7] = static_cast<T>(float((w4 & 0xf8) >> 3) * s + b);
              *(threadgroup vec<T, 8>*)(dst + 8 * p) = v;
            }
          } else if (bits == 6) {
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < L::NR; p++) {
              const uint w0 = hcn_byte(wv, 3 * p);
              const uint w1 = hcn_byte(wv, 3 * p + 1);
              const uint w2 = hcn_byte(wv, 3 * p + 2);
              vec<T, 4> v;
              v[0] = static_cast<T>(float(w0 & 0x3f) * s + b);
              v[1] = static_cast<T>(float(((w0 >> 6) & 0x03) + ((w1 & 0x0f) << 2)) * s + b);
              v[2] = static_cast<T>(float(((w1 >> 4) & 0x0f) + ((w2 & 0x03) << 4)) * s + b);
              v[3] = static_cast<T>(float((w2 >> 2) & 0x3f) * s + b);
              *(threadgroup vec<T, 4>*)(dst + 4 * p) = v;
            }
          }
        }

        // MLX steel/gemm/nax.h: 16x16 fragment coordinates and the 16x32x16
        // multiply-accumulate (BaseNAXFrag::mma).
        inline short2 hcn_frag_coord(ushort lane) {
          const short qid = short(lane >> 2);
          const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
          const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
          return short2(fn, fm);
        }

        typedef vec<float, 8> hcn_acc;

        template <typename T>
        inline void hcn_mma(
            thread hcn_acc& c0,
            thread hcn_acc& c1,
            thread const vec<T, 8>& a,
            thread const vec<T, 8>& b0,
            thread const vec<T, 8>& b1) {
          constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
              16, 32, 16, false, true, true,
              mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
          mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
          auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
          auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
          auto ct_c = gemm_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(ct_a)>,
              metal::remove_addrspace_t<decltype(ct_b)>,
              float>();
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            ct_a[i] = a[i];
          }
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            ct_b[i] = b0[i];
            ct_b[8 + i] = b1[i];
          }
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            ct_c[i] = c0[i];
            ct_c[8 + i] = c1[i];
          }
          gemm_op.run(ct_a, ct_b, ct_c);
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 8; i++) {
            c0[i] = ct_c[i];
            c1[i] = ct_c[8 + i];
          }
        }

        // An activation fragment (rows fm, fm + 8; columns fn .. fn + 3);
        // unless FULL, rows at or past `rows` read as zero.
        template <typename T, bool FULL>
        inline vec<T, 8> hcn_load_a(const device T* src, int ld, short2 fc, int rows) {
          vec<T, 8> v;
          _Pragma("clang loop unroll(full)")
          for (short r = 0; r < 2; r++) {
            const int row = fc.y + r * 8;
            vec<T, 4> q = vec<T, 4>(0);
            if (FULL || row < rows) {
              q = *(const device vec<T, 4>*)(src + row * ld + fc.x);
            }
            v[4 * r] = q[0];
            v[4 * r + 1] = q[1];
            v[4 * r + 2] = q[2];
            v[4 * r + 3] = q[3];
          }
          return v;
        }

        template <typename T, int LD>
        inline vec<T, 8> hcn_load_b(const threadgroup T* src, short2 fc) {
          vec<T, 8> v;
          _Pragma("clang loop unroll(full)")
          for (short r = 0; r < 2; r++) {
            const vec<T, 4> q =
                *(const threadgroup vec<T, 4>*)(src + (fc.y + r * 8) * LD + fc.x);
            v[4 * r] = q[0];
            v[4 * r + 1] = q[1];
            v[4 * r + 2] = q[2];
            v[4 * r + 3] = q[3];
          }
          return v;
        }

        // One 32x32 simdgroup tile: per 64-deep K step the weight tile is
        // dequantized between two barriers, then the four 16-deep slices run
        // in ascending K order.
        template <typename T, int bits, int BKP, bool FULL>
        inline void hcn_gemm(
            thread hcn_acc (&C)[2][2],
            const device T* xa,
            int K,
            const threadgroup T* wt,
            const device uint8_t* wsrc,
            const device T* ssrc,
            const device T* bsrc,
            threadgroup T* wdst,
            short2 fc,
            int rows) {
          using L = HcnLoader<bits>;
          for (int k = 0; k < K; k += 64) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hcn_load_w<T, bits>(wsrc + k * L::BPP / L::PF, ssrc[k / 64], bsrc[k / 64], wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(disable)")
            for (short kk1 = 0; kk1 < 64; kk1 += 32) {
              vec<T, 8> A[2][2];
              vec<T, 8> B[2][2];
              _Pragma("clang loop unroll(full)")
              for (short i = 0; i < 2; i++) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) {
                  A[i][j] = hcn_load_a<T, FULL>(
                      xa + (i * 16) * K + k + kk1 + j * 16, K, fc, rows - i * 16);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (short i = 0; i < 2; i++) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) {
                  B[i][j] = hcn_load_b<T, BKP>(wt + (i * 16) * BKP + kk1 + j * 16, fc);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (short mm = 0; mm < 2; mm++) {
                _Pragma("clang loop unroll(full)")
                for (short kk = 0; kk < 2; kk++) {
                  hcn_mma<T>(C[mm][0], C[mm][1], A[mm][kk], B[0][kk], B[1][kk]);
                }
              }
            }
          }
        }

        // MLX's Sigmoid functor on T.
        template <typename T>
        inline T hcn_sigmoid(T x) {
          auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
          return (x < 0) ? y : 1 - y;
        }

        """#

    // Threadgroup (column tile, row tile): 64 rows x the up rows
    // {s*H + h0 + j : s < 4, j < 16}. Simdgroups 2x2 of 32x32: column half
    // 0 holds streams 0 and 1, half 1 streams 2 and 3. The epilogue is
    // `qwen4_hc_tail`'s per element; half 0 hands its partial sum over.
    private static let source = #"""
                constexpr int BKP = 64 + 16 / sizeof(T);
                using L = HcnLoader<BITS>;
                constexpr int KW = R * L::BPP / L::PF;
                constexpr int KG = R / 64;
                constexpr int WIDTH = 4 * H;
                threadgroup T Ws[64 * BKP];
                threadgroup T half01[64 * 16];
                const int M = int(act_shape[0]);
                const uint t = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const ushort lane = ushort(thread_index_in_simdgroup);
                const int y_row = int(threadgroup_position_in_grid.y) * 64;
                const int h0 = int(threadgroup_position_in_grid.x) * 16;
                const int bi = (L::NR * int(t)) / L::BCP;
                const int bj = (L::NR * int(t)) % L::BCP;
                const int wrow = (bi / 16) * H + h0 + (bi % 16);
                const device uint8_t* wsrc =
                    (const device uint8_t*)w + (size_t)wrow * KW + bj * L::BPP;
                const device T* ssrc = scales + (size_t)wrow * KG;
                const device T* bsrc = biases + (size_t)wrow * KG;
                threadgroup T* wdst = Ws + bi * BKP + bj * L::PF;
                const short tm = 32 * short(sg / 2);
                const short tn = 32 * short(sg % 2);
                const short2 fc = hcn_frag_coord(lane);
                const int rows = M - (y_row + tm);
                const device T* xa = act + (size_t)(y_row + tm) * R;
                const int s0 = 2 * int(sg % 2);
                vec<T, 4> xq[2][2][2];
                for (short mm = 0; mm < 2; mm++) {
                    for (short r = 0; r < 2; r++) {
                        const int lr = mm * 16 + fc.y + r * 8;
                        const int row = lr < rows ? y_row + tm + lr : 0;
                        const device T* xr = xn + (size_t)row * WIDTH + h0 + fc.x;
                        for (short nn = 0; nn < 2; nn++) {
                            xq[mm][r][nn] = *(const device vec<T, 4>*)(xr + (s0 + nn) * H);
                        }
                    }
                }
                hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
                if (y_row + 64 <= M) {
                    hcn_gemm<T, BITS, BKP, true>(
                        C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
                } else {
                    hcn_gemm<T, BITS, BKP, false>(
                        C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
                }
                // qwen4_hc_tail per element: lifted_s = T(T(sigmoid(T(up_s))) * xn_s)
                // + 0; total = lifted_0, then lifted_s + total; mean = total * 1/4.
                T zero = T(0);
                T lifted[2][2][2][4];
                for (short mm = 0; mm < 2; mm++) {
                    for (short r = 0; r < 2; r++) {
                        for (short nn = 0; nn < 2; nn++) {
                            for (short c = 0; c < 4; c++) {
                                T up = static_cast<T>(C[mm][nn][r * 4 + c]);
                                T gate = hcn_sigmoid(up);
                                T product = gate * xq[mm][r][nn][c];
                                lifted[mm][r][nn][c] = product + zero;
                            }
                        }
                    }
                }
                if (s0 == 0) {
                    for (short mm = 0; mm < 2; mm++) {
                        for (short r = 0; r < 2; r++) {
                            const int lr = mm * 16 + fc.y + r * 8;
                            for (short c = 0; c < 4; c++) {
                                T total = lifted[mm][r][0][c];
                                total = lifted[mm][r][1][c] + total;
                                half01[(tm + lr) * 16 + fc.x + c] = total;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (s0 != 0) {
                    for (short mm = 0; mm < 2; mm++) {
                        for (short r = 0; r < 2; r++) {
                            const int lr = mm * 16 + fc.y + r * 8;
                            if (lr >= rows) continue;
                            device T* op = mixed + (size_t)(y_row + tm + lr) * H + h0 + fc.x;
                            for (short c = 0; c < 4; c++) {
                                T total = half01[(tm + lr) * 16 + fc.x + c];
                                total = lifted[mm][r][0][c] + total;
                                total = lifted[mm][r][1][c] + total;
                                op[c] = total * T(0.25f);
                            }
                        }
                    }
                }
                if (INJECT && threadgroup_position_in_grid.x == 0) {
                    for (int i = int(t); i < 64 * 4; i += 128) {
                        const int row = y_row + i / 4;
                        if (row >= M) continue;
                        const int r = i % 4;
                        T value = raw[(size_t)row * 4 + r];
                        T scaled = value / T(4.0f);
                        T gate = hcn_sigmoid(scaled);
                        inj[(size_t)row * 4 + r] = T(2.0f) * gate;
                    }
                }
        """#
}
