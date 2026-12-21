// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact 8-bit group-64 verify projections. The half conversion follows 77e17e24.
// Inspired by akki-rock05's dcdb138e, pair scale and bias in registers here
// so the original banks and their views remain the only source of weights.
// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpVerifyTile8: @unchecked Sendable {
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let shuffleEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8_SHUFFLE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Issue all row weight/factor loads before unpacking (`DARKBLOOM_QWEN4_VERIFY_TILE8_RF=0` restores interleaved loads).
    private static let readsFirstEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8_RF"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// VerifyFold8-style vectorized R=2 kernel for GDN `in_proj` (`K=2048, N=12352`)
    /// at `rows ∈ {2, 3}` (Pair 1 head rounds). Kill: `DARKBLOOM_QWEN4_GDN_W23_VEC=0`.
    private static let gdnW23VecEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_W23_VEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// VerifyFold8-style vectorized R=2 kernel for `K=4096, N=2048` (`gdn.out_proj`
    /// + `qsa.o_proj`, 40 layers/round on Pair 1) at `rows ∈ {2, 3}`.
    /// Env: `DARKBLOOM_QWEN4_VERIFY_TILE8_W23_OUT=0|force`.
    private static let outW23VecMode: (enabled: Bool, force: Bool) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8_W23_OUT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return (true, true) }
        return (!["0", "false", "no", "off"].contains(raw ?? ""), false)
    }()

    // Only the representative banks already visited by prepareTileSelfChecks.
    // The GDN input bank is private to Qwen35GatedDeltaNet. Do not rebuild it.
    final class Probes: @unchecked Sendable {
        private let lock = NSLock()
        private var banks = [QuantizedLinear]()

        func add(_ linear: QuantizedLinear) {
            lock.withLock { banks.append(linear) }
        }

        func matching(k: Int, n: Int) -> [QuantizedLinear] {
            lock.withLock { banks }.filter { packed($0, k: k, n: n) != nil }
        }
    }

    @TaskLocal static var probes: Probes?
    @TaskLocal static var window: Window?

    // A ticket applies only to the exact input of projectInputs(B:1,S:8).
    // If a non-fused or generic path runs instead, its outputs are discarded.
    final class PairTicket: @unchecked Sendable {
        let input: MLXArray
        let launch: MLXFast.MLXFastKernel.Launch
        /// The same launch reading the two windows where they are.
        let split: MLXFast.MLXFastKernel.Launch?
        let parts: (MLXArray, MLXArray)?
        var used = false
        init(
            _ input: MLXArray, _ launch: MLXFast.MLXFastKernel.Launch,
            split: MLXFast.MLXFastKernel.Launch? = nil, parts: (MLXArray, MLXArray)? = nil
        ) {
            self.input = input
            self.launch = launch
            self.split = split
            self.parts = parts
        }

        func apply(_ q: QuantizedLinear, _ x: MLXArray) -> MLXArray? {
            guard !used, x === input, x.dtype == .bfloat16, x.shape == [1, 8, 2048],
                let (w, scales, biases) = packed(q, k: 2048, n: 12_352)
            else { return nil }
            let outputs: [MLXArray]
            let sums = Qwen4ExpVerifyTile8.window?.inputSums.flatMap { $0.joined === launch ? $0 : nil }
            if let psb = Qwen4ExpVerifyTile8.window?.pairedInputSB,
                let sb = Qwen4ExpVerifyTile8.q8SB(forWeight: w, scales: scales, biases: biases, mode: psb.mode)
            {
                outputs = (psb.split != nil && parts != nil)
                    ? psb.split!([parts!.0, parts!.1, w, sb.0, sb.1])
                    : psb.joined([x, w, sb.0, sb.1])
            } else if let split, let parts {
                outputs = sums?.split(parts.0, parts.1, w, scales, biases)
                    ?? split([parts.0, parts.1, w, scales, biases])
            } else {
                outputs = sums.map { $0(x, w, scales, biases) } ?? launch([x, w, scales, biases])
            }
            guard outputs.count == 1, let y = checked(outputs[0], rows: 8, n: 12_352)
            else { return nil }
            used = true
            return y
        }
    }

    @TaskLocal static var pair: PairTicket?

    // At most seven prepared launches per model. Never retain weights or probes.
    private let lock = NSLock()
    private var generation: UInt = 0
    private var plan: (stream: StreamOrDevice, windows: [Int: Window])?

    // The caller has already checked exact QuantizedLinear type, affine, no bias.
    private static func packed(_ q: QuantizedLinear, k: Int, n: Int)
        -> (MLXArray, MLXArray, MLXArray)?
    {
        guard q.bits == 8, q.groupSize == 64, q.globalScale == nil,
            let biases = q.biases, biases.dtype == .bfloat16,
            biases.ndim == 2, biases.shape2 == (n, k / 64)
        else { return nil }
        let weight = q.weight
        let scales = q.scales
        guard weight.dtype == .uint32, weight.ndim == 2, weight.shape2 == (n, k / 4),
            scales.dtype == .bfloat16, scales.ndim == 2, scales.shape2 == (n, k / 64)
        else { return nil }
        return (weight, scales, biases)
    }

    private static func checked(_ y: MLXArray?, rows: Int, n: Int) -> MLXArray? {
        guard let y, y.ndim == 3, y.shape3 == (1, rows, n), y.dtype == .bfloat16
        else { return nil }
        return y
    }

    struct Window: Sendable {
        let rows: Int
        var pairedInput: MLXFast.MLXFastKernel.Launch? = nil
        /// Eight-row `K 4096, N 2048` launch (`pairOutput`), checked at load.
        var pairedOutput: MLXFast.MLXFastKernel.Launch? = nil
        /// Both with one input per window instead of a joined copy.
        var pairedInputSplit: MLXFast.MLXFastKernel.Launch? = nil
        var pairedOutputSplit: MLXFast.MLXFastKernel.Launch? = nil
        /// The four launches above with each token's lane sums written once
        /// (`PairSums`), checked at load against the launch in `joined`.
        var inputSums: PairSums? = nil
        var outputSums: PairSums? = nil
        var launches = [Int: MLXFast.MLXFastKernel.Launch]()
        var sbLaunches = [Int: (mode: Int, launch: MLXFast.MLXFastKernel.Launch)]()
        var pairedInputSB: (mode: Int, joined: MLXFast.MLXFastKernel.Launch, split: MLXFast.MLXFastKernel.Launch?)? = nil
        var pairedOutputSB: (mode: Int, joined: MLXFast.MLXFastKernel.Launch, split: MLXFast.MLXFastKernel.Launch?)? = nil

        func apply(
            _ q: QuantizedLinear, _ x: MLXArray,
            environment: [String: String] = Qwen4ExpEnvironment.snapshot
        ) -> MLXArray? {
            guard x.ndim == 3, x.dtype == .bfloat16 else { return nil }
            let (batch, width, k) = x.shape3
            let n = k == 2048 ? 12_352 : 2048
            guard batch == 1, width == rows, let launch = launches[k],
                Qwen4ExpAffineQMV.isEnabled(environment: environment),
                let (weight, scales, biases) = packed(q, k: k, n: n)
            else { return nil }
            let outputs: [MLXArray]
            if let sb = sbLaunches[k],
                let packedSB = Qwen4ExpVerifyTile8.q8SB(
                    forWeight: weight, scales: scales, biases: biases, mode: sb.mode)
            {
                outputs = sb.launch([x, weight, packedSB.0, packedSB.1])
            } else {
                outputs = launch([x, weight, scales, biases])
            }
            return outputs.count == 1 ? checked(outputs[0], rows: rows, n: n) : nil
        }
    }

    func window(rows: Int) -> Window? {
        guard let plan = lock.withLock({ plan }), plan.stream == .default else { return nil }
        return plan.windows[rows]
    }

    func withWindow<R>(_ tokens: MLXArray, _ body: () -> R) -> R {
        guard tokens.ndim == 2, tokens.dim(0) == 1, (2 ... 4).contains(tokens.dim(1)),
            let plan = lock.withLock({ plan }), let window = plan.windows[tokens.dim(1)],
            plan.stream == .default
        else { return Self.$window.withValue(nil, operation: body) }
        return Self.$window.withValue(window, operation: body)
    }

    func prepare(_ config: Qwen4ExpTextConfiguration, _ original: () -> Void) {
        // A later prepare, even one that disables the route, supersedes this one.
        let current = lock.withLock {
            plan = nil
            generation &+= 1
            return generation
        }
        guard Self.enabled, Qwen4ExpTileQMV.applies(modelType: config.modelType),
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            Device.defaultDevice().deviceType == .gpu,
            config.hiddenSize == 2048, config.linearNumKeyHeads == 16,
            config.linearNumValueHeads == 32, config.linearKeyHeadDim == 128,
            config.linearValueHeadDim == 128, config.attentionHeads == 16,
            config.kvHeads == 2, config.headDim == 256
        else { return Self.$probes.withValue(nil, operation: original) }
        let stream = StreamOrDevice.default
        let probes = Probes()
        Self.$probes.withValue(probes, operation: original)
        guard stream == .default, lock.withLock({ current == generation }) else { return }
        var windows = [Int: Window]()
        for (k, n) in [(2048, 12_352), (4096, 2048)] {
            guard let bank = Qwen4ExpTileR4.Bank.of(bits: 8, inputDim: k, outputDim: n),
                !Qwen4ExpTileR4.enabledBanks.contains(bank)
            else { continue }
            let banks = probes.matching(k: k, n: n)
            guard !banks.isEmpty else { continue }
            for rows in 2 ... 4 {
                guard rows < Qwen4ExpAffineQMM.tokenFloor(bits: 8),
                    let geometry = Qwen4ExpTileQMV.geometry(
                        rows: rows, inputDim: k, outputDim: n, bits: 8),
                    geometry.rowsPerSimdgroup == 2, geometry.rowsPerThreadgroup == rows,
                    let launch = Self.choose(banks, k: k, n: n, rows: rows)
                else { continue }
                windows[rows, default: Window(rows: rows)].launches[k] = launch
            }
        }
        if Qwen4ExpCopyPrefix.adjacentLayers > 0, Qwen4ExpCopyPrefix.enabledByEnvironment,
            Qwen4ExpTileQMV.enabledInProcess, !Qwen4ExpTileR4.enabledBanks.contains(.inproj),
            4 < Qwen4ExpAffineQMM.tokenFloor(bits: 8)
        {
            var four = windows[4] ?? Window(rows: 4)
            let inputs = probes.matching(k: 2048, n: 12_352)
            four.pairedInput = Self.qualifyPair(inputs, four: four)
            if four.pairedInput != nil, Self.pairOutputEnabled {
                four.pairedOutput = Self.qualifyPairOutput(
                    probes.matching(k: 4096, n: 2048), four: four)
            }
            if Self.pairSplitEnabled {
                if let joined = four.pairedInput {
                    four.pairedInputSplit = Self.qualifySplit(
                        inputs, joined: joined, k: 2048, n: 12_352)
                }
                if let joined = four.pairedOutput {
                    four.pairedOutputSplit = Self.qualifySplit(
                        probes.matching(k: 4096, n: 2048), joined: joined, k: 4096, n: 2048)
                }
            }
            if Self.pairRowsEnabled {
                if let joined = four.pairedInput,
                    let wide = Self.preferFourRows(
                        inputs, joined: joined, split: four.pairedInputSplit, k: 2048, n: 12_352)
                {
                    (four.pairedInput, four.pairedInputSplit) = (wide.joined, wide.split)
                }
                if let joined = four.pairedOutput,
                    let wide = Self.preferFourRows(
                        probes.matching(k: 4096, n: 2048), joined: joined,
                        split: four.pairedOutputSplit, k: 4096, n: 2048)
                {
                    (four.pairedOutput, four.pairedOutputSplit) = (wide.joined, wide.split)
                }
            }
            if Self.pairSumsEnabled {
                if let joined = four.pairedInput {
                    four.inputSums = Self.chooseSums(
                        inputs, joined: joined, split: four.pairedInputSplit, k: 2048, n: 12_352)
                }
                if let joined = four.pairedOutput {
                    let outputs = probes.matching(k: 4096, n: 2048)
                    four.outputSums = Self.chooseSums(
                        outputs, joined: joined, split: four.pairedOutputSplit, k: 4096, n: 2048)
                }
                let msg = "[qwen4-pair-q8-sums] eight-row q8 launches read lane sums from one launch: input=\(four.inputSums != nil) output=\(four.outputSums != nil) split=\(four.inputSums?.mainSplit != nil),\(four.outputSums?.mainSplit != nil)\n"
                FileHandle.standardError.write(Data(msg.utf8))
            }
            if four.pairedInput != nil { windows[4] = four }
            if Qwen4ExpCopyPrefix.logEnabled || Qwen4ExpCopyPrefix.checkEnabled {
                let msg = "[qwen4-pair] qualified=\(four.pairedInput != nil) output=\(four.pairedOutput != nil) split=\(four.pairedInputSplit != nil),\(four.pairedOutputSplit != nil) banks=\(inputs.count)\n"
                FileHandle.standardError.write(Data(msg.utf8))
            }
        }
        lock.withLock {
            if current == generation { plan = (stream, windows) }
        }
    }

    /// `DARKBLOOM_QWEN4_MTP_PAIR_OUTPUT=0` keeps one output projection per window.
    private static let pairOutputEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_OUTPUT")

    /// `DARKBLOOM_QWEN4_MTP_PAIR_SPLIT=0` joins the two windows in one buffer
    /// (a copy and a barrier) before each shared projection.
    static let pairSplitEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_SPLIT")

    /// `DARKBLOOM_QWEN4_FUSED_OUTPUT_SUMS=0` keeps the separate lane-sums launch for `outProj`.
    static let fusedOutputSumsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FUSED_OUTPUT_SUMS")

    /// One output projection (`K 4096, N 2048`) for two four-row windows, or
    /// nil where the eight-row launch was not qualified at load. `joined`:
    /// both windows where they already share one buffer. `precomputedSums`:
    /// exact `[4096]` float32 lane sums fused inside the producer kernel.
    static func pairOutput(
        _ linear: Linear, _ first: MLXArray, _ second: MLXArray,
        joined: MLXArray? = nil, sums precomputedSums: MLXArray? = nil
    ) -> (MLXArray, MLXArray)? {
        guard let launch = window?.pairedOutput, let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine,
            first.shape == [1, 4, 4096], second.shape == first.shape,
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            let (w, scales, biases) = packed(q, k: 4096, n: 2048)
        else { return nil }
        let outputs: [MLXArray]
        let sums = window?.outputSums.flatMap { $0.joined === launch ? $0 : nil }
        let psb = window?.pairedOutputSB
        let sb = psb.flatMap { q8SB(forWeight: w, scales: scales, biases: biases, mode: $0.mode) }
        if let psb, let sb, let joined, joined.shape == [1, 8, 4096], joined.dtype == .bfloat16 {
            outputs = psb.joined([joined, w, sb.0, sb.1])
        } else if let psb, let sb, let sp = psb.split {
            outputs = sp([first, second, w, sb.0, sb.1])
        } else if let joined, joined.shape == [1, 8, 4096], joined.dtype == .bfloat16 {
            if let sums, fusedOutputSumsEnabled, let precomputedSums,
                precomputedSums.shape == [4096], precomputedSums.dtype == .float32
            {
                outputs = sums(joined, precomputedSums: precomputedSums, w, scales, biases)
            } else {
                outputs = sums.map { $0(joined, w, scales, biases) }
                    ?? launch([joined, w, scales, biases])
            }
        } else if let split = window?.pairedOutputSplit {
            outputs = sums?.split(first, second, w, scales, biases)
                ?? split([first, second, w, scales, biases])
        } else {
            let both = concatenated([first, second], axis: 1)
            outputs = sums.map { $0(both, w, scales, biases) } ?? launch([both, w, scales, biases])
        }
        guard outputs.count == 1, let y = checked(outputs[0], rows: 8, n: 2048) else { return nil }
        return (y[0..., 0 ..< 4, 0...], y[0..., 4 ..< 8, 0...])
    }

    /// The eight-row launch with one input per window, where it gives the bits
    /// of the qualified joined one on every probe bank.
    private static func qualifySplit(
        _ banks: [QuantizedLinear], joined: MLXFast.MLXFastKernel.Launch, k: Int, n: Int
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard !banks.isEmpty, let splitKernel else { return nil }
        return try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
            let launch = splitKernel.prepare(
                template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", 8)],
                grid: (32, 2, n / 4), threadGroup: (32, 2, 1),
                outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                func probe(_ window: Int) -> MLXArray {
                    let key: MLXArray = MLXRandom.key(UInt64(0x5144_0A00 + i * 2 + window))
                    let noise: MLXArray = MLXRandom.normal([1, 4, k], key: key)
                    return (noise * factor).asType(.bfloat16)
                }
                let a = probe(0)
                let b = probe(1)
                for q in banks {
                    guard let (w, scales, biases) = packed(q, k: k, n: n) else { return nil }
                    let got = launch([a, b, w, scales, biases])
                    let want = joined([concatenated([a, b], axis: 1), w, scales, biases])
                    try fault.check()
                    guard got.count == 1, want.count == 1, got[0].shape == want[0].shape
                    else { return nil }
                    let same: MLXArray = all(
                        got[0].view(dtype: .uint16) .== want[0].view(dtype: .uint16))
                    try checkedEval([same])
                    try fault.check()
                    guard same.item(Bool.self) else { return nil }
                }
            }
            return launch
        }
    }

    private static func qualifyPairOutput(_ banks: [QuantizedLinear], four: Window)
        -> MLXFast.MLXFastKernel.Launch?
    {
        guard !banks.isEmpty, four.rows == 4 else { return nil }
        return try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
            let launch = kernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                ],
                grid: (32, 2, 512), threadGroup: (32, 2, 1),
                outputShapes: [[1, 8, 2048]], outputDTypes: [.bfloat16])
            try fault.check()
            var trial = four
            trial.pairedOutput = launch
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                let key: MLXArray = MLXRandom.key(UInt64(0x5144_0900 + i))
                let noise: MLXArray = MLXRandom.normal([1, 8, 4096], key: key)
                let x: MLXArray = (noise * factor).asType(.bfloat16)
                let a: MLXArray = contiguous(x[0..., 0 ..< 4, 0...])
                let b: MLXArray = contiguous(x[0..., 4 ..< 8, 0...])
                for q in banks {
                    let got = Self.$window.withValue(trial) { pairOutput(q, a, b) }
                    guard let got else { return nil }
                    let want = Self.$window.withValue(four) {
                        [
                            Qwen4ExpAffineQMM.apply(q, a, tile: true),
                            Qwen4ExpAffineQMM.apply(q, b, tile: true),
                        ]
                    }
                    try fault.check()
                    for (y, ref) in zip([got.0, got.1], want) {
                        guard ref.shape == y.shape, ref.dtype == y.dtype else { return nil }
                        let same: MLXArray = all(
                            y.view(dtype: .uint16) .== ref.view(dtype: .uint16))
                        try checkedEval([same])
                        try fault.check()
                        guard same.item(Bool.self) else { return nil }
                    }
                }
            }
            return launch
        }
    }

    // One TC=8 loop consumes both windows from the same packed weights.
    // Qualify against the two actual width-four routes, including the
    // selected shuffle/stock alternative, on the fused GDN bank at load.
    private static func qualifyPair(_ banks: [QuantizedLinear], four: Window)
        -> MLXFast.MLXFastKernel.Launch?
    {
        guard !banks.isEmpty, four.rows == 4 else { return nil }
        return try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
            let launch = kernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K_SIZE", 2048), ("N_SIZE", 12_352), ("TC", 8),
                ],
                grid: (32, 2, 3088), threadGroup: (32, 2, 1),
                outputShapes: [[1, 8, 12_352]], outputDTypes: [.bfloat16])
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                let x = (MLXRandom.normal(
                    [1, 8, 2048], key: MLXRandom.key(UInt64(0x5144_0800 + i)))
                    * factor).asType(.bfloat16)
                for q in banks {
                    guard let y = PairTicket(x, launch).apply(q, x) else { return nil }
                    let ref = Self.$window.withValue(four) {
                        concatenated([
                            Qwen4ExpAffineQMM.apply(q, x[0..., 0 ..< 4, 0...], tile: true),
                            Qwen4ExpAffineQMM.apply(q, x[0..., 4 ..< 8, 0...], tile: true),
                        ], axis: 1)
                    }
                    try fault.check()
                    guard ref.shape == y.shape, ref.dtype == y.dtype else { return nil }
                    let ok = all(y.view(dtype: .uint16) .== ref.view(dtype: .uint16))
                    try checkedEval([ok])
                    try fault.check()
                    guard ok.item(Bool.self) else { return nil }
                }
            }
            return launch
        }
    }

    // Compare every bit with both the one-row and current multi-row routes.
    // Time the prepared launch with its input checks, graph creation and
    // evaluation on the same banks, alternating GDN and QSA for the output.
    private static func choose(_ banks: [QuantizedLinear], k: Int, n: Int, rows: Int)
        -> MLXFast.MLXFastKernel.Launch?
    {
        try? withError { error -> MLXFast.MLXFastKernel.Launch? in
            let launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows)],
                grid: (32, 2, n / 4), threadGroup: (32, 2, 1),
                outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
            try error.check()
            let trial = Window(rows: rows, launches: [k: launch])
            let wantGDNVec = gdnW23VecEnabled && k == 2048 && n == 12_352 && (rows == 2 || rows == 3)
            let wantOutVec =
                outW23VecMode.enabled && k == 4096 && n == 2048 && (rows == 2 || rows == 3)
            var vecR2 = (wantGDNVec || wantOutVec) ? makeGDNW23Vec(k: k, n: n, rows: rows) : nil
            var shuffle = shuffleEnabled ? makeShuffle(k: k, n: n, rows: rows) : nil
            func stock(_ q: QuantizedLinear, _ x: MLXArray, tile: Bool) -> MLXArray? {
                guard let biases = q.biases else { return nil }
                let y = Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: q.weight, scales: q.scales, biases: biases,
                    bits: 8, groupSize: 64, tile: tile)
                return checked(y, rows: tile ? rows : 1, n: n)
            }

            var inputs = [MLXArray]()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                let x = (MLXRandom.normal(
                    [1, rows, k], key: MLXRandom.key(UInt64(0x5638_0000 + rows * 16 + i)))
                    * factor).asType(.bfloat16)
                try error.check()
                for q in banks {
                    guard let result = trial.apply(q, x), let reference = stock(q, x, tile: true)
                    else { return nil }
                    try error.check()
                    var singles = [MLXArray]()
                    for t in 0 ..< rows {
                        guard let y = stock(q, x[0..., t ..< t + 1, 0...], tile: false)
                        else { return nil }
                        try error.check()
                        singles.append(y)
                    }
                    let bits = result.view(dtype: .uint16)
                    let tileBits = reference.view(dtype: .uint16)
                    let rowBits = concatenated(singles, axis: 1).view(dtype: .uint16)
                    let sameTile = all(bits .== tileBits)
                    let sameRows = all(bits .== rowBits)
                    try error.check()
                    try checkedEval([sameTile, sameRows])
                    guard sameTile.item(Bool.self), sameRows.item(Bool.self) else { return nil }
                    if let candidate = vecR2 {
                        let passed = try? withError { probe -> Bool in
                            guard let y = candidate.apply(q, x) else { return false }
                            try probe.check()
                            let got = y.view(dtype: .uint16)
                            let matches = [bits, tileBits, rowBits].map { all(got .== $0) }
                            try probe.check()
                            try checkedEval(matches)
                            return matches.allSatisfy { $0.item(Bool.self) }
                        }
                        if passed != true { vecR2 = nil }
                    }
                    if let candidate = shuffle {
                        // Keep any failure local to this contender and width.
                        let passed = try? withError { probe -> Bool in
                            guard let y = candidate.apply(q, x) else { return false }
                            try probe.check()
                            let got = y.view(dtype: .uint16)
                            let matches = [bits, tileBits, rowBits].map { all(got .== $0) }
                            try probe.check()
                            try checkedEval(matches)
                            return matches.allSatisfy { $0.item(Bool.self) }
                        }
                        if passed != true { shuffle = nil }
                    }
                }
                inputs.append(x)
            }
            let label = "8-bit verify K=\(k) N=\(n) rows=\(rows)"
            func wins(_ candidate: Window, over baseline: Window?, _ name: String, _ probe: ErrorBox)
                throws -> Bool
            {
                try Qwen4ExpKernelChoice.preferAlternative(name, outputs: 1) { alternative, i in
                    let q = banks[i % banks.count]
                    let y: MLXArray?
                    if alternative {
                        y = candidate.apply(q, inputs[i])
                    } else if let baseline {
                        y = baseline.apply(q, inputs[i])
                    } else {
                        y = stock(q, inputs[i], tile: true)
                    }
                    try probe.check()
                    guard let y else { throw MLXError.caught("Invalid 8-bit verification probe") }
                    return [y]
                }
            }
            // An opt-in shape for two or three rows (`Qwen4ExpSmallRows`), never timed:
            // taken over whatever was chosen, on a bit match with the stock tile launch
            // on every probe.
            func finish(_ chosen: MLXFast.MLXFastKernel.Launch?) -> MLXFast.MLXFastKernel.Launch? {
                guard let shape = Qwen4ExpSmallRows.projectionShape(k: k, rows: rows) else {
                    return chosen
                }
                let option = Window(
                    rows: rows,
                    launches: [k: Qwen4ExpSmallRows.projection(k: k, n: n, rows: rows, shape: shape)])
                let same = Qwen4ExpSmallRows.passes {
                    for x in inputs {
                        for q in banks {
                            guard let y = option.apply(q, x), let want = stock(q, x, tile: true),
                                try Qwen4ExpSmallRows.same([y], [want])
                            else { return false }
                        }
                    }
                    return true
                }
                Qwen4ExpSmallRows.report("\(label) \(shape.rows)x\(shape.groups)", same)
                return same ? option.launches[k] : chosen
            }
            if wantGDNVec, let vecR2 {
                let useVec = (try? withError { probe -> Bool in
                    try wins(vecR2, over: nil, label + " vec_r2", probe)
                }) ?? false
                FileHandle.standardError.write(Data(
                    "[qwen4-verify-tile8] \(label) vec_r2: bit-exact, \(useVec ? "selected" : "kept fallback")\n"
                        .utf8))
                if useVec { return finish(vecR2.launches[k]) }
            }
            let faster = try wins(trial, over: nil, label, error)
            try error.check()
            var incumbent = faster ? launch : nil
            var incumbentWindow: Window? = faster ? trial : nil
            if let shuffle {
                // A narrow loss to stock does not remove W8 as an opponent.
                let won = try? withError { probe -> Bool in
                    for vsW8 in [faster, !faster] {
                        let name = label + (vsW8 ? " shuffle vs W8" : " shuffle vs stock")
                        guard try wins(shuffle, over: vsW8 ? trial : nil, name, probe)
                        else { return false }
                    }
                    return true
                }
                if won == true {
                    incumbent = shuffle.launches[k]
                    incumbentWindow = shuffle
                }
            }
            if wantOutVec, let vecR2 {
                let useVec: Bool
                if outW23VecMode.force {
                    useVec = true
                } else {
                    let baseWin = incumbentWindow
                    useVec = (try? withError { probe -> Bool in
                        try Qwen4ExpKernelChoice.preferAlternative(
                            label + " vec_r2 vs incumbent", outputs: 1,
                            trials: 16, cutoff: 0.99
                        ) { alternative, i in
                            let q = banks[i % banks.count]
                            let y: MLXArray?
                            if alternative {
                                y = vecR2.apply(q, inputs[i])
                            } else if let baseWin {
                                y = baseWin.apply(q, inputs[i])
                            } else {
                                y = stock(q, inputs[i], tile: true)
                            }
                            try probe.check()
                            guard let y else {
                                throw MLXError.caught("Invalid 8-bit verification probe")
                            }
                            return [y]
                        }
                    }) ?? false
                }
                let verdict =
                    useVec ? (outW23VecMode.force ? "forced" : "selected") : "kept incumbent"
                FileHandle.standardError.write(Data(
                    "[qwen4-verify-tile8] \(label) vec_r2: bit-exact, \(verdict)\n".utf8))
                if useVec { incumbent = vecR2.launches[k] }
            }
            return finish(incumbent)
        }
    }

    private static func makeGDNW23Vec(k: Int, n: Int, rows: Int) -> Window? {
        guard k % 2048 == 0, n % 4 == 0, rows == 2 || rows == 3 else { return nil }
        return try? withError { probe in
            let launch = gdnW23VecKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows),
                ],
                grid: (32, 2, n / 4), threadGroup: (32, 2, 1),
                outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
            try probe.check()
            return Window(rows: rows, launches: [k: launch])
        }
    }

    private static let gdnW23VecKernel = laneSummed(
        use: "v8", name: "qwen4_verify_q8_gdn_vec_r2", source: gdnW23VecSource, rows: "2",
        store: #"if \(lane == 0\) y\[t \* N_SIZE \+ row \+ r\] = T\(value\);"#,
        laneStore: """
            if (lane < uint(NV)) y[(lane / 2u) * N_SIZE + row + lane % 2u] = T(value);
            """)

    // VerifyFold8-style vectorized R=2 kernel for K % 2048 == 0 (GDN in_proj
    // K=2048/N=12352 and GDN+QSA out_proj K=4096/N=2048, TC=2|3):
    // 32-lane (scale, bias) strip preload + simd_shuffle, reads-first packed_uint2
    // weight loads, half4(uchar4) expansion, packed_ushort4 activation loads,
    // qwen4_lane_sum closing reduction (42-59 GPR, 0 B spill, 0 B TGP on g17s).
    private static let gdnW23VecSource = """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        static_assert(K_SIZE % 2048 == 0 && N_SIZE % 4 == 0, "whole strip tiles");
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.z * 4u + simdgroup_index_in_threadgroup * 2u;
        float result[TC][2] = {};
        #pragma clang loop unroll(disable)
        for (uint strip = 0u; strip < uint(K_SIZE); strip += 2048u) {
          uint factors[2];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const uint gi = (row + uint(r)) * (uint(K_SIZE) / 64u) + (strip >> 6u) + lane;
            factors[r] = as_type<uint>(ushort2(
                as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
          }
          #pragma clang loop unroll(disable)
          for (uint step = 0u; step < 8u; ++step) {
            const uint col = strip + step * 256u + lane * 8u;
            const ushort owner = ushort(step * 4u + (lane >> 3u));
            uint2 pw[2];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
              pw[r] = uint2(*(const device packed_uint2*)(
                  w + (row + uint(r)) * (uint(K_SIZE) / 4u) + (col >> 2u)));
            }
            half4 bytes[2][2];
            float s[2], b[2];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
              const half4 ev = as_type<half4>((pw[r] & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const half4 od = as_type<half4>(((pw[r] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
              bytes[r][0] = half4(ev.x, od.x, ev.y, od.y);
              bytes[r][1] = half4(ev.z, od.z, ev.w, od.w);
              const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
              s[r] = float(as_type<T>(sb.x));
              b[r] = float(as_type<T>(sb.y));
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              const device packed_ushort4* a =
                  (const device packed_ushort4*)(x + uint(t) * uint(K_SIZE) + col);
              float sum = 0.0f;
              float dots[2] = {};
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < 2; ++h) {
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                  sum += v[j];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 2; ++r) dots[r] += v[j] * float(bytes[r][h][j]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 2; ++r) {
                const float term = s[r] * dots[r] + sum * b[r];
                result[t][r] += term;
              }
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + row + r] = T(value);
          }
        }
        """

    private static func makeShuffle(k: Int, n: Int, rows: Int) -> Window? {
        try? withError { probe in
            // Reuse activations across three rows of the wide GDN bank.
            // Keep the smaller output bank at its original SIMD group count.
            let outputs = k == 2048 ? 3 : 2
            let span = 2 * outputs
            let launch = shuffleKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows),
                    ("ROWS", outputs),
                ],
                grid: (32, 2, (n + span - 1) / span), threadGroup: (32, 2, 1),
                outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
            try probe.check()
            return Window(rows: rows, launches: [k: launch])
        }
    }

    private static let shuffleKernel = laneSummed(
        use: "v8s", name: "qwen4_verify_q8_shuffle", source: shuffleSource, rows: "ROWS",
        store: #"if \(lane == 0 && base \+ r >= start\) y\[t \* N_SIZE \+ base \+ r\] = T\(value\);"#,
        laneStore: """
            if (lane < uint(NV)) {
                const uint t = lane / uint(ROWS);
                const uint r = lane % uint(ROWS);
                if (base + r >= start) y[t * N_SIZE + base + r] = T(value);
              }
            """)

    // A 2048-column strip has 32 groups. Each lane loads one exact BF16
    // pair per row. In each step, eight lanes need the same 32-bit word.
    // Slide the last strip of rows back into bounds and mask duplicate stores.
    private static let shuffleSource = """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        static_assert(K_SIZE % 2048 == 0 && N_SIZE >= ROWS, "whole factor strips");
        const uint lane = thread_index_in_simdgroup;
        const uint start = (threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup) * ROWS;
        const uint base = min(start, uint(N_SIZE - ROWS));
        float result[TC][ROWS] = {};
        for (uint strip = 0; strip < K_SIZE; strip += 2048) {
          uint factors[ROWS];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < ROWS; ++r) {
            const uint gi = (base + r) * (K_SIZE / 64) + strip / 64 + lane;
            factors[r] = as_type<uint>(ushort2(as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
          }
          for (uint step = 0; step < 8; ++step) {
            const uint col = strip + step * 256 + lane * 8;
            const ushort owner = ushort(step * 4 + lane / 8);
            half4 bytes[ROWS][2];
            float s[ROWS], b[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) {
              const uint wi = (base + r) * (K_SIZE / 4) + col / 4;
              const uint2 p = uint2(*(const device packed_uint2*)(w + wi));
              const half4 ev = as_type<half4>((p & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const half4 od = as_type<half4>(((p >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
              bytes[r][0] = half4(ev.x, od.x, ev.y, od.y);
              bytes[r][1] = half4(ev.z, od.z, ev.w, od.w);
              const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
              s[r] = float(as_type<T>(sb.x));
              b[r] = float(as_type<T>(sb.y));
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              const device packed_ushort4* a = (const device packed_ushort4*)(x + t * K_SIZE + col);
              float sum = 0.0f;
              float dots[ROWS] = {};
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < 2; ++h) {
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                  sum += v[j];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < ROWS; ++r) dots[r] += v[j] * float(bytes[r][h][j]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < ROWS; ++r) {
                const float term = s[r] * dots[r] + sum * b[r];
                result[t][r] += term;
              }
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < ROWS; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0 && base + r >= start) y[t * N_SIZE + base + r] = T(value);
          }
        }
        """

    private static let kernel = laneSummed(
        use: "v8", name: "qwen4_verify_q8_packed_load",
        source: readsFirstEnabled ? readsFirstSource : source, rows: "2",
        store: #"if \(lane == 0\) y\[t \* N_SIZE \+ row \+ r\] = T\(value\);"#,
        laneStore: """
            if (lane < uint(NV)) y[(lane / 2u) * N_SIZE + row + lane % 2u] = T(value);
            """)

    /// `DARKBLOOM_QWEN4_MTP_PAIR_ROWS=0` keeps two output rows per SIMD group
    /// in the shared eight-row projections.
    private static let pairRowsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_ROWS")

    /// The eight-row launches with four output rows per SIMD group, where they
    /// give the bits of the qualified joined launch on every probe bank and
    /// are faster. `split` is replaced only where there was one.
    private static func preferFourRows(
        _ banks: [QuantizedLinear], joined: MLXFast.MLXFastKernel.Launch,
        split: MLXFast.MLXFastKernel.Launch?, k: Int, n: Int
    ) -> (joined: MLXFast.MLXFastKernel.Launch, split: MLXFast.MLXFastKernel.Launch?)? {
        guard !banks.isEmpty else { return nil }
        return try? withError { fault -> (
            joined: MLXFast.MLXFastKernel.Launch, split: MLXFast.MLXFastKernel.Launch?
        )? in
            func prepare(_ kernel: MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel.Launch {
                kernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", 8)],
                    grid: (32, 1, n / 4), threadGroup: (32, 1, 1),
                    outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
            }
            let wide = prepare(fourRowKernel)
            let wideSplit = split == nil ? nil : prepare(fourRowSplitKernel)
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var inputs: [(a: MLXArray, b: MLXArray, both: MLXArray)] = []
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                func probe(_ window: Int) -> MLXArray {
                    let key: MLXArray = MLXRandom.key(UInt64(0x5144_0B00 + i * 2 + window))
                    let noise: MLXArray = MLXRandom.normal([1, 4, k], key: key)
                    return (noise * factor).asType(.bfloat16)
                }
                let a = probe(0)
                let b = probe(1)
                let both = concatenated([a, b], axis: 1)
                try checkedEval([a, b, both])
                inputs.append((a, b, both))
                for q in banks {
                    guard let (w, scales, biases) = packed(q, k: k, n: n) else { return nil }
                    let want = joined([both, w, scales, biases])
                    var got = wide([both, w, scales, biases])
                    if let wideSplit { got += wideSplit([a, b, w, scales, biases]) }
                    try fault.check()
                    guard want.count == 1, got.count == (wideSplit == nil ? 1 : 2) else { return nil }
                    let words: MLXArray = want[0].view(dtype: .uint16)
                    let same = got.map { all($0.view(dtype: .uint16) .== words) }
                    try checkedEval(same)
                    try fault.check()
                    guard same.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "8-bit pair K=\(k) N=\(n) four rows", outputs: 1
            ) { alternative, i in
                guard let (w, scales, biases) = packed(banks[i % banks.count], k: k, n: n)
                else { return [] }
                let x = inputs[i % inputs.count]
                let y: [MLXArray]
                if let split, let wideSplit {
                    y = (alternative ? wideSplit : split)([x.a, x.b, w, scales, biases])
                } else {
                    y = (alternative ? wide : joined)([x.both, w, scales, biases])
                }
                try fault.check()
                return y
            }
            return faster ? (wide, wideSplit) : nil
        }
    }

    private static let fourRowKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4", inputs: ["x"], token: "x + t * K_SIZE")
    private static let fourRowSplitKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_split", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE")

    /// `source` for eight tokens with four output rows in one SIMD group. Eight
    /// rows of activations make these launches arithmetic bound: each token's
    /// loads and its running sum now serve four output rows, not two. Every
    /// product, sum and reduction keeps its order.
    private static func fourRows(
        name: String, inputs: [String], token: String
    ) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: name, inputNames: inputs + ["w", "scales", "biases"], outputNames: ["y"],
            source: """
                static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                              "packed loads need only scalar alignment");
                static_assert(K_SIZE % 256 == 0 && N_SIZE % 4 == 0 && TC == 8, "whole tiles only");
                const uint lane = thread_index_in_simdgroup;
                const uint row = threadgroup_position_in_grid.z * 4;
                float result[TC][4] = {};
                for (uint k = 0; k < K_SIZE; k += 256) {
                  const uint col = k + lane * 8;
                  half4 lo[4], hi[4];
                  float s[4], b[4];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 4; ++r) {
                    const uint wi = (row + r) * (K_SIZE / 4) + col / 4;
                    const uint gi = (row + r) * (K_SIZE / 64) + col / 64;
                    const uint2 p = uint2(*(const device packed_uint2*)(w + wi));
                    const half4 ev = as_type<half4>((p & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    const half4 od = as_type<half4>(((p >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    lo[r] = half4(ev.x, od.x, ev.y, od.y);
                    hi[r] = half4(ev.z, od.z, ev.w, od.w);
                    s[r] = float(scales[gi]);
                    b[r] = float(biases[gi]);
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int t = 0; t < TC; ++t) {
                    const device packed_ushort4* a = (const device packed_ushort4*)(\(token) + col);
                    const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                    const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
                    float sum = 0.0f;
                    for (int j = 0; j < 4; ++j) sum += u[j];
                    for (int j = 0; j < 4; ++j) sum += v[j];
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < 4; ++r) {
                      float dot8 = 0.0f;
                      for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
                      for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
                      const float term = s[r] * dot8 + sum * b[r];
                      result[t][r] += term;
                    }
                  }
                }
                // Two rounds of sixteen closing sums (`Qwen4ExpLaneSums`).
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; ++h) {
                  float flat[16];
                  _Pragma("clang loop unroll(full)")
                  for (int i = 0; i < 16; ++i) flat[i] = result[h * 4 + i / 4][i % 4];
                  const float value = qwen4_lane_sum<16>(flat, lane);
                  if (lane < 16u) y[(uint(h) * 4u + lane / 4u) * N_SIZE + row + lane % 4u] = T(value);
                }
                """,
            header: Qwen4ExpLaneSums.header, ensureRowContiguous: true)
    }

    private static let readsFirstSource = source.replacingOccurrences(
        of: """
                  half4 lo[2], hi[2];
                  float s[2], b[2];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 2; ++r) {
                    const uint wi = (row + r) * (K_SIZE / 4) + col / 4;
                    const uint gi = (row + r) * (K_SIZE / 64) + col / 64;
                    const uint2 p = uint2(*(const device packed_uint2*)(w + wi));
                    const half4 ev = as_type<half4>((p & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    const half4 od = as_type<half4>(((p >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    lo[r] = half4(ev.x, od.x, ev.y, od.y);
                    hi[r] = half4(ev.z, od.z, ev.w, od.w);
                    s[r] = float(scales[gi]);
                    b[r] = float(biases[gi]);
                  }
        """,
        with: """
                  uint2 pw[2];
                  T sc_raw[2], bs_raw[2];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 2; ++r) {
                    const uint wi = (row + r) * (K_SIZE / 4) + col / 4;
                    const uint gi = (row + r) * (K_SIZE / 64) + col / 64;
                    pw[r] = uint2(*(const device packed_uint2*)(w + wi));
                    sc_raw[r] = scales[gi];
                    bs_raw[r] = biases[gi];
                  }
                  half4 lo[2], hi[2];
                  float s[2], b[2];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 2; ++r) {
                    const half4 ev = as_type<half4>((pw[r] & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    const half4 od = as_type<half4>(((pw[r] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    lo[r] = half4(ev.x, od.x, ev.y, od.y);
                    hi[r] = half4(ev.z, od.z, ev.w, od.w);
                    s[r] = float(sc_raw[r]);
                    b[r] = float(bs_raw[r]);
                  }
        """)

    /// `DARKBLOOM_QWEN4_MTP_PAIR_SUMS=0` keeps the running sum of each lane's
    /// eight activations in every SIMD group of the eight-row launches.
    private static let pairSumsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_SUMS")

    /// An eight-row launch whose sums of the eight activations under each lane
    /// (`sum` in `source`) come from one small launch, `sums[t * K_SIZE / 8 + c]`,
    /// instead of from every SIMD group. The sums are added in the same order,
    /// and every product, term and closing sum is unchanged.
    struct PairSums: Sendable {
        /// The qualified launch these give the bits of.
        let joined: MLXFast.MLXFastKernel.Launch
        let sums: MLXFast.MLXFastKernel.Launch
        let main: MLXFast.MLXFastKernel.Launch
        let sumsSplit: MLXFast.MLXFastKernel.Launch?
        let mainSplit: MLXFast.MLXFastKernel.Launch?

        func callAsFunction(
            _ x: MLXArray, _ w: MLXArray, _ scales: MLXArray, _ biases: MLXArray
        ) -> [MLXArray] {
            let s = sums([x])
            guard s.count == 1 else { return [] }
            return main([x, s[0], w, scales, biases])
        }

        func callAsFunction(
            _ x: MLXArray, precomputedSums: MLXArray,
            _ w: MLXArray, _ scales: MLXArray, _ biases: MLXArray
        ) -> [MLXArray] {
            main([x, precomputedSums, w, scales, biases])
        }

        /// Rows `0 ..< 4` from `a`, the others from `b`; nil without split launches.
        func split(
            _ a: MLXArray, _ b: MLXArray, _ w: MLXArray, _ scales: MLXArray, _ biases: MLXArray
        ) -> [MLXArray]? {
            guard let sumsSplit, let mainSplit else { return nil }
            let s = sumsSplit([a, b])
            guard s.count == 1 else { return [] }
            return mainSplit([a, b, s[0], w, scales, biases])
        }
    }

    private static func laneSumsSource(token: String) -> String {
        """
        const uint i = thread_position_in_grid.x;
        if (i >= uint(TC) * (K_SIZE / 8)) return;
        const uint t = i / (K_SIZE / 8), c = i % (K_SIZE / 8);
        const device packed_ushort4* a = (const device packed_ushort4*)(\(token) + c * 8);
        const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
        const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
        float sum = 0.0f;
        for (int j = 0; j < 4; ++j) sum += u[j];
        for (int j = 0; j < 4; ++j) sum += v[j];
        sums[i] = sum;
        """
    }

    private static let laneSumsKernel = MLXFast.metalKernel(
        name: "qwen4_verify_q8_pair_lane_sums", inputNames: ["x"], outputNames: ["sums"],
        source: laneSumsSource(token: "x + t * K_SIZE"), ensureRowContiguous: true)

    /// Reference 8-row K=4096 lane sums for load-time producer self-checks.
    static func referenceLaneSums(_ x: MLXArray) -> MLXArray? {
        guard x.shape == [1, 8, 4096], x.dtype == .bfloat16 else { return nil }
        let launch = laneSumsKernel.prepare(
            template: [("T", DType.bfloat16), ("K_SIZE", 4096), ("TC", 8)],
            grid: (4096, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[4096]], outputDTypes: [.float32])
        return launch([x]).first
    }
    private static let laneSumsSplitKernel = MLXFast.metalKernel(
        name: "qwen4_verify_q8_pair_lane_sums_split", inputNames: ["x", "x2"],
        outputNames: ["sums"],
        source: laneSumsSource(token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE"),
        ensureRowContiguous: true)

    /// `base` with its running lane sum read from `sums`, or nil where that
    /// sum is not found exactly once.
    private static func summed(_ base: String, name: String, inputs: [String])
        -> MLXFast.MLXFastKernel?
    {
        let sum =
            #"float sum = 0\.0f;\s*for \(int j = 0; j < 4; \+\+j\) sum \+= u\[j\];\s*"#
            + #"for \(int j = 0; j < 4; \+\+j\) sum \+= v\[j\];"#
        guard
            let text = Qwen4ExpLaneSums.replacingMatches(
                base, sum, "const float sum = sums[t * (K_SIZE / 8) + col / 8];", count: 1)
        else { return nil }
        return laneSummed(
            use: "v8", name: name, source: text, rows: "2",
            store: #"if \(lane == 0\) y\[t \* N_SIZE \+ row \+ r\] = T\(value\);"#,
            laneStore: """
                if (lane < uint(NV)) y[(lane / 2u) * N_SIZE + row + lane % 2u] = T(value);
                """,
            inputs: inputs)
    }

    private static let summedKernel = summed(
        readsFirstEnabled ? readsFirstSource : source, name: "qwen4_verify_q8_packed_load_summed",
        inputs: ["x", "sums"])
    private static let summedSplitKernel: MLXFast.MLXFastKernel? = {
        let row = "(x + t * K_SIZE + col)"
        let base = readsFirstEnabled ? readsFirstSource : source
        guard base.components(separatedBy: row).count == 2 else { return nil }
        return summed(
            base.replacingOccurrences(
                of: row, with: "((t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE + col)"),
            name: "qwen4_verify_q8_packed_load_split_summed", inputs: ["x", "x2", "sums"])
    }()

    /// Share each set of eight activations across three or four rows.
    /// Three rows can have a partial strip at the end. Four rows always
    /// fill the 32 lanes, with one output in each. Every shape must match
    /// the qualified joined kernel and the split kernel where available.
    private static func tileSummed(
        name: String, inputs: [String], token: String, rows: Int
    ) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: name, inputNames: inputs + ["sums", "w", "scales", "biases"],
            outputNames: ["y"],
            source: """
                static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                              "packed loads need only scalar alignment");
                constexpr int R = \(rows);
                static_assert(K_SIZE % 256 == 0 && TC == 8 && N_SIZE >= R, "whole strips, eight tokens");
                static_assert(R == 3 || (R == 4 && N_SIZE % 8 == 0), "three rows or full tiles");
                const uint lane = thread_index_in_simdgroup;
                const uint start =
                    (threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup) * R;
                if (start >= uint(N_SIZE)) return;
                const uint base = min(start, uint(N_SIZE - R));
                float result[TC][R] = {};
                for (uint k = 0; k < K_SIZE; k += 256) {
                  const uint col = k + lane * 8;
                  uint2 pw[R];
                  T sc_raw[R], bs_raw[R];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < R; ++r) {
                    const uint wi = (base + r) * (K_SIZE / 4) + col / 4;
                    const uint gi = (base + r) * (K_SIZE / 64) + col / 64;
                    pw[r] = uint2(*(const device packed_uint2*)(w + wi));
                    sc_raw[r] = scales[gi];
                    bs_raw[r] = biases[gi];
                  }
                  half4 lo[R], hi[R];
                  float s[R], b[R];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < R; ++r) {
                    const half4 ev = as_type<half4>((pw[r] & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    const half4 od = as_type<half4>(((pw[r] >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    lo[r] = half4(ev.x, od.x, ev.y, od.y);
                    hi[r] = half4(ev.z, od.z, ev.w, od.w);
                    s[r] = float(sc_raw[r]);
                    b[r] = float(bs_raw[r]);
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int t = 0; t < TC; ++t) {
                    const device packed_ushort4* a =
                        (const device packed_ushort4*)(\(token) + col);
                    const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                    const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
                    const float sum = sums[t * (K_SIZE / 8) + col / 8];
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < R; ++r) {
                      float dot8 = 0.0f;
                      for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
                      for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
                      const float term = s[r] * dot8 + sum * b[r];
                      result[t][r] += term;
                    }
                  }
                }
                if constexpr (R == 4) {
                  float flat[32];
                  _Pragma("clang loop unroll(full)")
                  for (int i = 0; i < 32; ++i) flat[i] = result[i / 4][i % 4];
                  const float value = qwen4_lane_sum<32>(flat, lane);
                  y[(lane / 4u) * uint(N_SIZE) + base + lane % 4u] = T(value);
                } else {
                  // Twenty-four closing sums in two rounds (`Qwen4ExpLaneSums`): lane i
                  // of the first round keeps value i, lane i of the second value 16 + i.
                  {
                    float flat[16];
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 16; ++i) flat[i] = result[i / 3][i % 3];
                    const float value = qwen4_lane_sum<16>(flat, lane);
                    if (lane < 16u) {
                      const uint t = lane / 3u, r = lane % 3u;
                      if (base + r >= start) y[t * uint(N_SIZE) + base + r] = T(value);
                    }
                  }
                  {
                    float rest[8];
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 8; ++i) rest[i] = result[(16 + i) / 3][(16 + i) % 3];
                    const float value = qwen4_lane_sum<8>(rest, lane);
                    if (lane < 8u) {
                      const uint t = (16u + lane) / 3u, r = (16u + lane) % 3u;
                      if (base + r >= start) y[t * uint(N_SIZE) + base + r] = T(value);
                    }
                  }
                }
                """,
            header: Qwen4ExpLaneSums.header, ensureRowContiguous: true)
    }

    private static let summedKernel3 = tileSummed(
        name: "qwen4_verify_q8_packed_load_summed_r3", inputs: ["x"], token: "x + t * K_SIZE", rows: 3)
    private static let summedSplitKernel3 = tileSummed(
        name: "qwen4_verify_q8_packed_load_split_summed_r3", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE", rows: 3)

    private static let summedKernel4 = tileSummed(
        name: "qwen4_verify_q8_packed_load_summed_r4", inputs: ["x"], token: "x + t * K_SIZE", rows: 4)
    private static let summedSplitKernel4 = tileSummed(
        name: "qwen4_verify_q8_packed_load_split_summed_r4", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE", rows: 4)

    /// Two rows are a useful alternative on some machines. Compare
    /// input and output independently, using their normal data layouts.
    /// An explicit row setting retains the original fixed choice.
    private static func chooseSums(
        _ banks: [QuantizedLinear], joined: MLXFast.MLXFastKernel.Launch,
        split: MLXFast.MLXFastKernel.Launch?, k: Int, n: Int
    ) -> PairSums? {
        func plan(_ r: Int) -> PairSums? {
            qualifySums(banks, joined: joined, split: split, k: k, n: n, rows: r)
        }
        let preferred = Qwen4ExpMagicDecodeExt.pairSumsRows
        guard var best = plan(preferred) else { return preferred == 3 ? plan(2) : nil }
        guard Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_SUMS_ROWS"] == nil,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_SUMS_RACE"),
            banks.count >= 6
        else { return best }
        do {
            return try withError { fault -> PairSums in
                let a = MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(k + 704))).asType(.bfloat16)
                let b = MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(k + 926))).asType(.bfloat16)
                let x = concatenated([a, b], axis: 1)
                guard let sums = best.sums([x]).first else { return best }
                try checkedEval([a, b, x, sums])
                var weights = [(MLXArray, MLXArray, MLXArray)]()
                for i in 0 ..< 6 {
                    let q = banks[i * banks.count / 6]
                    guard let packed = packed(q, k: k, n: n) else { return best }
                    weights.append(packed)
                }
                for rows in [2, 4] where rows != preferred {
                    guard let candidate = plan(rows) else { continue }
                    let current = best
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "pair sums K=\(k) N=\(n) rows=\(rows)", outputs: 2,
                        timeGraphConstruction: false, trials: 24, cutoff: 0.98
                    ) { useCandidate, sample in
                        let p = useCandidate ? candidate : current
                        var outputs = [MLXArray]()
                        for i in 0 ..< 2 {
                            let (w, sc, bs) = weights[2 * sample + i]
                            if k == 2048, let y = p.split(a, b, w, sc, bs) {
                                outputs += y
                            } else if k == 4096, fusedOutputSumsEnabled {
                                outputs += p(x, precomputedSums: sums, w, sc, bs)
                            } else {
                                outputs += p(x, w, sc, bs)
                            }
                        }
                        return outputs
                    }
                    try fault.check()
                    if faster { best = candidate }
                }
                return best
            }
        } catch { return best }
    }

    /// The summed launches for one shape where they give the bits of `joined`
    /// (and of a split launch where there is one) on every probe bank.
    private static func qualifySums(
        _ banks: [QuantizedLinear], joined: MLXFast.MLXFastKernel.Launch,
        split: MLXFast.MLXFastKernel.Launch?, k: Int, n: Int, rows: Int = 2
    ) -> PairSums? {
        guard rows != 4 || n % 8 == 0 else { return nil }
        let mainKernel = rows == 4 ? summedKernel4 : (rows == 3 ? summedKernel3 : summedKernel)
        guard !banks.isEmpty, let mainKernel else { return nil }
        let splitKernel = rows == 4 ? summedSplitKernel4 : (rows == 3 ? summedSplitKernel3 : summedSplitKernel)
        let mainSplitKernel = split == nil ? nil : splitKernel
        guard split == nil || mainSplitKernel != nil else { return nil }
        let qualified = try? withError { fault -> PairSums? in
            func sums(_ kernel: MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel.Launch {
                kernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("TC", 8)],
                    grid: (k, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[k]], outputDTypes: [.float32])
            }
            func main(_ kernel: MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel.Launch {
                kernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", 8)],
                    grid: (32, 2, (n + 2 * rows - 1) / (2 * rows)), threadGroup: (32, 2, 1),
                    outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
            }
            let plan = PairSums(
                joined: joined, sums: sums(laneSumsKernel), main: main(mainKernel),
                sumsSplit: mainSplitKernel == nil ? nil : sums(laneSumsSplitKernel),
                mainSplit: mainSplitKernel.map(main))
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                func probe(_ window: Int) -> MLXArray {
                    let key: MLXArray = MLXRandom.key(UInt64(0x5144_0C00 + i * 2 + window))
                    let noise: MLXArray = MLXRandom.normal([1, 4, k], key: key)
                    return (noise * factor).asType(.bfloat16)
                }
                let a = probe(0)
                let b = probe(1)
                let both = concatenated([a, b], axis: 1)
                try checkedEval([a, b, both])
                for q in banks {
                    guard let (w, scales, biases) = packed(q, k: k, n: n) else { return nil }
                    let want = joined([both, w, scales, biases])
                    var got = plan(both, w, scales, biases)
                    if split != nil {
                        guard let y = plan.split(a, b, w, scales, biases) else { return nil }
                        got += y
                    }
                    try fault.check()
                    guard want.count == 1, got.count == (split == nil ? 1 : 2) else { return nil }
                    let words: MLXArray = want[0].view(dtype: .uint16)
                    let same = got.map { all($0.view(dtype: .uint16) .== words) }
                    try checkedEval(same)
                    try fault.check()
                    guard same.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                }
            }
            return plan
        }
        if rows == 3 {
            let verdict = qualified == nil ? "DIFFERENT or failed: kept two rows" : "bit-exact, qualified"
            FileHandle.standardError.write(
                Data("[qwen4-pair-q8-sums-rows3] K=\(k) N=\(n): \(verdict)\n".utf8))
        }
        return qualified
    }

    /// `kernel` reading rows `0 ..< TC / 2` from `x` and the others from `x2`.
    private static let splitKernel: MLXFast.MLXFastKernel? = {
        let row = "(x + t * K_SIZE + col)"
        let base = readsFirstEnabled ? readsFirstSource : source
        guard base.components(separatedBy: row).count == 2 else { return nil }
        return laneSummed(
            use: "v8", name: "qwen4_verify_q8_packed_load_split",
            source: base.replacingOccurrences(
                of: row, with: "((t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE + col)"),
            rows: "2",
            store: #"if \(lane == 0\) y\[t \* N_SIZE \+ row \+ r\] = T\(value\);"#,
            laneStore: """
                if (lane < uint(NV)) y[(lane / 2u) * N_SIZE + row + lane % 2u] = T(value);
                """,
            inputs: ["x", "x2"])
    }()

    /// The launch with its `TC x rows` closing sums taken by
    /// `Qwen4ExpLaneSums` (`DARKBLOOM_QWEN4_LANE_SUMS`): lane i < TC x rows
    /// receives sum i and stores it (lane 0 stored all of them). The same
    /// bits; `choose` compares every output with the stock and one-row routes
    /// at load. `source` unchanged where the closing loop is not found once.
    private static func laneSummed(
        use: String, name: String, source: String, rows: String, store: String, laneStore: String,
        inputs: [String] = ["x"]
    ) -> MLXFast.MLXFastKernel {
        let loop =
            #"_Pragma\("clang loop unroll\(full\)"\)\s*for \(int t = 0; t < TC; \+\+t\) \{\s*"#
            + #"_Pragma\("clang loop unroll\(full\)"\)\s*for \(int r = 0; r < "#
            + NSRegularExpression.escapedPattern(for: rows)
            + #"; \+\+r\) \{\s*const float value = simd_sum\(result\[t\]\[r\]\);\s*"#
            + store + #"\s*\}\s*\}"#
        let summed = Qwen4ExpLaneSums.on(use)
            ? Qwen4ExpLaneSums.replacingMatches(
                source, loop,
                """
                {
                  constexpr int NV = TC * \(rows);
                  constexpr int NP = NV <= 2 ? 2 : (NV <= 4 ? 4 : (NV <= 8 ? 8 : 16));
                  static_assert(NV <= 16, "lane sums: at most 16 values");
                  float flat[NP];
                  _Pragma("clang loop unroll(full)")
                  for (int i = 0; i < NP; ++i) flat[i] = i < NV ? result[i / \(rows)][i % \(rows)] : 0.0f;
                  const float value = qwen4_lane_sum<NP>(flat, lane);
                  \(laneStore)
                }
                """, count: 1) : nil
        if Qwen4ExpLaneSums.on(use) { Qwen4ExpLaneSums.report(name, applied: summed != nil) }
        return MLXFast.metalKernel(
            name: name, inputNames: inputs + ["w", "scales", "biases"], outputNames: ["y"],
            source: summed ?? source, header: summed == nil ? "" : Qwen4ExpLaneSums.header,
            ensureRowContiguous: true)
    }

    // Keep the two weight fragments live and consume one token at a time.
    // Packed vectors allow views at any native element offset. An unsigned
    // byte fits exactly in half. All multiply-adds and reductions stay float.
    private static let source = """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        static_assert(K_SIZE % 256 == 0 && N_SIZE % 4 == 0, "whole tiles only");
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.z * 4 + simdgroup_index_in_threadgroup * 2;
        float result[TC][2] = {};
        for (uint k = 0; k < K_SIZE; k += 256) {
          const uint col = k + lane * 8;
          half4 lo[2], hi[2];
          float s[2], b[2];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const uint wi = (row + r) * (K_SIZE / 4) + col / 4;
            const uint gi = (row + r) * (K_SIZE / 64) + col / 64;
            const uint2 p = uint2(*(const device packed_uint2*)(w + wi));
            const half4 ev = as_type<half4>((p & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const half4 od = as_type<half4>(((p >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
            lo[r] = half4(ev.x, od.x, ev.y, od.y);
            hi[r] = half4(ev.z, od.z, ev.w, od.w);
            s[r] = float(scales[gi]);
            b[r] = float(biases[gi]);
          }
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device packed_ushort4* a = (const device packed_ushort4*)(x + t * K_SIZE + col);
            const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
            const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) sum += u[j];
            for (int j = 0; j < 4; ++j) sum += v[j];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
              float dot8 = 0.0f;
              for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
              for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
              const float term = s[r] * dot8 + sum * b[r];
              result[t][r] += term;
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + row + r] = T(value);
          }
        }
        """
}

// MARK: - Pair-1 only (r<=4) lossless Q8 scale/bias compression (inter uint32 & Qwen4ExpSB20Interleaved)
// Keeps r8 (P2/P3), pairedInput, pairedOutput, PairAttention, and LayerSubmission 100% untouched.
// Env: `DARKBLOOM_QWEN4_Q8_SB_PACK=0|race|inter|sb20` (default `race`).
extension Qwen4ExpVerifyTile8 {
    static let q8SBMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_SB_PACK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "no", "off"].contains(r) { return "off" }
        return r == "inter" ? "inter" : (["sb20", "force", "1", "true", "on", "yes"].contains(r) ? "sb20" : "race")
    }()
    /// `DARKBLOOM_QWEN4_Q8_SB_OUT_SB20=1`: `sb20` may win an output projection again.
    private static let outputSB20Off: Bool = !["1", "true", "yes", "on"].contains(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_SB_OUT_SB20"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "")
    private struct Q8SBEntry: @unchecked Sendable {
        let w: MLXArray; let s: MLXArray; let b: MLXArray
        var inter: MLXArray?; var sb20: MLXArray?; var meta: MLXArray?
    }
    /// The joined eight-row launches' packed-scale forms, raced at load:
    /// opt-in (`DARKBLOOM_QWEN4_Q8_SB_R8=1`), the dense form serves otherwise.
    private static let sbR8Race: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_Q8_SB_R8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()
    private static let sbLock = NSLock()
    nonisolated(unsafe) private static var sbEntries = [ObjectIdentifier: Q8SBEntry]()
    nonisolated(unsafe) private static let dummyMeta: MLXArray = {
        let a = MLXArray.zeros([8], dtype: .uint32); eval(a); return a
    }()
    static func q8SB(forWeight w: MLXArray, scales s: MLXArray, biases b: MLXArray, mode: Int) -> (MLXArray, MLXArray)? {
        sbLock.withLock {
            guard let e = sbEntries[ObjectIdentifier(w)], e.w === w, e.s === s, e.b === b else { return nil }
            return mode == 1 ? e.inter.map { ($0, dummyMeta) } : (mode == 2 ? e.sb20.flatMap { v in e.meta.map { (v, $0) } } : nil)
        }
    }
    /// 0-ULP Metal header (`SBM=1`: inter uint32, `SBM=2`: `Qwen4ExpSB20Interleaved`), `r<=4` only (`<=63 GPR`, `0 B` spill/TGP on `g17s`).
    static let q8SBHeader = Qwen4ExpLaneSums.header + "\n" + Qwen4ExpSB20Interleaved.decodeHeader + """
template<typename T,int K,int TC,int R,int SBM>
inline void q8_sb20i_r4(const device T* x,const device uint* w,const device uint* sb,const device uint* mt,device T* y,uint ns,uint start,uint lane){
  static_assert(alignof(packed_uint2)==4&&alignof(packed_ushort4)==2&&K%2048==0&&TC<=4,"align");
  if(start>=ns)return;
  const uint base=min(start,ns-uint(R));
  constexpr uint G=uint(K)/64u,W20=(uint(K)/512u)*5u;
  const uint lut=(SBM==2)?mt[lane]:0u;
  float res[TC][R]={};
  #pragma clang loop unroll(disable)
  for(uint st=0u;st<uint(K);st+=2048u){
    uint fac[R];
    _Pragma("clang loop unroll(full)") for(int r=0;r<R;++r)
      fac[r]=(SBM==1)?sb[(base+uint(r))*G+(st>>6u)+lane]:(lane<20u?sb[(base+uint(r))*W20+((st>>9u)*5u)+lane]:0u);
    #pragma clang loop unroll(disable)
    for(uint sp=0u;sp<8u;++sp){
      const uint col=st+sp*256u+lane*8u;const ushort own=ushort(sp*4u+(lane>>3u));
      _Pragma("clang loop unroll(full)") for(int r=0;r<R;++r){
        float sr,br;
        if(SBM==1){const ushort2 p=as_type<ushort2>(simd_shuffle(fac[r],own));sr=float(as_type<T>(p.x));br=float(as_type<T>(p.y));}
        else{const float2 v=sb20i_row(fac[r],uint(own)>>3u,uint(own)&7u,lut,mt);sr=v.x;br=v.y;}
        const uint2 pw=uint2(*(const device packed_uint2*)(w+(base+uint(r))*(uint(K)/4u)+(col>>2u)));
        const half4 ev=as_type<half4>((pw&0x00ff00ffu)|0x64006400u)-half(1024),od=as_type<half4>(((pw>>8u)&0x00ff00ffu)|0x64006400u)-half(1024);
        const half4 lo=half4(ev.x,od.x,ev.y,od.y),hi=half4(ev.z,od.z,ev.w,od.w);
        _Pragma("clang loop unroll(full)") for(int t=0;t<TC;++t){
          const device packed_ushort4* a=(const device packed_ushort4*)(x+uint(t)*uint(K)+col);
          const float4 u=float4(as_type<vec<T,4>>(ushort4(a[0]))),v=float4(as_type<vec<T,4>>(ushort4(a[1])));
          float sum=0.0f;for(int j=0;j<4;++j)sum+=u[j];for(int j=0;j<4;++j)sum+=v[j];
          float d=0.0f;for(int j=0;j<4;++j)d+=u[j]*float(lo[j]);for(int j=0;j<4;++j)d+=v[j]*float(hi[j]);
          const float term=sr*d+sum*br;res[t][r]+=term;
        }
      }
    }
  }
  constexpr int NV=TC*R,NP=NV<=4?4:8;
  float flat[NP];_Pragma("clang loop unroll(full)") for(int i=0;i<NP;++i)flat[i]=i<NV?res[i/R][i%R]:0.0f;
  const float val0=qwen4_lane_sum<NP>(flat,lane);
  if(lane<uint(NV)){const uint r=lane%uint(R);if(base+r>=start)y[(lane/uint(R))*ns+base+r]=T(val0);}
}
template<typename T,int K,int SBM,bool SPLIT>
inline void q8_sb20i_r8(const device T* x,const device T* x2,const device uint* w,const device uint* sb,const device uint* mt,device T* y,uint ns,uint start,uint lane){
  static_assert(alignof(packed_uint2)==4&&alignof(packed_ushort4)==2&&K%2048==0,"align");
  if(start>=ns)return;
  const uint base=min(start,ns-2u);constexpr uint G=uint(K)/64u,W20=(uint(K)/512u)*5u;
  const uint lut=(SBM==2)?mt[lane]:0u;
  float res[8][2]={};
  #pragma clang loop unroll(disable)
  for(uint st=0u;st<uint(K);st+=2048u){
    uint fac[2];
    _Pragma("clang loop unroll(full)") for(int r=0;r<2;++r)
      fac[r]=(SBM==1)?sb[(base+uint(r))*G+(st>>6u)+lane]:(lane<20u?sb[(base+uint(r))*W20+((st>>9u)*5u)+lane]:0u);
    #pragma clang loop unroll(disable)
    for(uint sp=0u;sp<8u;++sp){
      const uint col=st+sp*256u+lane*8u;const ushort own=ushort(sp*4u+(lane>>3u));
      half4 lo[2],hi[2];float sr[2],br[2];
      _Pragma("clang loop unroll(full)") for(int r=0;r<2;++r){
        if(SBM==1){const ushort2 p=as_type<ushort2>(simd_shuffle(fac[r],own));sr[r]=float(as_type<T>(p.x));br[r]=float(as_type<T>(p.y));}
        else{const float2 v=sb20i_row(fac[r],uint(own)>>3u,uint(own)&7u,lut,mt);sr[r]=v.x;br[r]=v.y;}
        const uint2 pw=uint2(*(const device packed_uint2*)(w+(base+uint(r))*(uint(K)/4u)+(col>>2u)));
        const half4 ev=as_type<half4>((pw&0x00ff00ffu)|0x64006400u)-half(1024),od=as_type<half4>(((pw>>8u)&0x00ff00ffu)|0x64006400u)-half(1024);
        lo[r]=half4(ev.x,od.x,ev.y,od.y);hi[r]=half4(ev.z,od.z,ev.w,od.w);
      }
      _Pragma("clang loop unroll(full)") for(int t=0;t<8;++t){
        const device packed_ushort4* a=(const device packed_ushort4*)((SPLIT?((t<4?x:x2)+uint(t&3)*uint(K)):(x+uint(t)*uint(K)))+col);
        const float4 u=float4(as_type<vec<T,4>>(ushort4(a[0]))),v=float4(as_type<vec<T,4>>(ushort4(a[1])));
        float sum=0.0f;for(int j=0;j<4;++j)sum+=u[j];for(int j=0;j<4;++j)sum+=v[j];
        _Pragma("clang loop unroll(full)") for(int r=0;r<2;++r){
          float d=0.0f;for(int j=0;j<4;++j)d+=u[j]*float(lo[r][j]);for(int j=0;j<4;++j)d+=v[j]*float(hi[r][j]);
          const float term=sr[r]*d+sum*br[r];res[t][r]+=term;
        }
      }
    }
  }
  float f[16];_Pragma("clang loop unroll(full)") for(int i=0;i<16;++i)f[i]=res[i>>1][i&1];
  const float val=qwen4_lane_sum<16>(f,lane);
  if(lane<16u){const uint r=lane&1u;if(base+r>=start)y[(lane>>1u)*ns+base+r]=T(val);}
}
"""
    private static let sbInterPackK = MLXFast.metalKernel(
        name: "qwen4_q8_sb_inter_pack", inputNames: ["scales", "biases"], outputNames: ["out"],
        source: "const uint i=thread_position_in_grid.x; if(i<uint(N_SIZE)*uint(G)) out[i]=as_type<uint>(ushort2(as_type<ushort>(scales[i]),as_type<ushort>(biases[i])));",
        ensureRowContiguous: true)
    private static let sbKernel = MLXFast.metalKernel(
        name: "qwen4_q8_sb20i_r4", inputNames: ["x", "w", "sb", "mt"], outputNames: ["y"],
        source: "q8_sb20i_r4<T,K_SIZE,TC,2,SBM>(x,w,sb,mt,y,uint(N_SIZE),(threadgroup_position_in_grid.z*2u+simdgroup_index_in_threadgroup)*2u,thread_index_in_simdgroup);",
        header: q8SBHeader, ensureRowContiguous: true)
    private static let sbR8Kernel = MLXFast.metalKernel(
        name: "qwen4_q8_sb20i_r8", inputNames: ["x", "w", "sb", "mt"], outputNames: ["y"],
        source: "q8_sb20i_r8<T,K_SIZE,SBM,false>(x,x,w,sb,mt,y,uint(N_SIZE),(threadgroup_position_in_grid.z*2u+simdgroup_index_in_threadgroup)*2u,thread_index_in_simdgroup);",
        header: q8SBHeader, ensureRowContiguous: true)
    private static let sbR8SplitKernel = MLXFast.metalKernel(
        name: "qwen4_q8_sb20i_r8_split", inputNames: ["x", "x2", "w", "sb", "mt"], outputNames: ["y"],
        source: "q8_sb20i_r8<T,K_SIZE,SBM,true>(x,x2,w,sb,mt,y,uint(N_SIZE),(threadgroup_position_in_grid.z*2u+simdgroup_index_in_threadgroup)*2u,thread_index_in_simdgroup);",
        header: q8SBHeader, ensureRowContiguous: true)
    private static func spread<T>(_ xs: [T], _ n: Int) -> [T] { xs.count > n && n > 1 ? (0 ..< n).map { xs[$0 * (xs.count - 1) / (n - 1)] } : xs }
    private static func packBank(_ w: MLXArray, _ sc: MLXArray, _ bi: MLXArray, _ ni: Bool, _ ns: Bool) -> Bool {
        guard ni || ns, w.dtype == .uint32, w.ndim == 2, sc.dtype == .bfloat16, bi.dtype == .bfloat16,
            sc.shape == bi.shape, sc.ndim == 2, sc.dim(0) == w.dim(0), sc.dim(1) % 32 == 0, w.dim(1) == sc.dim(1) * 16 else { return false }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let key = ObjectIdentifier(w), n = sc.dim(0), g = sc.dim(1)
        var e = sbLock.withLock { sbEntries[key] }.flatMap { $0.w === w && $0.s === sc && $0.b === bi ? $0 : nil } ?? Q8SBEntry(w: w, s: sc, b: bi)
        if ni && e.inter == nil {
            let l = sbInterPackK.prepare(template: [("T", DType.bfloat16), ("N_SIZE", n), ("G", g)], grid: ((n * g + 255) & ~255, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[n, g]], outputDTypes: [.uint32])
            if let o = l([sc, bi]).first, (try? checkedEval([o])) != nil { e.inter = o }
        }
        if ns && (e.sb20 == nil || e.meta == nil), let pk = Qwen4ExpSB20Interleaved.packArrays(scales: sc, biases: bi) {
            e.sb20 = pk.pkts; e.meta = pk.meta
        }
        if e.inter != nil || (e.sb20 != nil && e.meta != nil) { sbLock.withLock { sbEntries[key] = e } }
        return (!ni || e.inter != nil) && (!ns || (e.sb20 != nil && e.meta != nil))
    }
    private static func dropFmt(_ ws: [MLXArray], _ di: Bool, _ ds: Bool) {
        guard di || ds else { return }
        sbLock.withLock {
            for w in ws {
                let k = ObjectIdentifier(w); guard var e = sbEntries[k], e.w === w else { continue }
                if di { e.inter = nil }; if ds { e.sb20 = nil; e.meta = nil }
                sbEntries[k] = (e.inter == nil && e.sb20 == nil) ? nil : e
            }
        }
    }
    static func coldRace(count: Int, trials: Int = 12, cutoff: Double = 0.985, run: (Bool, Int) -> [MLXArray]?) -> (Bool, Double) {
        func smp(_ a: Bool) -> Double? {
            var outs = [MLXArray](); for i in 0 ..< count { guard let r = run(a, i), !r.isEmpty else { return nil }; outs += r }
            let t0 = DispatchTime.now().uptimeNanoseconds; guard (try? checkedEval(outs)) != nil else { return nil }
            let dt = DispatchTime.now().uptimeNanoseconds - t0; return dt == 0 ? nil : Double(dt)
        }
        guard count > 0, smp(false) != nil, smp(true) != nil else { return (false, 1.0) }
        var rs = [Double](); for t in 0 ..< trials { let af = t % 2 == 1; guard let f = smp(af), let s = smp(!af) else { return (false, 1.0) }; rs.append(af ? f / s : s / f) }
        let r = rs.sorted()[trials / 2]; return (r < cutoff, r)
    }
    static func pickWinner(_ lbl: String, count: Int, interOK: Bool, sb20OK: Bool, run: (Int, Int) -> [MLXArray]?) -> Int {
        if q8SBMode == "inter" || q8SBMode == "sb20" {
            let want = q8SBMode == "inter" ? (interOK ? 1 : 0) : (sb20OK ? 2 : 0)
            FileHandle.standardError.write(Data("[qwen4-q8-sb] \(lbl) (\(count)): forced -> \(want == 2 ? "sb20" : (want == 1 ? "inter" : "dense"))\n".utf8))
            return want
        }
        let r1 = interOK ? coldRace(count: count) { run($0 ? 1 : 0, $1) } : (false, 1.0)
        var r2 = sb20OK ? coldRace(count: count) { run($0 ? 2 : 0, $1) } : (false, 1.0)
        // The narrow output projections keep their race but not an `sb20` pick: it won by
        // chance in about one load of three, and whole narrow decodes were then about 1 %
        // slower.
        if outputSB20Off, lbl.hasPrefix("out_proj"), !lbl.hasSuffix("r8") { r2.0 = false }
        let (w, vs): (Int, String) = (r1.0 && r2.0) ? { let x = coldRace(count: count) { run($0 ? 2 : 1, $1) }; return (x.0 ? 2 : 1, String(format: " sb20/inter=%.4f", x.1)) }() : (r2.0 ? 2 : (r1.0 ? 1 : 0), "")
        FileHandle.standardError.write(Data(String(format: "[qwen4-q8-sb] %@ (%d): inter=%.4f sb20=%.4f%@ -> %@\n", lbl, count, r1.1, r2.1, vs, w == 2 ? "sb20" : (w == 1 ? "inter" : "dense")).utf8))
        return w
    }
    /// Pack, 0-ULP check, and cold-DRAM race `inter`/`sb20i` across target GDN+QSA Q8 banks for `r<=4` ONLY.
    func prepareQ8SB(_ layers: [Qwen4ExpDecoderLayer]) {
        Self.sbLock.withLock { Self.sbEntries.removeAll() }
        guard Self.q8SBMode != "off", Self.enabled, Device.defaultDevice().deviceType == .gpu else { return }
        let wantI = Self.q8SBMode != "sb20", wantS = Self.q8SBMode != "inter"
        let psAll = Probes(); Self.$probes.withValue(psAll) { for l in layers { _ = l.linearAttn?.qwen4PreCheckTiles() } }
        let inB = psAll.matching(k: 2048, n: 12_352); var outB = psAll.matching(k: 4096, n: 2048)
        for l in layers {
            if let q = l.selfAttn?.oProj as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
                q.bias == nil, q.mode == .affine, Self.packed(q, k: 4096, n: 2048) != nil { outB.append(q) }
        }
        guard var curPlan = lock.withLock({ plan }) else { return }
        func eq(_ g: MLXArray?, _ w: MLXArray?) -> Bool {
            guard let g, let w, g.shape == w.shape, g.dtype == w.dtype else { return false }
            let ok = all(g.view(dtype: .uint16) .== w.view(dtype: .uint16)); return (try? checkedEval([ok])) != nil && ok.item(Bool.self)
        }
        func packAll(_ bs: [(MLXArray, MLXArray, MLXArray)], _ iOK: inout Bool, _ sOK: inout Bool) {
            for b in bs where !Self.packBank(b.0, b.1, b.2, iOK, sOK) {
                if iOK && Self.q8SB(forWeight: b.0, scales: b.1, biases: b.2, mode: 1) == nil { iOK = false }
                if sOK && Self.q8SB(forWeight: b.0, scales: b.1, biases: b.2, mode: 2) == nil { sOK = false }
            }
        }
        for (tag, k, n, allB, rc) in [("in_proj", 2048, 12_352, inB, 12), ("out_proj", 4096, 2048, outB, 16)] where !allB.isEmpty {
            let race = Self.spread(allB, rc); var iOK = wantI, sOK = wantS, keepI = false, keepS = false
            packAll(race.compactMap { Self.packed($0, k: k, n: n) }, &iOK, &sOK)
            for rows in 2 ... 4 {
                guard var win = curPlan.windows[rows], let inc = win.launches[k] else { continue }
                let xs = [Float(0.5), 4, 0.01].enumerated().map { (MLXRandom.normal([1, rows, k], key: MLXRandom.key(UInt64(0x5B00_0000 + k + rows * 16 + $0.0))) * $0.1).asType(.bfloat16) }
                guard (try? checkedEval(xs)) != nil else { continue }
                var ls = [Int: MLXFast.MLXFastKernel.Launch]()
                for m in [1, 2] where (m == 1 ? iOK : sOK) {
                    let l = Self.sbKernel.prepare(template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows), ("SBM", m)], grid: (32, 2, n / 4), threadGroup: (32, 2, 1), outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
                    var ok = true
                    for x in xs where ok { for q in race where ok {
                        guard let (w, sc, bi) = Self.packed(q, k: k, n: n), let b = Self.q8SB(forWeight: w, scales: sc, biases: bi, mode: m),
                            eq(l([x, w, b.0, b.1]).first, inc([x, w, sc, bi]).first) else { ok = false; break }
                    } }
                    if ok { ls[m] = l }
                }
                if !ls.isEmpty {
                    let w = Self.pickWinner("\(tag) r\(rows)", count: race.count, interOK: ls[1] != nil, sb20OK: ls[2] != nil) { m, i in
                        guard let (wt, sc, bi) = Self.packed(race[i], k: k, n: n) else { return nil }; let x = xs[i % 3]
                        return m == 0 ? inc([x, wt, sc, bi]) : ls[m].flatMap { l in Self.q8SB(forWeight: wt, scales: sc, biases: bi, mode: m).map { l([x, wt, $0.0, $0.1]) } }
                    }
                    if let l = ls[w] { win.sbLaunches[k] = (w, l); if w == 1 { keepI = true } else { keepS = true }; curPlan.windows[rows] = win }
                }
            }
            if Self.sbR8Race, var w4 = curPlan.windows[4], let joined = (k == 2048 ? w4.pairedInput : w4.pairedOutput) {
                let pSums = k == 2048 ? w4.inputSums : w4.outputSums
                let xs = [Float(0.5), 4, 0.01].enumerated().map { (MLXRandom.normal([1, 8, k], key: MLXRandom.key(UInt64(0x5B08_0000 + k + $0.0))) * $0.1).asType(.bfloat16) }
                let xA = xs.map { contiguous($0[0..., 0 ..< 4, 0...]) }, xB = xs.map { contiguous($0[0..., 4 ..< 8, 0...]) }
                let preS: [MLXArray]? = (k == 4096) ? pSums.map { s in xs.compactMap { s.sums([$0]).first } } : nil
                if (try? checkedEval(xs + xA + xB + (preS ?? []))) != nil {
                    var ls = [Int: (MLXFast.MLXFastKernel.Launch, MLXFast.MLXFastKernel.Launch?)]()
                    for m in [1, 2] where (m == 1 ? iOK : sOK) {
                        let tpl: [(String, any KernelTemplateArg)] = [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("SBM", m)]
                        let lj = Self.sbR8Kernel.prepare(template: tpl, grid: (32, 2, n / 4), threadGroup: (32, 2, 1), outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
                        let lsp = Self.sbR8SplitKernel.prepare(template: tpl, grid: (32, 2, n / 4), threadGroup: (32, 2, 1), outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
                        var okJ = true, okS = true
                        for ti in 0 ..< 3 where okJ { for q in race where okJ {
                            guard let (w, sc, bi) = Self.packed(q, k: k, n: n), let b = Self.q8SB(forWeight: w, scales: sc, biases: bi, mode: m),
                                let ref = joined([xs[ti], w, sc, bi]).first, eq(lj([xs[ti], w, b.0, b.1]).first, ref) else { okJ = false; break }
                            if okS && !eq(lsp([xA[ti], xB[ti], w, b.0, b.1]).first, ref) { okS = false }
                        } }
                        if okJ { ls[m] = (lj, okS ? lsp : nil) }
                    }
                    if !ls.isEmpty {
                        let w = Self.pickWinner("\(tag) r8", count: race.count, interOK: ls[1] != nil, sb20OK: ls[2] != nil) { m, i in
                            guard let (wt, sc, bi) = Self.packed(race[i], k: k, n: n) else { return nil }; let ti = i % 3
                            if m == 0 {
                                if k == 4096, let s = pSums, let preS, preS.count == 3 { return s(xs[ti], precomputedSums: preS[ti], wt, sc, bi) }
                                return pSums.map { $0(xs[ti], wt, sc, bi) } ?? joined([xs[ti], wt, sc, bi])
                            }
                            return ls[m].flatMap { l in Self.q8SB(forWeight: wt, scales: sc, biases: bi, mode: m).map { l.0([xs[ti], wt, $0.0, $0.1]) } }
                        }
                        if let l = ls[w] {
                            if k == 2048 { w4.pairedInputSB = (w, l.0, l.1) } else { w4.pairedOutputSB = (w, l.0, l.1) }
                            if w == 1 { keepI = true } else { keepS = true }; curPlan.windows[4] = w4
                        }
                    }
                }
            }
            Self.dropFmt(race.map(\.weight), !keepI, !keepS)
            if keepI || keepS { var ki = keepI, ks = keepS; packAll(allB.compactMap { Self.packed($0, k: k, n: n) }, &ki, &ks) }
        }
        lock.withLock { plan = curPlan }
    }
}
