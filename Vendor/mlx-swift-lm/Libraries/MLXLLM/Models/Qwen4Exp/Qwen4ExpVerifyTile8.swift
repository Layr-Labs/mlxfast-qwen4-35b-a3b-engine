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
            if let split, let parts {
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
            let outputs = launch([x, weight, scales, biases])
            return outputs.count == 1 ? checked(outputs[0], rows: rows, n: n) : nil
        }
    }

    func withWindow<R>(_ tokens: MLXArray, _ body: () -> R) -> R {
        guard tokens.ndim == 2, tokens.dim(0) == 1, (2 ... 4).contains(tokens.dim(1)),
            let plan = lock.withLock({ plan }), let window = plan.windows[tokens.dim(1)],
            plan.stream == .default
        else { return Self.$window.withValue(nil, operation: body) }
        return Self.$window.withValue(window, operation: body)
    }

    /// `outputBanks`: the model's `K 4096, N 2048` output projections, for
    /// `qualifyOutputFactors`.
    func prepare(
        _ config: Qwen4ExpTextConfiguration, outputBanks: [Linear] = [],
        _ original: () -> Void
    ) {
        // A later prepare, even one that disables the route, supersedes this one.
        let current = lock.withLock {
            plan = nil
            generation &+= 1
            return generation
        }
        Self.factorLock.withLock {
            Self.factorWords.removeAll()
            Self.inputFactorWords.removeAll()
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
                // `DARKBLOOM_QWEN4_MTP_PAIR_SUMS_ROWS=3`: three output rows a SIMD
                // group, taken where they give the bits of the qualified launch; the
                // two-row launches keep any shape where they do not.
                let threeRows = Qwen4ExpMagicDecodeExt.pairSumsRows == 3
                if let joined = four.pairedInput {
                    four.inputSums =
                        (threeRows
                            ? Self.qualifySums(
                                inputs, joined: joined, split: four.pairedInputSplit,
                                k: 2048, n: 12_352, rows: 3) : nil)
                        ?? Self.qualifySums(
                            inputs, joined: joined, split: four.pairedInputSplit,
                            k: 2048, n: 12_352)
                    if let sums = four.inputSums {
                        four.inputSums = Self.qualifyInputFactors(sums, probes: inputs)
                    }
                }
                if let joined = four.pairedOutput {
                    let outputs = probes.matching(k: 4096, n: 2048)
                    four.outputSums =
                        (threeRows
                            ? Self.qualifySums(
                                outputs, joined: joined, split: four.pairedOutputSplit,
                                k: 4096, n: 2048, rows: 3) : nil)
                        ?? Self.qualifySums(
                            outputs, joined: joined, split: four.pairedOutputSplit,
                            k: 4096, n: 2048)
                }
                if let sums = four.outputSums {
                    four.outputSums = Self.qualifyOutputFactors(
                        sums, probes: probes.matching(k: 4096, n: 2048), banks: outputBanks)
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
        if let joined, joined.shape == [1, 8, 4096], joined.dtype == .bfloat16 {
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
              bytes[r][0] = half4(as_type<uchar4>(pw[r].x));
              bytes[r][1] = half4(as_type<uchar4>(pw[r].y));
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
              bytes[r][0] = half4(as_type<uchar4>(p.x));
              bytes[r][1] = half4(as_type<uchar4>(p.y));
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
                    lo[r] = half4(as_type<uchar4>(p.x));
                    hi[r] = half4(as_type<uchar4>(p.y));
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
                    lo[r] = half4(as_type<uchar4>(p.x));
                    hi[r] = half4(as_type<uchar4>(p.y));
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
                    lo[r] = half4(as_type<uchar4>(pw[r].x));
                    hi[r] = half4(as_type<uchar4>(pw[r].y));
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
        /// `main` and `mainSplit` reading each (scale, bias) pair as one word of
        /// `outputFactors(for:)` or lazy `inputFactors(for:scales:biases:)`.
        var factorMain: MLXFast.MLXFastKernel.Launch? = nil
        var factorSplit: MLXFast.MLXFastKernel.Launch? = nil
        var factorLazy: Bool = false

        private func factors(
            for w: MLXArray, _ scales: MLXArray, _ biases: MLXArray
        ) -> MLXArray? {
            if factorLazy {
                return Qwen4ExpVerifyTile8.inputFactors(for: w, scales: scales, biases: biases)
            }
            return Qwen4ExpVerifyTile8.outputFactors(for: w)
        }

        func callAsFunction(
            _ x: MLXArray, _ w: MLXArray, _ scales: MLXArray, _ biases: MLXArray
        ) -> [MLXArray] {
            let s = sums([x])
            guard s.count == 1 else { return [] }
            if let factorMain, let words = factors(for: w, scales, biases) {
                return factorMain([x, s[0], w, words])
            }
            return main([x, s[0], w, scales, biases])
        }

        func callAsFunction(
            _ x: MLXArray, precomputedSums: MLXArray,
            _ w: MLXArray, _ scales: MLXArray, _ biases: MLXArray
        ) -> [MLXArray] {
            if let factorMain, let words = factors(for: w, scales, biases) {
                return factorMain([x, precomputedSums, w, words])
            }
            return main([x, precomputedSums, w, scales, biases])
        }

        /// Rows `0 ..< 4` from `a`, the others from `b`; nil without split launches.
        func split(
            _ a: MLXArray, _ b: MLXArray, _ w: MLXArray, _ scales: MLXArray, _ biases: MLXArray
        ) -> [MLXArray]? {
            guard let sumsSplit, let mainSplit else { return nil }
            let s = sumsSplit([a, b])
            guard s.count == 1 else { return [] }
            if let factorSplit, let words = factors(for: w, scales, biases) {
                return factorSplit([a, b, s[0], w, words])
            }
            return mainSplit([a, b, s[0], w, scales, biases])
        }
    }

    // MARK: Output projection factor words

    /// `DARKBLOOM_QWEN4_MTP_PAIR_OUT_FACTORS=0` keeps the summed eight-row
    /// `K 4096, N 2048` launches reading the dense scales and biases.
    private static let outputFactorsEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_MTP_PAIR_OUT_FACTORS")

    /// A bank's copy; the weight is held weakly, only to confirm the identity.
    private final class FactorCopy: @unchecked Sendable {
        weak var weight: MLXArray?
        let words: MLXArray
        init(weight: MLXArray, words: MLXArray) {
            self.weight = weight
            self.words = words
        }
    }

    private static let factorLock = NSLock()
    nonisolated(unsafe) private static var factorWords = [ObjectIdentifier: FactorCopy]()
    nonisolated(unsafe) private static var inputFactorWords = [ObjectIdentifier: FactorCopy]()

    /// Env: `DARKBLOOM_QWEN4_MTP_PAIR_IN_FACTORS=0|race|force`.
    private enum InputFactorsMode { case off, race, force }

    private static let inputFactorsMode: InputFactorsMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_IN_FACTORS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" || raw == "u2x4" { return .force }
        if ["0", "false", "no", "off"].contains(raw ?? "") { return .off }
        return .race
    }()

    /// Lazy `[N, K / 64]` uint32 interleaved (scale, bias) bank for GDN `in_proj`.
    /// Never populated unless `qualifyInputFactors` selects a factor-word kernel.
    static func inputFactors(
        for weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> MLXArray {
        let key = ObjectIdentifier(weight)
        if let found = factorLock.withLock({ inputFactorWords[key] }), found.weight === weight {
            return found.words
        }
        let words = interleave(scales, biases)
        return factorLock.withLock {
            if let existing = inputFactorWords[key], existing.weight === weight {
                return existing.words
            }
            inputFactorWords[key] = FactorCopy(weight: weight, words: words)
            return words
        }
    }

    /// The `[N, K / 64]` uint32 copy of this bank's (scale, bias) pairs, or nil.
    static func outputFactors(for weight: MLXArray) -> MLXArray? {
        let found = factorLock.withLock { factorWords[ObjectIdentifier(weight)] }
        guard let found, found.weight === weight else { return nil }
        return found.words
    }

    /// Bias bits high, scale bits low: the same BF16 words, one load.
    private static func interleave(_ scales: MLXArray, _ biases: MLXArray) -> MLXArray {
        let high = biases.view(dtype: .uint16).asType(.uint32) * MLXArray(UInt32(65_536))
        return contiguous(high + scales.view(dtype: .uint16).asType(.uint32))
    }

    /// `sums` with the factor-word launches, where every model bank has a copy
    /// and both launches give the bits of `sums.joined` on every probe bank.
    /// Any failure frees the copies and returns `sums` unchanged.
    private static func qualifyOutputFactors(
        _ sums: PairSums, probes: [QuantizedLinear], banks: [Linear]
    ) -> PairSums {
        factorLock.withLock { factorWords.removeAll() }
        guard outputFactorsEnabled, !probes.isEmpty, !banks.isEmpty,
            let mainKernel = outputFactorsKernel
        else { return sums }
        let (k, n) = (4096, 2048)
        let qualified = try? withError { fault -> PairSums? in
            var words = [ObjectIdentifier: FactorCopy]()
            for linear in banks {
                // Another shape or type keeps the dense launch (no copy, `main`).
                guard let q = linear as? QuantizedLinear,
                    ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
                    q.bias == nil, q.mode == .affine,
                    let (w, scales, biases) = packed(q, k: k, n: n)
                else { continue }
                let copy = interleave(scales, biases)
                eval(copy)
                try fault.check()
                words[ObjectIdentifier(w)] = FactorCopy(weight: w, words: copy)
            }
            guard !words.isEmpty else { return nil }
            factorLock.withLock { factorWords = words }
            func prepare(_ kernel: MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel.Launch {
                kernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", 8)],
                    grid: (32, 4, n / 8), threadGroup: (32, 4, 1),
                    outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
            }
            var plan = sums
            plan.factorMain = prepare(mainKernel)
            if sums.mainSplit != nil {
                guard let splitKernel = outputFactorsSplitKernel else { return nil }
                plan.factorSplit = prepare(splitKernel)
            }
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, factor) in [Float(0.5), 4, 0.01, 60].enumerated() {
                func probe(_ window: Int) -> MLXArray {
                    let key: MLXArray = MLXRandom.key(UInt64(0x5144_0E00 + i * 2 + window))
                    let noise: MLXArray = MLXRandom.normal([1, 4, k], key: key)
                    return (noise * factor).asType(.bfloat16)
                }
                let a = probe(0)
                let b = probe(1)
                let both = concatenated([a, b], axis: 1)
                try checkedEval([a, b, both])
                for q in probes {
                    guard let (w, scales, biases) = packed(q, k: k, n: n),
                        outputFactors(for: w) != nil
                    else { return nil }
                    let want = sums.joined([both, w, scales, biases])
                    var got = plan(both, w, scales, biases)
                    if plan.factorSplit != nil {
                        guard let y = plan.split(a, b, w, scales, biases) else { return nil }
                        got += y
                    }
                    try fault.check()
                    guard want.count == 1, got.count == (plan.factorSplit == nil ? 1 : 2)
                    else { return nil }
                    let bits: MLXArray = want[0].view(dtype: .uint16)
                    let same = got.map { all($0.view(dtype: .uint16) .== bits) }
                    try checkedEval(same)
                    try fault.check()
                    guard same.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                }
            }
            return plan
        }
        let plan = qualified
        if plan == nil { factorLock.withLock { factorWords.removeAll() } }
        let count = factorLock.withLock { factorWords.count }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-pair-out-factors] K=\(k) N=\(n): "
                    + (plan == nil ? "off" : "bit-exact, used (\(count) banks)") + "\n").utf8))
        return plan ?? sums
    }

    /// The summed eight-row launch (two rows a SIMD group) with four SIMD
    /// groups a threadgroup, each (scale, bias) pair read as one word, and the
    /// next 256 columns' weights and factors loaded before the current ones are
    /// used. Every product, term, running sum and closing sum is `source`'s, in
    /// its order.
    private static func outputFactorsSource(token: String) -> String {
        """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        static_assert(K_SIZE % 256 == 0 && N_SIZE % 8 == 0 && TC == 8, "whole tiles, eight tokens");
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.z * 8 + simdgroup_index_in_threadgroup * 2;
        float result[TC][2] = {};
        uint2 next_w[2];
        uint next_f[2];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 2; ++r) {
          next_w[r] = uint2(*(const device packed_uint2*)(w + (row + r) * (K_SIZE / 4) + lane * 2));
          next_f[r] = factors[(row + r) * (K_SIZE / 64) + lane / 8];
        }
        for (uint k = 0; k < K_SIZE; k += 256) {
          const uint col = k + lane * 8;
          half4 lo[2], hi[2];
          float s[2], b[2];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            lo[r] = half4(as_type<uchar4>(next_w[r].x));
            hi[r] = half4(as_type<uchar4>(next_w[r].y));
            s[r] = float(as_type<T>(ushort(next_f[r] & 0xffffu)));
            b[r] = float(as_type<T>(ushort(next_f[r] >> 16)));
          }
          if (k + 256 < K_SIZE) {
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
              next_w[r] = uint2(*(const device packed_uint2*)(w + (row + r) * (K_SIZE / 4) + (col + 256) / 4));
              next_f[r] = factors[(row + r) * (K_SIZE / 64) + (col + 256) / 64];
            }
          }
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device packed_ushort4* a = (const device packed_ushort4*)(\(token) + col);
            const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
            const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
            const float sum = sums[t * (K_SIZE / 8) + col / 8];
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
        {
          float flat[16];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; ++i) flat[i] = result[i / 2][i % 2];
          const float value = qwen4_lane_sum<16>(flat, lane);
          if (lane < 16u) y[(lane / 2u) * N_SIZE + row + lane % 2u] = T(value);
        }
        """
    }

    private static let outputFactorsKernel: MLXFast.MLXFastKernel? =
        Qwen4ExpLaneSums.on("v8")
        ? MLXFast.metalKernel(
            name: "qwen4_verify_q8_out_factors_summed",
            inputNames: ["x", "sums", "w", "factors"], outputNames: ["y"],
            source: outputFactorsSource(token: "x + t * K_SIZE"),
            header: Qwen4ExpLaneSums.header, ensureRowContiguous: true) : nil
    private static let outputFactorsSplitKernel: MLXFast.MLXFastKernel? =
        Qwen4ExpLaneSums.on("v8")
        ? MLXFast.metalKernel(
            name: "qwen4_verify_q8_out_factors_split_summed",
            inputNames: ["x", "x2", "sums", "w", "factors"], outputNames: ["y"],
            source: outputFactorsSource(token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE"),
            header: Qwen4ExpLaneSums.header, ensureRowContiguous: true) : nil

    // MARK: GDN in_proj (K=2048, N=12352) interleaved factor-word launches (4 SGs/TG)

    /// 0-ULP bit-check across 4 scales, then cold-DRAM race across 10 cloned
    /// banks (`253 MB >> 48 MB` M5 Max SLC). Retains `0 B` if unselected.
    private static func qualifyInputFactors(
        _ sums: PairSums, probes: [QuantizedLinear]
    ) -> PairSums {
        factorLock.withLock { inputFactorWords.removeAll() }
        guard inputFactorsMode != .off, !probes.isEmpty,
            let fstripMainK = inputFactorsFStripKernel
        else { return sums }
        let (k, n) = (2048, 12_352)
        var note = "off"
        let qualified = try? withError { fault -> PairSums? in
            func prep(_ kernel: MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel.Launch {
                kernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", 8)],
                    grid: (32, 4, n / 8), threadGroup: (32, 4, 1),
                    outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
            }
            let hasSplit = sums.mainSplit != nil && sums.sumsSplit != nil
            let cMain = prep(fstripMainK)
            let cSplit: MLXFast.MLXFastKernel.Launch?
            if hasSplit {
                guard let fs = inputFactorsFStripSplitKernel else { return nil }
                cSplit = prep(fs)
            } else {
                cSplit = nil
            }
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var pBanks: [(w: MLXArray, s: MLXArray, b: MLXArray, f: MLXArray)] = []
            for q in probes {
                guard let (w, scales, biases) = packed(q, k: k, n: n) else { return nil }
                let f = interleave(scales, biases)
                try checkedEval(f)
                pBanks.append((w, scales, biases, f))
            }
            guard !pBanks.isEmpty else { return nil }
            for (i, factor) in [Float(0.5), 4, 0.01, 60].enumerated() {
                let a = (MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(0x5144_0F00 + i * 2))) * factor).asType(.bfloat16)
                let b = (MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(0x5144_0F01 + i * 2))) * factor).asType(.bfloat16)
                let both = concatenated([a, b], axis: 1)
                try checkedEval([a, b, both])
                let sJ = sums.sums([both])
                guard sJ.count == 1 else { return nil }
                let sS: MLXArray? = sums.sumsSplit.flatMap { let o = $0([a, b]); return o.count == 1 ? o[0] : nil }
                for bk in pBanks {
                    let want = sums.joined([both, bk.w, bk.s, bk.b])
                    var got = cMain([both, sJ[0], bk.w, bk.f])
                    if let cSplit, let sS { got.append(contentsOf: cSplit([a, b, sS, bk.w, bk.f])) }
                    try fault.check()
                    guard want.count == 1, got.count == (hasSplit ? 2 : 1) else { note = "mismatch"; return nil }
                    let bits: MLXArray = want[0].view(dtype: .uint16)
                    var checks: [MLXArray] = []
                    for y in got { checks.append(all(y.view(dtype: .uint16) .== bits)) }
                    try checkedEval(checks)
                    try fault.check()
                    guard checks.allSatisfy({ $0.item(Bool.self) }) else { note = "mismatch"; return nil }
                }
            }
            var plan = sums
            plan.factorLazy = true
            plan.factorMain = cMain
            plan.factorSplit = cSplit
            if inputFactorsMode == .force { note = "bit-exact, forced"; return plan }
            // 10 distinct cloned banks = 253 MB >> 48 MB M5 Max SLC.
            let ringCount = 10
            let zU = MLXArray(UInt32(0)), zB = MLXArray(Float(0)).asType(.bfloat16)
            try checkedEval(zU, zB)
            var ring: [(w: MLXArray, s: MLXArray, b: MLXArray, f: MLXArray, a: MLXArray, bx: MLXArray, both: MLXArray)] = []
            for idx in 0 ..< ringCount {
                let src = pBanks[idx % pBanks.count]
                let (wc, sc, bc) = try Qwen4ExpHCPrefillNax.cloneBank(src.w, src.s, src.b, zeroU: zU, zeroB: zB)
                let fc = interleave(sc, bc)
                let scf: Float = idx % 2 == 0 ? 0.5 : 3.0
                let xa = (MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(0x5144_1F00 + idx * 2))) * scf).asType(.bfloat16)
                let xb = (MLXRandom.normal([1, 4, k], key: MLXRandom.key(UInt64(0x5144_1F01 + idx * 2))) * scf).asType(.bfloat16)
                let xboth = concatenated([xa, xb], axis: 1)
                try checkedEval(fc, xa, xb, xboth)
                ring.append((wc, sc, bc, fc, xa, xb, xboth))
            }
            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                var outs: [MLXArray] = []
                outs.reserveCapacity(ringCount)
                for e in ring {
                    if hasSplit, let ssK = sums.sumsSplit, let mS = sums.mainSplit, let cSplit {
                        let ss = ssK([e.a, e.bx])
                        guard ss.count == 1 else { continue }
                        outs.append(contentsOf: alt ? cSplit([e.a, e.bx, ss[0], e.w, e.f]) : mS([e.a, e.bx, ss[0], e.w, e.s, e.b]))
                    } else {
                        let sj = sums.sums([e.both])
                        guard sj.count == 1 else { continue }
                        outs.append(contentsOf: alt ? cMain([e.both, sj[0], e.w, e.f]) : sums.main([e.both, sj[0], e.w, e.s, e.b]))
                    }
                }
                return outs
            }
            try fault.check()
            note = String(format: "bit-exact, %@ (cold10: fstrip=%.4f)", r.won ? "selected" : "kept incumbent", r.ratio)
            return r.won ? plan : nil
        }
        if qualified == nil { factorLock.withLock { inputFactorWords.removeAll() } }
        FileHandle.standardError.write(Data("[qwen4-pair-in-factors] K=\(k) N=\(n): \(note)\n".utf8))
        return qualified ?? sums
    }

    /// 4 SGs/TG `K=2048` 1-shot 32-lane interleaved uint32 `f_strip[2]` + 256-col
    /// `next_w[2]` prefetch + 2x4 half-loop (`87-88 GPR, 0 B spill, 0 B TGP` on g17s).
    private static func inputFactorsFStripSource(split: Bool) -> String {
        let xpExpr = split ? "(h == 0 ? x : x2) + col" : "x + uint(h) * 8192u + col"
        return """
static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2, "packed align");
static_assert(K_SIZE == 2048 && N_SIZE % 8 == 0 && TC == 8, "K=2048 strip, eight tokens");
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.z * 8u + simdgroup_index_in_threadgroup * 2u;
float result[TC][2] = {};
uint f_strip[2];
uint2 next_w[2];
_Pragma("clang loop unroll(full)")
for (int r = 0; r < 2; ++r) {
  f_strip[r] = factors[(row + uint(r)) * 32u + lane];
  next_w[r] = uint2(*(const device packed_uint2*)(w + (row + uint(r)) * 512u + lane * 2u));
}
#pragma clang loop unroll(disable)
for (uint step = 0u; step < 8u; ++step) {
  const uint col = step * 256u + lane * 8u;
  const ushort owner = ushort(step * 4u + (lane >> 3u));
  half4 lo[2], hi[2];
  float s[2], b[2];
  _Pragma("clang loop unroll(full)")
  for (int r = 0; r < 2; ++r) {
    lo[r] = half4(as_type<uchar4>(next_w[r].x));
    hi[r] = half4(as_type<uchar4>(next_w[r].y));
    const ushort2 sb = as_type<ushort2>(simd_shuffle(f_strip[r], owner));
    s[r] = float(as_type<T>(sb.x));
    b[r] = float(as_type<T>(sb.y));
  }
  if (step < 7u) {
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; ++r)
      next_w[r] = uint2(*(const device packed_uint2*)(w + (row + uint(r)) * 512u + ((col + 256u) >> 2u)));
  }
  #pragma clang loop unroll(disable)
  for (int h = 0; h < 2; ++h) {
    const device T* xp = \(xpExpr);
    const device float* sp = sums + uint(h) * 1024u + (col >> 3u);
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < 4; ++t) {
      const device packed_ushort4* a = (const device packed_ushort4*)(xp + uint(t) * 2048u);
      const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
      const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
      const float sum = sp[uint(t) * 256u];
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < 2; ++r) {
        float dot8 = 0.0f;
        for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
        for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
        const float term = s[r] * dot8 + sum * b[r];
        result[h * 4 + t][r] += term;
      }
    }
  }
}
{
  float flat[16];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 16; ++i) flat[i] = result[i / 2][i % 2];
  const float value = qwen4_lane_sum<16>(flat, lane);
  if (lane < 16u) y[(lane / 2u) * N_SIZE + row + lane % 2u] = T(value);
}
"""
    }

    private static let inputFactorsFStripKernel: MLXFast.MLXFastKernel? =
        Qwen4ExpLaneSums.on("v8")
        ? MLXFast.metalKernel(
            name: "qwen4_verify_q8_in_fstrip_summed",
            inputNames: ["x", "sums", "w", "factors"], outputNames: ["y"],
            source: inputFactorsFStripSource(split: false),
            header: Qwen4ExpLaneSums.header, ensureRowContiguous: true) : nil
    private static let inputFactorsFStripSplitKernel: MLXFast.MLXFastKernel? =
        Qwen4ExpLaneSums.on("v8")
        ? MLXFast.metalKernel(
            name: "qwen4_verify_q8_in_fstrip_split_summed",
            inputNames: ["x", "x2", "sums", "w", "factors"], outputNames: ["y"],
            source: inputFactorsFStripSource(split: true),
            header: Qwen4ExpLaneSums.header, ensureRowContiguous: true) : nil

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

    /// `summedKernel` with three output rows in every SIMD group (two SIMD
    /// groups, six rows a threadgroup): each token's loads and its lane sum
    /// from `sums` serve three rows, not two. Every product, term and closing
    /// sum is `source`'s, in its order; a SIMD group whose last rows would pass
    /// the end of the bank starts back inside it and stores only the rows it
    /// owns, and the twenty-four closing sums run in two rounds, as in
    /// `Qwen4ExpVerifyFold8`. Compared with `joined` at load (`qualifySums`).
    private static func threeRowSummed(
        name: String, inputs: [String], token: String
    ) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: name, inputNames: inputs + ["sums", "w", "scales", "biases"],
            outputNames: ["y"],
            source: """
                static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                              "packed loads need only scalar alignment");
                static_assert(K_SIZE % 256 == 0 && N_SIZE >= 3 && TC == 8, "whole strips, eight tokens");
                const uint lane = thread_index_in_simdgroup;
                const uint start =
                    (threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup) * 3;
                if (start >= uint(N_SIZE)) return;
                const uint base = min(start, uint(N_SIZE - 3));
                float result[TC][3] = {};
                for (uint k = 0; k < K_SIZE; k += 256) {
                  const uint col = k + lane * 8;
                  uint2 pw[3];
                  T sc_raw[3], bs_raw[3];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 3; ++r) {
                    const uint wi = (base + r) * (K_SIZE / 4) + col / 4;
                    const uint gi = (base + r) * (K_SIZE / 64) + col / 64;
                    pw[r] = uint2(*(const device packed_uint2*)(w + wi));
                    sc_raw[r] = scales[gi];
                    bs_raw[r] = biases[gi];
                  }
                  half4 lo[3], hi[3];
                  float s[3], b[3];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 3; ++r) {
                    lo[r] = half4(as_type<uchar4>(pw[r].x));
                    hi[r] = half4(as_type<uchar4>(pw[r].y));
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
                    for (int r = 0; r < 3; ++r) {
                      float dot8 = 0.0f;
                      for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
                      for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
                      const float term = s[r] * dot8 + sum * b[r];
                      result[t][r] += term;
                    }
                  }
                }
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
                """,
            header: Qwen4ExpLaneSums.header, ensureRowContiguous: true)
    }

    private static let summedKernel3 = threeRowSummed(
        name: "qwen4_verify_q8_packed_load_summed_r3", inputs: ["x"], token: "x + t * K_SIZE")
    private static let summedSplitKernel3 = threeRowSummed(
        name: "qwen4_verify_q8_packed_load_split_summed_r3", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE")

    /// The summed launches for one shape where they give the bits of `joined`
    /// (and of a split launch where there is one) on every probe bank.
    private static func qualifySums(
        _ banks: [QuantizedLinear], joined: MLXFast.MLXFastKernel.Launch,
        split: MLXFast.MLXFastKernel.Launch?, k: Int, n: Int, rows: Int = 2
    ) -> PairSums? {
        let mainKernel = rows == 3 ? summedKernel3 : summedKernel
        guard !banks.isEmpty, let mainKernel else { return nil }
        let mainSplitKernel = split == nil ? nil : (rows == 3 ? summedSplitKernel3 : summedSplitKernel)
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
                    grid: (32, 2, rows == 3 ? (n + 5) / 6 : n / 4), threadGroup: (32, 2, 1),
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
            let verdict = qualified == nil ? "DIFFERENT or failed: kept two rows" : "bit-exact, used"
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
            lo[r] = half4(as_type<uchar4>(p.x));
            hi[r] = half4(as_type<uchar4>(p.y));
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
