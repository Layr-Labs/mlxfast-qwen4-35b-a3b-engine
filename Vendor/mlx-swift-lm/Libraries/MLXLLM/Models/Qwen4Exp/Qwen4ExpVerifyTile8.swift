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
            if let split, let parts {
                outputs = split([parts.0, parts.1, w, scales, biases])
            } else {
                outputs = launch([x, w, scales, biases])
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
        /// Direct two-output `[1, 4, 2048] x 2` launch (`pairOutput`), eliminating 80 slices/round.
        var pairedOutputSplitTwo: MLXFast.MLXFastKernel.Launch? = nil
        /// Direct two-output `[1, 4, 2048] x 2` launch for single joined GDN buffer (`[1, 8, 4096]`).
        var pairedOutputJoinedTwo: MLXFast.MLXFastKernel.Launch? = nil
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
            if Self.pairOutputTwoEnabled {
                if Self.pairSplitEnabled, four.pairedOutputSplit != nil {
                    four.pairedOutputSplitTwo = Self.qualifyPairOutputTwo(
                        probes.matching(k: 4096, n: 2048), four: four)
                }
                if four.pairedOutput != nil {
                    four.pairedOutputJoinedTwo = Self.qualifyPairOutputJoinedTwo(
                        probes.matching(k: 4096, n: 2048), four: four)
                }
            }
            if four.pairedInput != nil { windows[4] = four }
            if Qwen4ExpCopyPrefix.logEnabled || Qwen4ExpCopyPrefix.checkEnabled {
                let msg = "[qwen4-pair] qualified=\(four.pairedInput != nil) output=\(four.pairedOutput != nil) split=\(four.pairedInputSplit != nil),\(four.pairedOutputSplit != nil) two=\(four.pairedOutputSplitTwo != nil),\(four.pairedOutputJoinedTwo != nil) banks=\(inputs.count)\n"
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

    /// Direct two-output `[1, 4, 2048] x 2` kernel for `pairOutput`, eliminating 80 slices/round.
    /// Kill: `DARKBLOOM_QWEN4_MTP_PAIR_OUTPUT_TWO=0`.
    private static let pairOutputTwoEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_MTP_PAIR_OUTPUT_TWO")

    /// Zero-copy placeholder bypass for `gdn.pairedInputs` when `pairedInputSplit != nil`.
    /// Kill: `DARKBLOOM_QWEN4_GDN_ZEROCOPY_PAIRED=0`.
    static let gdnZeroCopyPairedEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_GDN_ZEROCOPY_PAIRED")
    nonisolated(unsafe) static let pairInputPlaceholder: MLXArray = broadcast(
        MLXArray(Float(0), dtype: .bfloat16), to: [1, 8, 2048])

    /// One output projection (`K 4096, N 2048`) for two four-row windows, or
    /// nil where the eight-row launch was not qualified at load. `joined`:
    /// both windows where they already share one buffer.
    static func pairOutput(
        _ linear: Linear, _ first: MLXArray, _ second: MLXArray, joined: MLXArray? = nil
    ) -> (MLXArray, MLXArray)? {
        guard let launch = window?.pairedOutput, let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine,
            first.shape == [1, 4, 4096], second.shape == first.shape,
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            let (w, scales, biases) = packed(q, k: 4096, n: 2048)
        else { return nil }
        if joined == nil, let two = window?.pairedOutputSplitTwo {
            let outputs = two([first, second, w, scales, biases])
            guard outputs.count == 2,
                let a = checked(outputs[0], rows: 4, n: 2048),
                let b = checked(outputs[1], rows: 4, n: 2048)
            else { return nil }
            return (a, b)
        }
        let outputs: [MLXArray]
        if let joined, joined.shape == [1, 8, 4096], joined.dtype == .bfloat16 {
            if let twoJoined = window?.pairedOutputJoinedTwo {
                let splitOuts = twoJoined([joined, w, scales, biases])
                guard splitOuts.count == 2,
                    let a = checked(splitOuts[0], rows: 4, n: 2048),
                    let b = checked(splitOuts[1], rows: 4, n: 2048)
                else { return nil }
                return (a, b)
            }
            outputs = launch([joined, w, scales, biases])
        } else if let split = window?.pairedOutputSplit {
            outputs = split([first, second, w, scales, biases])
        } else {
            outputs = launch([concatenated([first, second], axis: 1), w, scales, biases])
        }
        guard outputs.count == 1, let y = checked(outputs[0], rows: 8, n: 2048) else { return nil }
        return (y[0..., 0 ..< 4, 0...], y[0..., 4 ..< 8, 0...])
    }

    private static func qualifyPairOutputTwo(
        _ banks: [QuantizedLinear], four: Window
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard !banks.isEmpty, let currentSplit = four.pairedOutputSplit else { return nil }
        return try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
            var candidates: [(label: String, launch: MLXFast.MLXFastKernel.Launch)] = []
            if let splitTwoKernel {
                candidates.append((
                    "split",
                    splitTwoKernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                        ],
                        grid: (32, 2, 512), threadGroup: (32, 2, 1),
                        outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                        outputDTypes: [.bfloat16, .bfloat16])
                ))
            }
            if pairRowsEnabled {
                candidates.append((
                    "rows4",
                    fourRowSplitTwoKernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                        ],
                        grid: (32, 1, 512), threadGroup: (32, 1, 1),
                        outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                        outputDTypes: [.bfloat16, .bfloat16])
                ))
                if pairRowsRFEnabled {
                    candidates.append((
                        "rf",
                        fourRowRFSplitTwoKernel.prepare(
                            template: [
                                ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                            ],
                            grid: (32, 1, 512), threadGroup: (32, 1, 1),
                            outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                            outputDTypes: [.bfloat16, .bfloat16])
                    ))
                    candidates.append((
                        "rf 2sg",
                        fourRowRF2SplitTwoKernel.prepare(
                            template: [
                                ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                            ],
                            grid: (32, 2, 256), threadGroup: (32, 2, 1),
                            outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                            outputDTypes: [.bfloat16, .bfloat16])
                    ))
                }
            }
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var probes: [(a: MLXArray, b: MLXArray)] = []
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                func probe(_ window: Int) -> MLXArray {
                    let key: MLXArray = MLXRandom.key(UInt64(0x5144_0E00 + i * 2 + window))
                    let noise: MLXArray = MLXRandom.normal([1, 4, 4096], key: key)
                    return (noise * factor).asType(.bfloat16)
                }
                let a = probe(0)
                let b = probe(1)
                try checkedEval([a, b])
                probes.append((a, b))
            }
            var best: MLXFast.MLXFastKernel.Launch? = nil
            for cand in candidates {
                var exact = true
                for p in probes where exact {
                    for q in banks {
                        guard let (w, scales, biases) = packed(q, k: 4096, n: 2048) else {
                            exact = false
                            break
                        }
                        let got = cand.launch([p.a, p.b, w, scales, biases])
                        let refOut = currentSplit([p.a, p.b, w, scales, biases])
                        try fault.check()
                        guard got.count == 2, refOut.count == 1,
                            got[0].shape == [1, 4, 2048], got[1].shape == [1, 4, 2048],
                            refOut[0].shape == [1, 8, 2048]
                        else {
                            exact = false
                            break
                        }
                        let y = refOut[0]
                        let same = [
                            all(got[0].view(dtype: .uint16) .== y[0..., 0 ..< 4, 0...].view(dtype: .uint16)),
                            all(got[1].view(dtype: .uint16) .== y[0..., 4 ..< 8, 0...].view(dtype: .uint16)),
                        ]
                        try checkedEval(same)
                        try fault.check()
                        if !same.allSatisfy({ $0.item(Bool.self) }) {
                            exact = false
                            break
                        }
                    }
                }
                guard exact else { continue }
                let label = "8-bit pair K=4096 N=2048 two outputs \(cand.label)"
                let won = try Qwen4ExpKernelChoice.preferAlternative(label, outputs: 2) {
                    alternative, i in
                    guard let (w, scales, biases) = packed(banks[i % banks.count], k: 4096, n: 2048)
                    else { return [] }
                    let p = probes[i % probes.count]
                    if alternative {
                        return cand.launch([p.a, p.b, w, scales, biases])
                    } else if let best {
                        return best([p.a, p.b, w, scales, biases])
                    } else {
                        guard let y = currentSplit([p.a, p.b, w, scales, biases]).first else {
                            return []
                        }
                        return [y[0..., 0 ..< 4, 0...], y[0..., 4 ..< 8, 0...]]
                    }
                }
                if won { best = cand.launch }
            }
            return best
        }
    }

    private static func qualifyPairOutputJoinedTwo(
        _ banks: [QuantizedLinear], four: Window
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard !banks.isEmpty, let currentJoined = four.pairedOutput else { return nil }
        return try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
            var candidates: [(label: String, launch: MLXFast.MLXFastKernel.Launch)] = []
            if let joinedTwoKernel {
                candidates.append((
                    "joined",
                    joinedTwoKernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                        ],
                        grid: (32, 2, 512), threadGroup: (32, 2, 1),
                        outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                        outputDTypes: [.bfloat16, .bfloat16])
                ))
            }
            if pairRowsEnabled {
                candidates.append((
                    "rows4",
                    fourRowJoinedTwoKernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                        ],
                        grid: (32, 1, 512), threadGroup: (32, 1, 1),
                        outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                        outputDTypes: [.bfloat16, .bfloat16])
                ))
                if pairRowsRFEnabled {
                    candidates.append((
                        "rf",
                        fourRowRFJoinedTwoKernel.prepare(
                            template: [
                                ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                            ],
                            grid: (32, 1, 512), threadGroup: (32, 1, 1),
                            outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                            outputDTypes: [.bfloat16, .bfloat16])
                    ))
                    candidates.append((
                        "rf 2sg",
                        fourRowRF2JoinedTwoKernel.prepare(
                            template: [
                                ("T", DType.bfloat16), ("K_SIZE", 4096), ("N_SIZE", 2048), ("TC", 8),
                            ],
                            grid: (32, 2, 256), threadGroup: (32, 2, 1),
                            outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                            outputDTypes: [.bfloat16, .bfloat16])
                    ))
                }
            }
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var probes: [MLXArray] = []
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                let key = MLXRandom.key(UInt64(0x5144_0F00 + i))
                let probe = (MLXRandom.normal([1, 8, 4096], key: key) * factor).asType(.bfloat16)
                try checkedEval([probe])
                probes.append(probe)
            }
            var best: MLXFast.MLXFastKernel.Launch? = nil
            for cand in candidates {
                var exact = true
                for probe in probes where exact {
                    for q in banks {
                        guard let (w, scales, biases) = packed(q, k: 4096, n: 2048) else {
                            exact = false
                            break
                        }
                        let got = cand.launch([probe, w, scales, biases])
                        let refOut = currentJoined([probe, w, scales, biases])
                        try fault.check()
                        guard got.count == 2, refOut.count == 1,
                            got[0].shape == [1, 4, 2048], got[1].shape == [1, 4, 2048],
                            refOut[0].shape == [1, 8, 2048]
                        else {
                            exact = false
                            break
                        }
                        let y = refOut[0]
                        let same = [
                            all(got[0].view(dtype: .uint16) .== y[0..., 0 ..< 4, 0...].view(dtype: .uint16)),
                            all(got[1].view(dtype: .uint16) .== y[0..., 4 ..< 8, 0...].view(dtype: .uint16)),
                        ]
                        try checkedEval(same)
                        try fault.check()
                        if !same.allSatisfy({ $0.item(Bool.self) }) {
                            exact = false
                            break
                        }
                    }
                }
                guard exact else { continue }
                let label = "8-bit pair joined K=4096 N=2048 two outputs \(cand.label)"
                let won = try Qwen4ExpKernelChoice.preferAlternative(label, outputs: 2) {
                    alternative, i in
                    guard let (w, scales, biases) = packed(banks[i % banks.count], k: 4096, n: 2048)
                    else { return [] }
                    let probe = probes[i % probes.count]
                    if alternative {
                        return cand.launch([probe, w, scales, biases])
                    } else if let best {
                        return best([probe, w, scales, biases])
                    } else {
                        guard let y = currentJoined([probe, w, scales, biases]).first else {
                            return []
                        }
                        return [y[0..., 0 ..< 4, 0...], y[0..., 4 ..< 8, 0...]]
                    }
                }
                if won { best = cand.launch }
            }
            return best
        }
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
            let faster = try wins(trial, over: nil, label, error)
            try error.check()
            let incumbent = faster ? launch : nil
            guard let shuffle else { return incumbent }
            // A narrow loss to stock does not remove W8 as an opponent.
            let won = try? withError { probe -> Bool in
                for vsW8 in [faster, !faster] {
                    let name = label + (vsW8 ? " shuffle vs W8" : " shuffle vs stock")
                    guard try wins(shuffle, over: vsW8 ? trial : nil, name, probe)
                    else { return false }
                }
                return true
            }
            return won == true ? shuffle.launches[k] : incumbent
        }
    }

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

    /// Issue all 4 weight/factor loads before unpacking in `fourRows` (`TC == 8`),
    /// and race 2-simdgroup (`8` rows/TG) against 1-simdgroup (`4` rows/TG).
    /// Kill: `DARKBLOOM_QWEN4_VERIFY_TILE8_PAIR_RF=0`.
    private static let pairRowsRFEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8_PAIR_RF"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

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
            func prepare(_ kernel: MLXFast.MLXFastKernel, twoSG: Bool = false)
                -> MLXFast.MLXFastKernel.Launch
            {
                let sg = twoSG ? 2 : 1
                let rowsPerTG = 4 * sg
                return kernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", 8)],
                    grid: (32, sg, n / rowsPerTG), threadGroup: (32, sg, 1),
                    outputShapes: [[1, 8, n]], outputDTypes: [.bfloat16])
            }
            var best = (joined: prepare(fourRowKernel), split: split.map { _ in prepare(fourRowSplitKernel) })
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
                    var got = best.joined([both, w, scales, biases])
                    if let s = best.split { got += s([a, b, w, scales, biases]) }
                    try fault.check()
                    guard want.count == 1, got.count == (best.split == nil ? 1 : 2) else { return nil }
                    let words: MLXArray = want[0].view(dtype: .uint16)
                    let same = got.map { all($0.view(dtype: .uint16) .== words) }
                    try checkedEval(same)
                    try fault.check()
                    guard same.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                }
            }
            if pairRowsRFEnabled && n % 8 == 0 {
                let candidates: [(label: String, jK: MLXFast.MLXFastKernel, sK: MLXFast.MLXFastKernel, twoSG: Bool)] = [
                    ("rf", fourRowRFKernel, fourRowRFSplitKernel, false),
                    ("rf 2sg", fourRowRF2Kernel, fourRowRF2SplitKernel, true),
                ]
                for c in candidates {
                    let won = try? withError { candFault -> (
                        joined: MLXFast.MLXFastKernel.Launch, split: MLXFast.MLXFastKernel.Launch?
                    )? in
                        let candJoined = prepare(c.jK, twoSG: c.twoSG)
                        let candSplit = split == nil ? nil : prepare(c.sK, twoSG: c.twoSG)
                        try candFault.check()
                        for x in inputs {
                            for q in banks {
                                guard let (w, scales, biases) = packed(q, k: k, n: n) else { return nil }
                                let want = best.joined([x.both, w, scales, biases])
                                var got = candJoined([x.both, w, scales, biases])
                                if let candSplit { got += candSplit([x.a, x.b, w, scales, biases]) }
                                try candFault.check()
                                guard want.count == 1, got.count == (candSplit == nil ? 1 : 2) else {
                                    return nil
                                }
                                let words = want[0].view(dtype: .uint16)
                                let same = got.map { all($0.view(dtype: .uint16) .== words) }
                                try checkedEval(same)
                                try candFault.check()
                                guard same.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                            }
                        }
                        let beats = try Qwen4ExpKernelChoice.preferAlternative(
                            "8-bit pair K=\(k) N=\(n) four rows \(c.label)", outputs: 1
                        ) { alternative, i in
                            guard let (w, scales, biases) = packed(banks[i % banks.count], k: k, n: n)
                            else { return [] }
                            let x = inputs[i % inputs.count]
                            let y: [MLXArray]
                            if let bSplit = best.split, let cSplit = candSplit {
                                y = (alternative ? cSplit : bSplit)([x.a, x.b, w, scales, biases])
                            } else {
                                y = (alternative ? candJoined : best.joined)([x.both, w, scales, biases])
                            }
                            try candFault.check()
                            return y
                        }
                        try candFault.check()
                        return beats ? (candJoined, candSplit) : nil
                    }
                    if let winner = won ?? nil { best = winner }
                }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "8-bit pair K=\(k) N=\(n) four rows", outputs: 1
            ) { alternative, i in
                guard let (w, scales, biases) = packed(banks[i % banks.count], k: k, n: n)
                else { return [] }
                let x = inputs[i % inputs.count]
                let y: [MLXArray]
                if let split, let wideSplit = best.split {
                    y = (alternative ? wideSplit : split)([x.a, x.b, w, scales, biases])
                } else {
                    y = (alternative ? best.joined : joined)([x.both, w, scales, biases])
                }
                try fault.check()
                return y
            }
            return faster ? best : nil
        }
    }

    private static let fourRowKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4", inputs: ["x"], token: "x + t * K_SIZE")
    private static let fourRowSplitKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_split", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE")
    private static let fourRowRFKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf", inputs: ["x"], token: "x + t * K_SIZE",
        readsFirst: true, twoSG: false)
    private static let fourRowRFSplitKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf_split", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE",
        readsFirst: true, twoSG: false)
    private static let fourRowRF2Kernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf_2sg", inputs: ["x"], token: "x + t * K_SIZE",
        readsFirst: true, twoSG: true)
    private static let fourRowRF2SplitKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf_2sg_split", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE",
        readsFirst: true, twoSG: true)
    private static let fourRowSplitTwoKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_split_two", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE", twoOutputs: true)
    private static let fourRowRFSplitTwoKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf_split_two", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE",
        readsFirst: true, twoSG: false, twoOutputs: true)
    private static let fourRowRF2SplitTwoKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf_2sg_split_two", inputs: ["x", "x2"],
        token: "(t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE",
        readsFirst: true, twoSG: true, twoOutputs: true)
    private static let fourRowJoinedTwoKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_joined_two", inputs: ["x"], token: "x + t * K_SIZE",
        twoOutputs: true)
    private static let fourRowRFJoinedTwoKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf_joined_two", inputs: ["x"], token: "x + t * K_SIZE",
        readsFirst: true, twoSG: false, twoOutputs: true)
    private static let fourRowRF2JoinedTwoKernel = fourRows(
        name: "qwen4_verify_q8_pair_rows4_rf_2sg_joined_two", inputs: ["x"], token: "x + t * K_SIZE",
        readsFirst: true, twoSG: true, twoOutputs: true)

    /// `source` for eight tokens with four output rows in one SIMD group. Eight
    /// rows of activations make these launches arithmetic bound: each token's
    /// loads and its running sum now serve four output rows, not two. Every
    /// product, sum and reduction keeps its order.
    private static func fourRows(
        name: String, inputs: [String], token: String,
        readsFirst: Bool = false, twoSG: Bool = false, twoOutputs: Bool = false
    ) -> MLXFast.MLXFastKernel {
        let rowExpr = twoSG
            ? "(threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup) * 4"
            : "threadgroup_position_in_grid.z * 4"
        let weightBlock = readsFirst ? """
                  uint2 pw[4];
                  T sc_raw[4], bs_raw[4];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 4; ++r) {
                    const uint wi = (row + r) * (K_SIZE / 4) + col / 4;
                    const uint gi = (row + r) * (K_SIZE / 64) + col / 64;
                    pw[r] = uint2(*(const device packed_uint2*)(w + wi));
                    sc_raw[r] = scales[gi];
                    bs_raw[r] = biases[gi];
                  }
                  half4 lo[4], hi[4];
                  float s[4], b[4];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 4; ++r) {
                    lo[r] = half4(as_type<uchar4>(pw[r].x));
                    hi[r] = half4(as_type<uchar4>(pw[r].y));
                    s[r] = float(sc_raw[r]);
                    b[r] = float(bs_raw[r]);
                  }
        """ : """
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
        """
        return MLXFast.metalKernel(
            name: name, inputNames: inputs + ["w", "scales", "biases"],
            outputNames: twoOutputs ? ["y", "y2"] : ["y"],
            source: """
                static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                              "packed loads need only scalar alignment");
                static_assert(K_SIZE % 256 == 0 && N_SIZE % \(twoSG ? 8 : 4) == 0 && TC == 8, "whole tiles only");
                const uint lane = thread_index_in_simdgroup;
                const uint row = \(rowExpr);
                float result[TC][4] = {};
                for (uint k = 0; k < K_SIZE; k += 256) {
                  const uint col = k + lane * 8;
                \(weightBlock)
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
                  if (lane < 16u) \(twoOutputs ? "(h == 0 ? y : y2)[(lane / 4u)" : "y[(uint(h) * 4u + lane / 4u)") * N_SIZE + row + lane % 4u] = T(value);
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

    private static let splitTwoKernel: MLXFast.MLXFastKernel? = {
        let row = "(x + t * K_SIZE + col)"
        let base = readsFirstEnabled ? readsFirstSource : source
        guard base.components(separatedBy: row).count == 2 else { return nil }
        return laneSummed(
            use: "v8", name: "qwen4_verify_q8_packed_load_split_two",
            source: base
                .replacingOccurrences(
                    of: row, with: "((t < TC / 2 ? x : x2) + (t % (TC / 2)) * K_SIZE + col)")
                .replacingOccurrences(
                    of: "if (lane == 0) y[t * N_SIZE + row + r] = T(value);",
                    with: "if (lane == 0) (t < 4 ? y : y2)[(t % 4) * N_SIZE + row + r] = T(value);"),
            rows: "2",
            store: #"if \(lane == 0\) \(t < 4 \? y : y2\)\[\(t % 4\) \* N_SIZE \+ row \+ r\] = T\(value\);"#,
            laneStore: """
                if (lane < uint(NV)) (lane < 8u ? y : y2)[((lane / 2u) & 3u) * N_SIZE + row + (lane & 1u)] = T(value);
                """,
            inputs: ["x", "x2"],
            outputNames: ["y", "y2"])
    }()

    private static let joinedTwoKernel: MLXFast.MLXFastKernel? = {
        let base = readsFirstEnabled ? readsFirstSource : source
        return laneSummed(
            use: "v8", name: "qwen4_verify_q8_packed_load_joined_two",
            source: base.replacingOccurrences(
                of: "if (lane == 0) y[t * N_SIZE + row + r] = T(value);",
                with: "if (lane == 0) (t < 4 ? y : y2)[(t % 4) * N_SIZE + row + r] = T(value);"),
            rows: "2",
            store: #"if \(lane == 0\) \(t < 4 \? y : y2\)\[\(t % 4\) \* N_SIZE \+ row \+ r\] = T\(value\);"#,
            laneStore: """
                if (lane < uint(NV)) (lane < 8u ? y : y2)[((lane / 2u) & 3u) * N_SIZE + row + (lane & 1u)] = T(value);
                """,
            inputs: ["x"],
            outputNames: ["y", "y2"])
    }()

    /// The launch with its `TC x rows` closing sums taken by
    /// `Qwen4ExpLaneSums` (`DARKBLOOM_QWEN4_LANE_SUMS`): lane i < TC x rows
    /// receives sum i and stores it (lane 0 stored all of them). The same
    /// bits; `choose` compares every output with the stock and one-row routes
    /// at load. `source` unchanged where the closing loop is not found once.
    private static func laneSummed(
        use: String, name: String, source: String, rows: String, store: String, laneStore: String,
        inputs: [String] = ["x"], outputNames: [String] = ["y"]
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
            name: name, inputNames: inputs + ["w", "scales", "biases"], outputNames: outputNames,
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
