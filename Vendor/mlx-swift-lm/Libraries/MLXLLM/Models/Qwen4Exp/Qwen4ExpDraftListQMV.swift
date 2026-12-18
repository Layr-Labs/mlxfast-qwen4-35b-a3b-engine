// Copyright © 2026 Eigen Labs / Darkbloom.
// The 4-bit dot product follows MLX's affine qmv_fast_impl in quantized.h
// (Copyright © 2023-2024 Apple Inc., MIT).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Single-row projections from the assistant's existing immutable Q4 bank.
/// Supports fused single-pass QMV + argmax/online-softmax
/// (`DARKBLOOM_QWEN4_DRAFT_LIST_FUSED=0` disables) and fused single-TG Top-K +
/// exact 6-bit head rescore (`DARKBLOOM_QWEN4_DRAFT_RESCORE_FUSED=0|force`),
/// bit-checked and raced against the incumbent path at load.
struct Qwen4ExpDraftListQMV {
    typealias Low = Qwen4ExpInlineMTPAssistant.DraftHeadRows
    private typealias Projection = (prefix: MLXArray, tail: MLXArray?)
    private typealias Pick = (token: MLXArray, confidence: MLXArray?)

    static let fusedEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_DRAFT_LIST_FUSED")

    private static let rescoreFusedMode: String = {
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_RESCORE_FUSED"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }()
    static let rescoreFusedEnabled = !["0", "false", "off", "no"].contains(rescoreFusedMode)
    static let rescoreFusedForced = (rescoreFusedMode == "force")

    enum PanelMode { case off, auto, force }
    private static func switchMode(_ key: String) -> PanelMode {
        let raw = (Qwen4ExpEnvironment.snapshot[key] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "false", "off", "no"].contains(raw) { return .off }
        if ["2", "force"].contains(raw) { return .force }
        return .auto
    }
    static let rescorePanelMode: PanelMode = switchMode("DARKBLOOM_QWEN4_DRAFT_RESCORE_PANEL")
    static let rescoreWideKMode: PanelMode = switchMode("DARKBLOOM_QWEN4_DRAFT_RESCORE_WIDE_K")
    static let pairFast16Mode: PanelMode = switchMode("DARKBLOOM_QWEN4_DRAFT_PAIR_FAST16")
    static let decode2Enabled: Bool = switchMode("DARKBLOOM_QWEN4_DRAFT_LIST_DECODE2") != .off

    enum RescoreConfMode: String {
        case stock = "stock"
        case hybrid = "hybrid"
        case flipP4 = "flip_p4"
        case minP6 = "min_p6"
        case minP4P6 = "min_p4_p6"
        case nan = "nan"

        var suffix: String {
            switch self {
            case .stock: return ""
            case .hybrid: return "_hyb"
            case .flipP4: return "_fp4"
            case .minP6: return "_mp6"
            case .minP4P6: return "_mp46"
            case .nan: return "_nan"
            }
        }
        var needsP4: Bool { self == .hybrid || self == .flipP4 || self == .minP4P6 }
    }

    static let rescoreConfOverride: RescoreConfMode? = {
        let raw = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_RESCORE_CONF"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return RescoreConfMode(rawValue: raw)
    }()
    static let rescoreConfMode: RescoreConfMode = rescoreConfOverride ?? .stock

    static let draftRescoreKOverride: Int? = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_RESCORE_K"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw), v >= 1, v <= 1536
        else { return nil }
        return v
    }()

    private struct LowBitSpec {
        let bits, groupSize, defaultK: Int
        let label: String
        let forced: Bool
        var kPasses: Int { bits == 3 ? 2 : 4 }
        var sbPerPass: Int { (2048 / groupSize) / kPasses }
        var wVecPerPass: Int { bits == 3 ? 96 : 32 }
        var slotStride: Int { sbPerPass + wVecPerPass }
    }

    private static let draftTop2Override: Bool? = {
        let raw = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_TOP2"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "false", "off", "no"].contains(raw) { return false }
        if ["1", "true", "on", "yes"].contains(raw) { return true }
        return nil
    }()

    private static let draftListLowBitSpec: LowBitSpec? = {
        let raw = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_LIST_BITS"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch raw {
        case "", "4", "off", "0", "false", "no": return nil
        case "3g64_auto", "auto":
            return rescoreWideKMode != .off ? LowBitSpec(bits: 3, groupSize: 64, defaultK: 512, label: "3b_g64", forced: false) : nil
        case "3auto", "3g128_auto": return LowBitSpec(bits: 3, groupSize: 128, defaultK: 512, label: "3b_g128", forced: false)
        case "3", "3g128", "3b_g128": return LowBitSpec(bits: 3, groupSize: 128, defaultK: 512, label: "3b_g128", forced: true)
        case "3g64", "3b_g64": return LowBitSpec(bits: 3, groupSize: 64, defaultK: 512, label: "3b_g64", forced: true)
        case "2", "2g64", "2b_g64": return LowBitSpec(bits: 2, groupSize: 64, defaultK: 512, label: "2b_g64", forced: true)
        case "2g32", "2b_g32": return LowBitSpec(bits: 2, groupSize: 32, defaultK: 512, label: "2b_g32", forced: true)
        default: return nil
        }
    }()

    private struct LowBitBundle {
        let spec: LowBitSpec
        let panel, weight, scales, biases: MLXArray
    }

    static let rescoreTilesOverride: Int = {
        let v = Int((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_RESCORE_TILES"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        return [1, 2, 8].contains(v) ? v : 0
    }()

    private struct Mode: Hashable {
        let tail: Bool
        let confidence: Bool
    }

    private struct HeadBank {
        let weight, scales, biases: MLXArray
        let vocab: Int
    }

    private struct FusedPlan {
        let partial, finish: MLXFast.MLXFastKernel.Launch
        var rescore: MLXFast.MLXFastKernel.Launch?
        var rescoreFinish: MLXFast.MLXFastKernel.Launch? = nil
        var wideStats = false, lowBit = false
        let confidence, panel: Bool
        let tiles: Int
        var selfCand: Bool { tiles < 8 }

        func run(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?) -> Pick? {
            runWithCandidates(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries)?.pick
        }

        func runPartial(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?) -> [MLXArray]? {
            let out: [MLXArray]?
            if panel {
                guard let panelArr else { return nil }
                out = try? withError { entries != nil ? partial([x, panelArr, bank.weight, bank.scales, bank.biases, entries!]) : partial([x, panelArr]) }
            } else {
                guard let factors else { return nil }
                out = try? withError { entries != nil ? partial([x, bank.weight, factors, bank.scales, bank.biases, entries!]) : partial([x, prefixWeight, factors]) }
            }
            let expected = (confidence ? 3 : 2) + (selfCand ? 0 : 2)
            guard let out, out.count == expected else { return nil }
            return out
        }

        func runWithCandidates(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?) -> (pick: Pick, candidatePeak: MLXArray, candidateBest: MLXArray)? {
            guard let partialOut = runPartial(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries) else { return nil }
            let base = confidence ? 3 : 2
            var ins = Array(partialOut.prefix(base))
            if let entries { ins.append(entries) }
            let out = try? withError { finish(ins) }
            guard let out, out.count == (confidence ? 2 : 1) else { return nil }
            return ((out[0], confidence ? out[1] : nil), selfCand ? partialOut[0] : partialOut[base], selfCand ? partialOut[1] : partialOut[base + 1])
        }

        func runRescored(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?, head: HeadBank) -> Pick? {
            guard let rescore, let partialOut = runPartial(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries) else { return nil }
            var ins: [MLXArray] = [x] + partialOut
            if selfCand { ins.append(contentsOf: [partialOut[0], partialOut[1]]) }
            ins.append(contentsOf: [head.weight, head.scales, head.biases])
            if let entries { ins.append(entries) }
            if let wf = rescoreFinish {
                let stage = try? withError { rescore(ins) }
                let expStage = 3 + (confidence ? 1 : 0) + (wideStats ? 3 : 0)
                guard let stage, stage.count == expStage else { return nil }
                let out = try? withError { wf(stage) }
                guard let out, out.count == (confidence ? 2 : 1) else { return nil }
                return (out[0], confidence ? out[1] : nil)
            }
            let out = try? withError { rescore(ins) }
            guard let out, out.count == (confidence ? 2 : 1) else { return nil }
            return (out[0], confidence ? out[1] : nil)
        }
    }

    private let stream: StreamOrDevice
    private let bank: Bank
    private let prefixWeight: MLXArray
    private var factors: MLXArray?
    private var panel: MLXArray?
    private var lowPanel: MLXArray?
    private let rescoreHead: HeadBank?
    private let rescoreK: Int
    private var launches = [Mode: MLXFast.MLXFastKernel.Launch]()
    private var fusedPlans = [Mode: FusedPlan]()
    private var rescorePlans = [Mode: FusedPlan]()
    private var fastRescorePlans = [Mode: FusedPlan]()

    func apply(_ x: MLXArray, entries: MLXArray?, confidence: Bool)
        -> (token: MLXArray, confidence: MLXArray?)?
    {
        let mode = Mode(tail: entries != nil, confidence: confidence)
        guard stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65])
        else { return nil }
        if let fused = fusedPlans[mode] {
            return fused.run(
                x, bank: bank, prefixWeight: prefixWeight, factors: factors,
                panelArr: panel, entries: entries)
        }
        guard let launch = launches[mode], let p = project(launch, x, entries) else { return nil }
        return Qwen4ExpDraftListPick.apply(
            p.prefix, tail: p.tail, entries: entries, confidence: confidence)
    }

    /// The fused single-pass pick plus the per-SIMD-group best candidates
    /// (`candidatePeak`, `candidateBest` in the partial kernel's encoding:
    /// `0x80000000 | column` for a finite winner, the column for a NaN, and
    /// `0xffffffff` for none). Nil when the fused plan did not win at load;
    /// callers then keep the existing unfused path.
    func applyWithCandidates(_ x: MLXArray, entries: MLXArray?, confidence: Bool)
        -> (token: MLXArray, confidence: MLXArray?, candidatePeak: MLXArray, candidateBest: MLXArray)?
    {
        let mode = Mode(tail: entries != nil, confidence: confidence)
        guard stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65]),
            let fused = fusedPlans[mode],
            let result = fused.runWithCandidates(
                x, bank: bank, prefixWeight: prefixWeight, factors: factors,
                panelArr: panel, entries: entries)
        else { return nil }
        return (
            result.pick.token, result.pick.confidence, result.candidatePeak,
            result.candidateBest
        )
    }

    /// Single-TG (2-launch fast K=16) or 32-TG (K=512) fused Top-K + exact 6-bit rescore.
    func applyRescored(
        _ x: MLXArray, entries: MLXArray?, confidence: Bool, k: Int, preferFast: Bool = false
    ) -> (token: MLXArray, confidence: MLXArray?)? {
        guard k > 0, k == rescoreK, let rescoreHead, stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65])
        else { return nil }
        let mode = Mode(tail: entries != nil, confidence: confidence)
        let useFast = (Self.pairFast16Mode == .force || (Self.pairFast16Mode == .auto && preferFast))
            && Self.rescoreWideKMode != .force
        let chosen: FusedPlan?
        if useFast, let fp = fastRescorePlans[mode] { chosen = fp } else { chosen = rescorePlans[mode] }
        guard let plan = chosen else { return nil }
        return plan.runRescored(
            x, bank: bank, prefixWeight: prefixWeight, factors: factors,
            panelArr: plan.lowBit ? lowPanel : panel, entries: entries, head: rescoreHead)
    }

    private func project(
        _ launch: MLXFast.MLXFastKernel.Launch, _ x: MLXArray, _ entries: MLXArray?
    ) -> Projection? {
        guard let factors else { return nil }
        let outputs = try? withError {
            if let entries {
                return launch([x, bank.weight, factors, bank.scales, bank.biases, entries])
            }
            return launch([x, prefixWeight, factors])
        }
        guard let outputs, outputs.count == (entries == nil ? 1 : 2),
            outputs[0].dtype == .bfloat16, outputs[0].ndim == 3,
            outputs[0].shape3 == (1, 1, 49_152),
            entries == nil
                || (outputs[1].dtype == .bfloat16 && outputs[1].ndim == 3
                    && outputs[1].shape3 == (1, 1, 64))
        else { return nil }
        return (outputs[0], entries == nil ? nil : outputs[1])
    }

    static func prepare(
        _ low: Low, confidenceGate: Bool = true,
        rescoreHead: QuantizedLinear? = nil, rescoreK: Int = 0
    ) -> Self? {
        guard Qwen4ExpDraftListPick.enabled,
            Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_LIST_QMV"),
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpInlineMTPAssistant.draftHeadGroupSize == 64,
            low.bits == 4,
            low.rows == 151_680 || low.rows == Qwen4ExpInlineMTPAssistant.qwen4ControlTokenStart,
            low.weight.dtype == .uint32,
            low.weight.shape == [low.rows, 256], low.scales.dtype == .bfloat16,
            low.scales.shape == [low.rows, 32], let biases = low.biases,
            biases.dtype == .bfloat16, biases.shape == low.scales.shape
        else { return nil }

        let verifiedHead: HeadBank? = {
            guard rescoreFusedEnabled, rescoreK > 0, rescoreK <= 1536,
                let h = rescoreHead, h.bias == nil, h.mode == .affine, h.bits == 6,
                h.groupSize == 64, h.weight.dtype == .uint32, h.weight.ndim == 2,
                h.weight.dim(0) > 49_152, h.weight.dim(1) == 384,
                h.scales.dtype == .bfloat16, h.scales.shape == [h.weight.dim(0), 32],
                let hb = h.biases, hb.dtype == .bfloat16, hb.shape == h.scales.shape
            else { return nil }
            return HeadBank(
                weight: h.weight, scales: h.scales, biases: hb,
                vocab: h.weight.dim(0))
        }()

        return try? withError { error -> Self? in
            let prefix = Bank(
                weight: low.weight[0 ..< 49_152], scales: low.scales[0 ..< 49_152],
                biases: biases[0 ..< 49_152])
            // One uint4 per group of four adjacent rows. Preserve both BF16 bit patterns.
            let pairs = stacked([prefix.scales, prefix.biases], axis: 2).view(dtype: .uint32)
                .reshaped(12_288, 4, 32).transposed(0, 2, 1).contiguous()
            var panelArr: MLXArray? = nil
            if fusedEnabled && rescorePanelMode != .off {
                // Coalesced 128-B panel: [12288 rowGroups, 4 k-passes, 72 uint4 (8 sb + 32 raw01 + 32 raw23), 4 u32].
                let wPanel = prefix.weight.reshaped(12_288, 2, 2, 4, 32, 2)
                    .transposed(0, 3, 1, 4, 2, 5).reshaped(12_288, 4, 64, 4)
                panelArr = concatenated([pairs.reshaped(12_288, 4, 8, 4), wPanel], axis: 2).contiguous()
            }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            if let p = panelArr {
                try checkedEval([pairs, p])
                if p.dtype != .uint32 || p.shape != [12_288, 4, 72, 4] { panelArr = nil }
            } else {
                try checkedEval(pairs)
            }
            guard pairs.dtype == .uint32, pairs.shape == [12_288, 32, 4] else { return nil }
            let bank = Bank(weight: low.weight, scales: low.scales, biases: biases)
            let lowBundle: LowBitBundle? = {
                guard fusedEnabled, let spec = draftListLowBitSpec, let head = verifiedHead else { return nil }
                return buildLowBitBundle(head: head, spec: spec)
            }()
            var plan = Self(
                stream: .default, bank: bank, prefixWeight: prefix.weight, factors: pairs,
                panel: panelArr, lowPanel: lowBundle?.panel, rescoreHead: verifiedHead,
                rescoreK: verifiedHead != nil ? rescoreK : 0)
            for listed in [true, false] {
                let launch = makeLaunch(listed: listed, maxRow: low.rows - 1)
                try error.check()
                var probes = [Probe]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x =
                        (MLXRandom.normal(
                            [1, 1, 2048], key: MLXRandom.key(UInt64(0x5144_0000 + i)))
                        * scale).asType(.bfloat16)
                    let probe = Probe(
                        x: x, bank: bank, count: listed ? [1, 11, 64][i] : 0)
                    try error.check()
                    let stock = probe.stock(prefix)
                    try error.check()
                    guard let result = plan.project(launch, x, probe.entries),
                        try probe.check(stock, result)
                    else {
                        FileHandle.standardError.write(
                            Data("[qwen4-mtp-list-qmv] self-check failed, using stock QMV\n".utf8))
                        return nil
                    }
                    probes.append(probe)
                }

                // Both paths start with ready views and tail gathers. Include graph
                // construction, both projections, selection and the optional gate.
                for confidence in [false, true] where !confidence || confidenceGate {
                    let mode = Mode(tail: listed, confidence: confidence)
                    plan.launches[mode] = launch
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "draft Q4 tail=\(listed) confidence=\(confidence)",
                        outputs: confidence ? 2 : 1
                    ) { alternative, i in
                        let probe = probes[i]
                        let pick: Pick?
                        if alternative {
                            pick = plan.apply(
                                probe.x, entries: probe.entries, confidence: confidence)
                            try error.check()
                        } else {
                            let p = probe.stock(prefix)
                            try error.check()
                            pick = Qwen4ExpDraftListPick.apply(
                                p.prefix, tail: p.tail, entries: probe.entries,
                                confidence: confidence)
                        }
                        guard let pick else { return [] }
                        return [pick.token] + [pick.confidence].compactMap { $0 }
                    }
                    try error.check()
                    if !faster { plan.launches[mode] = nil }
                }

                let stagedEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
                    "DARKBLOOM_QWEN4_MTP_LIST_QMV_STAGED")
                if stagedEnabled,
                    let staged = try? withError({ probeErr -> MLXFast.MLXFastKernel.Launch? in
                        let cand = makeStagedLaunch(listed: listed, maxRow: low.rows - 1)
                        try probeErr.check()
                        for probe in probes {
                            let stock = probe.stock(prefix)
                            try probeErr.check()
                            guard let result = plan.project(cand, probe.x, probe.entries),
                                try probe.check(stock, result)
                            else { return nil }
                        }
                        return cand
                    })
                {
                    for confidence in [false, true] where !confidence || confidenceGate {
                        let mode = Mode(tail: listed, confidence: confidence)
                        let incumbent = plan.launches[mode]
                        var trialPlan = plan
                        trialPlan.launches[mode] = staged
                        let label = "draft Q4 staged tail=\(listed) confidence=\(confidence) vs "
                            + (incumbent != nil ? "unstaged" : "stock")
                        let won = try Qwen4ExpKernelChoice.preferAlternative(
                            label, outputs: confidence ? 2 : 1
                        ) { alternative, i in
                            let probe = probes[i]
                            let pick: Pick?
                            if alternative {
                                pick = trialPlan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else if incumbent != nil {
                                pick = plan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else {
                                let p = probe.stock(prefix)
                                try error.check()
                                pick = Qwen4ExpDraftListPick.apply(
                                    p.prefix, tail: p.tail, entries: probe.entries,
                                    confidence: confidence)
                            }
                            guard let pick else { return [] }
                            return [pick.token] + [pick.confidence].compactMap { $0 }
                        }
                        try error.check()
                        if won { plan.launches[mode] = staged }
                    }
                }

                if fusedEnabled {
                    var edgeProbes = probes
                    edgeProbes.append(
                        Probe(
                            x: MLXArray.zeros([1, 1, 2048], dtype: .bfloat16),
                            bank: bank, count: listed ? 11 : 0))
                    var nanVals = [Float](repeating: 0, count: 2048)
                    nanVals[0] = .nan
                    edgeProbes.append(
                        Probe(
                            x: MLXArray(nanVals, [1, 1, 2048]).asType(.bfloat16),
                            bank: bank, count: listed ? 1 : 0))
                    try error.check()
                    let edgeStocks = edgeProbes.map { $0.stock(prefix) }
                    try error.check()
                    for confidence in [false, true] where !confidence || confidenceGate {
                        guard
                            let cand = try? withError({ probeErr -> FusedPlan? in
                                let built = makeFusedPlan(
                                    listed: listed, confidence: confidence, maxRow: low.rows - 1)
                                try probeErr.check()
                                for (probe, stock) in zip(edgeProbes, edgeStocks) {
                                    guard
                                        let alt = built.run(
                                            probe.x, bank: bank, prefixWeight: prefix.weight,
                                            factors: pairs, panelArr: nil, entries: probe.entries),
                                        try probe.checkFused(stock, alt: alt, confidence: confidence)
                                    else { return nil }
                                }
                                return built
                            })
                        else {
                            FileHandle.standardError.write(
                                Data(
                                    "[qwen4-draft-list-fused] self-check failed tail=\(listed) confidence=\(confidence), keeping incumbent\n"
                                        .utf8))
                            continue
                        }
                        let mode = Mode(tail: listed, confidence: confidence)
                        let incumbent = plan.launches[mode]
                        var trialPlan = plan
                        trialPlan.fusedPlans[mode] = cand
                        let label = "draft Q4 fused tail=\(listed) confidence=\(confidence) vs "
                            + (incumbent != nil ? "custom" : "stock")
                        let won = try Qwen4ExpKernelChoice.preferAlternative(
                            label, outputs: confidence ? 2 : 1
                        ) { alternative, i in
                            let probe = probes[i]
                            let pick: Pick?
                            if alternative {
                                pick = trialPlan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else if incumbent != nil {
                                pick = plan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else {
                                let p = probe.stock(prefix)
                                try error.check()
                                pick = Qwen4ExpDraftListPick.apply(
                                    p.prefix, tail: p.tail, entries: probe.entries,
                                    confidence: confidence)
                            }
                            guard let pick else { return [] }
                            return [pick.token] + [pick.confidence].compactMap { $0 }
                        }
                        try error.check()
                        if won { plan.fusedPlans[mode] = cand }
                        if rescoreK == 0, let pArr = panelArr,
                            let pCand = try? withError({ probeErr -> FusedPlan? in
                                let built = makeFusedPlan(listed: listed, confidence: confidence, maxRow: low.rows - 1, tiles: 1, panel: true)
                                try probeErr.check()
                                for (probe, stock) in zip(edgeProbes, edgeStocks) {
                                    guard let alt = built.run(probe.x, bank: bank, prefixWeight: prefix.weight, factors: pairs, panelArr: pArr, entries: probe.entries),
                                        try probe.checkFused(stock, alt: alt, confidence: confidence)
                                    else { return nil }
                                }
                                return built
                            })
                        {
                            var pTrial = plan; pTrial.fusedPlans[mode] = pCand
                            let pWon = try (rescorePanelMode == .force) || Qwen4ExpKernelChoice.preferAlternative(
                                "draft Q4 fused panel t1 tail=\(listed) confidence=\(confidence)",
                                outputs: confidence ? 2 : 1, trials: 16, cutoff: 0.985) { alt, i in
                                let probe = probes[i]; let pick: Pick?
                                if alt { pick = pTrial.apply(probe.x, entries: probe.entries, confidence: confidence); try error.check() }
                                else if plan.fusedPlans[mode] != nil || plan.launches[mode] != nil { pick = plan.apply(probe.x, entries: probe.entries, confidence: confidence); try error.check() }
                                else { let p = probe.stock(prefix); try error.check(); pick = Qwen4ExpDraftListPick.apply(p.prefix, tail: p.tail, entries: probe.entries, confidence: confidence) }
                                guard let pick else { return [] }
                                return [pick.token] + [pick.confidence].compactMap { $0 }
                            }
                            try error.check()
                            if pWon { plan.fusedPlans[mode] = pCand }
                        }
                        if let headBank = verifiedHead, rescoreK > 0 {
                            let ctx = RescoreCtx(
                                listed: listed, confidence: confidence, maxRow: low.rows - 1,
                                bank: bank, prefix: prefix, factors: pairs, panel4: panelArr,
                                head: headBank, probes: probes, edgeProbes: edgeProbes)
                            let k4 = draftRescoreKOverride
                                ?? ((rescoreWideKMode != .off && rescoreK == 8) ? 512 : rescoreK)
                            var rescorePlan = try prepareRescoreBest(cand8: cand, ctx: ctx, k: k4, edgeStocks: edgeStocks)
                            try error.check()
                            if rescorePlan == nil, k4 > 64, rescoreK <= 64 {
                                rescorePlan = try prepareRescoreBest(cand8: cand, ctx: ctx, k: rescoreK, edgeStocks: edgeStocks)
                                try error.check()
                            }
                            if let lb = lowBundle,
                                let lowPlan = try prepareLowBitRescore(bundle: lb, incumbent: rescorePlan, cand8: cand, ctx: ctx, callerK: rescoreK)
                            {
                                try error.check()
                                rescorePlan = lowPlan
                            }
                            if let rescorePlan { plan.rescorePlans[mode] = rescorePlan }
                            if pairFast16Mode != .off, rescoreWideKMode != .force,
                                draftRescoreKOverride == nil, k4 > 64,
                                let fastPlan = try prepareRescoreBest(cand8: cand, ctx: ctx, k: 16, edgeStocks: edgeStocks)
                            {
                                try error.check()
                                plan.fastRescorePlans[mode] = fastPlan
                            }
                        }
                    }
                }
            }
            let allRescore = Array(plan.rescorePlans.values) + Array(plan.fastRescorePlans.values)
            let usesPanel4 = plan.fusedPlans.values.contains(where: { $0.panel && !$0.lowBit })
                || allRescore.contains(where: { $0.panel && !$0.lowBit })
            let usesLowPanel = allRescore.contains(where: \.lowBit)
            let usesFactors = !plan.launches.isEmpty
                || plan.fusedPlans.values.contains(where: { !$0.panel })
                || allRescore.contains(where: { !$0.panel })
            if !usesPanel4 { plan.panel = nil }
            if !usesLowPanel { plan.lowPanel = nil }
            if !usesFactors { plan.factors = nil }
            return (plan.launches.isEmpty && plan.fusedPlans.isEmpty && allRescore.isEmpty) ? nil : plan
        }
    }

    private struct Bank {
        let weight, scales, biases: MLXArray
        func project(_ x: MLXArray) -> MLXArray {
            quantizedMM(x, weight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)
        }
    }

    private struct Probe {
        let x: MLXArray
        let entries: MLXArray?
        let tail: Bank?

        init(x: MLXArray, bank: Bank, count: Int) {
            self.x = x
            guard count > 0 else {
                entries = nil
                tail = nil
                return
            }
            var ids = [Int32]()
            ids.reserveCapacity(64)
            let span = bank.weight.dim(0) - 49_153
            let denom = max(1, count - 1)
            for i in 0 ..< 64 {
                ids.append(Int32(49_152 + min(i, count - 1) * span / denom))
            }
            let values = MLXArray([Int32(count)] + ids)
            let index = values[1...]
            entries = values
            tail = Bank(
                weight: take(bank.weight, index, axis: 0),
                scales: take(bank.scales, index, axis: 0),
                biases: take(bank.biases, index, axis: 0))
        }

        func stock(_ prefix: Bank) -> Projection {
            (prefix.project(x), tail?.project(x))
        }

        func checkFused(_ stock: Projection, alt: Pick, confidence: Bool) throws -> Bool {
            guard
                let ref = Qwen4ExpDraftListPick.apply(
                    stock.prefix, tail: stock.tail, entries: entries, confidence: confidence)
            else { return false }
            let toEval = [ref.token, alt.token] + [ref.confidence, alt.confidence].compactMap { $0 }
            try checkedEval(toEval)
            guard ref.token.item(Int32.self) == alt.token.item(Int32.self) else { return false }
            if confidence {
                guard let refP = ref.confidence?.item(Float.self),
                    let altP = alt.confidence?.item(Float.self)
                else { return false }
                if refP.isNaN || altP.isNaN {
                    guard refP.isNaN && altP.isNaN else { return false }
                } else {
                    let tol = max(Float(1e-8), 1e-5 * max(abs(refP), abs(altP)))
                    guard refP.isFinite && altP.isFinite && abs(refP - altP) <= tol else {
                        return false
                    }
                }
            }
            return true
        }

        func check(_ a: Projection, _ b: Projection) throws -> Bool {
            let lhs = [a.prefix] + [a.tail].compactMap { $0 }
            let rhs = [b.prefix] + [b.tail].compactMap { $0 }
            guard lhs.count == rhs.count else { return false }
            for (p, q) in zip(lhs, rhs) {
                guard p.shape == q.shape, p.dtype == q.dtype else { return false }
                let same = all(p.view(dtype: .uint16) .== q.view(dtype: .uint16))
                try checkedEval(same)
                guard same.item(Bool.self) else { return false }
            }
            for gate in [false, true] {
                guard
                    let ref = Qwen4ExpDraftListPick.apply(
                        a.prefix, tail: a.tail, entries: entries, confidence: gate),
                    let alt = Qwen4ExpDraftListPick.apply(
                        b.prefix, tail: b.tail, entries: entries, confidence: gate)
                else { return false }
                let scores = [ref.confidence, alt.confidence].compactMap { $0 }
                guard scores.count == (gate ? 2 : 0) else { return false }
                try checkedEval([ref.token, alt.token] + scores)
                guard ref.token.item(Int32.self) == alt.token.item(Int32.self),
                    ref.confidence?.item(Float.self).bitPattern
                        == alt.confidence?.item(Float.self).bitPattern
                else { return false }
            }
            return true
        }
    }

    private static func fusedParts(listed: Bool, tiles: Int) -> Int {
        49_152 / (tiles * 32) + (listed ? (tiles == 1 ? 2 : 1) : 0)
    }

    private static func makeFusedFinishLaunch(listed: Bool, confidence: Bool, tiles: Int, parts: Int) -> MLXFast.MLXFastKernel.Launch {
        let sfx = (tiles == 8 ? "" : "_t\(tiles)") + (listed ? "_tail" : "") + (confidence ? "_gate" : "")
        return MLXFast.metalKernel(
            name: "qwen4_draft_list_fused_finish\(sfx)",
            inputNames: ["out_peak", "out_best"] + (confidence ? ["out_sum"] : []) + (listed ? ["entries"] : []),
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: fusedFinishSource(listed: listed, confidence: confidence)
        ).prepare(
            template: listed ? [("PARTS", parts), ("PREFIX", 49_152)] : [("PARTS", parts)],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]],
            outputDTypes: confidence ? [.int32, .float32] : [.int32])
    }

    private static func makeFusedPlan(
        listed: Bool, confidence: Bool, maxRow: Int, tiles: Int = 8, panel: Bool = false, top2: Bool = false
    ) -> FusedPlan {
        let parts = fusedParts(listed: listed, tiles: tiles), selfCand = tiles < 8
        let useTop2 = top2 && tiles == 1
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let body = Qwen4ExpMagicDecodeExt.draftListText(
            fusedPartialSource(listed: listed, confidence: confidence, tiles: tiles, panel: panel, top2: useTop2),
            on: magic)
        let sfx = "\(panel ? "_panel" : "")\(tiles == 8 ? "" : "_t\(tiles)")\(useTop2 ? "_top2" : "")\(listed ? "_tail" : "")\(confidence ? "_gate" : "")"
        let inNames = panel
            ? (["x", "panel"] + (listed ? ["w", "scales", "biases", "entries"] : []))
            : (["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []))
        let outNames = (confidence ? ["out_peak", "out_best", "out_sum"] : ["out_peak", "out_best"])
            + (selfCand ? [] : ["cand_peak", "cand_best"])
        let cLen = useTop2 ? parts * 2 : parts
        let outShapes = (confidence ? [[cLen], [cLen], [parts]] : [[cLen], [cLen]])
            + (selfCand ? [] : [[parts * 8], [parts * 8]])
        let outDTypes: [DType] = (confidence ? [.float32, .uint32, .float32] : [.float32, .uint32])
            + (selfCand ? [] : [.float32, .uint32])
        let partialKernel = MLXFast.metalKernel(
            name: "qwen4_draft_list_q4_fused\(sfx)",
            inputNames: inNames,
            outputNames: outNames, source: body,
            header: magic ? Qwen4ExpMagicDecodeExt.function : "", ensureRowContiguous: true
        )
        let partial: MLXFast.MLXFastKernel.Launch
        if useTop2 {
            partial = partialKernel.prepare(
                template: [("T", DType.bfloat16), ("MAX_ROW", maxRow), ("PREFIX", 49_152), ("TILES_PER_TG", tiles), ("PARTS", parts)],
                grid: (32, 8, parts), threadGroup: (32, 8, 1),
                outputShapes: outShapes, outputDTypes: outDTypes)
        } else {
            partial = partialKernel.prepare(
                template: [("T", DType.bfloat16), ("MAX_ROW", maxRow), ("PREFIX", 49_152), ("TILES_PER_TG", tiles)],
                grid: (32, 8, parts), threadGroup: (32, 8, 1),
                outputShapes: outShapes, outputDTypes: outDTypes)
        }
        return FusedPlan(
            partial: partial, finish: makeFusedFinishLaunch(listed: listed, confidence: confidence, tiles: tiles, parts: parts),
            rescore: nil, confidence: confidence, panel: panel, tiles: tiles)
    }

    private struct RescoreCtx {
        let listed, confidence: Bool
        let maxRow: Int
        let bank, prefix: Bank
        let factors: MLXArray
        let panel4: MLXArray?
        let head: HeadBank
        let probes, edgeProbes: [Probe]
    }

    private static func checkRescorePlan(
        _ trial: FusedPlan, base: FusedPlan, ctx: RescoreCtx, confMode: RescoreConfMode,
        k: Int, panelArr: MLXArray?
    ) throws -> Bool {
        for (pi, p) in ctx.edgeProbes.enumerated() {
            guard let ref = referenceRescore(x: p.x, fused: base, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: panelArr, entries: p.entries, head: ctx.head, k: k),
                let alt = trial.runRescored(p.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: panelArr, entries: p.entries, head: ctx.head)
            else { return false }
            try checkedEval([ref.token, ref.fusedToken, alt.token] + [ref.confidence, alt.confidence].compactMap { $0 })
            let refTok = ref.token.item(Int32.self)
            if refTok != alt.token.item(Int32.self) { return false }
            if ctx.confidence {
                guard let rp = ref.confidence?.item(Float.self), let ap = alt.confidence?.item(Float.self) else { return false }
                let flipped = refTok != ref.fusedToken.item(Int32.self)
                let close = (rp.isNaN && ap.isNaN) || (!rp.isNaN && !ap.isNaN && (
                    !base.selfCand ? rp.bitPattern == ap.bitPattern
                    : (rp.isFinite && ap.isFinite && abs(rp - ap) <= max(Float(1e-8), 1e-5 * max(abs(rp), abs(ap))))))
                let cOk: Bool
                switch confMode {
                case .stock: cOk = close
                case .hybrid: cOk = rp.isNaN ? ap.isNaN : (pi == ctx.edgeProbes.count - 2 ? close : (ap.isFinite && ap > 0 && ap <= 1.0 + 1e-5))
                case .flipP4: cOk = (!flipped || rp.isNaN) ? close : (ap.isFinite && ap >= 0 && ap <= 0.5 + 1e-5 && ap <= rp + 1e-5)
                case .minP6: cOk = rp.isNaN ? ap.isNaN : (ap.isFinite && ap >= 0 && ap <= rp + 1e-5)
                case .minP4P6: cOk = rp.isNaN ? ap.isNaN : (ap.isFinite && ap >= 0 && ap <= rp + 1e-5 && (!flipped || ap <= 0.5 + 1e-5))
                case .nan: cOk = flipped ? ap.isNaN : close
                }
                if !cOk { return false }
            }
        }
        return true
    }

    private static func prepareRescoreBest(
        cand8: FusedPlan, ctx: RescoreCtx, k: Int, edgeStocks: [Projection]
    ) throws -> FusedPlan? {
        let confMode = ctx.confidence ? rescoreConfMode : .stock
        let isWide = k > 64
        if isWide { guard rescoreWideKMode != .off, confMode != .flipP4, confMode != .minP4P6 else { return nil } }
        let candidates: [(Int, Bool)]
        if rescorePanelMode == .force, ctx.panel4 != nil {
            candidates = [(rescoreTilesOverride == 2 ? 2 : 1, true)]
        } else if rescoreTilesOverride > 0 {
            let t = isWide && rescoreTilesOverride == 8 ? 1 : rescoreTilesOverride
            candidates = [(t, false)] + (rescorePanelMode != .off && ctx.panel4 != nil && t < 8 ? [(t, true)] : [])
        } else {
            candidates = (isWide ? [(1, false)] : [(8, false), (1, false)]) + (rescorePanelMode != .off && ctx.panel4 != nil ? [(1, true)] : [])
        }
        let top2For4Bit = isWide && (draftTop2Override == true)
        var best: FusedPlan? = nil
        var rescoreLaunches = [Int: MLXFast.MLXFastKernel.Launch]()
        var wideLaunches = [Int: (score: MLXFast.MLXFastKernel.Launch, finish: MLXFast.MLXFastKernel.Launch, wideStats: Bool)]()
        for (tiles, usePanel) in candidates {
            let useTop2 = top2For4Bit && tiles == 1
            var baseCand = cand8
            if tiles != 8 || usePanel || useTop2 {
                let built = makeFusedPlan(listed: ctx.listed, confidence: ctx.confidence, maxRow: ctx.maxRow, tiles: tiles, panel: usePanel, top2: useTop2)
                var baseOk = true
                for (probe, stock) in zip(ctx.edgeProbes, edgeStocks) where baseOk {
                    guard let alt = built.run(probe.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: ctx.panel4, entries: probe.entries),
                        try probe.checkFused(stock, alt: alt, confidence: ctx.confidence) else { baseOk = false; break }
                }
                guard baseOk else {
                    FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] base self-check failed tail=\(ctx.listed) confidence=\(ctx.confidence) tiles=\(tiles) panel=\(usePanel)\n".utf8))
                    continue
                }
                baseCand = built
            }
            var trial = baseCand
            if isWide {
                let wlKey = tiles * 2 + (useTop2 ? 1 : 0)
                let wl: (score: MLXFast.MLXFastKernel.Launch, finish: MLXFast.MLXFastKernel.Launch, wideStats: Bool)
                if let hit = wideLaunches[wlKey] { wl = hit } else {
                    let b = makeWideRescoreLaunches(listed: ctx.listed, confidence: ctx.confidence, vocab: ctx.head.vocab, k: k, tiles: tiles, confMode: confMode, top2: useTop2)
                    wideLaunches[wlKey] = b; wl = b
                }
                trial.rescore = wl.score; trial.rescoreFinish = wl.finish; trial.wideStats = wl.wideStats
            } else {
                let rl: MLXFast.MLXFastKernel.Launch
                if let hit = rescoreLaunches[tiles] { rl = hit } else {
                    let l = makeRescoreLaunch(listed: ctx.listed, confidence: ctx.confidence, vocab: ctx.head.vocab, k: k, tiles: tiles, confMode: confMode)
                    rescoreLaunches[tiles] = l; rl = l
                }
                trial.rescore = rl
            }
            guard try checkRescorePlan(trial, base: baseCand, ctx: ctx, confMode: confMode, k: k, panelArr: ctx.panel4) else {
                FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] self-check failed tail=\(ctx.listed) confidence=\(ctx.confidence) k=\(k) tiles=\(tiles) panel=\(usePanel) wide=\(isWide) conf=\(confMode.rawValue)\n".utf8))
                continue
            }
            let inc = best
            let label = "draft Q4 rescore \(isWide ? "wide" : "v2") \(usePanel ? "panel_t" : "t")\(tiles)\(inc.map { " vs \($0.panel ? "panel_t" : "t")\($0.tiles)" } ?? "") tail=\(ctx.listed) confidence=\(ctx.confidence) k=\(k)"
            let forceWin = (rescorePanelMode == .force && usePanel) || (isWide && rescoreWideKMode == .force && inc == nil) || (rescoreFusedForced && inc == nil)
            let won = try forceWin || Qwen4ExpKernelChoice.preferAlternative(label, outputs: ctx.confidence ? 2 : 1, trials: 16, cutoff: usePanel ? 0.985 : 0.99) { alt, i in
                let p = ctx.probes[i]; let pick: Pick?
                if alt { pick = trial.runRescored(p.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: ctx.panel4, entries: p.entries, head: ctx.head) }
                else if let inc { pick = inc.runRescored(p.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: ctx.panel4, entries: p.entries, head: ctx.head) }
                else if let r = referenceRescore(x: p.x, fused: cand8, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: nil, entries: p.entries, head: ctx.head, k: k) { pick = (r.token, r.confidence) }
                else { pick = nil }
                guard let pick else { return [] }
                return pick.confidence != nil ? [pick.token, pick.confidence!] : [pick.token]
            }
            if won { best = trial }
        }
        if let w = best {
            FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] active tail=\(ctx.listed) confidence=\(ctx.confidence) k=\(k) tiles=\(w.tiles) panel=\(w.panel) wide=\(isWide) conf=\(confMode.rawValue)\n".utf8))
        }
        return best
    }

    private static func buildLowBitBundle(head: HeadBank, spec: LowBitSpec) -> LowBitBundle? {
        try? withError { error -> LowBitBundle? in
            var ws = [MLXArray](), ss = [MLXArray](), bs = [MLXArray]()
            for start in stride(from: 0, to: 49_152, by: 16_384) {
                let dense = dequantized(
                    head.weight[start ..< start + 16_384], scales: head.scales[start ..< start + 16_384],
                    biases: head.biases[start ..< start + 16_384], groupSize: 64, bits: 6, mode: .affine
                ).asType(.float16)
                let (qw, qs, qb) = quantized(dense, groupSize: spec.groupSize, bits: spec.bits, mode: .affine)
                guard let qb else { return nil }
                try error.check(); try checkedEval([qw, qs, qb])
                ws.append(qw); ss.append(qs); bs.append(qb)
            }
            let qw = concatenated(ws, axis: 0), qs = concatenated(ss, axis: 0), qb = concatenated(bs, axis: 0)
            guard qs.dtype == .float16, qb.dtype == .float16 else { return nil }
            let pairs = stacked([qs, qb], axis: 2).view(dtype: .uint32)
                .reshaped(12_288, 4, spec.kPasses, spec.sbPerPass).transposed(0, 2, 3, 1)
            let wPanel = spec.bits == 3
                ? qw.reshaped(12_288, 4, 2, 32, 3).transposed(0, 2, 4, 3, 1).reshaped(12_288, 2, 96, 4)
                : qw.reshaped(12_288, 4, 4, 32).transposed(0, 2, 3, 1).reshaped(12_288, 4, 32, 4)
            let panel = concatenated([pairs, wPanel], axis: 2).contiguous()
            try error.check(); try checkedEval([qw, qs, qb, panel])
            guard panel.dtype == .uint32, panel.shape == [12_288, spec.kPasses, spec.slotStride, 4] else { return nil }
            return LowBitBundle(spec: spec, panel: panel, weight: qw, scales: qs, biases: qb)
        }
    }

    private static func makeLowBitFusedPlan(spec: LowBitSpec, listed: Bool, confidence: Bool, maxRow: Int, top2: Bool) -> FusedPlan {
        let parts = fusedParts(listed: listed, tiles: 1)
        let sfx = "_\(spec.label)\(top2 ? "_top2" : "")\(listed ? "_tail" : "")\(confidence ? "_gate" : "")"
        let cLen = top2 ? parts * 2 : parts
        let partial = MLXFast.metalKernel(
            name: "qwen4_draft_list_lowbit_panel\(sfx)",
            inputNames: ["x", "panel"] + (listed ? ["w", "scales", "biases", "entries"] : []),
            outputNames: confidence ? ["out_peak", "out_best", "out_sum"] : ["out_peak", "out_best"],
            source: lowBitPartialSource(spec: spec, listed: listed, confidence: confidence, top2: top2),
            header: Qwen4ExpMagicDecodeExt.function, ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow), ("PREFIX", 49_152), ("SB_CNT", spec.sbPerPass), ("PARTS", parts)],
            grid: (32, 8, parts), threadGroup: (32, 8, 1),
            outputShapes: confidence ? [[cLen], [cLen], [parts]] : [[cLen], [cLen]],
            outputDTypes: confidence ? [.float32, .uint32, .float32] : [.float32, .uint32])
        var plan = FusedPlan(
            partial: partial, finish: makeFusedFinishLaunch(listed: listed, confidence: confidence, tiles: 1, parts: parts),
            rescore: nil, confidence: confidence, panel: true, tiles: 1)
        plan.lowBit = true
        return plan
    }

    private static func prepareLowBitRescore(
        bundle: LowBitBundle, incumbent: FusedPlan?, cand8: FusedPlan, ctx: RescoreCtx, callerK: Int
    ) throws -> FusedPlan? {
        let spec = bundle.spec
        let kLow = draftRescoreKOverride ?? (Qwen4ExpDraftDepthList.rescoreKOverride ?? (rescoreWideKMode != .off ? spec.defaultK : 32))
        let effConf: RescoreConfMode = ctx.confidence ? (rescoreConfOverride ?? .hybrid) : .stock
        let isWide = kLow > 64
        if isWide { guard rescoreWideKMode != .off, effConf != .flipP4, effConf != .minP4P6 else { return nil } }
        let useTop2 = isWide && (draftTop2Override ?? true)
        let baseLow = makeLowBitFusedPlan(spec: spec, listed: ctx.listed, confidence: ctx.confidence, maxRow: ctx.maxRow, top2: useTop2)
        for (pi, p) in ctx.edgeProbes.enumerated() {
            let refPref = quantizedMM(p.x.asType(.float16), bundle.weight, scales: bundle.scales, biases: bundle.biases, transpose: true, groupSize: spec.groupSize, bits: spec.bits, mode: .affine).asType(.bfloat16)
            guard let refPick = Qwen4ExpDraftListPick.apply(refPref, tail: p.tail?.project(p.x), entries: p.entries, confidence: ctx.confidence),
                let pOut = baseLow.runPartial(p.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: bundle.panel, entries: p.entries),
                let altPick = baseLow.run(p.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: bundle.panel, entries: p.entries)
            else { return nil }
            if pi == ctx.edgeProbes.count - 1 {
                try checkedEval([refPick.token, altPick.token] + [refPick.confidence, altPick.confidence].compactMap { $0 })
                guard refPick.token.item(Int32.self) == altPick.token.item(Int32.self) else { return nil }
                if ctx.confidence, !(altPick.confidence?.item(Float.self).isNaN ?? false) { return nil }
            } else {
                let refBlk = max(refPref.reshaped([1536, 32]), axis: 1).asType(.float32)
                let maxDiff = max(abs(pOut[0][0 ..< 1536] - refBlk) - 0.02 * maximum(abs(refBlk), MLXArray(Float(1.0))))
                try checkedEval([maxDiff, refPick.token, altPick.token] + [refPick.confidence, altPick.confidence].compactMap { $0 })
                if maxDiff.item(Float.self) > 0 {
                    FileHandle.standardError.write(Data("[qwen4-draft-lowbit] block self-check failed bits=\(spec.label) tail=\(ctx.listed) confidence=\(ctx.confidence)\n".utf8))
                    return nil
                }
                if pi == ctx.edgeProbes.count - 2, refPick.token.item(Int32.self) != altPick.token.item(Int32.self) { return nil }
                if ctx.confidence {
                    guard let rc = refPick.confidence?.item(Float.self), let ac = altPick.confidence?.item(Float.self),
                        rc.isFinite, ac.isFinite, abs(rc - ac) <= 0.05 else { return nil }
                }
            }
        }
        var trial = baseLow
        if isWide {
            let wl = makeWideRescoreLaunches(listed: ctx.listed, confidence: ctx.confidence, vocab: ctx.head.vocab, k: kLow, tiles: 1, confMode: effConf, top2: useTop2)
            trial.rescore = wl.score; trial.rescoreFinish = wl.finish; trial.wideStats = wl.wideStats
        } else {
            trial.rescore = makeRescoreLaunch(listed: ctx.listed, confidence: ctx.confidence, vocab: ctx.head.vocab, k: kLow, tiles: 1, confMode: effConf)
        }
        guard try checkRescorePlan(trial, base: baseLow, ctx: ctx, confMode: effConf, k: kLow, panelArr: bundle.panel) else {
            FileHandle.standardError.write(Data("[qwen4-draft-lowbit] rescore self-check failed bits=\(spec.label) tail=\(ctx.listed) confidence=\(ctx.confidence) k=\(kLow) top2=\(useTop2) conf=\(effConf.rawValue)\n".utf8))
            return nil
        }
        let label = "draft \(spec.label)\(useTop2 ? "_t2" : "") rescore \(isWide ? "wide" : "v2") tail=\(ctx.listed) confidence=\(ctx.confidence) k=\(kLow)"
        let won = try spec.forced || Qwen4ExpKernelChoice.preferAlternative(label, outputs: ctx.confidence ? 2 : 1, trials: 16, cutoff: 0.985) { alt, i in
            let p = ctx.probes[i]; let pick: Pick?
            if alt { pick = trial.runRescored(p.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: bundle.panel, entries: p.entries, head: ctx.head) }
            else if let inc = incumbent { pick = inc.runRescored(p.x, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: ctx.panel4, entries: p.entries, head: ctx.head) }
            else if let r = referenceRescore(x: p.x, fused: cand8, bank: ctx.bank, prefixWeight: ctx.prefix.weight, factors: ctx.factors, panelArr: nil, entries: p.entries, head: ctx.head, k: callerK) { pick = (r.token, r.confidence) }
            else { pick = nil }
            guard let pick else { return [] }
            return pick.confidence != nil ? [pick.token, pick.confidence!] : [pick.token]
        }
        if won {
            FileHandle.standardError.write(Data("[qwen4-draft-lowbit] active bits=\(spec.label) tail=\(ctx.listed) confidence=\(ctx.confidence) k=\(kLow) top2=\(useTop2) wide=\(isWide) conf=\(effConf.rawValue)\n".utf8))
            return trial
        }
        return nil
    }

    private static func referenceRescore(
        x: MLXArray, fused: FusedPlan, bank: Bank, prefixWeight: MLXArray, factors: MLXArray,
        panelArr: MLXArray?, entries: MLXArray?, head: HeadBank, k: Int
    ) -> (token: MLXArray, confidence: MLXArray?, fusedToken: MLXArray)? {
        guard
            let r = fused.runWithCandidates(
                x, bank: bank, prefixWeight: prefixWeight, factors: factors,
                panelArr: panelArr, entries: entries)
        else { return nil }
        let n = r.candidatePeak.size
        guard n > 0, k > 0, r.candidateBest.size == n else { return nil }
        let peaks = MLX.where(r.candidateBest .!= MLXArray(UInt32.max), r.candidatePeak, MLXArray(-Float.infinity))
        let tk = min(k, n)
        let cols = take(r.candidateBest, argPartition(-peaks, kth: tk - 1)[0 ..< tk]) & MLXArray(UInt32(0x7fff_ffff))
        let topIDs: MLXArray
        if let entries {
            let isP = cols .< MLXArray(UInt32(49_152))
            let ti = MLX.where(isP, MLXArray(UInt32(0)), cols - UInt32(49_152) + UInt32(1))
            let st = MLX.where(ti .< MLXArray(UInt32(entries.size)), ti, MLXArray(UInt32(0)))
            topIDs = MLX.where(isP, cols, take(entries, st.asType(.int32))).asType(.int32)
        } else {
            topIDs = cols.asType(.int32)
        }
        let ids = concatenated([r.pick.token.reshaped([1]).asType(.int32), topIDs], axis: 0)
        let exact = quantizedMM(
            x.reshaped([1, -1]), take(head.weight, ids, axis: 0),
            scales: take(head.scales, ids, axis: 0), biases: take(head.biases, ids, axis: 0),
            transpose: true, groupSize: 64, bits: 6, mode: .affine)
        return (
            take(ids, argMax(exact.reshaped([-1]), axis: 0)).reshaped([1]),
            r.pick.confidence, r.pick.token
        )
    }

    private static func makeRescoreLaunch(
        listed: Bool, confidence: Bool, vocab: Int, k: Int, tiles: Int, confMode: RescoreConfMode
    ) -> MLXFast.MLXFastKernel.Launch {
        let parts = fusedParts(listed: listed, tiles: tiles), selfCand = tiles < 8
        let sfx = "_v2" + (tiles == 8 ? "" : "_t\(tiles)")
            + (listed ? "_tail" : "") + (confidence ? "_gate" + confMode.suffix : "")
        let ins = ["x", "out_peak", "out_best"] + (confidence ? ["out_sum"] : [])
            + ["cand_peak", "cand_best", "head_w", "head_s", "head_b"] + (listed ? ["entries"] : [])
        return MLXFast.metalKernel(
            name: "qwen4_draft_rescore_fused\(sfx)", inputNames: ins,
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: rescoreFusedFastSource(listed: listed, confidence: confidence, confMode: confMode, selfCand: selfCand),
            header: Qwen4ExpMagicDecodeExt.function, ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("PARTS", parts), ("N_CAND", selfCand ? parts : parts * 8),
                       ("PREFIX", 49_152), ("VOCAB", vocab), ("K", k)],
            grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]],
            outputDTypes: confidence ? [.int32, .float32] : [.int32])
    }

    private static func mapColExpr(_ col: String, dest: String, listed: Bool) -> String {
        listed
            ? "const uint ti = 1u + \(col) - uint(PREFIX); \(dest) = \(col) < uint(PREFIX) ? int(\(col)) : (ti < 65u ? entries[ti] : entries[0]);"
            : "\(dest) = int(\(col));"
    }

    private static func probFinalExpr(saveState: Bool, savePeak0: Bool) -> String {
        let write = saveState
            ? "tg_peak = peak; tg_lse = lse; tg_exp_sum = sum; tg_win_enc = winner; tg_p4 = metal::precise::exp(rowMax - lse);"
                + (savePeak0 ? " cand_p4[0] = peak;" : "")
            : "probability[0] = metal::precise::exp(rowMax - lse);"
        return "if (lane == 0u) { const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak; const float rowMax = winner < 0x80000000u ? metal::numeric_limits<float>::quiet_NaN() : (peak == -metal::numeric_limits<float>::max() ? -metal::numeric_limits<float>::infinity() : peak); \(write) }"
    }

    private static func rescoreProbTail(_ confMode: RescoreConfMode, customConf: Bool) -> String {
        guard customConf else { return "" }
        let p4Flip = "  if (bi > 0u && tg_win_enc >= 0x80000000u && tg_peak > -metal::numeric_limits<float>::max() && !metal::isinf(tg_peak) && metal::isfinite(tg_lse)) prob = metal::precise::exp(uniq_p4[bi] - tg_lse);\n"
        let p6Bound = "  if (!metal::isnan(bv) && tg_win_enc >= 0x80000000u) { float l6s = 0.0f; for (uint i = 0u; i < nu; ++i) { const float v = cand_scores[i]; l6s += (v == bv) ? 1.0f : metal::precise::exp(v - bv); } prob = metal::min(prob, 1.0f / l6s); }\n"
        switch confMode {
        case .stock: return ""
        case .hybrid:
            return """
if (tg_win_enc < 0x80000000u || metal::isnan(bv) || tg_peak <= -metal::numeric_limits<float>::max() || metal::isinf(tg_peak) || !metal::isfinite(tg_lse)) { probability[0] = tg_p4; }
else {
  float z_sub = 0.0f, z_add = 0.0f;
  for (uint i = 0u; i < nu; ++i) { z_sub += metal::precise::exp(uniq_p4[i] - tg_peak); const float v = cand_scores[i]; z_add += (v == bv) ? 1.0f : metal::precise::exp(v - bv); }
  const float z_tail = metal::max(0.0f, tg_exp_sum - z_sub), z_hyb = (z_tail > 0.0f ? (z_tail * metal::precise::exp(tg_peak - bv)) : 0.0f) + z_add;
  probability[0] = (z_hyb > 1.0f) ? (1.0f / z_hyb) : 1.0f;
}
"""
        case .flipP4: return "  float prob = tg_p4;\n\(p4Flip)  probability[0] = prob;"
        case .minP6: return "  float prob = tg_p4;\n\(p6Bound)  probability[0] = prob;"
        case .minP4P6: return "  float prob = tg_p4;\n\(p4Flip)\(p6Bound)  probability[0] = prob;"
        case .nan: return "  probability[0] = bi == 0u ? tg_p4 : metal::numeric_limits<float>::quiet_NaN();"
        }
    }

    private static let loadX6Bit = """
{
  const device T* xp = x + sg * 256u + lane * 8u; float sum = 0.0f, xt[8];
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
    sum += x0 + x1 + x2 + x3; xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
  }
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
  tg_sum[sg][lane] = sum;
}
"""

    private static func score6BitRowTGP(idArr: String, outArr: String) -> String {
        let unpack = decode2Enabled ? """
    const uint ma0 = 0x4B000000u | a, ma1 = 0x4B000000u | (a >> 8);
    const uint mb0 = 0x4B000000u | b, mb1 = 0x4B000000u | (b >> 8);
    const uint mc0 = 0x4B000000u | c, mc1 = 0x4B000000u | (c >> 8);
    accum += (as_type<float>(ma0 & 0x4B00003fu) - 8388608.0f) * x0; accum += (as_type<float>(ma0 & 0x4B0000c0u) - 8388608.0f) * x1; accum += (as_type<float>(ma1 & 0x4B00000fu) - 8388608.0f) * (x1 * 256.0f);
    accum += (as_type<float>(ma1 & 0x4B0000f0u) - 8388608.0f) * x2; accum += (as_type<float>(mb0 & 0x4B000003u) - 8388608.0f) * (x2 * 256.0f); accum += (as_type<float>(mb0 & 0x4B0000fcu) - 8388608.0f) * x3;
    accum += (as_type<float>(mb1 & 0x4B00003fu) - 8388608.0f) * x4; accum += (as_type<float>(mb1 & 0x4B0000c0u) - 8388608.0f) * x5; accum += (as_type<float>(mc0 & 0x4B00000fu) - 8388608.0f) * (x5 * 256.0f);
    accum += (as_type<float>(mc0 & 0x4B0000f0u) - 8388608.0f) * x6; accum += (as_type<float>(mc1 & 0x4B000003u) - 8388608.0f) * (x6 * 256.0f); accum += (as_type<float>(mc1 & 0x4B0000fcu) - 8388608.0f) * x7;
""" : """
    accum += qwen4_magic_u(a & 0x3fu) * x0; accum += qwen4_magic_u(a & 0xc0u) * x1; accum += qwen4_magic_u((a >> 8) & 0x0fu) * (x1 * 256.0f);
    accum += qwen4_magic_u((a >> 8) & 0xf0u) * x2; accum += qwen4_magic_u(b & 0x03u) * (x2 * 256.0f); accum += qwen4_magic_u(b & 0xfcu) * x3;
    accum += qwen4_magic_u((b >> 8) & 0x3fu) * x4; accum += qwen4_magic_u((b >> 8) & 0xc0u) * x5; accum += qwen4_magic_u(c & 0x0fu) * (x5 * 256.0f);
    accum += qwen4_magic_u(c & 0xf0u) * x6; accum += qwen4_magic_u((c >> 8) & 0x03u) * (x6 * 256.0f); accum += qwen4_magic_u((c >> 8) & 0xfcu) * x7;
"""
        return """
  const uint row = metal::min(uint(\(idArr)[ci]), uint(VOCAB) - 1u);
  const device uint4* wp = ((const device uint4*)head_w) + size_t(row) * 96u;
  const uint4 w0 = wp[lane], w1 = wp[32u + lane], w2 = wp[64u + lane];
  if (ci >= 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
  tg_u.row.w[sg][lane] = w0; tg_u.row.w[sg][32u + lane] = w1; tg_u.row.w[sg][64u + lane] = w2;
  tg_u.row.s[sg][lane] = head_s[size_t(row) * 32u + lane]; tg_u.row.b[sg][lane] = head_b[size_t(row) * 32u + lane];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup uint8_t* ws = ((const threadgroup uint8_t*)tg_u.row.w[sg]) + lane * 6u;
  const uint sidx = lane >> 3; float acc = 0.0f;
  _Pragma("clang loop unroll(disable)") for (uint k = 0u; k < 8u; ++k) {
    const threadgroup uint16_t* p = (const threadgroup uint16_t*)(ws + k * 192u);
    const uint a = p[0], b = p[1], c = p[2];
    const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
    const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
    float accum = 0.0f;
\(unpack)    acc += float(tg_u.row.s[sg][k * 4u + sidx]) * accum + tg_sum[k][lane] * float(tg_u.row.b[sg][k * 4u + sidx]);
  }
  const float score = float(T(simd_sum(acc)));
  if (lane == 0u) \(outArr)[ci] = score;
"""
    }

    private static func radixDescScan(target: String, outThr: String, outRem: String) -> String {
        """
{
  const uint bin = 255u - tid, c = metal::atomic_load_explicit(&tg_u.hist[bin], metal::memory_order_relaxed), sg_inc = simd_prefix_inclusive_sum(c);
  if (lane == 31u) tg_scan[sg] = sg_inc;
  if (tid == 0u) { \(outThr) = 0u; \(outRem) = \(target); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) { const uint ex = simd_prefix_exclusive_sum(lane < 8u ? tg_scan[lane] : 0u); if (lane < 8u) tg_scan[lane] = ex; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint inc = tg_scan[sg] + sg_inc, exc = inc - c;
  if (exc < \(target) && inc >= \(target)) { \(outThr) = bin; \(outRem) = \(target) - exc; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    }

    private static let wideScoreHeader = Qwen4ExpMagicDecodeExt.function + """
        inline uint qwen4_f32_to_ord16(float f) {
          if (metal::isnan(f)) return 1u;
          uint u = as_type<uint>(f);
          if (u == 0x80000000u) u = 0u;
          u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
          return u >> 16;
        }

        """

    private static func makeWideRescoreLaunches(
        listed: Bool, confidence: Bool, vocab: Int, k: Int, tiles: Int, confMode: RescoreConfMode, top2: Bool = false
    ) -> (score: MLXFast.MLXFastKernel.Launch, finish: MLXFast.MLXFastKernel.Launch, wideStats: Bool) {
        let parts = fusedParts(listed: listed, tiles: tiles), nCand = top2 ? parts * 2 : parts
        let wideStats = confidence && (confMode == .hybrid || confMode == .minP6)
        let finSfx = confidence ? "_gate\(confMode.suffix)" : ""
        let sfx = "_t\(tiles)\(top2 ? "_top2" : "")\(listed ? "_tail" : "")\(finSfx)"
        var ins: [String] = ["x", "out_peak", "out_best"]
        if confidence { ins.append("out_sum") }
        ins.append(contentsOf: ["cand_peak", "cand_best", "head_w", "head_s", "head_b"])
        if listed { ins.append("entries") }
        var stageNames: [String] = ["tg_val", "tg_id", "tg_pos"]
        var stageShapes: [[Int]] = [[32], [32], [32]]
        var stageDTypes: [DType] = [.float32, .int32, .uint32]
        if confidence { stageNames.append("meta"); stageShapes.append([5]); stageDTypes.append(.float32) }
        if wideStats {
            stageNames += ["tg_zsub", "tg_l6m", "tg_l6s"]
            stageShapes += [[32], [32], [32]]
            stageDTypes += [.float32, .float32, .float32]
        }
        let score = MLXFast.metalKernel(
            name: "qwen4_draft_wide_score\(sfx)", inputNames: ins, outputNames: stageNames,
            source: wideScoreDirectSource(listed: listed, confidence: confidence, wideStats: wideStats),
            header: wideScoreHeader, ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("PARTS", parts), ("N_CAND", nCand), ("PREFIX", 49_152), ("VOCAB", vocab), ("K", k)],
            grid: (32 * 32, 8, 1), threadGroup: (32, 8, 1), outputShapes: stageShapes, outputDTypes: stageDTypes)
        let finish = MLXFast.metalKernel(
            name: "qwen4_draft_wide_finish\(finSfx)", inputNames: stageNames,
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: wideFinishSource(confidence: confidence, confMode: confMode, wideStats: wideStats),
            ensureRowContiguous: true
        ).prepare(
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]], outputDTypes: confidence ? [.int32, .float32] : [.int32])
        return (score, finish, wideStats)
    }

    private static func wideScoreDirectSource(listed: Bool, confidence: Bool, wideStats: Bool) -> String {
        let mapId0 = mapColExpr("c", dest: "const int id0", listed: listed)
        let mapSlot = mapColExpr("col", dest: "my_ids[li]", listed: listed)
        let tgCond = wideStats ? "true" : "(tg == 0u)"
        let metaWrite = confidence ? """
if (tg == 0u) {
  const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak;
  const float rowMax = winner < 0x80000000u ? metal::numeric_limits<float>::quiet_NaN() : (peak == -metal::numeric_limits<float>::max() ? -metal::numeric_limits<float>::infinity() : peak);
  meta[0] = metal::precise::exp(rowMax - lse); meta[1] = peak; meta[2] = sum;
  meta[3] = (winner >= 0x80000000u && peak > -metal::numeric_limits<float>::max() && !metal::isinf(peak) && metal::isfinite(lse)) ? 1.0f : 0.0f;
  meta[4] = as_type<float>(id0);
}
""" : ""
        let sumAcc = confidence ? "if (tg == 0u) { const float s = out_sum[idx]; if (s > 0.0f) sm0 += p == peak ? s : s * metal::fast::exp(p - peak); }" : ""
        let statsEmit = wideStats ? """
  const int id0 = tg_id0; const float pk = tg_peak_val;
  float zs = 0.0f, lm = -metal::numeric_limits<float>::max(), ls = 0.0f;
  for (uint i = 0u; i < my_count; ++i) {
    const uint p = my_pos[i]; if (p == 0xffffffffu || (p > 0u && my_ids[i] == id0)) continue;
    const float v = my_scores[i];
    if (!metal::isnan(v) && !metal::isinf(pk)) {
      zs += metal::precise::exp(my_p4[i] - pk);
      if (v > lm) { ls = (ls > 0.0f) ? (ls * metal::precise::exp(lm - v) + 1.0f) : 1.0f; lm = v; }
      else { ls += (v == lm) ? 1.0f : metal::precise::exp(v - lm); }
    }
  }
  tg_zsub[tg] = zs; tg_l6m[tg] = lm; tg_l6s[tg] = ls;
""" : ""
        return """
constexpr uint N_TG = 32u, MAX_E = (uint(N_CAND) + 255u) / 256u, MAX_LOCAL = (uint(K) + N_TG) / N_TG + 1u;
threadgroup float tg_xt[8][8][32], tg_sum[8][32], tg_rv[8], tg_peak_val, my_scores[MAX_LOCAL];
\(confidence ? "threadgroup float tg_rs[8];\n" : "")\(wideStats ? "threadgroup float my_p4[MAX_LOCAL];\n" : "")threadgroup uint tg_ri[8], tg_scan[8], tg_scan2[8], tg_hi, tg_lo, tg_rem1, tg_rem2, tg_ngt, my_pos[MAX_LOCAL];
threadgroup int tg_id0, my_ids[MAX_LOCAL];
threadgroup union { metal::atomic_uint hist[256]; struct { uint4 w[8][96]; T s[8][32], b[8][32]; } row; } tg_u;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane, tg = threadgroup_position_in_grid.x;
\(loadX6Bit)
metal::atomic_store_explicit(&tg_u.hist[tid], 0u, metal::memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
float pk0 = -metal::numeric_limits<float>::max();
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND)) {
    const uint b = cand_best[idx];
    if (b != 0xffffffffu) {
      const float pv = cand_peak[idx];
      metal::atomic_fetch_add_explicit(&tg_u.hist[qwen4_f32_to_ord16(pv) >> 8], 1u, metal::memory_order_relaxed);
      if (\(tgCond) && idx < uint(PARTS)) pk0 = metal::max(pk0, pv);
    }
  }
}
if (\(tgCond)) { pk0 = simd_max(pk0); if (lane == 0u) tg_rv[sg] = pk0; }
threadgroup_barrier(mem_flags::mem_threadgroup);
\(radixDescScan(target: "uint(K)", outThr: "tg_hi", outRem: "tg_rem1"))
const uint hi_thr = tg_hi, rem1 = tg_rem1;
metal::atomic_store_explicit(&tg_u.hist[tid], 0u, metal::memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND) && cand_best[idx] != 0xffffffffu) {
    const uint o = qwen4_f32_to_ord16(cand_peak[idx]);
    if ((o >> 8) == hi_thr) metal::atomic_fetch_add_explicit(&tg_u.hist[o & 0xffu], 1u, metal::memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
\(radixDescScan(target: "rem1", outThr: "tg_lo", outRem: "tg_rem2"))
if (\(tgCond)) {
  const float peak = simd_max(lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max());
  uint win0 = 0xffffffffu;\(confidence ? " float sm0 = 0.0f;" : "")
  _Pragma("clang loop unroll(disable)") for (uint idx = tid; idx < uint(PARTS); idx += 256u) {
    const uint b = out_best[idx]; const float p = b != 0xffffffffu ? out_peak[idx] : -INFINITY;
    if (b < 0x80000000u || (b != 0xffffffffu && p == peak)) win0 = metal::min(win0, b);
    \(sumAcc)
  }
  win0 = simd_min(win0); if (lane == 0u) tg_ri[sg] = win0;
  \(confidence ? "if (tg == 0u) { sm0 = simd_sum(sm0); if (lane == 0u) tg_rs[sg] = sm0; }" : "")
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint winner = simd_min(lane < 8u ? tg_ri[lane] : 0xffffffffu);
    \(confidence ? "const float sum = tg == 0u ? simd_sum(lane < 8u ? tg_rs[lane] : 0.0f) : 0.0f;" : "")
    if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(mapId0) tg_id0 = id0; tg_peak_val = peak;\n\(metaWrite) }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint thr16 = (hi_thr << 8) | tg_lo, rem2 = tg_rem2; uint my_gt = 0u, my_eq = 0u;
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND) && cand_best[idx] != 0xffffffffu) {
    const uint o = qwen4_f32_to_ord16(cand_peak[idx]);
    if (o > thr16) ++my_gt; else if (o == thr16) ++my_eq;
  }
}
const uint ex_gt_l = simd_prefix_exclusive_sum(my_gt), ex_eq_l = simd_prefix_exclusive_sum(my_eq);
const uint sm_gt = simd_sum(my_gt), sm_eq = simd_sum(my_eq);
if (lane == 0u) { tg_scan[sg] = sm_gt; tg_scan2[sg] = sm_eq; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  const uint s1 = lane < 8u ? tg_scan[lane] : 0u, s2 = lane < 8u ? tg_scan2[lane] : 0u;
  const uint e1 = simd_prefix_exclusive_sum(s1), e2 = simd_prefix_exclusive_sum(s2), tot_gt = simd_sum(s1);
  if (lane < 8u) { tg_scan[lane] = e1; tg_scan2[lane] = e2; }
  if (lane == 0u) tg_ngt = tot_gt;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint my_count = (uint(K) + N_TG - tg) >> 5;
if (tid < my_count) my_pos[tid] = 0xffffffffu;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tg == 0u && tid == 0u) { my_ids[0] = tg_id0; my_pos[0] = 0u; \(wideStats ? "my_p4[0] = tg_peak_val;" : "") }
uint cur_gt = tg_scan[sg] + ex_gt_l, cur_eq = tg_scan2[sg] + ex_eq_l; const uint n_gt = tg_ngt;
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND)) {
    const uint b = cand_best[idx];
    if (b != 0xffffffffu) {
      const float pv = cand_peak[idx]; const uint o = qwen4_f32_to_ord16(pv); uint rank = 0xffffffffu;
      if (o > thr16) rank = cur_gt++;
      else if (o == thr16) { const uint ep = cur_eq++; if (ep < rem2) rank = n_gt + ep; }
      if (rank < uint(K)) {
        const uint slot = 1u + rank;
        if ((slot & 31u) == tg) {
          const uint li = slot >> 5, col = b & 0x7fffffffu;
          \(mapSlot) my_pos[li] = slot; \(wideStats ? "my_p4[li] = pv;" : "")
        }
      }
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint ci = sg; ci < my_count; ci += 8u) { if (my_pos[ci] == 0xffffffffu) continue;\n\(score6BitRowTGP(idArr: "my_ids", outArr: "my_scores"))}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
  float bv = -INFINITY; int bid = 0; uint bpos = 0xffffffffu;
  for (uint i = 0u; i < my_count; ++i) {
    const uint p = my_pos[i]; if (p == 0xffffffffu) continue; const float v = my_scores[i];
    if (bpos == 0xffffffffu || (!metal::isnan(bv) && metal::isnan(v)) || v > bv
        || ((v == bv || (metal::isnan(bv) && metal::isnan(v))) && p < bpos)) { bv = v; bid = my_ids[i]; bpos = p; }
  }
  tg_val[tg] = bv; tg_id[tg] = bid; tg_pos[tg] = bpos;
\(statsEmit)}
"""
    }

    private static func wideFinishSource(confidence: Bool, confMode: RescoreConfMode, wideStats: Bool) -> String {
        let confBlock: String
        if !confidence { confBlock = "" }
        else if !wideStats {
            confBlock = confMode == .nan
                ? "const int winId = tg_id[winLane]; if (lane == 0u) probability[0] = (winId == as_type<int>(meta[4])) ? meta[0] : metal::numeric_limits<float>::quiet_NaN();"
                : "if (lane == 0u) probability[0] = meta[0];"
        } else {
            let formula = confMode == .minP6
                ? "probability[0] = (meta[3] < 0.5f || metal::isnan(bv) || za <= 0.0f) ? meta[0] : metal::min(meta[0], 1.0f / za);"
                : "if (meta[3] < 0.5f || metal::isnan(bv)) { probability[0] = meta[0]; } else { const float zt = metal::max(0.0f, meta[2] - zs), zh = (zt > 0.0f ? (zt * metal::precise::exp(meta[1] - bv)) : 0.0f) + za; probability[0] = (zh > 1.0f) ? (1.0f / zh) : 1.0f; }"
            confBlock = "const float bv = simd_broadcast(v, winLane), zs = simd_sum(tg_zsub[lane]), lm = tg_l6m[lane], ls = tg_l6s[lane], za = simd_sum((ls > 0.0f && !metal::isnan(bv)) ? (lm == bv ? ls : ls * metal::precise::exp(lm - bv)) : 0.0f);\nif (lane == 0u) { \(formula) }"
        }
        return """
const uint lane = thread_index_in_simdgroup, p = tg_pos[lane]; const float v = tg_val[lane]; const bool valid = (p != 0xffffffffu);
const uint nanPos = simd_min((valid && metal::isnan(v)) ? p : 0xffffffffu); uint winLane = 0u;
if (nanPos != 0xffffffffu) { winLane = simd_min(p == nanPos ? lane : 32u); }
else { const float mx = simd_max(valid ? v : -INFINITY); const uint bp = simd_min((valid && v == mx) ? p : 0xffffffffu); winLane = simd_min(p == bp ? lane : 32u); }
if (lane == 0u) token[0] = tg_id[winLane];
\(confBlock)
"""
    }

    private static func lowBitPartialSource(spec: LowBitSpec, listed: Bool, confidence: Bool, top2: Bool) -> String {
        let is3 = spec.bits == 3
        let kPasses = is3 ? 2 : 4, wStr = is3 ? 96 : 32
        let unpack3 = decode2Enabled ? """
      const uint b24 = c == 0u ? w0[r] : (c == 1u ? ((w0[r] >> 24) | (w1[r] << 8)) : (c == 2u ? ((w1[r] >> 16) | (w2[r] << 16)) : (w2[r] >> 8)));
      const uint mlo = 0x4B000000u | b24, mhi = 0x4B000000u | (b24 >> 12);
      acc[r] += (as_type<float>(mlo & 0x4B000007u) - 8388608.0f) * x0 + (as_type<float>(mlo & 0x4B000038u) - 8388608.0f) * sx1 + (as_type<float>(mlo & 0x4B0001c0u) - 8388608.0f) * sx2 + (as_type<float>(mlo & 0x4B000e00u) - 8388608.0f) * sx3
              + (as_type<float>(mhi & 0x4B000007u) - 8388608.0f) * x4 + (as_type<float>(mhi & 0x4B000038u) - 8388608.0f) * sx5 + (as_type<float>(mhi & 0x4B0001c0u) - 8388608.0f) * sx6 + (as_type<float>(mhi & 0x4B000e00u) - 8388608.0f) * sx7;
""" : """
      const uint b24 = c == 0u ? (w0[r] & 0xffffffu) : (c == 1u ? ((w0[r] >> 24) | ((w1[r] & 0xffffu) << 8)) : (c == 2u ? ((w1[r] >> 16) | ((w2[r] & 0xffu) << 16)) : (w2[r] >> 8)));
      const uint lo = b24 & 0xfffu, hi = b24 >> 12;
      acc[r] += qwen4_magic_u(lo & 0x7u) * x0 + qwen4_magic_u(lo & 0x38u) * sx1 + qwen4_magic_u(lo & 0x1c0u) * sx2 + qwen4_magic_u(lo & 0xe00u) * sx3
              + qwen4_magic_u(hi & 0x7u) * x4 + qwen4_magic_u(hi & 0x38u) * sx5 + qwen4_magic_u(hi & 0x1c0u) * sx6 + qwen4_magic_u(hi & 0xe00u) * sx7;
"""
        let unpack2 = decode2Enabled ? """
      const uint wm = 0x4B000000u | (wv[r] >> sh);
      acc[r] += x0 * (as_type<float>(wm & 0x4B000003u) - 8388608.0f) + sx1 * (as_type<float>(wm & 0x4B00000cu) - 8388608.0f) + sx2 * (as_type<float>(wm & 0x4B000030u) - 8388608.0f) + sx3 * (as_type<float>(wm & 0x4B0000c0u) - 8388608.0f);
""" : """
      const uint wb = (wv[r] >> sh) & 0xffu;
      acc[r] += x0 * qwen4_magic_u(wb & 0x03u) + sx1 * qwen4_magic_u(wb & 0x0cu) + sx2 * qwen4_magic_u(wb & 0x30u) + sx3 * qwen4_magic_u(wb & 0xc0u);
"""
        let innerLoop = is3 ? """
  const uint4 w0 = pK[uint(SB_CNT) + lane], w1 = pK[uint(SB_CNT) + 32u + lane], w2 = pK[uint(SB_CNT) + 64u + lane];
  const threadgroup T* xp = tg_x + k * 1024u + lane * 32u;
  _Pragma("clang loop unroll(disable)") for (uint c = 0u; c < 4u; ++c) {
    const threadgroup T* xc = xp + c * 8u;
    const float x0 = float(xc[0]), x1 = float(xc[1]), x2 = float(xc[2]), x3 = float(xc[3]), x4 = float(xc[4]), x5 = float(xc[5]), x6 = float(xc[6]), x7 = float(xc[7]);
    xsum += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    const float sx1 = x1 * 0.125f, sx2 = x2 * 0.015625f, sx3 = x3 * 0.001953125f, sx5 = x5 * 0.125f, sx6 = x6 * 0.015625f, sx7 = x7 * 0.001953125f;
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
\(unpack3)    }
  }
""" : """
  const uint4 wv = pK[uint(SB_CNT) + lane];
  const threadgroup T* xp = tg_x + k * 512u + lane * 16u;
  _Pragma("clang loop unroll(disable)") for (uint c = 0u; c < 4u; ++c) {
    const threadgroup T* xc = xp + c * 4u;
    const float x0 = float(xc[0]), x1 = float(xc[1]), x2 = float(xc[2]), x3 = float(xc[3]);
    xsum += x0 + x1 + x2 + x3;
    const float sx1 = x1 * 0.25f, sx2 = x2 * 0.0625f, sx3 = x3 * 0.015625f; const uint sh = c * 8u;
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
\(unpack2)    }
  }
"""
        let prefixCore = """
const device uint4* pBase = ((const device uint4*)panel) + size_t(base >> 2) * (\(kPasses)u * (uint(SB_CNT) + \(wStr)u));
float result[4] = {};
_Pragma("clang loop unroll(disable)") for (uint k = 0u; k < \(kPasses)u; ++k) {
  const device uint4* pK = pBase + k * (uint(SB_CNT) + \(wStr)u);
  const uint4 sb = pK[(uint(SB_CNT) == 8u) ? (lane >> 2) : (lane >> 1)];
  float acc[4] = {}; float xsum = 0.0f;
\(innerLoop)  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
    const ushort2 pair = as_type<ushort2>(sb[r]);
    result[r] += float(as_type<half>(pair.x)) * acc[r] + xsum * float(as_type<half>(pair.y));
  }
}
"""
        let tail = listed ? partialTail4Bit(
            xLoad: """
            const threadgroup T* xp = tg_x + k * 512u + lane * 16u; float xt[16], sum = 0.0f;
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i += 4) {
              const float v0 = float(xp[i]), v1 = float(xp[i+1]), v2 = float(xp[i+2]), v3 = float(xp[i+3]);
              sum += v0 + v1 + v2 + v3; xt[i] = v0; xt[i+1] = v1 / 16.0f; xt[i+2] = v2 / 256.0f; xt[i+3] = v3 / 4096.0f;
            }
            """,
            dot: Qwen4ExpMagicDecodeExt.draftListText(fusedDot4, on: true),
            loopHead: "const uint off = (tgBase - uint(PREFIX)) + simd * 4u; if (off < cnt) {",
            confidence: confidence, top2: top2) : "}"
        return """
threadgroup T tg_x[2048]; threadgroup float tg_peak[8]; threadgroup uint tg_best[8];
\(top2 ? "threadgroup float tg_peak2[8]; threadgroup uint tg_best2[8];" : "")
\(confidence ? "threadgroup float tg_sum[8];" : "")
const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup, tid = simd * 32u + lane;
((threadgroup uint4*)tg_x)[tid] = ((const device uint4*)x)[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint tgIdx = threadgroup_position_in_grid.z, tgBase = tgIdx * 32u;
float pk = -metal::numeric_limits<float>::max(); uint col = 0xffffffffu, nanC = 0xffffffffu;
\(top2 ? "float pk2 = -metal::numeric_limits<float>::max(); uint col2 = 0xffffffffu, nanC2 = 0xffffffffu;" : "")
\(confidence ? "float sm = 0.0f;" : "")
\(listed ? "if (tgBase < uint(PREFIX)) {" : "{")
  const uint base = tgBase + simd * 4u;
\(prefixCore)
\(fusedTileReduce(tailGuard: false, confidence: confidence, top2: top2))
\(tail)
\(partialTGEpilogue(confidence: confidence, writeCand: "", top2: top2))
"""
    }

    private static func partialTail4Bit(xLoad: String, dot: String, loopHead: String, confidence: Bool, top2: Bool = false) -> String {
        """
} else {
  const uint cnt = uint(entries[0]);
  \(loopHead)
    const uint base = uint(PREFIX) + off; uint4 rows;
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) rows[r] = metal::min(uint(entries[1u + off + r]), uint(MAX_ROW));
    float result[4] = {};
    _Pragma("clang loop unroll(disable)") for (uint k = 0u; k < 4u; ++k) {
      const uint grp = k * 8u + (lane >> 2);
      \(xLoad)
      _Pragma("clang loop unroll(disable)") for (uint r = 0u; r < 4u; ++r) {
        const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + rows[r] * 256u + k * 64u + lane * 2u)));
        const uint idx = rows[r] * 32u + grp; const float s = float(scales[idx]), b = float(biases[idx]);
        \(dot)
      }
    }
    \(fusedTileReduce(tailGuard: true, confidence: confidence, top2: top2))
  }
}
"""
    }

    private static func partialTGEpilogue(confidence: Bool, writeCand: String, top2: Bool = false) -> String {
        let rSum = confidence
            ? "const float s = lane < 8u ? tg_sum[lane] : 0.0f; const float tgSum = simd_sum(s > 0.0f ? (p == tgPeak ? s : s * metal::fast::exp(p - tgPeak)) : 0.0f);"
            : ""
        let save2 = top2 ? "tg_peak2[simd] = pk2; tg_best2[simd] = metal::min(nanC2, col2 != 0xffffffffu ? (0x80000000u | col2) : 0xffffffffu);" : ""
        let reduce2 = top2 ? """
  const bool ok2 = (lane < 16u) && !(lane < 8u && tg_best[lane] == tgBest);
  const float p2 = ok2 ? (lane < 8u ? tg_peak[lane] : tg_peak2[lane - 8u]) : -metal::numeric_limits<float>::max();
  const float tgPeak2 = simd_max(p2); uint c2 = 0xffffffffu;
  if (ok2) { const uint b2 = lane < 8u ? tg_best[lane] : tg_best2[lane - 8u]; if (b2 < 0x80000000u || (b2 != 0xffffffffu && p2 == tgPeak2)) c2 = b2; }
  const uint tgBest2 = simd_min(c2);
""" : ""
        let out2 = top2 ? " out_peak[uint(PARTS) + tgIdx] = tgPeak2; out_best[uint(PARTS) + tgIdx] = tgBest2;" : ""
        return """
if (lane == 0u) {
  const uint best = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu);
  tg_peak[simd] = pk; tg_best[simd] = best; \(save2) \(writeCand) \(confidence ? "tg_sum[simd] = sm;" : "")
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd == 0u) {
  const float p = lane < 8u ? tg_peak[lane] : -metal::numeric_limits<float>::max();
  const float tgPeak = simd_max(p); uint cand = 0xffffffffu;
  if (lane < 8u) { const uint b = tg_best[lane]; if (b < 0x80000000u || (b != 0xffffffffu && p == tgPeak)) cand = b; }
  const uint tgBest = simd_min(cand); \(rSum)
\(reduce2)  if (lane == 0u) { out_peak[tgIdx] = tgPeak; out_best[tgIdx] = tgBest; \(confidence ? "out_sum[tgIdx] = tgSum;" : "")\(out2) }
}
"""
    }

    /// 2-stage low-barrier rescore (`3` barriers for `!confidence` or `!selfCand`,
    /// `4` for `selfCand && confidence` vs `19-21` in v1) + `tg_u` TGP union
    /// supporting up to `K=64` in `<= 23.9 KiB` + 3 coalesced `uint4` burst loads.
    private static func rescoreFusedFastSource(
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, selfCand: Bool
    ) -> String {
        let customConf = confidence && confMode != .stock
        let trackP4 = customConf && confMode.needsP4
        let map0 = mapColExpr("c", dest: "cand_ids[0]", listed: listed)
        let mapK = mapColExpr("col", dest: "cand_ids[1u + iter]", listed: listed)
        let extraTG =
            (selfCand && confidence ? "threadgroup float tg_rs[8];\n" : "")
            + (customConf ? "threadgroup float tg_peak, tg_lse, tg_exp_sum, tg_p4; threadgroup uint tg_win_enc;\n" : "")
            + (trackP4 ? "threadgroup float cand_p4[K + 1], uniq_p4[K + 1];\n" : "")
        let saveP4K = trackP4 ? "cand_p4[1u + iter] = tv;" : ""
        let saveP4FB = trackP4 ? "cand_p4[1u + iter] = tg_peak;" : ""
        let copyP4_0 = trackP4 ? "uniq_p4[0] = cand_p4[0];" : ""
        let copyP4 = trackP4 ? "uniq_p4[nu] = cand_p4[i];" : ""
        let tailDup = listed ? "if (!dup && id >= int(PREFIX)) { for (uint j = 1u; j < nu; ++j) if (uniq_ids[j] == id) { dup = true; break; } }" : ""
        let probTail = rescoreProbTail(confMode, customConf: customConf)
        let preBarrier1: String
        let midFinish: String
        let sg0Finish: String
        if selfCand && !confidence {
            preBarrier1 = """
pk0 = simd_max(pk0);
uint win0 = 0xffffffffu;
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == pk0)) win0 = metal::min(win0, b);
}
win0 = simd_min(win0);
if (lane == 0u) { tg_rv[sg] = pk0; tg_ri[sg] = win0; }
"""
            midFinish = ""
            sg0Finish = """
  const float p = lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max();
  const float peak = simd_max(p);
  uint c0 = 0xffffffffu;
  if (lane < 8u) { const uint b = tg_ri[lane]; if (b < 0x80000000u || (b != 0xffffffffu && p == peak)) c0 = b; }
  const uint winner = simd_min(c0);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
"""
        } else if selfCand {
            preBarrier1 = "pk0 = simd_max(pk0); if (lane == 0u) tg_rv[sg] = pk0;"
            midFinish = """
const float peak = simd_max(lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max());
uint win0 = 0xffffffffu; float sm0 = 0.0f;
_Pragma("clang loop unroll(disable)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(PARTS)) {
    const uint b = cand_best[idx];
    const float p = b != 0xffffffffu ? cand_peak[idx] : -INFINITY;
    if (b < 0x80000000u || (b != 0xffffffffu && p == peak)) win0 = metal::min(win0, b);
    const float s = out_sum[idx];
    if (s > 0.0f) sm0 += p == peak ? s : s * metal::fast::exp(p - peak);
  }
}
win0 = simd_min(win0); if (lane == 0u) tg_ri[sg] = win0;
sm0 = simd_sum(sm0); if (lane == 0u) tg_rs[sg] = sm0;
threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            sg0Finish = """
  const uint winner = simd_min(lane < 8u ? tg_ri[lane] : 0xffffffffu);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
  const float sum = simd_sum(lane < 8u ? tg_rs[lane] : 0.0f);
  \(probFinalExpr(saveState: customConf, savePeak0: trackP4))
"""
        } else {
            preBarrier1 = ""
            midFinish = ""
            sg0Finish = fusedFinishBody(
                dest: "cand_ids[0]", listed: listed, confidence: confidence,
                saveState: customConf, savePeak0: trackP4)
        }
        return """
constexpr uint MAX_E = (uint(N_CAND) + 255u) / 256u, SG_TK = 8u * uint(K), M_E = (SG_TK + 31u) / 32u;
threadgroup float tg_xt[8][8][32], tg_sum[8][32], tg_rv[8], cand_scores[K + 1];
threadgroup uint tg_ri[8], tg_nu;
threadgroup int cand_ids[K + 1], uniq_ids[K + 1];
threadgroup union {
  struct { float v[SG_TK]; uint i[SG_TK], b[SG_TK]; } tk;
  struct { uint4 w[8][96]; T s[8][32], b[8][32]; } row;
} tg_u;
\(extraTG)const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane;
\(loadX6Bit)
float lpk[MAX_E]; uint lbest[MAX_E], amask = 0u;\(selfCand ? " float pk0 = -metal::numeric_limits<float>::max();" : "")
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u, b = idx < uint(N_CAND) ? cand_best[idx] : 0xffffffffu;
  const float pv = b != 0xffffffffu ? cand_peak[idx] : -INFINITY;
  lbest[e] = b; lpk[e] = pv;
  if (b != 0xffffffffu) { amask |= (1u << e);\(selfCand ? " pk0 = metal::max(pk0, pv);" : "") }
}
\(preBarrier1)
_Pragma("clang loop unroll(disable)")
for (uint iter = 0u; iter < uint(K); ++iter) {
  float tv = -INFINITY; uint ti = 0xffffffffu, tb = 0xffffffffu, ts = MAX_E;
  _Pragma("clang loop unroll(full)")
  for (uint e = 0u; e < MAX_E; ++e) {
    if ((amask & (1u << e)) != 0u) {
      const float v = lpk[e]; const uint idx = tid + e * 256u;
      if (ti == 0xffffffffu || v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; tb = lbest[e]; ts = e; }
    }
  }
  const float smx = simd_max(tv);
  const uint si = simd_min((ti != 0xffffffffu && tv == smx) ? ti : 0xffffffffu);
  if (ti == si && si != 0xffffffffu) {
    tg_u.tk.v[sg * uint(K) + iter] = tv; tg_u.tk.i[sg * uint(K) + iter] = si; tg_u.tk.b[sg * uint(K) + iter] = tb;
    amask &= ~(1u << ts);
  } else if (lane == 0u && si == 0xffffffffu) {
    tg_u.tk.v[sg * uint(K) + iter] = -INFINITY; tg_u.tk.i[sg * uint(K) + iter] = 0xffffffffu; tg_u.tk.b[sg * uint(K) + iter] = 0xffffffffu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
\(midFinish)
if (sg == 0u) {
\(sg0Finish)
  float mv[M_E]; uint mi[M_E], mb[M_E], mmask = 0u;
  _Pragma("clang loop unroll(disable)")
  for (uint e = 0u; e < M_E; ++e) {
    const uint pos = lane + e * 32u;
    const uint idx = pos < SG_TK ? tg_u.tk.i[pos] : 0xffffffffu;
    mv[e] = idx != 0xffffffffu ? tg_u.tk.v[pos] : -INFINITY;
    mi[e] = idx; mb[e] = idx != 0xffffffffu ? tg_u.tk.b[pos] : 0xffffffffu;
    if (idx != 0xffffffffu) mmask |= (1u << e);
  }
  _Pragma("clang loop unroll(disable)")
  for (uint iter = 0u; iter < uint(K); ++iter) {
    float tv = -INFINITY; uint ti = 0xffffffffu, tb = 0xffffffffu, ts = M_E;
    _Pragma("clang loop unroll(disable)")
    for (uint e = 0u; e < M_E; ++e) {
      if ((mmask & (1u << e)) != 0u) {
        const float v = mv[e]; const uint idx = mi[e];
        if (ti == 0xffffffffu || v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; tb = mb[e]; ts = e; }
      }
    }
    const float gmx = simd_max(tv);
    const uint gi = simd_min((ti != 0xffffffffu && tv == gmx) ? ti : 0xffffffffu);
    if (ti == gi && gi != 0xffffffffu) {
      const uint col = tb & 0x7fffffffu; \(mapK) \(saveP4K) mmask &= ~(1u << ts);
    } else if (lane == 0u && gi == 0xffffffffu) { cand_ids[1u + iter] = cand_ids[0]; \(saveP4FB) }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint nu = 1u; const int id0 = cand_ids[0]; uniq_ids[0] = id0; \(copyP4_0)
    for (uint i = 1u; i <= uint(K); ++i) {
      const int id = cand_ids[i]; bool dup = (id == id0);
      \(tailDup)
      if (!dup) { \(copyP4) uniq_ids[nu++] = id; }
    }
    tg_nu = nu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint nu = tg_nu;
for (uint ci = sg; ci < nu; ci += 8u) {
\(score6BitRowTGP(idArr: "uniq_ids", outArr: "cand_scores"))}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
  float bv = cand_scores[0]; uint bi = 0u;
  for (uint i = 1u; i < nu; ++i) {
    const float v = cand_scores[i];
    if ((!metal::isnan(bv) && metal::isnan(v)) || v > bv) { bv = v; bi = i; }
  }
  token[0] = uniq_ids[bi];
\(probTail)
}
"""
    }

    private static let fusedDot4: String = decode2Enabled ? """
        float accum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) {
          const uint wm = 0x4B000000u | uint(ws[i]);
          accum += (xt[4*i] * (as_type<float>(wm & 0x4B00000fu) - 8388608.0f)
                + xt[4*i+1] * (as_type<float>(wm & 0x4B0000f0u) - 8388608.0f)
                + xt[4*i+2] * (as_type<float>(wm & 0x4B000f00u) - 8388608.0f)
                + xt[4*i+3] * (as_type<float>(wm & 0x4B00f000u) - 8388608.0f));
        }
        result[r] += s * accum + sum * b;
        """ : """
        float accum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i)
          accum += (xt[4*i] * (ws[i] & 0x000f) + xt[4*i+1] * (ws[i] & 0x00f0)
                + xt[4*i+2] * (ws[i] & 0x0f00) + xt[4*i+3] * (ws[i] & 0xf000));
        result[r] += s * accum + sum * b;
        """

    private static func fusedTileReduce(tailGuard: Bool, confidence: Bool, top2: Bool = false) -> String {
        let g = tailGuard ? "if (off + r < cnt) " : ""
        let gate = confidence
            ? "if (sm > 0.0f && prev != pk) sm *= metal::fast::exp(prev - pk); _Pragma(\"clang loop unroll(full)\") for (uint r = 0; r < 4; ++r) { \(g)sm += metal::fast::exp(vals[r] - pk); }"
            : ""
        let track2 = top2 ? """
  const uint win1 = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu) & 0x7fffffffu;
  _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; ++r) { \(g){ const uint c = base + r; if (c != win1) { const float v = vals[r]; if (col2 == 0xffffffffu) col2 = c; if (metal::isnan(v)) nanC2 = metal::min(nanC2, c); if (pk2 < v) { pk2 = v; col2 = c; } } } }
""" : ""
        return """
float vals[4];
_Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; ++r) vals[r] = float(T(simd_sum(result[r])));
if (lane == 0) {
  const float prev = pk;
  _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; ++r) { \(g){ const float v = vals[r]; const uint c = base + r; if (col == 0xffffffffu) col = c; if (metal::isnan(v)) nanC = metal::min(nanC, c); if (pk < v) { pk = v; col = c; } } }
  \(gate)
\(track2)}
"""
    }

    private static func fusedPartialSource(
        listed: Bool, confidence: Bool, tiles: Int = 8, panel: Bool = false, top2: Bool = false
    ) -> String {
        let tailLoopHead = tiles == 1
            ? "const uint off = (tgBase - uint(PREFIX)) + simd * 4u;\n          if (off < cnt) {"
            : "for (uint tile = 0; tile < 2u; ++tile) {\n            const uint off = tile * 32u + simd * 4u;\n            if (off >= cnt) break;"
        let tail = listed ? partialTail4Bit(
            xLoad: "const float sum = tg_x[k][16][lane]; float xt[16]; _Pragma(\"clang loop unroll(full)\") for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];",
            dot: fusedDot4, loopHead: tailLoopHead, confidence: confidence, top2: top2) : "}"
        let prefixCore = panel ? """
const device uint4* pBase = ((const device uint4*)panel) + size_t(base >> 2) * 288u;
float result[4] = {};
_Pragma("clang loop unroll(disable)")
for (uint k = 0; k < 4; ++k) {
  const device uint4* pK = pBase + k * 72u;
  const uint4 sb = pK[lane >> 2], raw01 = pK[8u + lane], raw23 = pK[40u + lane];
  const float sum = tg_x[k][16][lane]; float xt[16];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];
  const uint2 raws[4] = { raw01.xy, raw01.zw, raw23.xy, raw23.zw };
  _Pragma("clang loop unroll(disable)")
  for (uint r = 0; r < 4; ++r) {
    const ushort4 ws = as_type<ushort4>(raws[r]);
    const ushort2 pair = as_type<ushort2>(sb[r]);
    const float s = float(as_type<T>(pair.x)), b = float(as_type<T>(pair.y));
    \(fusedDot4)
  }
}
""" : """
const device uint* wTile = w + base * 256u + lane * 2u;
const device uint4* pTile = ((const device uint4*)pairs) + (base / 4u) * 32u + (lane / 4u);
float result[4] = {};
_Pragma("clang loop unroll(disable)")
for (uint k = 0; k < 4; ++k) {
  const uint4 sb = pTile[k * 8u];
  const float sum = tg_x[k][16][lane]; float xt[16];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];
  uint2 raw[4];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < 4; ++r) raw[r] = uint2(*(const device packed_uint2*)(wTile + r * 256u + k * 64u));
  _Pragma("clang loop unroll(disable)")
  for (uint r = 0; r < 4; ++r) {
    const ushort4 ws = as_type<ushort4>(raw[r]);
    const ushort2 pair = as_type<ushort2>(sb[r]);
    const float s = float(as_type<T>(pair.x)), b = float(as_type<T>(pair.y));
    \(fusedDot4)
  }
}
"""
        let prefixBody = tiles == 1
            ? "const uint base = tgBase + simd * 4u;\n\(prefixCore)\n\(fusedTileReduce(tailGuard: false, confidence: confidence, top2: top2))"
            : "for (uint tile = 0; tile < uint(TILES_PER_TG); ++tile) {\nconst uint base = tgBase + tile * 32u + simd * 4u;\n\(prefixCore)\n\(fusedTileReduce(tailGuard: false, confidence: confidence))\n}"
        let writeCand = tiles == 8
            ? "cand_peak[tgIdx * 8u + simd] = pk; cand_best[tgIdx * 8u + simd] = best;"
            : ""
        return """
        threadgroup float tg_x[4][17][32], tg_peak[8];
        threadgroup uint tg_best[8];
        \(top2 ? "threadgroup float tg_peak2[8]; threadgroup uint tg_best2[8];" : "")
        \(confidence ? "threadgroup float tg_sum[8];" : "")
        const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
        if (simd < 4u) {
          const device T* v = x + simd * 512u + lane * 16u;
          float sum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; i += 4) {
            sum += float(v[i]) + float(v[i+1]) + float(v[i+2]) + float(v[i+3]);
            tg_x[simd][i][lane] = float(v[i]); tg_x[simd][i+1][lane] = float(v[i+1]) / 16.0f;
            tg_x[simd][i+2][lane] = float(v[i+2]) / 256.0f; tg_x[simd][i+3][lane] = float(v[i+3]) / 4096.0f;
          }
          tg_x[simd][16][lane] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tgIdx = threadgroup_position_in_grid.z, tgBase = tgIdx * (uint(TILES_PER_TG) * 32u);
        float pk = -metal::numeric_limits<float>::max();
        uint col = 0xffffffffu, nanC = 0xffffffffu;
        \(top2 ? "float pk2 = -metal::numeric_limits<float>::max(); uint col2 = 0xffffffffu, nanC2 = 0xffffffffu;" : "")
        \(confidence ? "float sm = 0.0f;" : "")
        \(listed ? "if (tgBase < uint(PREFIX)) {" : "{")
          \(prefixBody)
        \(tail)
        \(partialTGEpilogue(confidence: confidence, writeCand: writeCand, top2: top2))
        """
    }

    private static func fusedFinishBody(
        dest: String, listed: Bool, confidence: Bool,
        saveState: Bool = false, savePeak0: Bool = false
    ) -> String {
        let tok = mapColExpr("c", dest: dest, listed: listed)
        let conf = confidence ? """
        float sum = 0.0f;
        for (uint i = lane; i < uint(PARTS); i += 32u) {
          const float s = out_sum[i];
          if (s > 0.0f) { const float p = out_peak[i]; sum += p == peak ? s : s * metal::fast::exp(p - peak); }
        }
        sum = simd_sum(sum);
        \(probFinalExpr(saveState: saveState, savePeak0: savePeak0))
        """ : ""
        return """
        float peak = -metal::numeric_limits<float>::max();
        for (uint i = lane; i < uint(PARTS); i += 32u) peak = metal::max(peak, out_peak[i]);
        peak = simd_max(peak);
        uint winner = 0xffffffffu;
        for (uint i = lane; i < uint(PARTS); i += 32u) {
          const uint b = out_best[i];
          if (b < 0x80000000u || (b != 0xffffffffu && out_peak[i] == peak)) winner = metal::min(winner, b);
        }
        winner = simd_min(winner);
        if (lane == 0) { const uint c = winner & 0x7fffffffu; \(tok) }
        \(conf)
        """
    }

    private static func fusedFinishSource(listed: Bool, confidence: Bool) -> String {
        "const uint lane = thread_index_in_simdgroup;\n"
            + fusedFinishBody(dest: "token[0]", listed: listed, confidence: confidence)
    }

    private static func makeLaunch(listed: Bool, maxRow: Int) -> MLXFast.MLXFastKernel.Launch {
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let source = Qwen4ExpMagicDecodeExt.draftListText([
            setup, listed ? selectRows : "", loop, listed ? listedFactors : prefixFactors, dot,
        ].joined(separator: "\n"), on: magic)
        let kernel = MLXFast.metalKernel(
            name: listed ? "qwen4_draft_list_q4_tail" : "qwen4_draft_list_q4",
            inputNames: ["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []),
            outputNames: listed ? ["prefix", "tail"] : ["prefix"],
            source: source, header: magic ? Qwen4ExpMagicDecodeExt.function : "",
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow)],
            grid: (32, 2, listed ? 6152 : 6144),
            threadGroup: (32, 2, 1),
            outputShapes: listed ? [[1, 1, 49_152], [1, 1, 64]] : [[1, 1, 49_152]],
            outputDTypes: listed ? [.bfloat16, .bfloat16] : [.bfloat16])
    }

    private static func makeStagedLaunch(listed: Bool, maxRow: Int) -> MLXFast.MLXFastKernel.Launch {
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let source = Qwen4ExpMagicDecodeExt.draftListText([
            stagedSetup, listed ? selectRows : "", stagedLoop,
            listed ? listedFactors : prefixFactors, stagedDot,
        ].joined(separator: "\n"), on: magic)
        let kernel = MLXFast.metalKernel(
            name: listed ? "qwen4_draft_list_q4_tail_staged" : "qwen4_draft_list_q4_staged",
            inputNames: ["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []),
            outputNames: listed ? ["prefix", "tail"] : ["prefix"],
            source: source, header: magic ? Qwen4ExpMagicDecodeExt.function : "",
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow)],
            grid: (32, 8, listed ? 1538 : 1536),
            threadGroup: (32, 8, 1),
            outputShapes: listed ? [[1, 1, 49_152], [1, 1, 64]] : [[1, 1, 49_152]],
            outputDTypes: listed ? [.bfloat16, .bfloat16] : [.bfloat16])
    }

    private static let stagedSetup = """
        threadgroup float tg_x[4][17][32];
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        if (simd < 4u) {
          const device T* v = x + simd * 512 + lane * 16;
          float sum = 0;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; i += 4) {
            sum += float(v[i]) + float(v[i + 1]) + float(v[i + 2]) + float(v[i + 3]);
            tg_x[simd][i][lane] = v[i];
            tg_x[simd][i + 1][lane] = v[i + 1] / 16.0f;
            tg_x[simd][i + 2][lane] = v[i + 2] / 256.0f;
            tg_x[simd][i + 3][lane] = v[i + 3] / 4096.0f;
          }
          tg_x[simd][16][lane] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint first = threadgroup_position_in_grid.z * 32 + simd * 4;
        uint4 rows = uint4(first, first + 1, first + 2, first + 3);
        device T* dst = prefix;
        uint offset = first;
        """

    private static let stagedLoop = """
        float result[4] = {};
        for (uint k = 0; k < 4; ++k) {
          const uint group = k * 8 + lane / 4;
        """

    private static let stagedDot = """
          const float sum = tg_x[k][16][lane];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < 4; ++r) {
            const uint wi = rows[r] * 256 + k * 64 + lane * 2;
            const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + wi)));
            const ushort2 pair = as_type<ushort2>(sb[r]);
            const float s = float(as_type<T>(pair.x));
            const float b = float(as_type<T>(pair.y));
            float accum = 0;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) {
              accum += (tg_x[k][4*i][lane] * (ws[i] & 0x000f)
                    + tg_x[k][4*i+1][lane] * (ws[i] & 0x00f0)
                    + tg_x[k][4*i+2][lane] * (ws[i] & 0x0f00)
                    + tg_x[k][4*i+3][lane] * (ws[i] & 0xf000));
            }
            result[r] += s * accum + sum * b;
          }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < 4; ++r) {
          const float value = simd_sum(result[r]);
          if (lane == 0) dst[offset + r] = T(value);
        }
        """

    private static let setup = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 8 + simdgroup_index_in_threadgroup * 4;
        uint4 rows = uint4(first, first + 1, first + 2, first + 3);
        device T* dst = prefix;
        uint offset = first;
        """

    private static let selectRows = """
        if (first >= 49152u) {
          dst = tail;
          offset -= 49152u;
          for (uint r = 0; r < 4; ++r) {
            rows[r] = metal::min(uint(entries[1 + offset + r]), uint(MAX_ROW));
          }
        }
        """

    private static let loop = """
        float result[4] = {};
        for (uint k = 0; k < 4; ++k) {
          const uint group = k * 8 + lane / 4;
        """

    private static let prefixFactors = """
          const uint4 sb = ((const device uint4*)pairs)[first / 4 * 32 + group];
        """

    private static let listedFactors = """
          uint4 sb;
          if (first < 49152u) {
            sb = ((const device uint4*)pairs)[first / 4 * 32 + group];
          } else {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r) {
              const uint i = rows[r] * 32 + group;
              sb[r] = as_type<uint>(ushort2(as_type<ushort>(scales[i]), as_type<ushort>(biases[i])));
            }
          }
        """

    private static let dot = """
          const device T* v = x + k * 512 + lane * 16;
          float xt[16];
          float sum = 0;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; i += 4) {
            sum += float(v[i]) + float(v[i + 1]) + float(v[i + 2]) + float(v[i + 3]);
            xt[i] = v[i];
            xt[i + 1] = v[i + 1] / 16.0f;
            xt[i + 2] = v[i + 2] / 256.0f;
            xt[i + 3] = v[i + 3] / 4096.0f;
          }
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < 4; ++r) {
            const uint wi = rows[r] * 256 + k * 64 + lane * 2;
            const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + wi)));
            const ushort2 pair = as_type<ushort2>(sb[r]);
            const float s = float(as_type<T>(pair.x));
            const float b = float(as_type<T>(pair.y));
            float accum = 0;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) {
              accum += (xt[4*i] * (ws[i] & 0x000f) + xt[4*i+1] * (ws[i] & 0x00f0)
                    + xt[4*i+2] * (ws[i] & 0x0f00) + xt[4*i+3] * (ws[i] & 0xf000));
            }
            result[r] += s * accum + sum * b;
          }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < 4; ++r) {
          const float value = simd_sum(result[r]);
          if (lane == 0) dst[offset + r] = T(value);
        }
        """
}
