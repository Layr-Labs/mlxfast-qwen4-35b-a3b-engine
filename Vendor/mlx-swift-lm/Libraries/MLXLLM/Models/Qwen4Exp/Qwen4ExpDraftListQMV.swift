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
    static let rescoreFastMode: PanelMode = switchMode("DARKBLOOM_QWEN4_DRAFT_RESCORE_FAST")

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_BITS=2|4|force`: Stage-1 precision for the
    /// draft-list screener (default `2`: 2-bit gs=64 Top-2/tile + wide exact
    /// 6-bit rescore, bit-checked and cold-DRAM raced vs 4-bit K=16 incumbent;
    /// `4` disables 2-bit; `force` mandates bit-checked 2-bit).
    static let draft2BitMode: PanelMode = {
        let raw = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_DRAFT_BITS"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["4", "0", "false", "off", "no"].contains(raw) { return .off }
        if ["force", "2force"].contains(raw) { return .force }
        return .auto
    }()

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
        var needsP4: Bool { self == .flipP4 || self == .minP4P6 }
    }

    private static let rescoreConfOverride: RescoreConfMode? = {
        let raw = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_RESCORE_CONF"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return RescoreConfMode(rawValue: raw)
    }()
    static let rescoreConfMode: RescoreConfMode = {
        guard let o = rescoreConfOverride, o != .hybrid else { return .stock }
        return o
    }()
    static let rescore2BitConfMode: RescoreConfMode = {
        guard let o = rescoreConfOverride,
            o == .stock || o == .hybrid || o == .minP6 || o == .nan
        else { return .hybrid }
        return o
    }()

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
        let partial: MLXFast.MLXFastKernel.Launch
        let finish: MLXFast.MLXFastKernel.Launch?
        var rescore: MLXFast.MLXFastKernel.Launch?
        var wideFinish: MLXFast.MLXFastKernel.Launch?
        var wideStats = false
        var fastRescore = false
        let confidence, panel: Bool
        var panel2 = false
        let tiles: Int
        var selfCand: Bool { tiles < 8 || panel2 }

        func run(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?) -> Pick? {
            runWithCandidates(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries)?.pick
        }

        fileprivate func runPartial(
            _ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?,
            panelArr: MLXArray?, panel2Arr: MLXArray? = nil, entries: MLXArray?
        ) -> [MLXArray]? {
            let out: [MLXArray]?
            if panel2 {
                guard let panel2Arr else { return nil }
                out = try? withError { entries != nil ? partial([x, panel2Arr, bank.weight, bank.scales, bank.biases, entries!]) : partial([x, panel2Arr]) }
            } else if panel {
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
            guard let finish, let partialOut = runPartial(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries) else { return nil }
            let base = confidence ? 3 : 2
            var ins = Array(partialOut.prefix(base))
            if let entries { ins.append(entries) }
            let out = try? withError { finish(ins) }
            guard let out, out.count == (confidence ? 2 : 1) else { return nil }
            return ((out[0], confidence ? out[1] : nil), selfCand ? partialOut[0] : partialOut[base], selfCand ? partialOut[1] : partialOut[base + 1])
        }

        func runRescored(
            _ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?,
            panelArr: MLXArray?, panel2Arr: MLXArray? = nil, entries: MLXArray?, head: HeadBank
        ) -> Pick? {
            guard let rescore, let partialOut = runPartial(
                x, bank: bank, prefixWeight: prefixWeight, factors: factors,
                panelArr: panelArr, panel2Arr: panel2Arr, entries: entries)
            else { return nil }
            if let wideFinish {
                var ins: [MLXArray] = [x] + partialOut
                ins.append(contentsOf: [head.weight, head.scales, head.biases])
                if let entries { ins.append(entries) }
                let stage = try? withError { rescore(ins) }
                let expectedStage = 3 + (confidence ? 1 : 0) + (wideStats ? 3 : 0)
                guard let stage, stage.count == expectedStage else { return nil }
                let out = try? withError { wideFinish(stage) }
                guard let out, out.count == (confidence ? 2 : 1) else { return nil }
                return (out[0], confidence ? out[1] : nil)
            }
            var ins: [MLXArray] = [x] + partialOut
            if selfCand { ins.append(contentsOf: [partialOut[0], partialOut[1]]) }
            ins.append(contentsOf: [head.weight, head.scales, head.biases])
            if let entries { ins.append(entries) }
            let out = try? withError { rescore(ins) }
            guard let out, out.count == (confidence ? 2 : 1) else { return nil }
            return (out[0], confidence ? out[1] : nil)
        }
    }

    private let stream: StreamOrDevice
    private let leading: Int
    private(set) var activeLeading: Int
    private let bank: Bank
    private let prefixWeight: MLXArray
    private var factors: MLXArray?
    private var panel: MLXArray?
    private var panel2: MLXArray?
    private let rescoreHead: HeadBank?
    private let rescoreK: Int
    private let wideRescoreK: Int
    private var launches = [Mode: MLXFast.MLXFastKernel.Launch]()
    private var fusedPlans = [Mode: FusedPlan]()
    private var rescorePlans = [Mode: FusedPlan]()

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

    /// Single-TG or 2-bit+Wide-K fused finish + Top-K + exact 6-bit pinned-head rescore.
    func applyRescored(
        _ x: MLXArray, entries: MLXArray?, confidence: Bool, k: Int
    ) -> (token: MLXArray, confidence: MLXArray?)? {
        guard k > 0, k == rescoreK || (wideRescoreK > 0 && k == wideRescoreK),
            let rescoreHead, stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65]),
            let plan = rescorePlans[Mode(tail: entries != nil, confidence: confidence)]
        else { return nil }
        return plan.runRescored(
            x, bank: bank, prefixWeight: prefixWeight, factors: factors,
            panelArr: panel, panel2Arr: panel2, entries: entries, head: rescoreHead)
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
            outputs[0].shape3 == (1, 1, leading),
            entries == nil
                || (outputs[1].dtype == .bfloat16 && outputs[1].ndim == 3
                    && outputs[1].shape3 == (1, 1, 64))
        else { return nil }
        return (outputs[0], entries == nil ? nil : outputs[1])
    }

    static func prepare(
        _ low: Low, leading: Int = 49_152, leading2Bit: Int? = nil, confidenceGate: Bool = true,
        rescoreHead: QuantizedLinear? = nil, rescoreK: Int = 0, wideRescoreK: Int = 0
    ) -> Self? {
        let lead2 = leading2Bit ?? leading
        guard Qwen4ExpDraftListPick.enabled,
            Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_LIST_QMV"),
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpInlineMTPAssistant.draftHeadGroupSize == 64,
            leading >= 1024, leading % 1024 == 0, low.rows >= leading,
            lead2 >= 1024, lead2 % 1024 == 0, low.rows >= lead2,
            low.bits == 4,
            low.rows == 151_680 || low.rows == Qwen4ExpInlineMTPAssistant.qwen4ControlTokenStart,
            low.weight.dtype == .uint32,
            low.weight.shape == [low.rows, 256], low.scales.dtype == .bfloat16,
            low.scales.shape == [low.rows, 32], let biases = low.biases,
            biases.dtype == .bfloat16, biases.shape == low.scales.shape
        else { return nil }

        let verifiedHead: HeadBank? = {
            guard rescoreFusedEnabled, rescoreK > 0 || wideRescoreK > 0,
                let h = rescoreHead, h.bias == nil, h.mode == .affine, h.bits == 6,
                h.groupSize == 64, h.weight.dtype == .uint32, h.weight.ndim == 2,
                h.weight.dim(0) > max(leading, lead2), h.weight.dim(1) == 384,
                h.scales.dtype == .bfloat16, h.scales.shape == [h.weight.dim(0), 32],
                let hb = h.biases, hb.dtype == .bfloat16, hb.shape == h.scales.shape
            else { return nil }
            return HeadBank(
                weight: h.weight, scales: h.scales, biases: hb,
                vocab: h.weight.dim(0))
        }()

        return try? withError { error -> Self? in
            let rowGroups = leading / 4
            let prefix = Bank(
                weight: low.weight[0 ..< leading], scales: low.scales[0 ..< leading],
                biases: biases[0 ..< leading])
            // One uint4 per group of four adjacent rows. Preserve both BF16 bit patterns.
            let pairs = stacked([prefix.scales, prefix.biases], axis: 2).view(dtype: .uint32)
                .reshaped(rowGroups, 4, 32).transposed(0, 2, 1).contiguous()
            var panelArr: MLXArray? = nil
            if fusedEnabled && rescorePanelMode != .off && leading == 49_152 {
                // Coalesced 128-B panel: [rowGroups, 4 k-passes, 72 uint4 (8 sb + 32 raw01 + 32 raw23), 4 u32].
                let wPanel = prefix.weight.reshaped(rowGroups, 2, 2, 4, 32, 2)
                    .transposed(0, 3, 1, 4, 2, 5).reshaped(rowGroups, 4, 64, 4)
                panelArr = concatenated([pairs.reshaped(rowGroups, 4, 8, 4), wPanel], axis: 2).contiguous()
            }
            var q2Bundle: Bank2Bundle? = nil
            if fusedEnabled, draft2BitMode != .off, wideRescoreK > 0, let headBank = verifiedHead {
                q2Bundle = try build2BitBank(head: headBank, leading: lead2)
            }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            if let p = panelArr {
                try checkedEval([pairs, p])
                if p.dtype != .uint32 || p.shape != [rowGroups, 4, 72, 4] { panelArr = nil }
            } else {
                try checkedEval(pairs)
            }
            guard pairs.dtype == .uint32, pairs.shape == [rowGroups, 32, 4] else { return nil }
            let bank = Bank(weight: low.weight, scales: low.scales, biases: biases)
            var plan = Self(
                stream: .default, leading: leading, activeLeading: leading, bank: bank,
                prefixWeight: prefix.weight, factors: pairs,
                panel: panelArr, panel2: q2Bundle?.panel, rescoreHead: verifiedHead,
                rescoreK: verifiedHead != nil ? rescoreK : 0,
                wideRescoreK: verifiedHead != nil ? wideRescoreK : 0)
            let needLead2Probes = (q2Bundle != nil && lead2 != leading)
            var incumbent4Plans = [Mode: FusedPlan]()
            var candidateQ2Plans = [Mode: FusedPlan]()
            var probesByListed = [Bool: [Probe]]()
            var probes2ByListed = [Bool: [Probe]]()
            for listed in [true, false] {
                var probes = [Probe]()
                var probes2 = [Probe]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x =
                        (MLXRandom.normal(
                            [1, 1, 2048], key: MLXRandom.key(UInt64(0x5144_0000 + i)))
                        * scale).asType(.bfloat16)
                    let cnt = listed ? [1, 11, 64][i] : 0
                    let p4 = Probe(x: x, bank: bank, leading: leading, count: cnt)
                    probes.append(p4)
                    probes2.append(
                        needLead2Probes ? Probe(x: x, bank: bank, leading: lead2, count: cnt) : p4)
                }
                probesByListed[listed] = probes
                probes2ByListed[listed] = probes2
                if leading == 49_152 {
                    let launch = makeLaunch(listed: listed, maxRow: low.rows - 1, leading: leading)
                    try error.check()
                    for probe in probes {
                        let stock = probe.stock(prefix)
                        try error.check()
                        guard let result = plan.project(launch, probe.x, probe.entries),
                            try probe.check(stock, result)
                        else {
                            FileHandle.standardError.write(
                                Data("[qwen4-mtp-list-qmv] self-check failed, using stock QMV\n".utf8))
                            return nil
                        }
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
                            let cand = makeStagedLaunch(listed: listed, maxRow: low.rows - 1, leading: leading)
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
                }

                if fusedEnabled {
                    var edgeProbes = probes
                    let zeroX = MLXArray.zeros([1, 1, 2048], dtype: .bfloat16)
                    edgeProbes.append(
                        Probe(
                            x: zeroX,
                            bank: bank, leading: leading, count: listed ? 11 : 0))
                    var nanVals = [Float](repeating: 0, count: 2048)
                    nanVals[0] = .nan
                    let nanX = MLXArray(nanVals, [1, 1, 2048]).asType(.bfloat16)
                    edgeProbes.append(
                        Probe(
                            x: nanX,
                            bank: bank, leading: leading, count: listed ? 1 : 0))
                    var edgeProbes2 = probes2
                    if !needLead2Probes {
                        edgeProbes2 = edgeProbes
                    } else {
                        edgeProbes2.append(Probe(x: zeroX, bank: bank, leading: lead2, count: listed ? 11 : 0))
                        edgeProbes2.append(Probe(x: nanX, bank: bank, leading: lead2, count: listed ? 1 : 0))
                    }
                    try error.check()
                    var edgeStocks = [Projection]()
                    if leading == 49_152 {
                        edgeStocks.reserveCapacity(edgeProbes.count)
                        for ep in edgeProbes { edgeStocks.append(ep.stock(prefix)) }
                    }
                    try error.check()
                    for confidence in [false, true] where !confidence || confidenceGate {
                        let mode = Mode(tail: listed, confidence: confidence)
                        if leading == 49_152 {
                            if let cand = try? withError({ probeErr -> FusedPlan? in
                                let built = makeFusedPlan(
                                    listed: listed, confidence: confidence, maxRow: low.rows - 1, leading: leading)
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
                            }) {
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
                                        let built = makeFusedPlan(
                                            listed: listed, confidence: confidence,
                                            maxRow: low.rows - 1, leading: leading, tiles: 1, panel: true)
                                        try probeErr.check()
                                        for (probe, stock) in zip(edgeProbes, edgeStocks) {
                                            guard let alt = built.run(
                                                probe.x, bank: bank, prefixWeight: prefix.weight,
                                                factors: pairs, panelArr: pArr, entries: probe.entries),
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
                                if let headBank = verifiedHead, rescoreK > 0, rescoreK <= 64,
                                    let rescorePlan = try prepareRescoreBest(
                                        cand8: cand, listed: listed, confidence: confidence,
                                        maxRow: low.rows - 1, leading: leading, k: rescoreK, bank: bank, prefix: prefix,
                                        factors: pairs, panelArr: panelArr, head: headBank, probes: probes,
                                        edgeProbes: edgeProbes, edgeStocks: edgeStocks)
                                {
                                    try error.check()
                                    plan.rescorePlans[mode] = rescorePlan
                                    incumbent4Plans[mode] = rescorePlan
                                }
                            } else {
                                FileHandle.standardError.write(
                                    Data("[qwen4-draft-list-fused] self-check failed tail=\(listed) confidence=\(confidence), keeping incumbent\n".utf8))
                            }
                        }
                        if let headBank = verifiedHead, let q2 = q2Bundle, wideRescoreK > 0,
                            let q2Plan = try prepare2BitCandidate(
                                q2: q2, listed: listed, confidence: confidence, maxRow: low.rows - 1,
                                leading2: lead2, k: wideRescoreK, bank: bank, prefix: prefix,
                                factors: pairs, panelArr: panelArr, head: headBank,
                                probes2: probes2, edgeProbes2: edgeProbes2)
                        {
                            try error.check()
                            candidateQ2Plans[mode] = q2Plan
                        }
                    }
                }
            }
            let expectedModes = confidenceGate ? 4 : 2
            if let headBank = verifiedHead, let q2 = q2Bundle, wideRescoreK > 0 {
                if candidateQ2Plans.count == expectedModes {
                    let missingInc = candidateQ2Plans.keys.contains(where: { incumbent4Plans[$0] == nil })
                    let q2Selected: Bool
                    if draft2BitMode == .force || missingInc {
                        q2Selected = true
                    } else {
                        let raceModes: [Mode] = confidenceGate
                            ? [Mode(tail: true, confidence: true), Mode(tail: false, confidence: true)]
                            : [Mode(tail: true, confidence: false), Mode(tail: false, confidence: false)]
                        let outPerCall = confidenceGate ? 4 : 2
                        let raceCutoff = lead2 > leading ? 1.02 : 0.99
                        let label = "draft Q2 lead=\(lead2) k=\(wideRescoreK) vs Q4 lead=\(leading)"
                        q2Selected = try Qwen4ExpKernelChoice.preferAlternative(
                            label, outputs: outPerCall, trials: 20, cutoff: raceCutoff) { alt, i in
                            var outs = [MLXArray]()
                            outs.reserveCapacity(outPerCall)
                            for m in raceModes {
                                guard let q2p = candidateQ2Plans[m], let inc = incumbent4Plans[m],
                                    let pList = alt ? probes2ByListed[m.tail] : probesByListed[m.tail],
                                    i < pList.count
                                else { return [] }
                                let p = pList[i]
                                let pick: Pick?
                                if alt {
                                    pick = q2p.runRescored(
                                        p.x, bank: bank, prefixWeight: prefix.weight, factors: pairs,
                                        panelArr: panelArr, panel2Arr: q2.panel, entries: p.entries, head: headBank)
                                } else {
                                    pick = inc.runRescored(
                                        p.x, bank: bank, prefixWeight: prefix.weight, factors: pairs,
                                        panelArr: panelArr, entries: p.entries, head: headBank)
                                }
                                guard let pick else { return [] }
                                outs.append(pick.token)
                                if let c = pick.confidence { outs.append(c) }
                            }
                            return outs
                        }
                        try error.check()
                    }
                    if q2Selected {
                        plan.rescorePlans = candidateQ2Plans
                        plan.activeLeading = lead2
                        plan.launches.removeAll()
                        plan.fusedPlans.removeAll()
                        FileHandle.standardError.write(
                            Data("[qwen4-draft-q2-rescore] SELECTED Q2 leading=\(lead2) k=\(wideRescoreK) modes=\(candidateQ2Plans.count)\n".utf8))
                    } else {
                        plan.rescorePlans = incumbent4Plans
                        plan.panel2 = nil
                        FileHandle.standardError.write(
                            Data("[qwen4-draft-q2-rescore] kept Q4 leading=\(leading)\n".utf8))
                    }
                } else {
                    plan.rescorePlans = incumbent4Plans
                    plan.panel2 = nil
                    FileHandle.standardError.write(
                        Data("[qwen4-draft-q2-rescore] incomplete self-check (\(candidateQ2Plans.count)/\(expectedModes)), kept Q4 leading=\(leading)\n".utf8))
                }
            }
            let usesPanel2 = plan.rescorePlans.values.contains(where: \.panel2)
            let usesPanel4 = plan.fusedPlans.values.contains(where: \.panel)
                || plan.rescorePlans.values.contains(where: { $0.panel && !$0.panel2 })
            let usesFactors = !plan.launches.isEmpty
                || plan.fusedPlans.values.contains(where: { !$0.panel })
                || plan.rescorePlans.values.contains(where: { !$0.panel && !$0.panel2 })
            if !usesPanel2 { plan.panel2 = nil }
            if !usesPanel4 { plan.panel = nil }
            if !usesFactors { plan.factors = nil }
            return (plan.launches.isEmpty && plan.fusedPlans.isEmpty && plan.rescorePlans.isEmpty) ? nil : plan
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

        init(x: MLXArray, bank: Bank, leading: Int = 49_152, count: Int) {
            self.x = x
            guard count > 0 else {
                entries = nil
                tail = nil
                return
            }
            var ids = [Int32]()
            ids.reserveCapacity(64)
            let span = max(0, bank.weight.dim(0) - (leading + 1))
            let denom = max(1, count - 1)
            for i in 0 ..< 64 {
                ids.append(Int32(leading + min(i, count - 1) * span / denom))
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

    private static func fusedParts(listed: Bool, tiles: Int, leading: Int = 49_152) -> Int {
        leading / (tiles * 32) + (listed ? (tiles == 1 ? 2 : 1) : 0)
    }

    private static func makeFusedPlan(
        listed: Bool, confidence: Bool, maxRow: Int, leading: Int = 49_152,
        tiles: Int = 8, panel: Bool = false
    ) -> FusedPlan {
        let parts = fusedParts(listed: listed, tiles: tiles, leading: leading), selfCand = tiles < 8
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let body = Qwen4ExpMagicDecodeExt.draftListText(
            fusedPartialSource(listed: listed, confidence: confidence, tiles: tiles, panel: panel),
            on: magic)
        let sfx = (panel ? "_panel" : "") + (tiles == 8 ? "" : "_t\(tiles)")
            + (listed ? "_tail" : "") + (confidence ? "_gate" : "")
        let inNames = panel
            ? (["x", "panel"] + (listed ? ["w", "scales", "biases", "entries"] : []))
            : (["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []))
        let outNames = (confidence ? ["out_peak", "out_best", "out_sum"] : ["out_peak", "out_best"])
            + (selfCand ? [] : ["cand_peak", "cand_best"])
        let outShapes = (confidence ? [[parts], [parts], [parts]] : [[parts], [parts]])
            + (selfCand ? [] : [[parts * 8], [parts * 8]])
        let outDTypes: [DType] = (confidence ? [.float32, .uint32, .float32] : [.float32, .uint32])
            + (selfCand ? [] : [.float32, .uint32])
        let partial = MLXFast.metalKernel(
            name: "qwen4_draft_list_q4_fused\(sfx)",
            inputNames: inNames,
            outputNames: outNames, source: body,
            header: magic ? Qwen4ExpMagicDecodeExt.function : "", ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow), ("PREFIX", leading), ("TILES_PER_TG", tiles)],
            grid: (32, 8, parts), threadGroup: (32, 8, 1),
            outputShapes: outShapes, outputDTypes: outDTypes)
        let finishSfx = (tiles == 8 ? "" : "_t\(tiles)") + (listed ? "_tail" : "") + (confidence ? "_gate" : "")
        let finish = MLXFast.metalKernel(
            name: "qwen4_draft_list_fused_finish\(finishSfx)",
            inputNames: ["out_peak", "out_best"] + (confidence ? ["out_sum"] : []) + (listed ? ["entries"] : []),
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: fusedFinishSource(listed: listed, confidence: confidence)
        ).prepare(
            template: listed ? [("PARTS", parts), ("PREFIX", leading)] : [("PARTS", parts)],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]],
            outputDTypes: confidence ? [.int32, .float32] : [.int32])
        return FusedPlan(
            partial: partial, finish: finish, rescore: nil, confidence: confidence,
            panel: panel, tiles: tiles)
    }

    private static func prepareRescoreBest(
        cand8: FusedPlan, listed: Bool, confidence: Bool, maxRow: Int, leading: Int = 49_152, k: Int,
        bank: Bank, prefix: Bank, factors: MLXArray, panelArr: MLXArray?, head: HeadBank,
        probes: [Probe], edgeProbes: [Probe], edgeStocks: [Projection]
    ) throws -> FusedPlan? {
        let confMode = confidence ? rescoreConfMode : .stock
        let candidates: [(Int, Bool)]
        if rescorePanelMode == .force, panelArr != nil {
            candidates = [(rescoreTilesOverride == 2 ? 2 : 1, true)]
        } else if rescoreTilesOverride > 0 {
            candidates = [(rescoreTilesOverride, false)]
                + (rescorePanelMode != .off && panelArr != nil && rescoreTilesOverride < 8 ? [(rescoreTilesOverride, true)] : [])
        } else {
            candidates = [(8, false), (1, false)] + (rescorePanelMode != .off && panelArr != nil ? [(1, true)] : [])
        }
        func checkRescore(_ trial: FusedPlan, base: FusedPlan) throws -> Bool {
            for p in edgeProbes {
                guard let ref = referenceRescore(x: p.x, fused: base, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head, leading: leading, k: k),
                    let alt = trial.runRescored(p.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head)
                else { return false }
                try checkedEval([ref.token, ref.fusedToken, alt.token] + [ref.confidence, alt.confidence].compactMap { $0 })
                let refTok = ref.token.item(Int32.self)
                if refTok != alt.token.item(Int32.self) { return false }
                if confidence {
                    guard let rp = ref.confidence?.item(Float.self), let ap = alt.confidence?.item(Float.self) else { return false }
                    let flipped = refTok != ref.fusedToken.item(Int32.self)
                    let close = (rp.isNaN && ap.isNaN) || (!rp.isNaN && !ap.isNaN && (
                        !base.selfCand ? rp.bitPattern == ap.bitPattern
                        : (rp.isFinite && ap.isFinite && abs(rp - ap) <= max(Float(1e-8), 1e-5 * max(abs(rp), abs(ap))))))
                    let cOk: Bool
                    switch confMode {
                    case .stock, .hybrid: cOk = close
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
        var best: FusedPlan? = nil
        var rescoreLaunches = [Int: MLXFast.MLXFastKernel.Launch]()
        for (tiles, usePanel) in candidates {
            var baseCand = cand8
            if tiles != 8 || usePanel {
                let built = makeFusedPlan(listed: listed, confidence: confidence, maxRow: maxRow, leading: leading, tiles: tiles, panel: usePanel)
                var baseOk = true
                for (probe, stock) in zip(edgeProbes, edgeStocks) where baseOk {
                    guard let alt = built.run(probe.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: probe.entries),
                        try probe.checkFused(stock, alt: alt, confidence: confidence)
                    else { baseOk = false; break }
                }
                guard baseOk else {
                    FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] base self-check failed tail=\(listed) confidence=\(confidence) tiles=\(tiles) panel=\(usePanel)\n".utf8))
                    continue
                }
                baseCand = built
            }
            let launch = rescoreLaunches[tiles] ?? {
                let b = makeRescoreLaunch(listed: listed, confidence: confidence, vocab: head.vocab, leading: leading, k: k, tiles: tiles, confMode: confMode, fast: false)
                rescoreLaunches[tiles] = b; return b
            }()
            var trial = baseCand; trial.rescore = launch
            guard try checkRescore(trial, base: baseCand) else {
                FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] self-check failed tail=\(listed) confidence=\(confidence) k=\(k) tiles=\(tiles) panel=\(usePanel) conf=\(confMode.rawValue)\n".utf8))
                continue
            }
            let inc = best
            let label = "draft Q4 rescore fused \(usePanel ? "panel_t" : "t")\(tiles)\(inc.map { " vs \($0.panel ? "panel_t" : "t")\($0.tiles)" } ?? "") tail=\(listed) confidence=\(confidence) k=\(k)"
            let forceWin = (rescorePanelMode == .force && usePanel) || (rescoreFusedForced && inc == nil)
            let won = try forceWin || Qwen4ExpKernelChoice.preferAlternative(label, outputs: confidence ? 2 : 1, trials: 16, cutoff: usePanel ? 0.985 : 0.99) { alt, i in
                let p = probes[i]; let pick: Pick?
                if alt { pick = trial.runRescored(p.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head) }
                else if let inc { pick = inc.runRescored(p.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head) }
                else if let r = referenceRescore(x: p.x, fused: cand8, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: nil, entries: p.entries, head: head, leading: leading, k: k) { pick = (r.token, r.confidence) }
                else { pick = nil }
                guard let pick else { return [] }
                return pick.confidence != nil ? [pick.token, pick.confidence!] : [pick.token]
            }
            if won { best = trial }
        }
        if let cur = best, rescoreFastMode != .off, k <= 64 {
            var fastTrial = cur
            fastTrial.rescore = makeRescoreLaunch(
                listed: listed, confidence: confidence, vocab: head.vocab,
                leading: leading, k: k, tiles: cur.tiles, confMode: confMode, fast: true)
            fastTrial.fastRescore = true
            if try checkRescore(fastTrial, base: cur) {
                let fLabel = "draft Q4 rescore v2 \(cur.panel ? "panel_t" : "t")\(cur.tiles) tail=\(listed) confidence=\(confidence) k=\(k)"
                let fWon = try (rescoreFastMode == .force) || Qwen4ExpKernelChoice.preferAlternative(
                    fLabel, outputs: confidence ? 2 : 1, trials: 16, cutoff: 0.99) { alt, i in
                    let p = probes[i]
                    let pick = (alt ? fastTrial : cur).runRescored(
                        p.x, bank: bank, prefixWeight: prefix.weight, factors: factors,
                        panelArr: panelArr, entries: p.entries, head: head)
                    guard let pick else { return [] }
                    return pick.confidence != nil ? [pick.token, pick.confidence!] : [pick.token]
                }
                if fWon { best = fastTrial }
            } else {
                FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] v2 self-check failed tail=\(listed) confidence=\(confidence) k=\(k) tiles=\(cur.tiles)\n".utf8))
            }
        }
        if let w = best {
            FileHandle.standardError.write(
                Data("[qwen4-draft-rescore-fused] active tail=\(listed) confidence=\(confidence) k=\(k) tiles=\(w.tiles) panel=\(w.panel) fast=\(w.fastRescore) conf=\(confMode.rawValue)\n".utf8))
        }
        return best
    }

    private struct Bank2Bundle {
        let weight, scales, biases, panel: MLXArray
        func project(_ x: MLXArray) -> MLXArray {
            quantizedMM(x, weight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 2, mode: .affine)
        }
    }

    private static func build2BitBank(head: HeadBank, leading: Int) throws -> Bank2Bundle? {
        guard leading >= 1024, leading % 1024 == 0, leading <= head.vocab else { return nil }
        var ws = [MLXArray](), ss = [MLXArray](), bs = [MLXArray]()
        let chunk = 16 * 1024
        var start = 0
        while start < leading {
            let end = min(start + chunk, leading)
            let dense = dequantized(
                head.weight[start ..< end], scales: head.scales[start ..< end],
                biases: head.biases[start ..< end],
                groupSize: 64, bits: 6, mode: .affine)
            let q = quantized(dense, groupSize: 64, bits: 2, mode: .affine)
            guard let bi = q.biases else { return nil }
            try checkedEval([q.wq, q.scales, bi])
            ws.append(q.wq); ss.append(q.scales); bs.append(bi)
            start = end
        }
        let w2 = concatenated(ws, axis: 0)
        let s2 = concatenated(ss, axis: 0)
        let b2 = concatenated(bs, axis: 0)
        guard w2.dtype == .uint32, w2.shape == [leading, 128],
            s2.dtype == .bfloat16, s2.shape == [leading, 32],
            b2.dtype == .bfloat16, b2.shape == [leading, 32]
        else { return nil }
        let rowGroups = leading / 4
        let pairs2 = stacked([s2, b2], axis: 2).view(dtype: .uint32)
            .reshaped(rowGroups, 4, 32).transposed(0, 2, 1).reshaped(rowGroups, 4, 8, 4)
        let wPanel2 = w2.reshaped(rowGroups, 4, 4, 32).transposed(0, 2, 3, 1)
        let panel2 = concatenated([pairs2, wPanel2], axis: 2).contiguous()
        try checkedEval([w2, s2, b2, panel2])
        guard panel2.dtype == .uint32, panel2.shape == [rowGroups, 4, 40, 4] else { return nil }
        return Bank2Bundle(weight: w2, scales: s2, biases: b2, panel: panel2)
    }

    private static func make2BitPartialPlan(
        listed: Bool, confidence: Bool, maxRow: Int, leading: Int, tiles: Int
    ) -> FusedPlan {
        let parts = leading / 32 + (listed ? 2 : 0)
        let tgCount = (parts + tiles - 1) / tiles
        let sfx = "_t\(tiles)" + (listed ? "_tail" : "") + (confidence ? "_gate" : "")
        let inNames = ["x", "panel"] + (listed ? ["w", "scales", "biases", "entries"] : [])
        let outNames = confidence ? ["out_peak", "out_best", "out_sum"] : ["out_peak", "out_best"]
        let outShapes = confidence ? [[parts * 2], [parts * 2], [parts]] : [[parts * 2], [parts * 2]]
        let outDTypes: [DType] = confidence ? [.float32, .uint32, .float32] : [.float32, .uint32]
        let partial = MLXFast.metalKernel(
            name: "qwen4_draft_list_q2_panel\(sfx)",
            inputNames: inNames, outputNames: outNames,
            source: q2PartialSource(listed: listed, confidence: confidence, tiles: tiles),
            ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow), ("PREFIX", leading), ("TILES", tiles)],
            grid: (32, 8, tgCount), threadGroup: (32, 8, 1),
            outputShapes: outShapes, outputDTypes: outDTypes)
        var built = FusedPlan(
            partial: partial, finish: nil, rescore: nil, confidence: confidence,
            panel: false, tiles: tiles)
        built.panel2 = true
        return built
    }

    private static func check2BitStage1(
        trial: FusedPlan, q2: Bank2Bundle, bank: Bank, leading: Int,
        listed: Bool, confidence: Bool, edgeProbes: [Probe]
    ) throws -> Bool {
        let parts = leading / 32 + (listed ? 2 : 0)
        for p in edgeProbes {
            let refPref = q2.project(p.x).reshaped([leading]).asType(.float32)
            let refTail = p.tail?.project(p.x).reshaped([64]).asType(.float32)
            guard let po = trial.runPartial(
                p.x, bank: bank, prefixWeight: bank.weight, factors: nil,
                panelArr: nil, panel2Arr: q2.panel, entries: p.entries)
            else { return false }
            var toEval: [MLXArray] = [refPref] + po
            if let refTail { toEval.append(refTail) }
            if let e = p.entries { toEval.append(e) }
            try checkedEval(toEval)
            let rp = refPref.asArray(Float.self)
            let rt = refTail?.asArray(Float.self) ?? []
            let cnt = p.entries.map { Int($0.asArray(Int32.self)[0]) } ?? 0
            let ap = po[0].asArray(Float.self)
            let ab = po[1].asArray(UInt32.self)
            let asum = confidence ? po[2].asArray(Float.self) : []
            guard ap.count == parts * 2, ab.count == parts * 2,
                !confidence || asum.count == parts
            else { return false }
            for slot in 0 ..< parts {
                let tgBase = slot * 32
                var pk1: Float = -Float.greatestFiniteMagnitude
                var col1: UInt32 = UInt32.max, nan1: UInt32 = UInt32.max
                var vals = [Float](repeating: 0, count: 32)
                var valid = [Bool](repeating: false, count: 32)
                if tgBase < leading {
                    for i in 0 ..< 32 {
                        let v = rp[tgBase + i]
                        vals[i] = v; valid[i] = true
                        let c = UInt32(tgBase + i)
                        if col1 == UInt32.max { col1 = c }
                        if v.isNaN { nan1 = min(nan1, c) }
                        if pk1 < v { pk1 = v; col1 = c }
                    }
                } else {
                    let off0 = tgBase - leading
                    for i in 0 ..< 32 where off0 + i < cnt {
                        let v = rt[off0 + i]
                        vals[i] = v; valid[i] = true
                        let c = UInt32(leading + off0 + i)
                        if col1 == UInt32.max { col1 = c }
                        if v.isNaN { nan1 = min(nan1, c) }
                        if pk1 < v { pk1 = v; col1 = c }
                    }
                }
                let best1 = min(nan1, col1 != UInt32.max ? (0x8000_0000 | col1) : UInt32.max)
                let win1 = best1 & 0x7fff_ffff
                var pk2: Float = -Float.greatestFiniteMagnitude
                var col2: UInt32 = UInt32.max, nan2: UInt32 = UInt32.max
                var sm: Float = 0
                for i in 0 ..< 32 where valid[i] {
                    let v = vals[i]
                    if confidence { sm += expf(v - pk1) }
                    let c = UInt32(tgBase + i)
                    if c != win1 {
                        if col2 == UInt32.max { col2 = c }
                        if v.isNaN { nan2 = min(nan2, c) }
                        if pk2 < v { pk2 = v; col2 = c }
                    }
                }
                let best2 = min(nan2, col2 != UInt32.max ? (0x8000_0000 | col2) : UInt32.max)
                if ab[slot] != best1 || ab[parts + slot] != best2 { return false }
                if ap[slot].bitPattern != pk1.bitPattern || ap[parts + slot].bitPattern != pk2.bitPattern {
                    return false
                }
                if confidence {
                    let expectedSm: Float = sm > 0 ? sm : 0
                    let sAlt = asum[slot]
                    let tol = max(Float(1e-5), 1e-4 * max(abs(expectedSm), abs(sAlt)))
                    if !(expectedSm.isFinite && sAlt.isFinite && abs(expectedSm - sAlt) <= tol) { return false }
                }
            }
        }
        return true
    }

    private static func check2BitWideRescore(
        trial: FusedPlan, q2: Bank2Bundle, bank: Bank, head: HeadBank, leading: Int,
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, k: Int, edgeProbes: [Probe]
    ) throws -> Bool {
        let parts = leading / 32 + (listed ? 2 : 0)
        for p in edgeProbes {
            guard let po = trial.runPartial(
                p.x, bank: bank, prefixWeight: bank.weight, factors: nil,
                panelArr: nil, panel2Arr: q2.panel, entries: p.entries),
                let alt = trial.runRescored(
                    p.x, bank: bank, prefixWeight: bank.weight, factors: nil,
                    panelArr: nil, panel2Arr: q2.panel, entries: p.entries, head: head)
            else { return false }
            let outPeak = po[0], outBest = po[1]
            let n = outPeak.size, tk = min(k, n)
            let p0 = outPeak[0 ..< parts], b0 = outBest[0 ..< parts]
            let v0 = MLX.where(b0 .!= MLXArray(UInt32.max), p0, MLXArray(-Float.infinity))
            let peaks = MLX.where(outBest .!= MLXArray(UInt32.max), outPeak, MLXArray(-Float.infinity))
            let topCols = take(outBest, argPartition(-peaks, kth: tk - 1)[0 ..< tk]) & MLXArray(UInt32(0x7fff_ffff))
            let id0Col = take(b0, argMax(v0, axis: 0)) & MLXArray(UInt32(0x7fff_ffff))
            func mapCol(_ cols: MLXArray) -> MLXArray {
                guard let entries = p.entries else { return cols.asType(.int32) }
                let leadU = UInt32(leading)
                let isP = cols .< MLXArray(leadU)
                let ti = MLX.where(isP, MLXArray(UInt32(0)), cols - leadU + UInt32(1))
                let st = MLX.where(ti .< MLXArray(UInt32(entries.size)), ti, MLXArray(UInt32(0)))
                return MLX.where(isP, cols, take(entries, st.asType(.int32))).asType(.int32)
            }
            let ids = concatenated([mapCol(id0Col.reshaped([1])), mapCol(topCols)], axis: 0)
            let exact = quantizedMM(
                p.x.reshaped([1, -1]), take(head.weight, ids, axis: 0),
                scales: take(head.scales, ids, axis: 0), biases: take(head.biases, ids, axis: 0),
                transpose: true, groupSize: 64, bits: 6, mode: .affine).reshaped([-1])
            let refTokArr = take(ids, argMax(exact, axis: 0)).reshaped([1])
            let altScore = quantizedMM(
                p.x.reshaped([1, -1]), take(head.weight, alt.token.reshaped([1]), axis: 0),
                scales: take(head.scales, alt.token.reshaped([1]), axis: 0),
                biases: take(head.biases, alt.token.reshaped([1]), axis: 0),
                transpose: true, groupSize: 64, bits: 6, mode: .affine).reshaped([1])
            var toEval: [MLXArray] = [refTokArr, alt.token, exact, altScore, ids, outPeak, outBest]
            if confidence { toEval.append(po[2]); if let ac = alt.confidence { toEval.append(ac) } }
            try checkedEval(toEval)
            let refTok = refTokArr.item(Int32.self), altTok = alt.token.item(Int32.self)
            let refExact = exact.asType(.float32).asArray(Float.self)
            let altVal = altScore.asType(.float32).item(Float.self)
            var maxVal = refExact[0]
            for v in refExact {
                if (!maxVal.isNaN && v.isNaN) || v > maxVal { maxVal = v }
            }
            // Exact 6-bit argmax check (allow tie with bit-identical 6-bit score only if boundary ties occurred).
            if refTok != altTok {
                if !(maxVal.isNaN && altVal.isNaN) && altVal.bitPattern != maxVal.bitPattern {
                    return false
                }
            }
            if confidence {
                guard let ap = alt.confidence?.item(Float.self) else { return false }
                let hPeak = outPeak.asArray(Float.self)
                let hBest = outBest.asArray(UInt32.self)
                let hSum = po[2].asArray(Float.self)
                var gPeak: Float = -Float.greatestFiniteMagnitude
                var gWin: UInt32 = UInt32.max
                for i in 0 ..< parts {
                    if hBest[i] != UInt32.max, hPeak[i] > gPeak { gPeak = hPeak[i] }
                }
                for i in 0 ..< parts {
                    let b = hBest[i]
                    if b < 0x8000_0000 || (b != UInt32.max && hPeak[i] == gPeak) { gWin = min(gWin, b) }
                }
                var z2: Float = 0
                for i in 0 ..< parts {
                    let s = hSum[i]
                    if s > 0 { z2 += (hPeak[i] == gPeak) ? s : s * expf(hPeak[i] - gPeak) }
                }
                let lse2: Float = gPeak.isInfinite ? gPeak : (logf(z2) + gPeak)
                let rowMax: Float = gWin < 0x8000_0000 ? .nan : (gPeak == -Float.greatestFiniteMagnitude ? -.infinity : gPeak)
                let stockP = expf(rowMax - lse2)
                if stockP.isNaN || maxVal.isNaN {
                    if !ap.isNaN { return false }
                } else {
                    switch confMode {
                    case .stock:
                        let tol = max(Float(1e-6), 1e-4 * max(abs(stockP), abs(ap)))
                        if !(ap.isFinite && abs(stockP - ap) <= tol) { return false }
                    case .hybrid:
                        if !(ap.isFinite && ap >= 0 && ap <= 1.0001) { return false }
                    case .minP6:
                        if !(ap.isFinite && ap >= 0 && ap <= stockP + 1e-4) { return false }
                    case .nan:
                        if !ap.isNaN && !(ap.isFinite && abs(stockP - ap) <= max(Float(1e-6), 1e-4 * abs(stockP))) {
                            return false
                        }
                    default:
                        if !(ap.isFinite && ap >= 0 && ap <= 1.0001) { return false }
                    }
                }
            }
        }
        return true
    }

    private static func prepare2BitCandidate(
        q2: Bank2Bundle, listed: Bool, confidence: Bool,
        maxRow: Int, leading2: Int, k: Int, bank: Bank, prefix: Bank,
        factors: MLXArray, panelArr: MLXArray?, head: HeadBank,
        probes2: [Probe], edgeProbes2: [Probe]
    ) throws -> FusedPlan? {
        let confMode = confidence ? rescore2BitConfMode : .stock
        let wide = makeWideRescoreLaunches(
            listed: listed, confidence: confidence, vocab: head.vocab,
            leading: leading2, k: k, confMode: confMode)
        let tileChoices: [Int]
        if rescoreTilesOverride == 1 || rescoreTilesOverride == 2 {
            tileChoices = [rescoreTilesOverride]
        } else {
            tileChoices = [1, 2]
        }
        var bestQ2: FusedPlan? = nil
        for tiles in tileChoices {
            var cand = make2BitPartialPlan(
                listed: listed, confidence: confidence, maxRow: maxRow,
                leading: leading2, tiles: tiles)
            cand.rescore = wide.score
            cand.wideFinish = wide.finish
            cand.wideStats = wide.wideStats
            guard try check2BitStage1(
                trial: cand, q2: q2, bank: bank, leading: leading2,
                listed: listed, confidence: confidence, edgeProbes: edgeProbes2)
            else {
                FileHandle.standardError.write(
                    Data("[qwen4-draft-q2-rescore] stage1 self-check failed tail=\(listed) confidence=\(confidence) tiles=\(tiles)\n".utf8))
                continue
            }
            guard try check2BitWideRescore(
                trial: cand, q2: q2, bank: bank, head: head, leading: leading2,
                listed: listed, confidence: confidence, confMode: confMode, k: k, edgeProbes: edgeProbes2)
            else {
                FileHandle.standardError.write(
                    Data("[qwen4-draft-q2-rescore] stage2 self-check failed tail=\(listed) confidence=\(confidence) tiles=\(tiles) k=\(k)\n".utf8))
                continue
            }
            if let cur = bestQ2 {
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "draft Q2 panel t\(tiles) vs t\(cur.tiles) tail=\(listed) confidence=\(confidence) k=\(k) lead=\(leading2)",
                    outputs: confidence ? 2 : 1, trials: 16, cutoff: 0.99) { alt, i in
                    let p = probes2[i]
                    let pick = (alt ? cand : cur).runRescored(
                        p.x, bank: bank, prefixWeight: prefix.weight, factors: factors,
                        panelArr: panelArr, panel2Arr: q2.panel, entries: p.entries, head: head)
                    guard let pick else { return [] }
                    return pick.confidence != nil ? [pick.token, pick.confidence!] : [pick.token]
                }
                if won { bestQ2 = cand }
            } else {
                bestQ2 = cand
            }
        }
        if let winnerQ2 = bestQ2 {
            FileHandle.standardError.write(
                Data("[qwen4-draft-q2-rescore] verified tail=\(listed) confidence=\(confidence) k=\(k) tiles=\(winnerQ2.tiles) leading=\(leading2) conf=\(confMode.rawValue)\n".utf8))
        }
        return bestQ2
    }

    private static func referenceRescore(
        x: MLXArray, fused: FusedPlan, bank: Bank, prefixWeight: MLXArray, factors: MLXArray,
        panelArr: MLXArray?, entries: MLXArray?, head: HeadBank, leading: Int = 49_152, k: Int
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
            let leadU = UInt32(leading)
            let isP = cols .< MLXArray(leadU)
            let ti = MLX.where(isP, MLXArray(UInt32(0)), cols - leadU + UInt32(1))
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
        listed: Bool, confidence: Bool, vocab: Int, leading: Int = 49_152, k: Int, tiles: Int,
        confMode: RescoreConfMode, fast: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch {
        let parts = fusedParts(listed: listed, tiles: tiles, leading: leading), selfCand = tiles < 8
        let sfx = (fast ? "_v2" : "") + (tiles == 8 ? "" : "_t\(tiles)")
            + (listed ? "_tail" : "") + (confidence ? "_gate" + confMode.suffix : "")
        let ins = ["x", "out_peak", "out_best"] + (confidence ? ["out_sum"] : [])
            + ["cand_peak", "cand_best", "head_w", "head_s", "head_b"] + (listed ? ["entries"] : [])
        return MLXFast.metalKernel(
            name: "qwen4_draft_rescore_fused\(sfx)", inputNames: ins,
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: fast
                ? rescoreFusedFastSource(listed: listed, confidence: confidence, confMode: confMode, selfCand: selfCand)
                : rescoreFusedSource(listed: listed, confidence: confidence, confMode: confMode, selfCand: selfCand),
            header: fast ? Qwen4ExpMagicDecodeExt.function : "",
            ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("PARTS", parts), ("N_CAND", selfCand ? parts : parts * 8),
                       ("PREFIX", leading), ("VOCAB", vocab), ("K", k)],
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
            ? "tg_peak = peak; tg_lse = lse; tg_win_enc = winner; tg_p4 = metal::precise::exp(rowMax - lse);"
                + (savePeak0 ? " cand_p4[0] = peak;" : "")
            : "probability[0] = metal::precise::exp(rowMax - lse);"
        return "if (lane == 0u) { const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak; const float rowMax = winner < 0x80000000u ? metal::numeric_limits<float>::quiet_NaN() : (peak == -metal::numeric_limits<float>::max() ? -metal::numeric_limits<float>::infinity() : peak); \(write) }"
    }

    private static func rescoreProbTail(_ confMode: RescoreConfMode, customConf: Bool) -> String {
        guard customConf else { return "" }
        let p4Flip = """
          if (bi > 0u && tg_win_enc >= 0x80000000u && tg_peak > -metal::numeric_limits<float>::max()
              && !metal::isinf(tg_peak) && metal::isfinite(tg_lse)) {
            prob = metal::precise::exp(uniq_p4[bi] - tg_lse);
          }
        """
        let p6Bound = """
          if (!metal::isnan(bv) && tg_win_enc >= 0x80000000u) {
            float l6s = 0.0f;
            for (uint i = 0u; i < nu; ++i) {
              const float v = cand_scores[i];
              l6s += (v == bv) ? 1.0f : metal::precise::exp(v - bv);
            }
            prob = metal::min(prob, 1.0f / l6s);
          }
        """
        switch confMode {
        case .stock, .hybrid: return ""
        case .flipP4: return "  float prob = tg_p4;\n\(p4Flip)  probability[0] = prob;"
        case .minP6: return "  float prob = tg_p4;\n\(p6Bound)  probability[0] = prob;"
        case .minP4P6: return "  float prob = tg_p4;\n\(p4Flip)\(p6Bound)  probability[0] = prob;"
        case .nan: return "  probability[0] = bi == 0u ? tg_p4 : metal::numeric_limits<float>::quiet_NaN();"
        }
    }

    private static let wideScoreHeader = """
        inline uint qwen4_f32_to_ord16(float f) {
          if (metal::isnan(f)) return 1u;
          uint u = as_type<uint>(f);
          if (u == 0x80000000u) u = 0u;
          u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
          return u >> 16;
        }

        """

    private static func makeWideRescoreLaunches(
        listed: Bool, confidence: Bool, vocab: Int, leading: Int, k: Int, confMode: RescoreConfMode
    ) -> (score: MLXFast.MLXFastKernel.Launch, finish: MLXFast.MLXFastKernel.Launch, wideStats: Bool) {
        let parts = leading / 32 + (listed ? 2 : 0)
        let nCand = parts * 2
        let wideStats = confidence && (confMode == .hybrid || confMode == .minP6)
        let finSfx = confidence ? "_gate\(confMode.suffix)" : ""
        let sfx = (listed ? "_tail" : "") + finSfx
        var ins: [String] = ["x", "out_peak", "out_best"]
        if confidence { ins.append("out_sum") }
        ins.append(contentsOf: ["head_w", "head_s", "head_b"])
        if listed { ins.append("entries") }
        var stageNames: [String] = ["tg_val", "tg_id", "tg_pos"]
        var stageShapes: [[Int]] = [[32], [32], [32]]
        var stageDTypes: [DType] = [.float32, .int32, .uint32]
        if confidence {
            stageNames.append("meta"); stageShapes.append([5]); stageDTypes.append(.float32)
        }
        if wideStats {
            stageNames.append(contentsOf: ["tg_zsub", "tg_l6m", "tg_l6s"])
            stageShapes.append(contentsOf: [[32], [32], [32]])
            stageDTypes.append(contentsOf: [.float32, .float32, .float32])
        }
        let score = MLXFast.metalKernel(
            name: "qwen4_draft_wide_score_16k\(sfx)", inputNames: ins, outputNames: stageNames,
            source: wideScore16KSource(listed: listed, confidence: confidence, wideStats: wideStats),
            header: wideScoreHeader, ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("PARTS", parts), ("N_CAND", nCand),
                       ("PREFIX", leading), ("VOCAB", vocab), ("K", k)],
            grid: (32 * 32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: stageShapes, outputDTypes: stageDTypes)
        let finish = MLXFast.metalKernel(
            name: "qwen4_draft_wide_finish\(finSfx)", inputNames: stageNames,
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: wideFinishSource(confidence: confidence, confMode: confMode, wideStats: wideStats),
            ensureRowContiguous: true
        ).prepare(
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]],
            outputDTypes: confidence ? [.int32, .float32] : [.int32])
        return (score, finish, wideStats)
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

    /// 32-TG wide-K exact 6-bit rescore in `<= 16 KiB` TGP (`53 GPR, 0 B spill, 15,844 B TGP`):
    /// stages 4 k-chunks (`48 uint4`) per half-pass and shuffles 32 scales/biases in registers.
    private static func wideScore16KSource(listed: Bool, confidence: Bool, wideStats: Bool) -> String {
        let mapId0 = mapColExpr("c", dest: "const int id0", listed: listed)
        let mapSlot = mapColExpr("col", dest: "my_ids[li]", listed: listed)
        let tgCond = wideStats ? "true" : "(tg == 0u)"
        let sumAcc = confidence
            ? "if (tg == 0u) { const float s = out_sum[idx]; if (s > 0.0f) sm0 += p == peak ? s : s * metal::fast::exp(p - peak); }"
            : ""
        let metaWrite = confidence ? """
        if (tg == 0u) {
          const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak;
          const float rowMax = winner < 0x80000000u ? metal::numeric_limits<float>::quiet_NaN() : (peak == -metal::numeric_limits<float>::max() ? -metal::numeric_limits<float>::infinity() : peak);
          meta[0] = metal::precise::exp(rowMax - lse); meta[1] = peak; meta[2] = sum;
          meta[3] = (winner >= 0x80000000u && peak > -metal::numeric_limits<float>::max() && !metal::isinf(peak) && metal::isfinite(lse)) ? 1.0f : 0.0f;
          meta[4] = as_type<float>(id0);
        }
""" : ""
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
        let tgRsDecl = confidence ? "threadgroup float tg_rs[8];\n" : ""
        let myP4Decl = wideStats ? "threadgroup float my_p4[MAX_LOCAL];\n" : ""
        let sm0Decl = confidence ? " float sm0 = 0.0f;" : ""
        let sm0Red = confidence ? "if (tg == 0u) { sm0 = simd_sum(sm0); if (lane == 0u) tg_rs[sg] = sm0; }\n" : ""
        let sumRed = confidence ? "const float sum = tg == 0u ? simd_sum(lane < 8u ? tg_rs[lane] : 0.0f) : 0.0f;\n" : ""
        let p4Init0 = wideStats ? " my_p4[0] = tg_peak_val;" : ""
        let p4Set = wideStats ? " my_p4[li] = pv;" : ""
        return """
constexpr uint N_TG = 32u, MAX_E = (uint(N_CAND) + 255u) / 256u, MAX_LOCAL = (uint(K) + N_TG) / N_TG + 1u;
threadgroup float tg_xt[8][8][32], tg_sum[8][32], tg_rv[8], tg_peak_val, my_scores[MAX_LOCAL];
\(tgRsDecl)\(myP4Decl)threadgroup uint tg_ri[8], tg_scan[8], tg_scan2[8], tg_hi, tg_lo, tg_rem1, tg_rem2, tg_ngt, my_pos[MAX_LOCAL];
threadgroup int tg_id0, my_ids[MAX_LOCAL];
threadgroup union { metal::atomic_uint hist[256]; uint4 w[8][48]; } tg_u;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane, tg = threadgroup_position_in_grid.x;
{
  const device T* xp = x + sg * 256u + lane * 8u; float sum = 0.0f, xt[8];
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
    sum += x0 + x1 + x2 + x3; xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
  }
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
  tg_sum[sg][lane] = sum;
}
metal::atomic_store_explicit(&tg_u.hist[tid], 0u, metal::memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
float pk0 = -metal::numeric_limits<float>::max();
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND)) {
    const uint b = out_best[idx];
    if (b != 0xffffffffu) {
      const float pv = out_peak[idx];
      metal::atomic_fetch_add_explicit(&tg_u.hist[qwen4_f32_to_ord16(pv) >> 8], 1u, metal::memory_order_relaxed);
      if (\(tgCond) && idx < uint(PARTS)) pk0 = metal::max(pk0, pv);
    }
  }
}
if (\(tgCond)) { pk0 = simd_max(pk0); if (lane == 0u) tg_rv[sg] = pk0; }
threadgroup_barrier(mem_flags::mem_threadgroup);
\(radixDescScan(target: "uint(K)", outThr: "tg_hi", outRem: "tg_rem1"))const uint hi_thr = tg_hi, rem1 = tg_rem1;
metal::atomic_store_explicit(&tg_u.hist[tid], 0u, metal::memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND) && out_best[idx] != 0xffffffffu) {
    const uint o = qwen4_f32_to_ord16(out_peak[idx]);
    if ((o >> 8) == hi_thr) metal::atomic_fetch_add_explicit(&tg_u.hist[o & 0xffu], 1u, metal::memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
\(radixDescScan(target: "rem1", outThr: "tg_lo", outRem: "tg_rem2"))if (\(tgCond)) {
  const float peak = simd_max(lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max());
  uint win0 = 0xffffffffu;\(sm0Decl)
  _Pragma("clang loop unroll(disable)") for (uint idx = tid; idx < uint(PARTS); idx += 256u) {
    const uint b = out_best[idx]; const float p = b != 0xffffffffu ? out_peak[idx] : -INFINITY;
    if (b < 0x80000000u || (b != 0xffffffffu && p == peak)) win0 = metal::min(win0, b);
    \(sumAcc)
  }
  win0 = simd_min(win0); if (lane == 0u) tg_ri[sg] = win0;
  \(sm0Red)threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint winner = simd_min(lane < 8u ? tg_ri[lane] : 0xffffffffu);
    \(sumRed)if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(mapId0) tg_id0 = id0; tg_peak_val = peak;\n\(metaWrite) }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint thr16 = (hi_thr << 8) | tg_lo, rem2 = tg_rem2; uint my_gt = 0u, my_eq = 0u;
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND) && out_best[idx] != 0xffffffffu) {
    const uint o = qwen4_f32_to_ord16(out_peak[idx]);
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
if (tg == 0u && tid == 0u) { my_ids[0] = tg_id0; my_pos[0] = 0u;\(p4Init0) }
uint cur_gt = tg_scan[sg] + ex_gt_l, cur_eq = tg_scan2[sg] + ex_eq_l; const uint n_gt = tg_ngt;
_Pragma("clang loop unroll(disable)") for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u;
  if (idx < uint(N_CAND)) {
    const uint b = out_best[idx];
    if (b != 0xffffffffu) {
      const float pv = out_peak[idx]; const uint o = qwen4_f32_to_ord16(pv); uint rank = 0xffffffffu;
      if (o > thr16) rank = cur_gt++;
      else if (o == thr16) { const uint ep = cur_eq++; if (ep < rem2) rank = n_gt + ep; }
      if (rank < uint(K)) {
        const uint slot = 1u + rank;
        if ((slot & 31u) == tg) {
          const uint li = slot >> 5, col = b & 0x7fffffffu;
          \(mapSlot) my_pos[li] = slot;\(p4Set)
        }
      }
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint ci = sg; ci < my_count; ci += 8u) {
  if (my_pos[ci] == 0xffffffffu) continue;
  const uint row = metal::min(uint(my_ids[ci]), uint(VOCAB) - 1u);
  const device uint4* wp = ((const device uint4*)head_w) + size_t(row) * 96u;
  const uint4 w0 = wp[lane], w1 = wp[32u + lane], w2 = wp[64u + lane];
  const float s_lane = float(head_s[size_t(row) * 32u + lane]);
  const float b_lane = float(head_b[size_t(row) * 32u + lane]);
  const uint sidx = lane >> 3; float acc = 0.0f;
  _Pragma("clang loop unroll(disable)") for (uint half_i = 0u; half_i < 2u; ++half_i) {
    if (half_i == 0u) {
      tg_u.w[sg][lane] = w0;
      if (lane < 16u) tg_u.w[sg][32u + lane] = w1;
    } else {
      if (lane >= 16u) tg_u.w[sg][lane - 16u] = w1;
      tg_u.w[sg][16u + lane] = w2;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup uint8_t* ws = ((const threadgroup uint8_t*)tg_u.w[sg]) + lane * 6u;
    const uint k_off = half_i * 4u;
    _Pragma("clang loop unroll(disable)") for (uint lk = 0u; lk < 4u; ++lk) {
      const uint k = k_off + lk;
      const threadgroup uint16_t* p = (const threadgroup uint16_t*)(ws + lk * 192u);
      const uint a = p[0], b = p[1], c = p[2];
      const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
      const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
      const uint ma0 = 0x4B000000u | a, ma1 = 0x4B000000u | (a >> 8);
      const uint mb0 = 0x4B000000u | b, mb1 = 0x4B000000u | (b >> 8);
      const uint mc0 = 0x4B000000u | c, mc1 = 0x4B000000u | (c >> 8);
      float accum = 0.0f;
      accum += (as_type<float>(ma0 & 0x4B00003fu) - 8388608.0f) * x0; accum += (as_type<float>(ma0 & 0x4B0000c0u) - 8388608.0f) * x1; accum += (as_type<float>(ma1 & 0x4B00000fu) - 8388608.0f) * (x1 * 256.0f);
      accum += (as_type<float>(ma1 & 0x4B0000f0u) - 8388608.0f) * x2; accum += (as_type<float>(mb0 & 0x4B000003u) - 8388608.0f) * (x2 * 256.0f); accum += (as_type<float>(mb0 & 0x4B0000fcu) - 8388608.0f) * x3;
      accum += (as_type<float>(mb1 & 0x4B00003fu) - 8388608.0f) * x4; accum += (as_type<float>(mb1 & 0x4B0000c0u) - 8388608.0f) * x5; accum += (as_type<float>(mc0 & 0x4B00000fu) - 8388608.0f) * (x5 * 256.0f);
      accum += (as_type<float>(mc0 & 0x4B0000f0u) - 8388608.0f) * x6; accum += (as_type<float>(mc1 & 0x4B000003u) - 8388608.0f) * (x6 * 256.0f); accum += (as_type<float>(mc1 & 0x4B0000fcu) - 8388608.0f) * x7;
      const ushort gidx = ushort(k * 4u + sidx);
      acc += simd_shuffle(s_lane, gidx) * accum + tg_sum[k][lane] * simd_shuffle(b_lane, gidx);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float score = float(T(simd_sum(acc)));
  if (lane == 0u) my_scores[ci] = score;
}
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
        if !confidence {
            confBlock = ""
        } else if !wideStats {
            confBlock = confMode == .nan
                ? "const int winId = tg_id[winLane]; if (lane == 0u) probability[0] = (winId == as_type<int>(meta[4])) ? meta[0] : metal::numeric_limits<float>::quiet_NaN();"
                : "if (lane == 0u) probability[0] = meta[0];"
        } else {
            let formula = confMode == .minP6
                ? "probability[0] = (meta[3] < 0.5f || metal::isnan(bv) || za <= 0.0f) ? meta[0] : metal::min(meta[0], 1.0f / za);"
                : "if (meta[3] < 0.5f || metal::isnan(bv)) { probability[0] = meta[0]; } else { const float zt = metal::max(0.0f, meta[2] - zs); const float zh = (zt > 0.0f ? (zt * metal::precise::exp(meta[1] - bv)) : 0.0f) + za; probability[0] = (zh > 1.0f) ? (1.0f / zh) : 1.0f; }"
            confBlock = """
const float bv = simd_broadcast(v, winLane), zs = simd_sum(tg_zsub[lane]), lm = tg_l6m[lane], ls = tg_l6s[lane];
const float za = simd_sum((ls > 0.0f && !metal::isnan(bv)) ? (lm == bv ? ls : ls * metal::precise::exp(lm - bv)) : 0.0f);
if (lane == 0u) { \(formula) }
"""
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

    /// Coalesced 128-B 2-bit gs=64 Stage-1 screener emitting exact Top-2 per 32-row tile
    /// (`GPR=44/52, 0 B spill, 8,864 B TGP`; 0-ULP bit-exact to MLX `qmv_fast_impl`).
    private static func q2PartialSource(listed: Bool, confidence: Bool, tiles: Int) -> String {
        let sumDecl = confidence ? ", tg_sum[8]" : ""
        let smDecl = confidence ? ", sm = 0.0f" : ""
        let smPref = confidence
            ? "_Pragma(\"clang loop unroll(full)\") for (uint r = 0u; r < 4u; ++r) sm += metal::fast::exp(vals[r] - pk);"
            : ""
        let smTail = confidence
            ? "_Pragma(\"clang loop unroll(full)\") for (uint r = 0u; r < 4u; ++r) { if (off + r < cnt) sm += metal::fast::exp(vals[r] - pk); }"
            : ""
        let smSave = confidence ? " tg_sum[simd] = sm;" : ""
        let smRed = confidence
            ? "const float s = lane < 8u ? tg_sum[lane] : 0.0f; const float tgSum = simd_sum(s > 0.0f ? (p == tgPeak ? s : s * metal::fast::exp(p - tgPeak)) : 0.0f);"
            : ""
        let smOut = confidence ? " out_sum[slot] = tgSum;" : ""
        let tailBranch = listed ? """
  } else {
    const uint cnt = uint(entries[0]);
    const uint off = (tgBase - uint(PREFIX)) + simd * 4u;
    if (off < cnt) {
      const uint base = uint(PREFIX) + off; uint4 rows;
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) rows[r] = metal::min(uint(entries[1u + off + r]), uint(MAX_ROW));
      float result[4] = {};
      _Pragma("clang loop unroll(disable)") for (uint k = 0u; k < 4u; ++k) {
        const uint grp = k * 8u + (lane >> 2);
        const float xsum = tg_x[k][16][lane];
        _Pragma("clang loop unroll(disable)") for (uint r = 0u; r < 4u; ++r) {
          const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + rows[r] * 256u + k * 64u + lane * 2u)));
          const uint idx = rows[r] * 32u + grp; const float s = float(scales[idx]), b = float(biases[idx]);
          float accum = 0.0f;
          _Pragma("clang loop unroll(disable)") for (int i = 0; i < 4; ++i) {
            const float x0 = tg_x[k][4 * i][lane];
            const float x1 = tg_x[k][4 * i + 1][lane] * 0.25f;
            const float x2 = tg_x[k][4 * i + 2][lane] * 0.0625f;
            const float x3 = tg_x[k][4 * i + 3][lane] * 0.015625f;
            const uint wm = 0x4B000000u | uint(ws[i]);
            accum += (x0 * (as_type<float>(wm & 0x4B00000fu) - 8388608.0f)
                    + x1 * (as_type<float>(wm & 0x4B0000f0u) - 8388608.0f)
                    + x2 * (as_type<float>(wm & 0x4B000f00u) - 8388608.0f)
                    + x3 * (as_type<float>(wm & 0x4B00f000u) - 8388608.0f));
          }
          result[r] += s * accum + xsum * b;
        }
      }
      float vals[4];
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) vals[r] = float(T(simd_sum(result[r])));
      if (lane == 0u) {
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
          if (off + r < cnt) {
            const float v = vals[r]; const uint c = base + r;
            if (col == 0xffffffffu) col = c;
            if (metal::isnan(v)) nanC = metal::min(nanC, c);
            if (pk < v) { pk = v; col = c; }
          }
        }
        \(smTail)
        const uint win1 = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu) & 0x7fffffffu;
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
          if (off + r < cnt) {
            const uint c = base + r;
            if (c != win1) {
              const float v = vals[r];
              if (col2 == 0xffffffffu) col2 = c;
              if (metal::isnan(v)) nanC2 = metal::min(nanC2, c);
              if (pk2 < v) { pk2 = v; col2 = c; }
            }
          }
        }
      }
    }
  }
""" : "  }\n"
        let loopHead = tiles > 1
            ? "for (uint tile = 0u; tile < uint(TILES); ++tile) {\n  const uint slot = tgIdx * uint(TILES) + tile;\n  if (slot >= PARTS) break;\n"
            : "const uint slot = tgIdx;\n"
        let loopFoot = tiles > 1
            ? "  if (tile + 1u < uint(TILES)) threadgroup_barrier(mem_flags::mem_threadgroup);\n}\n"
            : ""
        let partsExpr = listed ? "uint(PREFIX) / 32u + 2u" : "uint(PREFIX) / 32u"
        let prefGuard = listed ? "if (tgBase < uint(PREFIX)) {" : "{"
        return """
constexpr uint PARTS = \(partsExpr);
threadgroup float tg_x[4][17][32], tg_peak[8], tg_peak2[8]\(sumDecl);
threadgroup uint tg_best[8], tg_best2[8];
const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
if (simd < 4u) {
  const device T* v = x + simd * 512u + lane * 16u;
  float sum = 0.0f;
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i += 4) {
    const float x0 = float(v[i]), x1 = float(v[i + 1]), x2 = float(v[i + 2]), x3 = float(v[i + 3]);
    sum += x0 + x1 + x2 + x3;
    tg_x[simd][i][lane] = x0;
    tg_x[simd][i + 1][lane] = x1 * 0.25f;
    tg_x[simd][i + 2][lane] = x2 * 0.0625f;
    tg_x[simd][i + 3][lane] = x3 * 0.015625f;
  }
  tg_x[simd][16][lane] = sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint tgIdx = threadgroup_position_in_grid.z;
\(loopHead)  const uint tgBase = slot * 32u;
  float pk = -metal::numeric_limits<float>::max(), pk2 = -metal::numeric_limits<float>::max()\(smDecl);
  uint col = 0xffffffffu, nanC = 0xffffffffu, col2 = 0xffffffffu, nanC2 = 0xffffffffu;
  \(prefGuard)
    const uint base = tgBase + simd * 4u;
    const device uint4* pBase = ((const device uint4*)panel) + size_t(base >> 2) * 160u;
    float result[4] = {};
    _Pragma("clang loop unroll(disable)") for (uint k = 0u; k < 4u; ++k) {
      const device uint4* pK = pBase + k * 40u;
      const uint4 sb = pK[lane >> 2];
      const uint4 wv = pK[8u + lane];
      const float xsum = tg_x[k][16][lane];
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      _Pragma("clang loop unroll(disable)") for (uint c = 0u; c < 4u; ++c) {
        const float x0 = tg_x[k][4u * c][lane], x1 = tg_x[k][4u * c + 1u][lane];
        const float x2 = tg_x[k][4u * c + 2u][lane], x3 = tg_x[k][4u * c + 3u][lane];
        const uint sh = c * 8u;
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
          const uint wm = 0x4B000000u | (wv[r] >> sh);
          acc[r] += (x0 * (as_type<float>(wm & 0x4B000003u) - 8388608.0f)
                   + x1 * (as_type<float>(wm & 0x4B00000cu) - 8388608.0f)
                   + x2 * (as_type<float>(wm & 0x4B000030u) - 8388608.0f)
                   + x3 * (as_type<float>(wm & 0x4B0000c0u) - 8388608.0f));
        }
      }
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
        const ushort2 pair = as_type<ushort2>(sb[r]);
        result[r] += float(as_type<T>(pair.x)) * acc[r] + xsum * float(as_type<T>(pair.y));
      }
    }
    float vals[4];
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) vals[r] = float(T(simd_sum(result[r])));
    if (lane == 0u) {
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
        const float v = vals[r]; const uint c = base + r;
        if (col == 0xffffffffu) col = c;
        if (metal::isnan(v)) nanC = metal::min(nanC, c);
        if (pk < v) { pk = v; col = c; }
      }
      \(smPref)
      const uint win1 = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu) & 0x7fffffffu;
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 4u; ++r) {
        const uint c = base + r;
        if (c != win1) {
          const float v = vals[r];
          if (col2 == 0xffffffffu) col2 = c;
          if (metal::isnan(v)) nanC2 = metal::min(nanC2, c);
          if (pk2 < v) { pk2 = v; col2 = c; }
        }
      }
    }
\(tailBranch)  if (lane == 0u) {
    tg_peak[simd] = pk;
    tg_best[simd] = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu);
    tg_peak2[simd] = pk2;
    tg_best2[simd] = metal::min(nanC2, col2 != 0xffffffffu ? (0x80000000u | col2) : 0xffffffffu);\(smSave)
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0u) {
    const float p = lane < 8u ? tg_peak[lane] : -metal::numeric_limits<float>::max();
    const float tgPeak = simd_max(p); uint cand = 0xffffffffu;
    if (lane < 8u) { const uint b = tg_best[lane]; if (b < 0x80000000u || (b != 0xffffffffu && p == tgPeak)) cand = b; }
    const uint tgBest = simd_min(cand);
    \(smRed)
    const bool ok2 = (lane < 16u) && !(lane < 8u && tg_best[lane] == tgBest);
    const float p2 = ok2 ? (lane < 8u ? tg_peak[lane] : tg_peak2[lane - 8u]) : -metal::numeric_limits<float>::max();
    const float tgPeak2 = simd_max(p2); uint c2 = 0xffffffffu;
    if (ok2) { const uint b2 = lane < 8u ? tg_best[lane] : tg_best2[lane - 8u]; if (b2 < 0x80000000u || (b2 != 0xffffffffu && p2 == tgPeak2)) c2 = b2; }
    const uint tgBest2 = simd_min(c2);
    if (lane == 0u) {
      out_peak[slot] = tgPeak; out_best[slot] = tgBest;\(smOut)
      out_peak[PARTS + slot] = tgPeak2; out_best[PARTS + slot] = tgBest2;
    }
  }
\(loopFoot)
"""
    }

    /// 2-stage low-barrier rescore (`3` barriers for `!confidence` or `!selfCand`,
    /// `4` for `selfCand && confidence` vs `19-21` in v1) + 3 coalesced 128-bit
    /// `uint4` burst loads per SG into SG-private TGP + `qwen4_magic_u` 6-bit dot.
    private static func rescoreFusedFastSource(
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, selfCand: Bool
    ) -> String {
        let customConf = confidence && confMode != .stock
        let trackP4 = customConf && confMode.needsP4
        let map0 = mapColExpr("c", dest: "cand_ids[0]", listed: listed)
        let mapK = mapColExpr("col", dest: "cand_ids[1u + iter]", listed: listed)
        let extraTG =
            (selfCand && confidence ? "threadgroup float tg_rs[8];\n" : "")
            + (customConf ? "threadgroup float tg_peak, tg_lse, tg_p4; threadgroup uint tg_win_enc;\n" : "")
            + (trackP4 ? "threadgroup float cand_p4[K + 1], uniq_p4[K + 1];\n" : "")
        let saveP4K = trackP4 ? "cand_p4[1u + iter] = tv;" : ""
        let saveP4FB = trackP4 ? "cand_p4[1u + iter] = tg_peak;" : ""
        let copyP4 = trackP4 ? "uniq_p4[nu] = cand_p4[i];" : ""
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
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == peak)) win0 = metal::min(win0, b);
  const uint idx = tid + e * 256u;
  if (idx < uint(PARTS)) { const float s = out_sum[idx]; if (s > 0.0f) { const float p = lpk[e]; sm0 += p == peak ? s : s * metal::fast::exp(p - peak); } }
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
constexpr uint MAX_E = (uint(N_CAND) + 255u) / 256u, SG_TK = 8u * uint(K);
static_assert(3u * SG_TK <= 8u * 96u * 4u, "tg_tk alias fits in tg_w (K <= 64)");
threadgroup float tg_xt[8][8][32], tg_sum[8][32], tg_rv[8], cand_scores[K + 1];
threadgroup uint tg_ri[8], tg_nu;
threadgroup int cand_ids[K + 1], uniq_ids[K + 1];
threadgroup uint4 tg_w[8][96];
threadgroup T tg_s[8][32], tg_b[8][32];
\(extraTG)threadgroup float* tg_tk_v = (threadgroup float*)tg_w;
threadgroup uint* tg_tk_i = ((threadgroup uint*)tg_w) + SG_TK;
threadgroup uint* tg_tk_b = ((threadgroup uint*)tg_w) + 2u * SG_TK;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane;
{
  const device T* xp = x + sg * 256u + lane * 8u;
  float sum = 0.0f, xt[8];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
    sum += x0 + x1 + x2 + x3;
    xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
  tg_sum[sg][lane] = sum;
}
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
    tg_tk_v[sg * uint(K) + iter] = tv; tg_tk_i[sg * uint(K) + iter] = si; tg_tk_b[sg * uint(K) + iter] = tb;
    amask &= ~(1u << ts);
  } else if (lane == 0u && si == 0xffffffffu) {
    tg_tk_v[sg * uint(K) + iter] = -INFINITY; tg_tk_i[sg * uint(K) + iter] = 0xffffffffu; tg_tk_b[sg * uint(K) + iter] = 0xffffffffu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
\(midFinish)
if (sg == 0u) {
\(sg0Finish)
  // 8-way merge of the 8 per-SG sorted top-K lists (O(K), 4 scalar regs vs O(K*M_E) & 48 regs).
  uint ptr = 0u;
  float tv = -INFINITY;
  uint cur_i = 0xffffffffu, cur_b = 0xffffffffu;
  if (lane < 8u) {
    const uint pos = lane * uint(K);
    cur_i = tg_tk_i[pos];
    if (cur_i != 0xffffffffu) { tv = tg_tk_v[pos]; cur_b = tg_tk_b[pos]; }
  }
  _Pragma("clang loop unroll(disable)")
  for (uint iter = 0u; iter < uint(K); ++iter) {
    const float gmx = simd_max(tv);
    const uint gi = simd_min((cur_i != 0xffffffffu && tv == gmx) ? cur_i : 0xffffffffu);
    if (lane < 8u && cur_i == gi && gi != 0xffffffffu) {
      const uint col = cur_b & 0x7fffffffu; \(mapK) \(saveP4K)
      ptr += 1u;
      if (ptr < uint(K)) {
        const uint pos = lane * uint(K) + ptr;
        cur_i = tg_tk_i[pos];
        tv = cur_i != 0xffffffffu ? tg_tk_v[pos] : -INFINITY;
        cur_b = cur_i != 0xffffffffu ? tg_tk_b[pos] : 0xffffffffu;
      } else {
        tv = -INFINITY; cur_i = 0xffffffffu; cur_b = 0xffffffffu;
      }
    } else if (lane == 0u && gi == 0xffffffffu) { cand_ids[1u + iter] = cand_ids[0]; \(saveP4FB) }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  {
    uint nu = 0u;
    for (uint i = 0u; i <= uint(K); ++i) {
      const int id = cand_ids[i];
      uint hit = 0u;
      for (uint j = lane; j < nu; j += 32u) { if (uniq_ids[j] == id) hit = 1u; }
      if (simd_or(hit) == 0u) {
        if (lane == 0u) { \(copyP4) uniq_ids[nu] = id; }
        nu += 1u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (lane == 0u) tg_nu = nu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint nu = tg_nu;
if (sg < nu) {
  const uint row0 = metal::min(uint(uniq_ids[sg]), uint(VOCAB) - 1u);
  const device uint4* wp0 = ((const device uint4*)head_w) + size_t(row0) * 96u;
  uint4 w0 = wp0[lane], w1 = wp0[32u + lane], w2 = wp0[64u + lane];
  T s_cur = head_s[size_t(row0) * 32u + lane];
  T b_cur = head_b[size_t(row0) * 32u + lane];
  for (uint ci = sg; ci < nu; ci += 8u) {
    tg_w[sg][lane] = w0; tg_w[sg][32u + lane] = w1; tg_w[sg][64u + lane] = w2;
    tg_s[sg][lane] = s_cur; tg_b[sg][lane] = b_cur;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const bool has_next = (ci + 8u < nu);
    if (has_next) {
      const uint nrow = metal::min(uint(uniq_ids[ci + 8u]), uint(VOCAB) - 1u);
      const device uint4* nwp = ((const device uint4*)head_w) + size_t(nrow) * 96u;
      w0 = nwp[lane]; w1 = nwp[32u + lane]; w2 = nwp[64u + lane];
      s_cur = head_s[size_t(nrow) * 32u + lane];
      b_cur = head_b[size_t(nrow) * 32u + lane];
    }
    const threadgroup uint8_t* ws = ((const threadgroup uint8_t*)tg_w[sg]) + lane * 6u;
    const uint sidx = lane >> 3;
    float acc = 0.0f;
    _Pragma("clang loop unroll(disable)")
    for (uint k = 0u; k < 8u; ++k) {
      const threadgroup uint16_t* p = (const threadgroup uint16_t*)(ws + k * 192u);
      const uint a = p[0], b = p[1], c = p[2];
      const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
      const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
      float accum = 0.0f;
      accum += qwen4_magic_u(a & 0x3fu) * x0; accum += qwen4_magic_u(a & 0xc0u) * x1; accum += qwen4_magic_u((a >> 8) & 0x0fu) * (x1 * 256.0f);
      accum += qwen4_magic_u((a >> 8) & 0xf0u) * x2; accum += qwen4_magic_u(b & 0x03u) * (x2 * 256.0f); accum += qwen4_magic_u(b & 0xfcu) * x3;
      accum += qwen4_magic_u((b >> 8) & 0x3fu) * x4; accum += qwen4_magic_u((b >> 8) & 0xc0u) * x5; accum += qwen4_magic_u(c & 0x0fu) * (x5 * 256.0f);
      accum += qwen4_magic_u(c & 0xf0u) * x6; accum += qwen4_magic_u((c >> 8) & 0x03u) * (x6 * 256.0f); accum += qwen4_magic_u((c >> 8) & 0xfcu) * x7;
      acc += float(tg_s[sg][k * 4u + sidx]) * accum + tg_sum[k][lane] * float(tg_b[sg][k * 4u + sidx]);
    }
    const float score = float(T(simd_sum(acc)));
    if (lane == 0u) cand_scores[ci] = score;
    if (has_next) simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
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

    private static func rescoreFusedSource(
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, selfCand: Bool
    ) -> String {
        let customConf = confidence && confMode != .stock
        let trackP4 = customConf && confMode.needsP4
        let map0 = mapColExpr("c", dest: "cand_ids[0]", listed: listed)
        let mapK = mapColExpr("col", dest: "cand_ids[1u + iter]", listed: listed)
        let finishBlock: String
        if selfCand {
            let sLoop = confidence
                ? "const uint idx = tid + e * 256u; if (idx < uint(PARTS)) { const float s = out_sum[idx]; if (s > 0.0f) { const float p = lpk[e]; sm0 += p == peak ? s : s * metal::fast::exp(p - peak); } }"
                : ""
            let sTail = confidence
                ? "const float sum = simd_sum(lane < 8u ? tg_rs[lane] : 0.0f);\n"
                    + probFinalExpr(saveState: customConf, savePeak0: trackP4) + "\n"
                : ""
            finishBlock = """
pk0 = simd_max(pk0); if (lane == 0u) tg_rv[sg] = pk0;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float peak = simd_max(lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max());
uint win0 = 0xffffffffu;\(confidence ? " float sm0 = 0.0f;" : "")
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == peak)) win0 = metal::min(win0, b);
  \(sLoop)
}
win0 = simd_min(win0); if (lane == 0u) tg_ri[sg] = win0;
\(confidence ? "sm0 = simd_sum(sm0); if (lane == 0u) tg_rs[sg] = sm0;" : "")
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  const uint winner = simd_min(lane < 8u ? tg_ri[lane] : 0xffffffffu);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
\(sTail)}
threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        } else {
            let f0 = fusedFinishBody(
                dest: "cand_ids[0]", listed: listed, confidence: confidence,
                saveState: customConf, savePeak0: trackP4)
            finishBlock = "if (sg == 0u) {\n\(f0)\n}"
        }
        let loadCand = """
float lpk[MAX_E]; uint lbest[MAX_E], amask = 0u;\(selfCand ? " float pk0 = -metal::numeric_limits<float>::max();" : "")
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u, b = idx < uint(N_CAND) ? cand_best[idx] : 0xffffffffu;
  const float pv = b != 0xffffffffu ? cand_peak[idx] : -INFINITY;
  lbest[e] = b; lpk[e] = pv;
  if (b != 0xffffffffu) { amask |= (1u << e);\(selfCand ? " pk0 = metal::max(pk0, pv);" : "") }
}
"""
        let finishAndLoad = loadCand + finishBlock
        let extraTG =
            (selfCand && confidence ? "threadgroup float tg_rs[8];\n" : "")
            + (customConf ? "threadgroup float tg_peak, tg_lse, tg_p4; threadgroup uint tg_win_enc;\n" : "")
            + (trackP4 ? "threadgroup float cand_p4[K + 1], uniq_p4[K + 1];\n" : "")
        let saveP4K = trackP4 ? "cand_p4[1u + iter] = v;" : ""
        let saveP4FB = trackP4 ? "cand_p4[1u + iter] = tg_peak;" : ""
        let copyP4 = trackP4 ? "uniq_p4[nu] = cand_p4[i];" : ""
        let probTail = rescoreProbTail(confMode, customConf: customConf)
        return """
constexpr uint MAX_E = (uint(N_CAND) + 255u) / 256u;
threadgroup float tg_xt[8][8][32], tg_sum[8][32], tg_rv[8], cand_scores[K + 1];
threadgroup uint tg_ri[8], tg_rb[8], tg_win, tg_nu;
threadgroup int cand_ids[K + 1], uniq_ids[K + 1];
\(extraTG)const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane;
{
  const device T* xp = x + sg * 256u + lane * 8u;
  float sum = 0.0f, xt[8];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
    sum += x0 + x1 + x2 + x3;
    xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
  tg_sum[sg][lane] = sum;
}
\(finishAndLoad)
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
  if (ti == si && si != 0xffffffffu) { tg_rv[sg] = tv; tg_ri[sg] = si; tg_rb[sg] = tb; }
  else if (lane == 0u && si == 0xffffffffu) { tg_rv[sg] = -INFINITY; tg_ri[sg] = 0xffffffffu; tg_rb[sg] = 0xffffffffu; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float v = lane < 8u ? tg_rv[lane] : -INFINITY;
    const uint idx = lane < 8u ? tg_ri[lane] : 0xffffffffu;
    const float gmx = simd_max(v);
    const uint gi = simd_min((idx != 0xffffffffu && v == gmx) ? idx : 0xffffffffu);
    if (lane < 8u && idx == gi && gi != 0xffffffffu) {
      const uint col = tg_rb[lane] & 0x7fffffffu; \(mapK) \(saveP4K) tg_win = gi;
    } else if (lane == 0u && gi == 0xffffffffu) { cand_ids[1u + iter] = cand_ids[0]; \(saveP4FB) tg_win = 0xffffffffu; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ti == tg_win && ts < MAX_E) amask &= ~(1u << ts);
}
if (sg == 0u && lane == 0u) {
  uint nu = 0u;
  for (uint i = 0u; i <= uint(K); ++i) {
    const int id = cand_ids[i]; bool dup = false;
    for (uint j = 0u; j < nu; ++j) if (uniq_ids[j] == id) { dup = true; break; }
    if (!dup) { \(copyP4) uniq_ids[nu++] = id; }
  }
  tg_nu = nu;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint nu = tg_nu;
for (uint ci = sg; ci < nu; ci += 8u) {
  const uint row = metal::min(uint(uniq_ids[ci]), uint(VOCAB) - 1u);
  const device uint8_t* ws = ((const device uint8_t*)head_w) + size_t(row) * 1536u + lane * 6u;
  const device T* sl = head_s + size_t(row) * 32u + (lane >> 3);
  const device T* bl = head_b + size_t(row) * 32u + (lane >> 3);
  float acc = 0.0f;
  _Pragma("clang loop unroll(disable)")
  for (uint k = 0u; k < 8u; ++k) {
    const device uint16_t* p = (const device uint16_t*)(ws + k * 192u);
    const int a = p[0], b = p[1], c = p[2];
    const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
    const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
    float accum = 0.0f;
    accum += (a & 0x3f) * x0; accum += (a & 0xc0) * x1; accum += ((a >> 8) & 0x0f) * (x1 * 256.0f);
    accum += ((a >> 8) & 0xf0) * x2; accum += (b & 0x03) * (x2 * 256.0f); accum += (b & 0xfc) * x3;
    accum += ((b >> 8) & 0x3f) * x4; accum += ((b >> 8) & 0xc0) * x5; accum += (c & 0x0f) * (x5 * 256.0f);
    accum += (c & 0xf0) * x6; accum += ((c >> 8) & 0x03) * (x6 * 256.0f); accum += ((c >> 8) & 0xfc) * x7;
    acc += float(sl[k * 4u]) * accum + tg_sum[k][lane] * float(bl[k * 4u]);
  }
  const float score = float(T(simd_sum(acc)));
  if (lane == 0u) cand_scores[ci] = score;
}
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

    private static let fusedDot4 = """
        float accum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i)
          accum += (xt[4*i] * (ws[i] & 0x000f) + xt[4*i+1] * (ws[i] & 0x00f0)
                + xt[4*i+2] * (ws[i] & 0x0f00) + xt[4*i+3] * (ws[i] & 0xf000));
        result[r] += s * accum + sum * b;
        """

    private static func fusedTileReduce(tailGuard: Bool, confidence: Bool) -> String {
        let g = tailGuard ? "if (off + r < cnt) " : ""
        let gate = confidence
            ? """
            if (sm > 0.0f && prev != pk) sm *= metal::fast::exp(prev - pk);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r) { \(g)sm += metal::fast::exp(vals[r] - pk); }
            """ : ""
        return """
        float vals[4];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < 4; ++r) vals[r] = float(T(simd_sum(result[r])));
        if (lane == 0) {
          const float prev = pk;
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < 4; ++r) {
            \(g){
              const float v = vals[r]; const uint c = base + r;
              if (col == 0xffffffffu) col = c;
              if (metal::isnan(v)) nanC = metal::min(nanC, c);
              if (pk < v) { pk = v; col = c; }
            }
          }
          \(gate)
        }
        """
    }

    private static func fusedPartialSource(
        listed: Bool, confidence: Bool, tiles: Int = 8, panel: Bool = false
    ) -> String {
        let tailLoopHead = tiles == 1
            ? "const uint off = (tgBase - uint(PREFIX)) + simd * 4u;\n          if (off < cnt) {"
            : "for (uint tile = 0; tile < 2u; ++tile) {\n            const uint off = tile * 32u + simd * 4u;\n            if (off >= cnt) break;"
        let tail = listed ? """
        } else {
          const uint cnt = uint(entries[0]);
          \(tailLoopHead)
            const uint base = uint(PREFIX) + off;
            uint4 rows;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r) rows[r] = metal::min(uint(entries[1u + off + r]), uint(MAX_ROW));
            float result[4] = {};
            _Pragma("clang loop unroll(disable)")
            for (uint k = 0; k < 4; ++k) {
              const uint grp = k * 8u + lane / 4u;
              const float sum = tg_x[k][16][lane];
              float xt[16];
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];
              _Pragma("clang loop unroll(disable)")
              for (uint r = 0; r < 4; ++r) {
                const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + rows[r] * 256u + k * 64u + lane * 2u)));
                const uint idx = rows[r] * 32u + grp;
                const float s = float(scales[idx]), b = float(biases[idx]);
                \(fusedDot4)
              }
            }
            \(fusedTileReduce(tailGuard: true, confidence: confidence))
          }
        }
        """ : "}"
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
            ? "const uint base = tgBase + simd * 4u;\n\(prefixCore)\n\(fusedTileReduce(tailGuard: false, confidence: confidence))"
            : "for (uint tile = 0; tile < uint(TILES_PER_TG); ++tile) {\nconst uint base = tgBase + tile * 32u + simd * 4u;\n\(prefixCore)\n\(fusedTileReduce(tailGuard: false, confidence: confidence))\n}"
        let writeCand = tiles == 8
            ? "cand_peak[tgIdx * 8u + simd] = pk;\n          cand_best[tgIdx * 8u + simd] = best;"
            : ""
        let rSum = confidence
            ? "const float s = lane < 8u ? tg_sum[lane] : 0.0f;\nconst float tgSum = simd_sum(s > 0.0f ? (p == tgPeak ? s : s * metal::fast::exp(p - tgPeak)) : 0.0f);"
            : ""
        return """
        threadgroup float tg_x[4][17][32], tg_peak[8];
        threadgroup uint tg_best[8];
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
        \(confidence ? "float sm = 0.0f;" : "")
        \(listed ? "if (tgBase < uint(PREFIX)) {" : "{")
          \(prefixBody)
        \(tail)
        if (lane == 0) {
          const uint best = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu);
          tg_peak[simd] = pk;
          tg_best[simd] = best;
          \(writeCand)
          \(confidence ? "tg_sum[simd] = sm;" : "")
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
          const float p = lane < 8u ? tg_peak[lane] : -metal::numeric_limits<float>::max();
          const float tgPeak = simd_max(p);
          uint cand = 0xffffffffu;
          if (lane < 8u) {
            const uint b = tg_best[lane];
            if (b < 0x80000000u || (b != 0xffffffffu && p == tgPeak)) cand = b;
          }
          const uint tgBest = simd_min(cand);
          \(rSum)
          if (lane == 0) {
            out_peak[tgIdx] = tgPeak; out_best[tgIdx] = tgBest;
            \(confidence ? "out_sum[tgIdx] = tgSum;" : "")
          }
        }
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

    private static func makeLaunch(listed: Bool, maxRow: Int, leading: Int = 49_152) -> MLXFast.MLXFastKernel.Launch {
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
            grid: (32, 2, leading / 8 + (listed ? 8 : 0)),
            threadGroup: (32, 2, 1),
            outputShapes: listed ? [[1, 1, leading], [1, 1, 64]] : [[1, 1, leading]],
            outputDTypes: listed ? [.bfloat16, .bfloat16] : [.bfloat16])
    }

    private static func makeStagedLaunch(listed: Bool, maxRow: Int, leading: Int = 49_152) -> MLXFast.MLXFastKernel.Launch {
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
            grid: (32, 8, leading / 32 + (listed ? 2 : 0)),
            threadGroup: (32, 8, 1),
            outputShapes: listed ? [[1, 1, leading], [1, 1, 64]] : [[1, 1, leading]],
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
