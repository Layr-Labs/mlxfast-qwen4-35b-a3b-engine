// Copyright © 2026 Eigen Labs / Darkbloom.
// The 4-bit dot product follows MLX's affine qmv_fast_impl in quantized.h
// (Copyright © 2023-2024 Apple Inc., MIT).

import Foundation
import MLX
import MLXLMCommon

/// Single-row projections from the assistant's existing immutable Q4 bank.
/// Supports fused single-pass QMV + argmax/online-softmax
/// (`DARKBLOOM_QWEN4_DRAFT_LIST_FUSED=0` disables) raced against the unfused
/// DraftListQMV + DraftListPick path at load.
struct Qwen4ExpDraftListQMV {
    typealias Low = Qwen4ExpInlineMTPAssistant.DraftHeadRows
    private typealias Projection = (prefix: MLXArray, tail: MLXArray?)
    private typealias Pick = (token: MLXArray, confidence: MLXArray?)

    static let fusedEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_DRAFT_LIST_FUSED")
    static let fusedPanelsEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_DRAFT_LIST_FUSED_PANELS")

    private struct Mode: Hashable {
        let tail: Bool
        let confidence: Bool
    }

    private struct FusedPlan {
        let partial: MLXFast.MLXFastKernel.Launch
        let finish: MLXFast.MLXFastKernel.Launch
        let confidence: Bool
        let usePanels: Bool

        func run(
            _ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray,
            panels: MLXArray?, entries: MLXArray?
        ) -> Pick? {
            let partialOut = try? withError {
                if usePanels {
                    guard let panels else { return [MLXArray]() }
                    if let entries {
                        return partial([x, panels, bank.weight, bank.scales, bank.biases, entries])
                    }
                    return partial([x, panels])
                }
                if let entries {
                    return partial([x, bank.weight, factors, bank.scales, bank.biases, entries])
                }
                return partial([x, prefixWeight, factors])
            }
            guard let partialOut, partialOut.count == (confidence ? 3 : 2) else { return nil }
            var finishInputs = partialOut
            if let entries { finishInputs.append(entries) }
            let out = try? withError { finish(finishInputs) }
            guard let out, out.count == (confidence ? 2 : 1) else { return nil }
            return (out[0], confidence ? out[1] : nil)
        }
    }

    private let stream: StreamOrDevice
    private let bank: Bank
    private let prefixWeight: MLXArray
    private let factors: MLXArray
    private var panels: MLXArray?
    private var launches = [Mode: MLXFast.MLXFastKernel.Launch]()
    private var fusedPlans = [Mode: FusedPlan]()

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
                panels: panels, entries: entries)
        }
        guard let launch = launches[mode], let p = project(launch, x, entries) else { return nil }
        return Qwen4ExpDraftListPick.apply(
            p.prefix, tail: p.tail, entries: entries, confidence: confidence)
    }

    private func project(
        _ launch: MLXFast.MLXFastKernel.Launch, _ x: MLXArray, _ entries: MLXArray?
    ) -> Projection? {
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

    static func prepare(_ low: Low, confidenceGate: Bool = true) -> Self? {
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

        return try? withError { error -> Self? in
            let prefix = Bank(
                weight: low.weight[0 ..< 49_152], scales: low.scales[0 ..< 49_152],
                biases: biases[0 ..< 49_152])
            // One uint4 per group of four adjacent rows. Preserve both BF16 bit patterns.
            let pairs = stacked([prefix.scales, prefix.biases], axis: 2).view(dtype: .uint32)
                .reshaped(12_288, 4, 32).transposed(0, 2, 1).contiguous()
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(pairs)
            guard pairs.dtype == .uint32, pairs.shape == [12_288, 32, 4] else { return nil }
            let bank = Bank(weight: low.weight, scales: low.scales, biases: biases)
            var plan = Self(
                stream: .default, bank: bank, prefixWeight: prefix.weight, factors: pairs)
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
                    if fusedPanelsEnabled, plan.panels == nil {
                        let pPairs = stacked([prefix.scales, prefix.biases], axis: 2)
                            .view(dtype: .uint32)
                            .reshaped(12_288, 4, 4, 8).transposed(0, 2, 3, 1)
                            .reshaped(12_288, 4, 32)
                        let pWords = prefix.weight.reshaped(12_288, 2, 2, 4, 32, 2)
                            .transposed(0, 3, 1, 4, 2, 5).reshaped(12_288, 4, 256)
                        let packedPanels = concatenated([pPairs, pWords], axis: 2).contiguous()
                        try error.check()
                        try checkedEval(packedPanels)
                        if packedPanels.shape == [12_288, 4, 288], packedPanels.dtype == .uint32 {
                            plan.panels = packedPanels
                        }
                    }
                    for confidence in [false, true] where !confidence || confidenceGate {
                        let mode = Mode(tail: listed, confidence: confidence)
                        for usePanels in (plan.panels != nil ? [false, true] : [false]) {
                            guard
                                let cand = try? withError({ probeErr -> FusedPlan? in
                                    let built = makeFusedPlan(
                                        listed: listed, confidence: confidence,
                                        maxRow: low.rows - 1, usePanels: usePanels)
                                    try probeErr.check()
                                    for (probe, stock) in zip(edgeProbes, edgeStocks) {
                                        guard
                                            let alt = built.run(
                                                probe.x, bank: bank, prefixWeight: prefix.weight,
                                                factors: pairs, panels: plan.panels,
                                                entries: probe.entries),
                                            try probe.checkFused(
                                                stock, alt: alt, confidence: confidence)
                                        else { return nil }
                                    }
                                    return built
                                })
                            else {
                                let kind = usePanels ? "fused-panels" : "fused"
                                FileHandle.standardError.write(
                                    Data(
                                        "[qwen4-draft-list-\(kind)] self-check failed tail=\(listed) confidence=\(confidence), keeping incumbent\n"
                                            .utf8))
                                continue
                            }
                            let hasFusedIncumbent = plan.fusedPlans[mode] != nil
                            let hasLaunchIncumbent = plan.launches[mode] != nil
                            var trialPlan = plan
                            trialPlan.fusedPlans[mode] = cand
                            let incLabel = hasFusedIncumbent ? "fused" : (hasLaunchIncumbent ? "custom" : "stock")
                            let candLabel = usePanels ? "draft Q4 fused panels" : "draft Q4 fused"
                            let label = "\(candLabel) tail=\(listed) confidence=\(confidence) vs \(incLabel)"
                            let won = try Qwen4ExpKernelChoice.preferAlternative(
                                label, outputs: confidence ? 2 : 1
                            ) { alternative, i in
                                let probe = probes[i]
                                let pick: Pick?
                                if alternative {
                                    pick = trialPlan.apply(
                                        probe.x, entries: probe.entries, confidence: confidence)
                                    try error.check()
                                } else if hasFusedIncumbent || hasLaunchIncumbent {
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
                        }
                    }
                }
            }
            if !plan.fusedPlans.values.contains(where: \.usePanels) {
                plan.panels = nil
            }
            return (plan.launches.isEmpty && plan.fusedPlans.isEmpty) ? nil : plan
        }
    }

    private struct Bank {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray

        func project(_ x: MLXArray) -> MLXArray {
            quantizedMM(
                x, weight, scales: scales, biases: biases,
                transpose: true, groupSize: 64, bits: 4, mode: .affine)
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
            let ids = (0 ..< 64).map { i in
                Int32(
                    49_152 + min(i, count - 1) * (bank.weight.dim(0) - 49_153) / max(1, count - 1))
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

    private static func makeFusedPlan(
        listed: Bool, confidence: Bool, maxRow: Int, usePanels: Bool = false
    ) -> FusedPlan {
        let prefixRows = 49_152
        let tiles = 1
        let parts = prefixRows / (tiles * 32) + (listed ? 1 : 0)
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let body = Qwen4ExpMagicDecodeExt.draftListText(
            fusedPartialSource(listed: listed, confidence: confidence, usePanels: usePanels),
            on: magic)
        let sfx = (usePanels ? "_panels" : "") + (listed ? "_tail" : "")
            + (confidence ? "_gate" : "")
        let partialInputs =
            usePanels
            ? (["x", "panels"] + (listed ? ["w", "scales", "biases", "entries"] : []))
            : (["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []))
        let partial = MLXFast.metalKernel(
            name: "qwen4_draft_list_q4_fused\(sfx)",
            inputNames: partialInputs,
            outputNames: confidence ? ["out_peak", "out_best", "out_sum"] : ["out_peak", "out_best"],
            source: body, header: magic ? Qwen4ExpMagicDecodeExt.function : "",
            ensureRowContiguous: true
        ).prepare(
            template: [
                ("T", DType.bfloat16), ("MAX_ROW", maxRow),
                ("PREFIX", prefixRows), ("TILES_PER_TG", tiles),
            ],
            grid: (32, 8, parts), threadGroup: (32, 8, 1),
            outputShapes: confidence ? [[parts], [parts], [parts]] : [[parts], [parts]],
            outputDTypes: confidence ? [.float32, .uint32, .float32] : [.float32, .uint32])
        let finish = MLXFast.metalKernel(
            name: "qwen4_draft_list_fused_finish\(sfx)",
            inputNames: ["out_peak", "out_best"]
                + (confidence ? ["out_sum"] : [])
                + (listed ? ["entries"] : []),
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: fusedFinishSource(listed: listed, confidence: confidence)
        ).prepare(
            template: listed ? [("PARTS", parts), ("PREFIX", prefixRows)] : [("PARTS", parts)],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]],
            outputDTypes: confidence ? [.int32, .float32] : [.int32])
        return FusedPlan(partial: partial, finish: finish, confidence: confidence, usePanels: usePanels)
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
        listed: Bool, confidence: Bool, usePanels: Bool = false
    ) -> String {
        let tail = listed ? """
        } else {
          const uint cnt = uint(entries[0]);
          for (uint tile = 0; tile < 2u; ++tile) {
            const uint off = tile * 32u + simd * 4u;
            if (off >= cnt) break;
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
          for (uint tile = 0; tile < uint(TILES_PER_TG); ++tile) {
            const uint base = tgBase + tile * 32u + simd * 4u;
            \(usePanels ? "" : """
            const device uint* wTile = w + base * 256u + lane * 2u;
            const device uint4* pTile = ((const device uint4*)pairs) + (base / 4u) * 32u + (lane / 4u);
            """)
            float result[4] = {};
            _Pragma("clang loop unroll(disable)")
            for (uint k = 0; k < 4; ++k) {
              \(usePanels ? """
              const device uint4* pkt = ((const device uint4*)panels) + (base + k) * 72u;
              const uint4 sb = pkt[lane / 4u];
              const uint4 lo = pkt[8u + lane];
              const uint4 hi = pkt[40u + lane];
              uint2 raw[4] = { lo.xy, lo.zw, hi.xy, hi.zw };
              """ : """
              const uint4 sb = pTile[k * 8u];
              uint2 raw[4];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0; r < 4; ++r) raw[r] = uint2(*(const device packed_uint2*)(wTile + r * 256u + k * 64u));
              """)
              const float sum = tg_x[k][16][lane];
              float xt[16];
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];
              _Pragma("clang loop unroll(disable)")
              for (uint r = 0; r < 4; ++r) {
                const ushort4 ws = as_type<ushort4>(raw[r]);
                const ushort2 pair = as_type<ushort2>(sb[r]);
                const float s = float(as_type<T>(pair.x)), b = float(as_type<T>(pair.y));
                \(fusedDot4)
              }
            }
            \(fusedTileReduce(tailGuard: false, confidence: confidence))
          }
        \(tail)
        if (lane == 0) {
          tg_peak[simd] = pk;
          tg_best[simd] = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu);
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

    private static func fusedFinishSource(listed: Bool, confidence: Bool) -> String {
        let tok = listed ? "token[0] = c < uint(PREFIX) ? int(c) : entries[1u + c - uint(PREFIX)];" : "token[0] = int(c);"
        let conf = confidence ? """
        float sum = 0.0f;
        for (uint i = lane; i < uint(PARTS); i += 32u) {
          const float s = out_sum[i];
          if (s > 0.0f) { const float p = out_peak[i]; sum += p == peak ? s : s * metal::fast::exp(p - peak); }
        }
        sum = simd_sum(sum);
        if (lane == 0) {
          const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak;
          const float rowMax = winner < 0x80000000u ? metal::numeric_limits<float>::quiet_NaN()
              : (peak == -metal::numeric_limits<float>::max() ? -metal::numeric_limits<float>::infinity() : peak);
          probability[0] = metal::precise::exp(rowMax - lse);
        }
        """ : ""
        return """
        const uint lane = thread_index_in_simdgroup;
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
