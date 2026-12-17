// Copyright © 2026 Eigen Labs / Darkbloom.
// The 4-bit dot product follows MLX's affine qmv_fast_impl in quantized.h
// (Copyright © 2023-2024 Apple Inc., MIT).

import Foundation
import MLX
import MLXLMCommon

/// Single-row projections from the assistant's existing immutable Q4 bank.
/// Keep the two BF16 arrays consumed by DraftListPick in their original order.
struct Qwen4ExpDraftListQMV {
    typealias Low = Qwen4ExpInlineMTPAssistant.DraftHeadRows
    private typealias Projection = (prefix: MLXArray, tail: MLXArray?)
    private typealias Pick = (token: MLXArray, confidence: MLXArray?)

    private struct Mode: Hashable {
        let tail: Bool
        let confidence: Bool
    }

    private let stream: StreamOrDevice
    private let bank: Bank
    private let prefixWeight: MLXArray
    private let factors: MLXArray
    private var launches = [Mode: MLXFast.MLXFastKernel.Launch]()

    func apply(
        _ x: MLXArray, entries: MLXArray?, confidence: Bool,
        rescore: Qwen4ExpDraftListRescore.Bank? = nil
    ) -> (token: MLXArray, confidence: MLXArray?)? {
        let mode = Mode(tail: entries != nil, confidence: confidence)
        guard let launch = launches[mode], stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65]),
            let p = project(launch, x, entries)
        else { return nil }
        if let rescore,
            let rescored = Qwen4ExpDraftListRescore.apply(
                p.prefix, tail: p.tail, entries: entries, confidence: confidence,
                hidden: x, bank: rescore)
        {
            return rescored
        }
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
            }
            return plan.launches.isEmpty ? nil : plan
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
