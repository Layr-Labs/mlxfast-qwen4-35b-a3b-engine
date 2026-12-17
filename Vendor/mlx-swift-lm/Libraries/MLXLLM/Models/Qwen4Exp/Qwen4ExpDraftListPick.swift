// Copyright © 2026 Eigen Labs / Darkbloom.
// The online log-sum-exp recurrence follows MLX's logsumexp_looped
// (mlx/backend/metal/kernels/logsumexp.h, Copyright © 2025 Apple Inc.).

import Foundation
import MLX

/// One-row MTP draft list only. The prefix and optional tail are the two
/// original QMV outputs. entries = [distinct tail count, 64 padded token IDs].
/// The column order is ascending, with duplicate padding only at the end.
enum Qwen4ExpDraftListPick {
    static let enabled = Qwen4ExpInlineMTPAssistant.draftPickEnabled
        && Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_LIST_PICK")
    /// `DARKBLOOM_QWEN4_MTP_LIST_PICK_WIDE=0` restricts the specialized picker
    /// to 49,152 leading rows and 64 tail rows.
    static let wideEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_MTP_LIST_PICK_WIDE")

    private static let supportedWidePrefixes: Set<Int> = [49_152, 65_536, 98_304]
    private nonisolated(unsafe) static let empty = MLXArray([Int32](repeating: 0, count: 129))

    static func apply(
        _ prefix: MLXArray, tail: MLXArray?, entries: MLXArray?, confidence: Bool
    ) -> (token: MLXArray, confidence: MLXArray?)? {
        let prefixRows = prefix.size
        let prefixAllowed =
            prefixRows == 49_152 || (wideEnabled && supportedWidePrefixes.contains(prefixRows))
        let tailAllowed: Bool
        if tail == nil && entries == nil {
            tailAllowed = true
        } else if let tail, let entries, tail.dtype == .bfloat16, entries.dtype == .int32,
            entries.size == 1 + tail.size
        {
            tailAllowed = tail.size == 64 || (wideEnabled && tail.size == 128)
        } else {
            tailAllowed = false
        }
        guard enabled, prefixAllowed, prefix.dtype == .bfloat16, tailAllowed,
            Device.defaultDevice().deviceType == .gpu, verified
        else { return nil }
        let expectedOutputs: Int = confidence ? 2 : 1
        if prefixRows == 49_152, tail == nil || tail?.size == 64,
            let launch = joined[confidence],
            let result = try? withError({ fault -> [MLXArray] in
                let out = launch([prefix, tail ?? prefix, entries ?? empty])
                try fault.check()
                return out
            }), result.count == expectedOutputs
        {
            let probability: MLXArray? = confidence ? result[1] : nil
            return (result[0], probability)
        }
        return try? withError {
            plan(prefixRows: prefixRows, confidence: confidence)
                .run(prefix, tail: tail, entries: entries ?? empty)
        }
    }

    private struct PlanKey: Hashable {
        let prefixRows: Int
        let confidence: Bool
    }

    private struct Plan {
        let requiresConfidence: Bool
        let partial: MLXFast.MLXFastKernel.Launch
        let finish: MLXFast.MLXFastKernel.Launch

        init(prefixRows: Int, confidence: Bool) {
            requiresConfidence = confidence
            // Gate: exactly the 32 SIMD groups of MLX's 1024-thread LSE.
            // Pick only: spread the same elements over more groups.
            let parts = confidence ? 32 : 128
            partial = partialKernel.prepare(
                template: [("PARTS", parts), ("GATE", confidence), ("PREFIX", prefixRows)],
                grid: (32 * parts, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[confidence ? 3 : 2, parts]], outputDTypes: [.float32])
            let kernel = MLXFast.metalKernel(
                name: confidence ? "qwen4_draft_list_gate" : "qwen4_draft_list_pick",
                inputNames: ["parts", "entries"],
                outputNames: confidence ? ["token", "probability"] : ["token"],
                source: finishSource + (confidence ? "\n" + confidenceSource : ""))
            finish = kernel.prepare(
                template: [("PARTS", parts), ("PREFIX", prefixRows)],
                grid: (32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: confidence ? [[1], [1]] : [[1]],
                outputDTypes: confidence ? [.int32, .float32] : [.int32])
        }

        func run(_ prefix: MLXArray, tail: MLXArray?, entries: MLXArray)
            -> (token: MLXArray, confidence: MLXArray?)?
        {
            // No tail: entries[0] == 0 and the second input is never read.
            guard let parts = partial([prefix, tail ?? prefix, entries]).first else { return nil }
            let out = finish([parts, entries])
            guard out.count == (requiresConfidence ? 2 : 1) else { return nil }
            return (out[0], requiresConfidence ? out[1] : nil)
        }
    }

    private static let planLock = NSLock()
    nonisolated(unsafe) private static var planCache: [PlanKey: Plan] = [:]

    private static func plan(prefixRows: Int, confidence: Bool) -> Plan {
        let key = PlanKey(prefixRows: prefixRows, confidence: confidence)
        return planLock.withLock {
            if let existing = planCache[key] { return existing }
            let built = Plan(prefixRows: prefixRows, confidence: confidence)
            planCache[key] = built
            return built
        }
    }

    static func preCheck() {
        guard enabled, Device.defaultDevice().deviceType == .gpu else { return }
        if verified { _ = joined } else {
            FileHandle.standardError.write(
                Data("[qwen4-mtp-list-pick] self-check mismatch, using stock reductions\n".utf8))
        }
    }

    // Reuse the same Metal reductions inside a single threadgroup. The
    // threadgroup barrier publishes all 32 partials to SIMD group zero.
    // No global counter, shared scratch between calls or intergroup wait.
    private static let joined: [Bool: MLXFast.MLXFastKernel.Launch] = {
        guard Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_JOIN_LIST"),
            verified else { return [:] }
        var selected: [Bool: MLXFast.MLXFastKernel.Launch] = [:]
        for gate in [true, false] {
            let candidate = try? withError { fault -> MLXFast.MLXFastKernel.Launch? in
                let partial = partialSource.replacingOccurrences(
                    of: "threadgroup_position_in_grid.x", with: "simdgroup_index_in_threadgroup")
                let extra: String = gate ? confidenceSource : ""
                let source = "threadgroup float parts[96];\n{\n" + partial
                    + "\n}\nthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
                    + "if (simdgroup_index_in_threadgroup == 0) {\n"
                    + finishSource + "\n" + extra + "\n}"
                let name: String = gate ? "qwen4_list_one_gate" : "qwen4_list_one_pick"
                let names: [String] = gate ? ["token", "probability"] : ["token"]
                let dtypes: [DType] = gate ? [.int32, .float32] : [.int32]
                let kernel = MLXFast.metalKernel(
                    name: name, inputNames: ["prefix", "tail", "entries"],
                    outputNames: names, source: source)
                let launch = kernel.prepare(
                    template: [("PARTS", 32), ("GATE", gate), ("PREFIX", 49_152)],
                    grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                    outputShapes: Array(repeating: [1], count: names.count), outputDTypes: dtypes)
                let stock = plan(prefixRows: 49_152, confidence: gate)
                var samples: [[MLXArray]] = []
                func run(_ args: [MLXArray], _ alt: Bool) -> [MLXArray] {
                    if alt { return launch(args) }
                    guard let result = stock.run(args[0], tail: args[1], entries: args[2])
                    else { return [] }
                    if let p = result.confidence { return [result.token, p] }
                    return [result.token]
                }
                for n in [0, 11, 64, 1] {
                    var values: [Float] = (0 ..< 49_152).map { i -> Float in
                        Float((i * 191) % 1021 - 510) / 128
                    }
                    values[127] = 12
                    values[49_151] = 12
                    var tail = [Float](repeating: 14, count: 64)
                    if n == 11 { tail = [Float](repeating: 12, count: 64) }
                    if n == 1 { tail[0] = .nan }
                    let ids: [Int32] = (0 ..< 64).map { i -> Int32 in Int32(70000 + i) }
                    let args: [MLXArray] = [
                        MLXArray(values).asType(.bfloat16), MLXArray(tail).asType(.bfloat16),
                        MLXArray([Int32(n)] + ids),
                    ]
                    let ref = run(args, false)
                    let out = run(args, true)
                    try fault.check()
                    guard ref.count == names.count, out.count == ref.count else { return nil }
                    try checkedEval(ref + out)
                    for j in ref.indices {
                        guard ref[j].view(dtype: .uint32).asArray(UInt32.self)
                            == out[j].view(dtype: .uint32).asArray(UInt32.self) else { return nil }
                    }
                    samples.append(args)
                }
                let win = try Qwen4ExpKernelChoice.preferAlternative(
                    name, outputs: names.count, trials: 12, cutoff: 0.97
                ) { alt, i in run(samples[i], alt) }
                try fault.check()
                if win { return launch }
                return nil
            }
            if let candidate { selected[gate] = candidate }
        }
        return selected
    }()

    // Reject a different MLX reduction geometry or compiler arithmetic.
    // Probe a head tie, a one-ID tail, a partial group and a full tail.
    private static let verified: Bool = (try? withError { _ in try checkPlans() }) ?? false

    private static func checkPlans() throws -> Bool {
        let configs: [(prefixRows: Int, tailCounts: [Int])] =
            wideEnabled
            ? [(49_152, [0, 1, 11, 64]), (65_536, [0, 1, 11, 64, 65, 128])]
            : [(49_152, [0, 1, 11, 64])]
        for config in configs {
            let prefixRows = config.prefixRows
            var values = (0 ..< prefixRows).map { Float(($0 * 191) % 1021 - 510) / 128 }
            values[127] = 12
            values[prefixRows - 1] = 12
            let prefix = MLXArray(values).asType(.bfloat16)
            let plainPlan = plan(prefixRows: prefixRows, confidence: false)
            let gatedPlan = plan(prefixRows: prefixRows, confidence: true)
            for n in config.tailCounts {
                let paddedTail = n == 0 ? 0 : (n <= 64 ? 64 : 128)
                var extras = [Float](repeating: n == 11 ? 12 : 14, count: paddedTail)
                for i in 0 ..< max(0, n - 1) { extras[i] = -3 }
                let tail = n == 0 ? nil : MLXArray(extras).asType(.bfloat16)
                let ids = (0 ..< paddedTail).map { Int32(70_000 + 5 * min($0, n - 1)) }
                let entries = n == 0 ? empty : MLXArray([Int32(n)] + ids)
                let row = (tail.map { concatenated([prefix, $0]) } ?? prefix).reshaped([1, -1])
                let index = argMax(row, axis: -1).asType(.int32)
                let x = row[0..., 0 ..< (prefixRows + n)].asType(.float32)
                let reference = exp(x.max(axis: -1) - logSumExp(x, axis: -1))
                guard let simple = plainPlan.run(prefix, tail: tail, entries: entries),
                    let result = gatedPlan.run(prefix, tail: tail, entries: entries),
                    let p = result.confidence
                else { return false }
                try checkedEval([index, reference, simple.token, result.token, p])
                let i = Int(index.item(Int32.self))
                guard (0 ..< row.size).contains(i) else { return false }
                let expected = i < prefixRows ? Int32(i) : ids[i - prefixRows]
                guard simple.token.item(Int32.self) == expected,
                    result.token.item(Int32.self) == expected,
                    p.item(Float.self).bitPattern == reference.item(Float.self).bitPattern
                else { return false }
            }
            // NaN priority across the 65,536 boundary: first NaN wins and confidence is NaN.
            var nanTailVals = [Float](repeating: 14, count: 64)
            nanTailVals[0] = Float.nan
            let nanTail = MLXArray(nanTailVals).asType(.bfloat16)
            let nanIDs = (0 ..< 64).map { Int32(200_000 + $0) }
            let nanEntries = MLXArray([Int32(64)] + nanIDs)
            guard let nanSimple = plainPlan.run(prefix, tail: nanTail, entries: nanEntries),
                let nanResult = gatedPlan.run(prefix, tail: nanTail, entries: nanEntries),
                let nanP = nanResult.confidence
            else { return false }
            try checkedEval([nanSimple.token, nanResult.token, nanP])
            guard nanSimple.token.item(Int32.self) == nanIDs[0],
                nanResult.token.item(Int32.self) == nanIDs[0],
                nanP.item(Float.self).isNaN
            else { return false }
        }
        return true
    }

    private static let partialKernel = MLXFast.metalKernel(
        name: "qwen4_draft_list_partial", inputNames: ["prefix", "tail", "entries"],
        outputNames: ["parts"], source: partialSource)

    private static let partialSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint group = threadgroup_position_in_grid.x;
        const uint first = thread_position_in_grid.x * 4;
        const uint end = uint(PREFIX) + uint(entries[0]);
        float peak = -metal::numeric_limits<float>::max();
        float sum = 0;
        uint column = first;
        uint firstNan = 0xffffffffu;
        // Keep MLX's final padded iteration in every lane for confidence.
        // For a plain pick only lanes with real tail data need that iteration.
        const uint stop = GATE ? end : end - first;
        for (uint base = 0; base < stop; base += 4 * 32 * PARTS) {
          const uint offset = base + first;
          const float previous = peak;
          float v[4];
          for (uint i = 0; i < 4; ++i) {
            const uint j = offset + i;
            v[i] = base < uint(PREFIX) ? float(prefix[j])
                : (j < end ? float(tail[j - uint(PREFIX)]) : -metal::numeric_limits<float>::infinity());
            if (metal::isnan(v[i])) firstNan = metal::min(firstNan, j);
            if (peak < v[i]) { peak = v[i]; column = j; }
          }
          if constexpr (GATE) {
            sum *= metal::fast::exp(previous - peak);
            for (uint i = 0; i < 4; ++i) sum += metal::fast::exp(v[i] - peak);
          }
        }
        const float groupPeak = simd_max(peak);
        // All column indices (< 131,072) fit 17 bits, exact in FP32. NaNs sort
        // before numbers and the first column wins within either class, including +/-0 ties.
        const uint best = simd_min(metal::min(firstNan,
            peak == groupPeak ? column + 131072u : 0xffffffffu));
        if constexpr (GATE) {
          sum *= metal::fast::exp(peak - groupPeak);
          sum = simd_sum(sum);
        }
        if (lane == 0) {
          parts[group] = groupPeak;
          parts[PARTS + group] = float(best);
          if constexpr (GATE) parts[2 * PARTS + group] = sum;
        }
        """

    private static let finishSource = """
        const uint lane = thread_index_in_simdgroup;
        float peak = parts[lane];
        for (uint i = lane + 32; i < PARTS; i += 32) peak = metal::max(peak, parts[i]);
        peak = simd_max(peak);
        uint winner = 0xffffffffu;
        for (uint i = lane; i < PARTS; i += 32) {
          const uint c = uint(parts[PARTS + i]);
          if (c < 131072u || parts[i] == peak) winner = metal::min(winner, c);
        }
        winner = simd_min(winner);
        if (lane == 0) {
          const uint c = winner & 131071u;
          token[0] = c < uint(PREFIX) ? int(c) : entries[1 + c - uint(PREFIX)];
        }
        """

    private static let confidenceSource = """
        float sum = parts[64 + lane] * metal::fast::exp(parts[lane] - peak);
        sum = simd_sum(sum);
        if (lane == 0) {
          // Keep the FP32 log, addition and subtraction before precise exp.
          // -FLT_MAX is below every finite BF16, so it marks all -inf.
          const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak;
          const float rowMax = winner < 131072u ? metal::numeric_limits<float>::quiet_NaN()
              : (peak == -metal::numeric_limits<float>::max()
                  ? -metal::numeric_limits<float>::infinity() : peak);
          probability[0] = metal::precise::exp(rowMax - lse);
        }
        """
}
