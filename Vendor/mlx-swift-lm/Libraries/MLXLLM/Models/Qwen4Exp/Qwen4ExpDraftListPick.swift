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

    private nonisolated(unsafe) static let empty = MLXArray([Int32](repeating: 0, count: 129))

    static func apply(
        _ prefix: MLXArray, tail: MLXArray?, entries: MLXArray?, confidence: Bool
    ) -> (token: MLXArray, confidence: MLXArray?)? {
        guard enabled, prefix.size == 32_768, prefix.dtype == .bfloat16,
            (tail == nil && entries == nil)
                || (tail?.size == 128 && tail?.dtype == .bfloat16
                    && entries?.size == 129 && entries?.dtype == .int32),
            Device.defaultDevice().deviceType == .gpu, verified
        else { return nil }
        return try? withError {
            (confidence ? gated : plain).run(prefix, tail: tail, entries: entries ?? empty)
        }
    }

    private struct Plan {
        let requiresConfidence: Bool
        let partial: MLXFast.MLXFastKernel.Launch
        let finish: MLXFast.MLXFastKernel.Launch

        init(confidence: Bool) {
            requiresConfidence = confidence
            // Gate: exactly the 32 SIMD groups of MLX's 1024-thread LSE.
            // Pick only: spread the same elements over more groups.
            let parts = confidence ? 32 : 128
            partial = partialKernel.prepare(
                template: [("PARTS", parts), ("GATE", confidence)],
                grid: (32 * parts, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[confidence ? 3 : 2, parts]], outputDTypes: [.float32])
            let kernel = MLXFast.metalKernel(
                name: confidence ? "qwen4_draft_list_gate" : "qwen4_draft_list_pick",
                inputNames: ["parts", "entries"],
                outputNames: confidence ? ["token", "probability"] : ["token"],
                source: finishSource + (confidence ? "\n" + confidenceSource : ""))
            finish = kernel.prepare(
                template: [("PARTS", parts)], grid: (32, 1, 1), threadGroup: (32, 1, 1),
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

    private static let gated = Plan(confidence: true)
    private static let plain = Plan(confidence: false)

    static func preCheck() {
        guard enabled, Device.defaultDevice().deviceType == .gpu else { return }
        if !verified {
            FileHandle.standardError.write(
                Data("[qwen4-mtp-list-pick] self-check mismatch, using stock reductions\n".utf8))
        }
    }

    // Reject a different MLX reduction geometry or compiler arithmetic.
    // Probe a head tie, a one-ID tail, a partial group and a full tail.
    private static let verified: Bool = (try? withError { _ in try checkPlans() }) ?? false

    private static func checkPlans() throws -> Bool {
        var values = (0 ..< 32_768).map { Float(($0 * 191) % 1021 - 510) / 128 }
        values[127] = 12
        values[32767] = 12
        let prefix = MLXArray(values).asType(.bfloat16)
        for n in [0, 1, 11, 128] {
            var extras = [Float](repeating: n == 11 ? 12 : 14, count: 128)
            for i in 0 ..< max(0, n - 1) { extras[i] = -3 }
            let tail = n == 0 ? nil : MLXArray(extras).asType(.bfloat16)
            let ids = (0 ..< 128).map { Int32(70_000 + 5 * min($0, n - 1)) }
            let entries = n == 0 ? empty : MLXArray([Int32(n)] + ids)
            let row = (tail.map { concatenated([prefix, $0]) } ?? prefix).reshaped([1, -1])
            let index = argMax(row, axis: -1).asType(.int32)
            let x = row[0..., 0 ..< (32_768 + n)].asType(.float32)
            let reference = exp(x.max(axis: -1) - logSumExp(x, axis: -1))
            guard let simple = plain.run(prefix, tail: tail, entries: entries),
                let result = gated.run(prefix, tail: tail, entries: entries),
                let p = result.confidence
            else { return false }
            try checkedEval([index, reference, simple.token, result.token, p])
            let i = Int(index.item(Int32.self))
            guard (0 ..< row.size).contains(i) else { return false }
            let expected = i < 32_768 ? Int32(i) : ids[i - 32_768]
            guard simple.token.item(Int32.self) == expected, result.token.item(Int32.self) == expected,
                p.item(Float.self).bitPattern == reference.item(Float.self).bitPattern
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
        const uint end = 32768u + uint(entries[0]);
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
            v[i] = base < 32768u ? float(prefix[j])
                : (j < end ? float(tail[j - 32768u]) : -metal::numeric_limits<float>::infinity());
            if (metal::isnan(v[i])) firstNan = metal::min(firstNan, j);
            if (peak < v[i]) { peak = v[i]; column = j; }
          }
          if constexpr (GATE) {
            sum *= metal::fast::exp(previous - peak);
            for (uint i = 0; i < 4; ++i) sum += metal::fast::exp(v[i] - peak);
          }
        }
        const float groupPeak = simd_max(peak);
        // All column indices fit 16 bits. NaNs sort before numbers and
        // the first column wins within either class, including +/-0 ties.
        const uint best = simd_min(metal::min(firstNan,
            peak == groupPeak ? column + 65536u : 0xffffffffu));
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
          if (c < 65536u || parts[i] == peak) winner = metal::min(winner, c);
        }
        winner = simd_min(winner);
        if (lane == 0) {
          const uint c = winner & 65535u;
          token[0] = c < 32768u ? int(c) : entries[1 + c - 32768u];
        }
        """

    private static let confidenceSource = """
        float sum = parts[64 + lane] * metal::fast::exp(parts[lane] - peak);
        sum = simd_sum(sum);
        if (lane == 0) {
          // Keep the FP32 log, addition and subtraction before precise exp.
          // -FLT_MAX is below every finite BF16, so it marks all -inf.
          const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak;
          const float rowMax = winner < 65536u ? metal::numeric_limits<float>::quiet_NaN()
              : (peak == -metal::numeric_limits<float>::max()
                  ? -metal::numeric_limits<float>::infinity() : peak);
          probability[0] = metal::precise::exp(rowMax - lse);
        }
        """
}
