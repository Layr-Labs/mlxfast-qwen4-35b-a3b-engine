// Copyright © 2026 Eigen Labs / Darkbloom.
// The online log-sum-exp recurrence follows MLX's logsumexp_looped
// (mlx/backend/metal/kernels/logsumexp.h, Copyright © 2025 Apple Inc.).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// First-draft rescoring fused into the draft-list pick (drafts only: the
/// target verifies every draft, so committed tokens are unchanged).
///
/// The partial launch of `Qwen4ExpDraftListPick` keeps the two best (value,
/// column) pairs per SIMD group instead of one; the finish launch merges them
/// exactly as before (top-1 and the width-gate confidence are computed by the
/// same arithmetic from the 4-bit scores), then takes the two best columns'
/// ids, dots their two rows of the target's own 6-bit head with the same hidden
/// row and returns the id with the larger dot (the 4-bit top-1 on a tie, a NaN
/// or when there is no second candidate). No extra launch: the dot runs at the
/// end of the finish launch (about two dependent DRAM reads).
///
/// Off by default: `DARKBLOOM_QWEN4_MTP_RESCORE_FUSED=1/on/true/yes` turns it
/// on. Unset or `0`: no load check runs and the draft list keeps the 4-bit
/// top-1 launches of e36546a4 exactly. Why off: the only judged run of a
/// first-draft rescore (43816284, k = 2 at depth 1, on d1e22cd7, same
/// control mode) was slower on all three prompts (4.420 / 1.808 / 1.577
/// against 4.379 / 1.777 / 1.571 ms a token), and its added launch cost
/// accounts for about all of the drafted prompt's loss, so the hidden prompts
/// showed no acceptance gain to pay for a changed first proposal, which the
/// short-copy agreement and the realignment after a break also read.
/// `DARKBLOOM_QWEN4_MTP_RESCORE_FUSED_DEPTHS=1,2` selects the draft depths
/// (default `1`). Ignored when `DARKBLOOM_QWEN4_MTP_RESCORE_K` is set (that
/// older unfused path then decides).
enum Qwen4ExpDraftListRescore {
    static let enabled =
        Qwen4ExpInlineMTPAssistant.parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_RESCORE_FUSED"]) ?? false

    static let depths: Set<Int> = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_RESCORE_FUSED_DEPTHS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw else { return [1] }
        return Set(raw.split(separator: ",").compactMap { Int($0) }.filter { (1 ... 3).contains($0) })
    }()

    static func applies(depth: Int) -> Bool { enabled && depths.contains(depth) }

    private static let prefixRows = 49_152
    private nonisolated(unsafe) static let empty = MLXArray([Int32](repeating: 0, count: 65))

    /// The target's 6-bit head arrays, verified at load.
    final class Bank: @unchecked Sendable {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let maxRow: Int
        private let lock = NSLock()
        private var plans = [PlanKey: Plan]()

        fileprivate init(weight: MLXArray, scales: MLXArray, biases: MLXArray) {
            self.weight = weight
            self.scales = scales
            self.biases = biases
            maxRow = weight.dim(0) - 1
        }

        fileprivate func plan(confidence: Bool, diagnostics: Bool) -> Plan {
            let key = PlanKey(confidence: confidence, diagnostics: diagnostics)
            return lock.withLock {
                if let existing = plans[key] { return existing }
                let built = Plan(confidence: confidence, diagnostics: diagnostics, maxRow: maxRow)
                plans[key] = built
                return built
            }
        }
    }

    fileprivate struct PlanKey: Hashable {
        let confidence: Bool
        let diagnostics: Bool
    }

    /// Same admission rules as `Qwen4ExpDraftListPick.apply` narrowed to the
    /// 49,152-row prefix and a 0- or 64-row tail; nil means "use today's pick".
    static func apply(
        _ prefix: MLXArray, tail: MLXArray?, entries: MLXArray?, confidence: Bool,
        hidden: MLXArray, bank: Bank
    ) -> (token: MLXArray, confidence: MLXArray?)? {
        let tailAllowed: Bool
        if tail == nil && entries == nil {
            tailAllowed = true
        } else if let tail, let entries, tail.dtype == .bfloat16, entries.dtype == .int32,
            tail.size == 64, entries.size == 65
        {
            tailAllowed = true
        } else {
            tailAllowed = false
        }
        guard enabled, Qwen4ExpDraftListPick.enabled, prefix.size == prefixRows,
            prefix.dtype == .bfloat16, tailAllowed, hidden.dtype == .bfloat16,
            hidden.size == 2048, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let plan = bank.plan(confidence: confidence, diagnostics: false)
        let result = try? withError {
            plan.run(prefix, tail: tail, entries: entries ?? empty, hidden: hidden, bank: bank)
        }
        guard let outputs = result else { return nil }
        return (outputs[0], confidence ? outputs[1] : nil)
    }

    fileprivate struct Plan {
        let confidence: Bool
        let diagnostics: Bool
        let partial: MLXFast.MLXFastKernel.Launch
        let finish: MLXFast.MLXFastKernel.Launch

        init(confidence: Bool, diagnostics: Bool, maxRow: Int) {
            self.confidence = confidence
            self.diagnostics = diagnostics
            // Gate: exactly the 32 SIMD groups of MLX's 1024-thread LSE.
            // Pick only: spread the same elements over more groups.
            let parts = confidence ? 32 : 128
            partial = Qwen4ExpDraftListRescore.partialKernel.prepare(
                template: [
                    ("PARTS", parts), ("GATE", confidence),
                    ("PREFIX", Qwen4ExpDraftListRescore.prefixRows),
                ],
                grid: (32 * parts, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[5, parts]], outputDTypes: [.float32])
            var names = ["token"]
            var shapes: [[Int]] = [[1]]
            var types: [DType] = [.int32]
            var body = Qwen4ExpDraftListRescore.finishSource
            if confidence {
                names.append("probability")
                shapes.append([1])
                types.append(.float32)
                body += "\n" + Qwen4ExpDraftListRescore.confidenceSource
            }
            if diagnostics {
                names += ["topid", "secondid", "scores"]
                shapes += [[1], [1], [2]]
                types += [.int32, .int32, .float32]
                body += "\n" + Qwen4ExpDraftListRescore.diagnosticSource
            }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_draft_list_rescore" + (confidence ? "_gate" : "")
                    + (diagnostics ? "_diag" : ""),
                inputNames: ["parts", "entries", "x", "w", "scales", "biases"],
                outputNames: names, source: body)
            finish = kernel.prepare(
                template: [
                    ("PARTS", parts), ("PREFIX", Qwen4ExpDraftListRescore.prefixRows),
                    ("MAX_ROW", maxRow),
                ],
                grid: (32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: shapes, outputDTypes: types)
        }

        /// token, [probability], [topid, secondid, scores].
        func run(
            _ prefix: MLXArray, tail: MLXArray?, entries: MLXArray, hidden: MLXArray, bank: Bank
        ) -> [MLXArray]? {
            // No tail: entries[0] == 0 and the tail input is never read.
            guard let parts = partial([prefix, tail ?? prefix, entries]).first else { return nil }
            let out = finish([parts, entries, hidden, bank.weight, bank.scales, bank.biases])
            let expected = 1 + (confidence ? 1 : 0) + (diagnostics ? 3 : 0)
            return out.count == expected ? out : nil
        }
    }

    // MARK: load-time check

    /// nil (today's launches stay) unless the head is the expected 6-bit bank,
    /// the kernels compile and run, and on synthetic rows they reproduce
    /// today's top-1 id and confidence bit for bit, the two best columns with
    /// their tie order, and the head's two row dots.
    static func prepare(head: QuantizedLinear) -> Bank? {
        guard enabled, Qwen4ExpDraftListPick.enabled,
            Device.defaultDevice().deviceType == .gpu,
            head.mode == .affine, head.bits == 6, head.groupSize == 64, head.bias == nil,
            head.globalScale == nil, let biases = head.biases,
            head.weight.dtype == .uint32, head.weight.ndim == 2, head.weight.dim(1) == 384,
            head.weight.dim(0) >= Qwen4ExpInlineMTPAssistant.qwen4ControlTokenStart,
            head.scales.dtype == .bfloat16, head.scales.shape == [head.weight.dim(0), 32],
            biases.dtype == .bfloat16, biases.shape == head.scales.shape
        else { return nil }
        let bank = Bank(weight: head.weight, scales: head.scales, biases: biases)
        let ok = (try? withError { _ in try check(bank) }) ?? false
        if !ok {
            FileHandle.standardError.write(
                Data("[qwen4-mtp-rescore-fused] self-check failed, using today's launches\n".utf8))
            return nil
        }
        return bank
    }

    private static func check(_ bank: Bank) throws -> Bool {
        let rows = prefixRows
        for scenario in 0 ..< 4 {
            var values = (0 ..< rows).map { Float(($0 * 191) % 1021 - 510) / 128 }
            switch scenario {
            case 0:
                values[127] = 12
                values[rows - 1] = 12
            case 1:
                values[1000] = 13
                values[1001] = 12.5
            case 2:
                values[5] = 13
                values[5000] = 12.5
            default:
                values[49_000] = 13
                values[20] = 13
            }
            let prefix = MLXArray(values).asType(.bfloat16)
            let hostPrefix = prefix.asType(.float32).asArray(Float.self)
            for (index, n) in [0, 1, 11, 64].enumerated() {
                let paddedTail = n == 0 ? 0 : 64
                var extras = [Float](repeating: n == 11 ? 12 : 14, count: paddedTail)
                for i in 0 ..< max(0, n - 1) { extras[i] = -3 }
                let tail = n == 0 ? nil : MLXArray(extras).asType(.bfloat16)
                let hostTail = tail.map { $0.asType(.float32).asArray(Float.self) } ?? []
                let ids = (0 ..< paddedTail).map { Int32(70_000 + 5 * min($0, n - 1)) }
                let entries = n == 0 ? empty : MLXArray([Int32(n)] + ids)

                // Host reference: (value descending, column ascending).
                var best = (value: -Float.greatestFiniteMagnitude, column: 0)
                var next = (value: -Float.greatestFiniteMagnitude, column: -1)
                var column = 0
                for v in hostPrefix + hostTail.prefix(n) {
                    if v > best.value {
                        next = best
                        best = (v, column)
                    } else if v > next.value {
                        next = (v, column)
                    }
                    column += 1
                }
                func id(_ c: Int) -> Int32 { c < rows ? Int32(c) : ids[c - rows] }
                guard next.column >= 0 else { return false }
                let id1 = id(best.column)
                let id2 = id(next.column)

                let x = (MLXRandom.normal(
                    [1, 1, 2048], key: MLXRandom.key(UInt64(0x5245_0000 + scenario * 16 + index)))
                    * 0.5).asType(.bfloat16)
                let pair = MLXArray([id1, id2])
                let reference = quantizedMM(
                    x.reshaped([1, -1]), take(bank.weight, pair, axis: 0),
                    scales: take(bank.scales, pair, axis: 0),
                    biases: take(bank.biases, pair, axis: 0),
                    transpose: true, groupSize: 64, bits: 6, mode: .affine
                ).asType(.float32).reshaped([2])

                let gated = bank.plan(confidence: true, diagnostics: true)
                let plain = bank.plan(confidence: false, diagnostics: true)
                let shipped = bank.plan(confidence: true, diagnostics: false)
                let shippedPlain = bank.plan(confidence: false, diagnostics: false)
                guard let g = gated.run(prefix, tail: tail, entries: entries, hidden: x, bank: bank),
                    let p = plain.run(prefix, tail: tail, entries: entries, hidden: x, bank: bank),
                    let s = shipped.run(prefix, tail: tail, entries: entries, hidden: x, bank: bank),
                    let sp = shippedPlain.run(
                        prefix, tail: tail, entries: entries, hidden: x, bank: bank),
                    let today = Qwen4ExpDraftListPick.apply(
                        prefix, tail: tail, entries: n == 0 ? nil : entries, confidence: true),
                    let todayConfidence = today.confidence
                else { return false }
                // g: token, probability, topid, secondid, scores; p: token, topid, secondid, scores.
                try checkedEval(
                    [g[0], g[1], g[2], g[3], g[4], p[0], p[1], p[2], p[3], s[0], s[1], sp[0],
                        today.token, todayConfidence, reference])
                let scores = g[4].asArray(Float.self)
                let refScores = reference.asArray(Float.self)
                guard scores.count == 2, refScores.count == 2 else { return false }
                let chosen = scores[1] > scores[0] ? id2 : id1
                let plainScores = p[3].asArray(Float.self)
                guard g[2].item(Int32.self) == id1, p[1].item(Int32.self) == id1,
                    g[3].item(Int32.self) == id2, p[2].item(Int32.self) == id2,
                    // Today's top-1 and confidence, bit for bit.
                    today.token.item(Int32.self) == id1,
                    g[1].item(Float.self).bitPattern == todayConfidence.item(Float.self).bitPattern,
                    // The head's two row dots (BF16 reference output).
                    zip(scores, refScores).allSatisfy({ abs($0 - $1) <= abs($1) / 64 + 1e-3 }),
                    plainScores == scores,
                    g[0].item(Int32.self) == chosen, p[0].item(Int32.self) == chosen,
                    s[0].item(Int32.self) == chosen, sp[0].item(Int32.self) == chosen,
                    s[1].item(Float.self).bitPattern == todayConfidence.item(Float.self).bitPattern
                else { return false }
            }
        }
        // NaN on the first column: the 4-bit top-1 is kept and the confidence is NaN.
        var nanValues = (0 ..< rows).map { Float(($0 * 191) % 1021 - 510) / 128 }
        nanValues[0] = Float.nan
        let nanPrefix = MLXArray(nanValues).asType(.bfloat16)
        let nanX = (MLXRandom.normal([1, 1, 2048], key: MLXRandom.key(0x5245_9999)) * 0.5)
            .asType(.bfloat16)
        let nan = bank.plan(confidence: true, diagnostics: false)
        guard let n = nan.run(nanPrefix, tail: nil, entries: empty, hidden: nanX, bank: bank),
            let today = Qwen4ExpDraftListPick.apply(
                nanPrefix, tail: nil, entries: nil, confidence: true),
            let todayConfidence = today.confidence
        else { return false }
        try checkedEval([n[0], n[1], today.token, todayConfidence])
        return n[0].item(Int32.self) == today.token.item(Int32.self)
            && n[1].item(Float.self).isNaN && todayConfidence.item(Float.self).isNaN
    }

    // MARK: kernels

    private static let partialKernel = MLXFast.metalKernel(
        name: "qwen4_draft_list_rescore_partial", inputNames: ["prefix", "tail", "entries"],
        outputNames: ["parts"], source: partialSource)

    /// `DraftListPick`'s partial launch plus each lane's second best (value,
    /// column) and each group's second best after removing its winner.
    /// parts rows: peak, best (column + 131072 or a NaN column), sum (gate
    /// only), second peak, second column.
    private static let partialSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint group = threadgroup_position_in_grid.x;
        const uint first = thread_position_in_grid.x * 4;
        const uint end = uint(PREFIX) + uint(entries[0]);
        float peak = -metal::numeric_limits<float>::max();
        float peak2 = -metal::numeric_limits<float>::max();
        float sum = 0;
        uint column = first;
        uint column2 = first;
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
            if (peak < v[i]) {
              peak2 = peak;
              column2 = column;
              peak = v[i];
              column = j;
            } else if (peak2 < v[i]) {
              peak2 = v[i];
              column2 = j;
            }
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
        // The group's second: the winner's lane offers its own second.
        const bool owner = peak == groupPeak && column == (best & 131071u);
        const float offered = owner ? peak2 : peak;
        const uint offeredColumn = owner ? column2 : column;
        const float groupSecond = simd_max(offered);
        const uint second = simd_min(offered == groupSecond ? offeredColumn : 0xffffffffu);
        if constexpr (GATE) {
          sum *= metal::fast::exp(peak - groupPeak);
          sum = simd_sum(sum);
        }
        if (lane == 0) {
          parts[group] = groupPeak;
          parts[PARTS + group] = float(best);
          parts[2 * PARTS + group] = GATE ? sum : 0.0f;
          parts[3 * PARTS + group] = groupSecond;
          parts[4 * PARTS + group] = float(second & 131071u);
        }
        """

    /// Today's finish (top-1 and gate unchanged), then the second best over
    /// all groups (the winner's group offers its second), then the 6-bit dot
    /// of both ids' head rows: lane `l` owns quantization group `l` (64
    /// values, 48 bytes) of each row.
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

        const uint col1 = winner & 131071u;
        const bool nan1 = winner < 131072u;
        float v2 = -metal::numeric_limits<float>::infinity();
        uint c2 = 0xffffffffu;
        for (uint i = lane; i < PARTS; i += 32) {
          const uint b = uint(parts[PARTS + i]);
          const bool own = (b & 131071u) == col1;
          const float v = own ? parts[3 * PARTS + i] : parts[i];
          const uint c = own ? uint(parts[4 * PARTS + i]) : (b & 131071u);
          if (v > v2 || (v == v2 && c < c2)) { v2 = v; c2 = c; }
        }
        const float second = simd_max(v2);
        c2 = simd_min(v2 == second ? c2 : 0xffffffffu);
        const uint columnsEnd = uint(PREFIX) + uint(entries[0]);
        const bool usable = !nan1 && second > -3.0e38f && c2 < columnsEnd && c2 != col1;
        const uint id1 = col1 < uint(PREFIX) ? col1 : uint(entries[1 + col1 - uint(PREFIX)]);
        const uint id2 = !usable ? id1
            : (c2 < uint(PREFIX) ? c2 : uint(entries[1 + c2 - uint(PREFIX)]));

        float xv[64];
        float xsum = 0;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 64; ++i) {
          xv[i] = float(x[lane * 64 + i]);
          xsum += xv[i];
        }
        // Both rows are always dotted (an unusable second repeats the first).
        const uint rowIds[2] = {id1, id2};
        float score[2];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < 2; ++r) {
          const uint row = metal::min(rowIds[r], uint(MAX_ROW));
          const device uint* wr = w + row * 384 + lane * 12;
          float acc = 0;
          _Pragma("clang loop unroll(full)")
          for (uint t = 0; t < 4; ++t) {
            const uint a = wr[3 * t];
            const uint b = wr[3 * t + 1];
            const uint c = wr[3 * t + 2];
            const uint tr[4] = {
              a & 0xffffffu, (a >> 24) | ((b & 0xffffu) << 8),
              (b >> 16) | ((c & 0xffu) << 16), c >> 8};
            _Pragma("clang loop unroll(full)")
            for (uint u = 0; u < 4; ++u) {
              _Pragma("clang loop unroll(full)")
              for (uint k = 0; k < 4; ++k) {
                acc += xv[t * 16 + u * 4 + k] * float((tr[u] >> (6 * k)) & 63u);
              }
            }
          }
          const float s = float(scales[row * 32 + lane]);
          const float bi = float(biases[row * 32 + lane]);
          score[r] = simd_sum(s * acc + bi * xsum);
        }
        const uint chosen = (usable && score[1] > score[0]) ? id2 : id1;
        if (lane == 0) token[0] = int(chosen);
        """

    private static let confidenceSource = """
        float sum = parts[2 * PARTS + lane] * metal::fast::exp(parts[lane] - peak);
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

    private static let diagnosticSource = """
        if (lane == 0) {
          topid[0] = int(id1);
          secondid[0] = int(id2);
          scores[0] = score[0];
          scores[1] = usable ? score[1] : metal::numeric_limits<float>::quiet_NaN();
        }
        """
}
