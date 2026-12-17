// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// Compare two already warmed and bit-checked implementations at model load.
/// Both use the same synthetic inputs and real weights. A close result keeps
/// the original layout. No request state or model outputs survive a trial.
enum Qwen4ExpKernelChoice {
    private static let adaptive = !["0", "false", "off", "no"].contains(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ADAPTIVE_KERNEL_CHOICE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "")

    private static func median(_ sorted: [Double]) -> Double {
        let n = sorted.count
        return (sorted[(n - 1) / 2] + sorted[n / 2]) * 0.5
    }

    private static func trimmed(_ sorted: [Double]) -> Double {
        let trim = max(1, sorted.count / 5)
        let middle = sorted[trim ..< (sorted.count - trim)]
        return middle.reduce(0, +) / Double(middle.count)
    }

    // A letter names the first arm of each pair. AABBBBAA has two
    // same-arm boundaries in 16 samples. Complement the next eight
    // pairs to vary phase. If expensive, finish AABBBA after the pilot.
    private static func balanced(
        _ sample: (Bool) throws -> Double?
    ) throws -> (chosen: Bool, ratio: Double, pairs: Int)? {
        let begin = DispatchTime.now().uptimeNanoseconds
        var originalFirst = [Double]()
        var alternativeFirst = [Double]()
        originalFirst.reserveCapacity(12)
        alternativeFirst.reserveCapacity(12)
        var pairs = 0
        var target = 8
        var center = 0.0
        while true {
            while pairs < target {
                let alt = target == 6 && pairs == 5 ? false : (pairs / 2).nonzeroBitCount % 2 == 1
                guard let first = try sample(alt), let second = try sample(!alt)
                else { return nil }
                let ratio = alt ? first / second : second / first
                let delta = log(ratio / 0.98)
                if alt { alternativeFirst.append(delta) }
                else { originalFirst.append(delta) }
                pairs += 1
                // Project the whole comparison, including untimed graph construction.
                if pairs == 4 && DispatchTime.now().uptimeNanoseconds - begin > 2_000_000 {
                    target = 6
                }
            }

            // Trim within order, then weight both orders equally. A constant
            // first-position cost in log time cancels even with a large skew.
            let a = originalFirst.sorted()
            let b = alternativeFirst.sorted()
            center = 0.5 * (trimmed(a) + trimmed(b))
            if pairs == 6 || pairs == 24 { break }
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - begin)
            if elapsed * Double(pairs + 8) > 4_000_000 * Double(pairs) { break }
            let ma = median(a)
            let mb = median(b)
            let residuals = a.map { abs($0 - ma) } + b.map { abs($0 - mb) }
            let mad = median(residuals.sorted())
            // Stop clear cases early. The dispersion floor handles tied readings.
            // This band controls the number of trials.
            let band = 2 * max(0.015, 1.4826 * mad) / sqrt(Double(pairs))
            if abs(center) > band { break }
            target += 8
        }
        return (center < -1e-12, 0.98 * exp(center), pairs)
    }

    static func preferAlternative(
        _ label: String, outputs: Int, timeGraphConstruction: Bool = true,
        run: (Bool, Int) throws -> [MLXArray]
    ) throws -> Bool {
        func sample(_ alternative: Bool) throws -> Double? {
            var results = [MLXArray]()
            results.reserveCapacity(3 * outputs)
            // Compiled serving replays a cached graph. For those paths, build
            // fresh lazy graphs first so per-call Swift setup cannot decide a win.
            let beforeBuild = timeGraphConstruction ? DispatchTime.now().uptimeNanoseconds : nil
            for i in 0 ..< 3 {
                let arrays = try run(alternative, i)
                guard arrays.count == outputs else { return nil }
                results.append(contentsOf: arrays)
            }
            let start = beforeBuild ?? DispatchTime.now().uptimeNanoseconds
            try checkedEval(results)
            let elapsed = DispatchTime.now().uptimeNanoseconds - start
            return elapsed == 0 ? nil : Double(elapsed)
        }

        if adaptive {
            guard let decision = try balanced(sample) else { return false }
            let message = "[qwen4-kernel-choice] \(label) balanced \(decision.pairs) pairs relative time "
                + String(format: "%.4f", decision.ratio)
                + (decision.chosen ? " selected\n" : " kept original\n")
            FileHandle.standardError.write(Data(message.utf8))
            return decision.chosen
        }

        // Balance ordering and require a margin in at least four of six pairs.
        var ratios = [Double]()
        for trial in 0 ..< 6 {
            let alternativeFirst = trial % 2 == 1
            guard let first = try sample(alternativeFirst),
                let second = try sample(!alternativeFirst)
            else { return false }
            ratios.append(alternativeFirst ? first / second : second / first)
        }
        let ratio = ratios.sorted()[3]
        let chosen = ratio < 0.98
        let message = "[qwen4-kernel-choice] \(label) upper median relative time "
            + String(format: "%.4f", ratio) + (chosen ? " selected\n" : " kept original\n")
        FileHandle.standardError.write(Data(message.utf8))
        return chosen
    }
}
