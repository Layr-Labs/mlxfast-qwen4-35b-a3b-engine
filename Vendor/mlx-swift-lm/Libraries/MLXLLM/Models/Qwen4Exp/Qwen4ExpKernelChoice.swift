// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX

/// Compare two already warmed and bit-checked implementations at model load.
/// Both use the same synthetic inputs and real weights. A close result keeps
/// the original layout. No request state or model outputs survive a trial.
enum Qwen4ExpKernelChoice {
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
