// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// Compare two already warmed and bit-checked implementations at model load.
/// Both use the same synthetic inputs and real weights. A close result keeps
/// the original layout. No request state or model outputs survive a trial.
enum Qwen4ExpKernelChoice {
    /// Explicit trial count override from `DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS`.
    /// Nil lets each unpinned call site choose its own balanced pair count.
    private static let explicitTrials: Int? = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.map { max(6, min($0, 400)) }
    }()

    /// Balanced pairs a trial runs (default 6). `DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS`
    /// raises it to calibrate the pins below.
    private static let trials: Int = explicitTrials ?? 6

    /// Choices fixed by a long calibration instead of six pairs at load. A pin
    /// is read only after the caller's bit comparison passed, so it selects
    /// between two checked kernels. `DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS`:
    /// `0` drops the table; `label=1;label=0` replaces it.
    private static let pins: [String: Bool] = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, !raw.isEmpty else { return calibrated }
        var table = [String: Bool]()
        for entry in raw.split(separator: ";") {
            guard let at = entry.lastIndex(of: "=") else { continue }
            table[String(entry[..<at])] = entry[entry.index(after: at)...] == "1"
        }
        return table
    }()
    /// M5 Max (40-core GPU), 120 balanced pairs per choice in each of two
    /// model loads; `true` where the mean of the two medians is below 0.985.
    private static let calibrated: [String: Bool] = [
        "8-bit verify K=2048 N=12352 rows=2": false,
        "8-bit verify K=2048 N=12352 rows=2 shuffle vs stock": false,
        "8-bit verify K=2048 N=12352 rows=3": false,
        "8-bit verify K=2048 N=12352 rows=3 shuffle vs stock": false,
        "8-bit verify K=2048 N=12352 rows=4": false,
        "8-bit verify K=2048 N=12352 rows=4 shuffle vs stock": true,
        "8-bit verify K=2048 N=12352 rows=4 shuffle vs W8": true,
        "8-bit verify K=4096 N=2048 rows=2": true,
        "8-bit verify K=4096 N=2048 rows=2 shuffle vs W8": false,
        "8-bit verify K=4096 N=2048 rows=3": true,
        "8-bit verify K=4096 N=2048 rows=3 shuffle vs stock": false,
        "8-bit verify K=4096 N=2048 rows=4": true,
        "8-bit verify K=4096 N=2048 rows=4 shuffle vs W8": false,
        "6-bit head rows=2": true,
        "6-bit head rows=2 prep vs packed": false,
        "6-bit head rows=3": true,
        "6-bit head rows=3 prep vs packed": true,
        "6-bit head rows=3 prep vs stock": true,
        "6-bit head rows=4": true,
        "6-bit head rows=4 prep vs packed": true,
        "6-bit head rows=4 prep vs stock": true,
        "registers expert n1024 k2048 rows=4096 vs staged": true,
        "stripes expert n1024 k2048 rows=4096 vs registers": false,
        "registers expert n2048 k512 rows=4096 vs staged": true,
        "stripes expert n2048 k512 rows=4096 vs registers": false,
        "registers expert n1024 k2048 rows=1024 vs staged": true,
        "stripes expert n1024 k2048 rows=1024 vs registers": true,
        "registers expert n2048 k512 rows=1024 vs staged": true,
        "stripes expert n2048 k512 rows=1024 vs registers": true,
        "prompt q rows=512->128": true,
        "prompt o rows=512->320": true,
        "packed GDN width=2 keep=0 carry=false": true,
        "packed GDN width=3 keep=0 carry=false": true,
        "packed GDN width=4 keep=0 carry=false": true,
        "packed GDN width=2 keep=1 carry=true": true,
        "packed GDN width=2 keep=2 carry=true": true,
        "packed GDN width=2 keep=3 carry=true": true,
        "packed GDN width=2 keep=4 carry=true": true,
        "packed GDN width=2 keep=5 carry=true": true,
        "packed GDN width=2 keep=6 carry=false": true,
        "packed GDN width=3 keep=1 carry=true": true,
        "packed GDN width=3 keep=2 carry=true": true,
        "packed GDN width=3 keep=3 carry=true": true,
        "packed GDN width=3 keep=4 carry=true": true,
        "packed GDN width=3 keep=5 carry=false": true,
        "packed GDN width=3 keep=6 carry=false": true,
        "packed GDN width=4 keep=1 carry=true": true,
        "packed GDN width=4 keep=2 carry=true": true,
        "packed GDN width=4 keep=3 carry=true": true,
        "packed GDN width=4 keep=4 carry=false": true,
        "packed GDN width=4 keep=5 carry=false": true,
        "packed GDN width=4 keep=6 carry=false": false,
        "GDN paired prefill": false,
        "GDN sliding prework": true,
        "HC window projection rows=2": true,
        "HC window projection rows=3": true,
        "HC window projection rows=4": true,
        "paired HC upmix rows=2": false,
        "paired HC upmix rows=3": false,
        "paired HC upmix rows=4": false,
        "staged up projection": false,
        "shared residual norm": false,
        "expert front separate vs folded rows=2": false,
        "expert front deduplicated vs folded rows=2": false,
        "expert front words vs folded rows=2": false,
        "expert front shuffled vs folded rows=2": false,
        "expert front separate vs folded rows=3": false,
        "expert front deduplicated vs folded rows=3": false,
        "expert front words vs folded rows=3": false,
        "expert front shuffled vs folded rows=3": false,
        "expert front separate vs folded rows=4": true,
        "expert front deduplicated vs separate rows=4": false,
        "expert front words vs separate rows=4": false,
        "expert front shuffled vs separate rows=4": false,
        "expert tail parallel vs stock rows=2": false,
        "expert tail split vs stock rows=2": true,
        "expert tail parallel vs stock rows=3": false,
        "expert tail split vs stock rows=3": true,
        "expert tail parallel vs stock rows=4": false,
        "expert tail split vs stock rows=4": true,
        // Two-row tiles, timed in the whole model: decode about -0.4 %.
        "expert tail parallelR2 vs split rows=2": true,
        "expert tail parallelR2 vs split rows=3": true,
        "expert tail parallelR2 vs split rows=4": true,
        "mtp fuse inputs T=1": true,
        "mtp fuse inputs T=4": true,
        "assistant MoE separate vs folded rows=1": true,
        "draft Q4 tail=true confidence=false": false,
        "draft Q4 tail=true confidence=true": false,
        "draft Q4 tail=false confidence=false": false,
        "draft Q4 tail=false confidence=true": false,
        "assistant o rows=2->1": false,
        "assistant o rows=3->1": true,
        "assistant o rows=4->1": true,
        "copy KV and raw index width=2": true,
        "copy KV and raw index width=3": true,
        "copy KV and raw index width=4": true,
        "8-bit verify K=4096 N=2048 rows=3 shuffle vs W8": false,
        "expert front words vs deduplicated rows=3": false,
        "expert front shuffled vs deduplicated rows=3": false,
        "expert front deduplicated vs folded rows=4": false,
    ]

    static func preferAlternative(
        _ label: String, outputs: Int, timeGraphConstruction: Bool = true,
        trials requestedTrials: Int? = nil, cutoff: Double = 0.98,
        run: (Bool, Int) throws -> [MLXArray]
    ) throws -> Bool {
        if let pinned = pins[label] {
            FileHandle.standardError.write(
                Data("[qwen4-kernel-choice] \(label) pinned \(pinned ? "selected" : "original")\n".utf8))
            return pinned
        }
        let pairCount = explicitTrials ?? requestedTrials.map { max(6, min($0, 400)) } ?? trials
        guard let ratio = try upperMedianRatio(
            outputs: outputs, timeGraphConstruction: timeGraphConstruction,
            trials: pairCount, run: run)
        else { return false }
        let chosen = ratio < cutoff
        let message = "[qwen4-kernel-choice] \(label) upper median relative time "
            + String(format: "%.4f", ratio) + " (\(pairCount) pairs)"
            + (chosen ? " selected\n" : " kept original\n")
        FileHandle.standardError.write(Data(message.utf8))
        return chosen
    }

    static func upperMedianRatio(
        outputs: Int, timeGraphConstruction: Bool = true,
        trials pairCount: Int,
        run: (Bool, Int) throws -> [MLXArray]
    ) throws -> Double? {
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

        let effectivePairs = explicitTrials ?? max(6, min(pairCount, 400))
        // Balance ordering and compute the upper median ratio across pairs.
        var ratios = [Double]()
        ratios.reserveCapacity(effectivePairs)
        for trial in 0 ..< effectivePairs {
            let alternativeFirst = trial % 2 == 1
            guard let first = try sample(alternativeFirst),
                let second = try sample(!alternativeFirst)
            else { return nil }
            ratios.append(alternativeFirst ? first / second : second / first)
        }
        return ratios.sorted()[effectivePairs / 2]
    }
}
