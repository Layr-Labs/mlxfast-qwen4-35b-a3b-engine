// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// Per-event graph counts. Sum by operation across the desired interval.
enum Qwen4ExpWork {
    static let logging: Bool = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WORK_LOG"] == "1"
    static let reuseHistory: Bool = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REUSE_CONV_HISTORY")
    static let longRows: Bool = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LONG_EMBED_ROWS")
    /// Opt-in (`1`, `true`, `yes`, `on`): the compact last-layer tail never ran in a
    /// parity pass; the head pin changes which launch the load-time race keeps.
    static let trimTail: Bool = optIn("DARKBLOOM_QWEN4_SKIP_TAIL_PAD")
    static let pinHead: Bool = optIn("DARKBLOOM_QWEN4_PIN_TAIL_HEAD")
    /// Kill: `DARKBLOOM_QWEN4_PFMOE_AHEAD_ROTATE=0` restores the one-layer, 12-pair race.
    static let rotateBanks: Bool = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_AHEAD_ROTATE")

    private static func optIn(_ name: String) -> Bool {
        let raw: String? = Qwen4ExpEnvironment.snapshot[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    static func count(_ op: String, would: Int, did: Int) {
        guard logging else { return }
        let line: String = "[qwen4-work] \(op) would=\(would) did=\(did)\n"
        FileHandle.standardError.write(Data(line.utf8))
    }
}

/// Compare two already warmed and bit-checked implementations at model load.
/// Both use the same synthetic inputs and real weights. A close result keeps
/// the original layout. No request state or model outputs survive a trial.
enum Qwen4ExpKernelChoice {
    /// Balanced pairs a trial runs (default 6). `DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS`
    /// raises it to calibrate the pins below.
    private static let trials: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return max(6, min(raw.flatMap { Int($0) } ?? 6, 400))
    }()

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
    /// Two entries follow the median over 40 further M5 Max loads instead,
    /// where that differed by more than 1.5 %: the packed GDN windows that
    /// keep six of two or four rows. The double-inject, prompt tail and
    /// weight warm entries follow the medians of nine such loads.
    private static let calibrated: [String: Bool] = [
        "8-bit verify K=2048 N=12352 rows=2": false,
        "8-bit verify K=2048 N=12352 rows=2 shuffle vs stock": false,
        "8-bit verify K=2048 N=12352 rows=2 vec_r2": true,
        "8-bit verify K=2048 N=12352 rows=3": false,
        "8-bit verify K=2048 N=12352 rows=3 shuffle vs stock": false,
        "8-bit verify K=2048 N=12352 rows=3 vec_r2": true,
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
        "packed GDN width=2 keep=6 carry=false": false,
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
        "packed GDN width=4 keep=6 carry=false": true,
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
        "double-inject residual norm": true,
        Qwen4ExpWork.pinHead ? "prompt tail 1-row head (coalesced)" : "prompt tail 1-row head": true,
        "attn mixer up warm (W=4)": false,
        "warm packed head (8MB, W=4)": false,
        "warm ple key_proj (4MB, W=4)": false,
        "8-bit verify K=4096 N=2048 rows=3 shuffle vs W8": false,
        "expert front words vs deduplicated rows=3": false,
        "expert front shuffled vs deduplicated rows=3": false,
        "expert front deduplicated vs folded rows=4": false,
        // The balanced tail is for the eight rows of a pair. Forced on for one
        // window too, drafted text was 0.2 to 0.3 % slower (spariev, dd7e51a1);
        // a short trial at load took it or not from start to start.
        "expert tail balanced4 vs parallelR2 rows=2": false,
        "expert tail balanced4 vs parallelR2 rows=3": false,
        "expert tail balanced4 vs parallelR2 rows=4": false,
        // One launch for both windows' routers; its bits are still compared.
        "pair router two inputs": true,
        // Fixed weight-reusing 8-row paired HC mixers (16 KiB TGP, 513-TG upmix);
        // bit-checked at load. Kill: DARKBLOOM_QWEN4_HC_PAIR_FIXED=0.
        "HC window pair rows=8": true,
        "HC upmix pair rows=8": true,
        // Over 45 M5 Max loads the four-row form of the first won its trial in
        // about four of ten loads, and those loads decoded fully copied text
        // about 2 % slower.
        "8-bit pair K=2048 N=12352 four rows": false,
        "8-bit pair K=4096 N=2048 four rows": false,
        // Prefill-only calibrated pins (M5 Max); bit-checked before selection.
        "GDN prompt XOR T=256 lanes=8 vs incumbent": true,
        "GDN prompt XOR T=512 lanes=8 vs incumbent": true,
        "GDN prompt XOR T=256 lanes=16 vs 8": false,
        "GDN prompt XOR T=512 lanes=16 vs 8": false,
        "pfmoe router sg vs 64t rows=512": true,
    ]

    static func preferAlternative(
        _ label: String, outputs: Int, timeGraphConstruction: Bool = true,
        trials customTrials: Int? = nil, cutoff: Double = 0.98,
        run: (Bool, Int) throws -> [MLXArray]
    ) throws -> Bool {
        let traceHead: Bool = Qwen4ExpWork.logging && label == "prompt tail 1-row head (coalesced)"
        var headCalls: Int = 0
        defer {
            if traceHead {
                let custom: Bool = !(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"]?
                    .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
                let skipped: Bool = !custom && pins[label] != nil
                Qwen4ExpWork.count(
                    "tail_head_projections", would: skipped ? 6 * trials : headCalls, did: headCalls)
            }
        }
        if let pinned = pins[label] {
            FileHandle.standardError.write(
                Data("[qwen4-kernel-choice] \(label) pinned \(pinned ? "selected" : "original")\n".utf8))
            return pinned
        }
        let pairCount = customTrials.map { max(trials, min($0, 400)) } ?? trials
        func sample(_ alternative: Bool) throws -> Double? {
            var results = [MLXArray]()
            results.reserveCapacity(3 * outputs)
            // Compiled serving replays a cached graph. For those paths, build
            // fresh lazy graphs first so per-call Swift setup cannot decide a win.
            let beforeBuild = timeGraphConstruction ? DispatchTime.now().uptimeNanoseconds : nil
            for i in 0 ..< 3 {
                if traceHead { headCalls += 1 }
                let arrays = try run(alternative, i)
                guard arrays.count == outputs else { return nil }
                results.append(contentsOf: arrays)
            }
            let start = beforeBuild ?? DispatchTime.now().uptimeNanoseconds
            try checkedEval(results)
            let elapsed = DispatchTime.now().uptimeNanoseconds - start
            return elapsed == 0 ? nil : Double(elapsed)
        }

        // Balance ordering and require a margin in at least half of pairs.
        var ratios = [Double]()
        for trial in 0 ..< pairCount {
            let alternativeFirst = trial % 2 == 1
            guard let first = try sample(alternativeFirst),
                let second = try sample(!alternativeFirst)
            else { return false }
            ratios.append(alternativeFirst ? first / second : second / first)
        }
        let ratio = ratios.sorted()[pairCount / 2]
        let chosen = ratio < cutoff
        let message = "[qwen4-kernel-choice] \(label) upper median relative time "
            + String(format: "%.4f", ratio) + (chosen ? " selected\n" : " kept original\n")
        FileHandle.standardError.write(Data(message.utf8))
        return chosen
    }
}
