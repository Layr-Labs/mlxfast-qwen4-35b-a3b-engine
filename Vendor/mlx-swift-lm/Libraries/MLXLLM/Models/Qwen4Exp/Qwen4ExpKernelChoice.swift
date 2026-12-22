// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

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

    /// Unpinned decode races whose samples are mostly host time: 48 balanced
    /// pairs instead of 6 or 16 (label prefix, suffix). Kill:
    /// `DARKBLOOM_QWEN4_KERNEL_CHOICE_DEEP=0`.
    private static let deepTrials: [(prefix: String, suffix: String, pairs: Int)] = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_DEEP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !["0", "false", "no", "off"].contains(raw ?? "") else { return [] }
        return [
            ("pair attention 8x3x2 vs 8x2x2", "", 48),
            ("8-bit verify K=4096 N=2048 rows=", " vec_r2 vs incumbent", 48),
            ("qsa pair qk 8-row", "", 48),
            ("qsa decode ", "", 48),
        ]
    }()

    /// Forced picks by label prefix, on top of the pins: `prefix=1;prefix=0`
    /// (`DARKBLOOM_QWEN4_KERNEL_CHOICE_FORCE`, unset by default). The longest
    /// matching prefix wins.
    private static let forced: [(prefix: String, pick: Bool)] = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_FORCE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, !raw.isEmpty else { return [] }
        var list = [(prefix: String, pick: Bool)]()
        for entry in raw.split(separator: ";") {
            guard let at = entry.lastIndex(of: "="), at > entry.startIndex else { continue }
            list.append((String(entry[..<at]), entry[entry.index(after: at)...] == "1"))
        }
        return list.sorted { $0.prefix.count > $1.prefix.count }
    }()

    /// Choices fixed by a long calibration instead of six pairs at load. A pin
    /// is read only after the caller's bit comparison passed, so it selects
    /// between two checked kernels. `DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS`:
    /// `0` drops the table; `label=1;label=0` replaces it.
    private static let pins: [String: Bool] = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, !raw.isEmpty else {
            let s77Off = ["0", "false", "no", "off"].contains(
                Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_S77_PINS"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            )
            let fragmentsOff = ["0", "false", "no", "off"].contains(
                Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FRAGMENT_PINS"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            )
            let iwOff = ["0", "false", "no", "off"].contains(
                Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_IW_PINS"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            )
            let first = iwOff ? calibrated : calibrated.merging(iwCalibrated) { _, new in new }
            let base = s77Off ? first : first.merging(s77Calibrated) { _, new in new }
            let roundsOff = ["0", "false", "no", "off"].contains(
                Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUND_PINS"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            )
            let rounds = roundsOff ? base : base.merging(roundCalibrated) { _, new in new }
            let earlier = fragmentsOff ? rounds : rounds.merging(fragmentCalibrated) { _, new in new }
            return Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_STEADY_PINS") ? earlier.merging(steadyCalibrated) { _, new in new } : earlier
        }
        var table = [String: Bool]()
        for entry in raw.split(separator: ";") {
            guard let at = entry.lastIndex(of: "=") else { continue }
            table[String(entry[..<at])] = entry[entry.index(after: at)...] == "1"
        }
        return table
    }()
    /// Choices fixed because one freak ratio in the short races at load could turn them. From the logs of nine loads of related trees (M5 Max,
    /// 40 GPU cores; two to eight races a choice): the `true` ones won with a median ratio of 0.64 to 0.96 but some lost a load, the settled router
    /// at 128 rows with 2.09 (0.83 and 0.83 otherwise), the fold split for 4 to 8 steps with 2.20 (0.92), the residual's absorption at 128 with 1.39 (0.88).
    /// Weaker: the unified front (medians 0.97 and 0.99), the shared expert at 128 rows (0.97 and 1.40 in two loads). The `false` ones are near 1
    /// or slower. No bits depend on them. `DARKBLOOM_QWEN4_STEADY_PINS=0`: raced as before.
    private static let steadyCalibrated: [String: Bool] = [
        "plane head wide 24 i4 vs i8": true,
        "gdn fold split k1-3/s4": true,
        "gdn fold split k4-8/s2": true,
        "gdn fold split k9-16/s2": true,
        "gdn quad fold 6": true,
        "settled query 104 64x32 vs 112x32": false,
        "settled query 104 32x64 vs 112x32": false,
        "settled query 104 112x32 in registers vs 112x32": false,
        "settled query 104 gate absorbed in 512": true,
        "settled query 104 gate absorbed in 1024": false,
        "settled query 104 with the keys": true,
        "settled query 128 64x32 vs 32x32": false,
        "settled query 128 32x64 vs 32x32": false,
        "settled query 128 32x32 in registers vs 32x32": false,
        "settled query 128 64x32 in registers vs 32x32": false,
        "settled query 128 gate absorbed in 512": true,
        "settled query 128 gate absorbed in 1024": false,
        "settled query 128 with the keys": true,
        "settled GDN in 104 64x32 vs 112x32": false,
        "settled GDN in 104 32x64 vs 112x32": false,
        "settled GDN in 104 112x32 in registers vs 112x32": false,
        "settled GDN in 128 64x32 vs 32x32": false,
        "settled GDN in 128 32x64 vs 32x32": false,
        "settled GDN in 128 32x32 in registers vs 32x32": false,
        "settled out 104 64x32 vs 32x32": false,
        "settled out 104 32x64 vs 32x32": false,
        "settled out 104 32x32 in registers vs 32x32": false,
        "settled out 104 16x32 in registers vs 32x32": false,
        "settled out 104 absorbing": true,
        "settled out 104 absorbing, next list": false,
        "settled out 128 64x32 vs 32x32": false,
        "settled out 128 32x64 vs 32x32": false,
        "settled out 128 32x32 in registers vs 32x32": false,
        "settled out 128 absorbing": true,
        "settled out 128 absorbing, next list": false,
        "settled query 24 gate absorbed": true,
        "settled embedding 104": true,
        "settled embedding 128": true,
        "gdn norm with rows 104": true,
        "gdn norm with rows 128": true,
        "settled router 104": true,
        "settled router 128": true,
        "routed front unified nt64 104": true,
        "routed front unified nt32 104": false,
        "settled shared gate/up 16x32 104": true,
        "routed down tiles-first 104": false,
        "routed front unified nt64 128": true,
        "routed front unified nt32 128": false,
        "settled shared gate/up 16x32 128": true,
        "routed down tiles-first 128": false,
    ]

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
        // MLX's two launches against one, alone: 19.0 -> 12.6 us and 12.0 -> 4.6 us.
        "prompt router in one launch": true,
        "prompt gate in one launch": true,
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
        // From `a389043d` (Meganpark980320), as are the two marked below: three unrelated launches at once do not show what the smaller groups
        // save at the barrier behind each mixer launch; switched from request to request inside one load they are faster.
        "HC window 4p rows=3": true,
        "HC window 4p rows=4": true,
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
        // Counted over 73 loads on two M5 Max: the settled forms won 365 of 366 of these races, by
        // 7 to 34 % in the newest 34 loads; the stock keys lost 146 of 146. The bits are compared before, as without a pin.
        "settled GDN in 24": true,
        "settled GDN in 104": true,
        "settled GDN in 128": true,
        "settled out 104": true,
        "settled out 128": true,
        "settled attention out 104": true,
        "settled attention out 128": true,
        "settled query 24": true,
        "settled query 104": true,
        "settled query 128": true,
        "wide QSA accel 104 keys": false,
        "wide QSA accel 128 keys": false,
        // For the two- and three-row folded lane kernel without a separate activation pass,
        // the packed coefficients were about 13% slower at the median on the M5 Max.
        "expert front sb20i vs dense rows=2 prep=none": false,
        "expert front sb20i vs dense rows=3 prep=none": false,
        // From `f205f1dc` (bellum19): only the key fragments let the query and its gate serve apart, and in two of six loads there they lost
        // the race on the median. In our loads they always won it.
        "wide QSA accel 104 key fragments": true,
        "wide QSA accel 128 key fragments": true,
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
        // Median ratio 1.008 over 61 loads (0.972 to 1.042); the pair keeps a packed bank of 5.6 GiB.
        "paired routed down rows 24": false,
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
        "prompt tail 1-row head": true,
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
        // Scale and bias in one word: 0.970x over 245 loads, below 1 in 221 of them. The wide tail is built on the same table,
        // so a load that kept two tables here also lost the wide forms that need one.
        "pair tail cold sb vs dense": true,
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
        // Calibrated on an M5 Max, still bit-checked before selection. The load-time
        // race times three layers at once and ranks the 96-row grouped front 1.5x
        // slower, but in decode it saves about 4 ms per 96-row round. At 32 rows the
        // packets are too short to pay for the extra launches.
        "plane head v3 f16 rows=2": true,
        "plane head v3 f16 rows=3": true,
        "plane head v3 f16 rows=4": true,
        "wide grouped vs stock front 128": true,
        "wide grouped vs stock front 104": true,
        "wide grouped vs stock front 96": true,
        "wide grouped vs stock front 64": true,
        "wide grouped vs stock front 32": false,
        // Prefill-only calibrated pins (M5 Max); bit-checked before selection.
        "GDN prompt XOR T=256 lanes=8 vs incumbent": true,
        "GDN prompt XOR T=512 lanes=8 vs incumbent": true,
        "GDN prompt XOR T=256 lanes=16 vs 8": false,
        "GDN prompt XOR T=512 lanes=16 vs 8": false,
        "pfmoe router sg vs 64t rows=512": true,
    ]

    /// iwantaname21's pins (32dd1d83), read with `calibrated` (no label in both).
    /// Kill: `DARKBLOOM_QWEN4_IW_PINS=0`.
    private static let iwCalibrated: [String: Bool] = [
        // The fused one-tile rescore against the eight-tile one it follows (16 candidates, no
        // tail). That warm 16-trial race runs after the target's load and its cache clears, where
        // fixed per-call costs push a faster one-tile kernel past the 0.99 cutoff. Both kernels are
        // still built and bit-checked; the pin only skips the timing.
        "draft Q4 rescore fused t1 vs t8 tail=false confidence=false k=16": true,
        "draft Q4 rescore fused t1 vs t8 tail=false confidence=true k=16": true,
        // The same steps when the eight-tile candidate lost its own race: the label then has no "vs t8".
        "draft Q4 rescore fused t1 tail=false confidence=false k=16": true,
        "draft Q4 rescore fused t1 tail=false confidence=true k=16": true,
        // Drafter rescore and MTP races with one-sided load outcomes (local logged loads: 12-18 per
        // label; ratio medians 0.65-0.94 when true, 1.12-1.20 when false). Both kernels stay built
        // and bit-checked; the pin only skips a 16-pair or 6-pair timing.
        "draft Q4 rescore fused t8 tail=false confidence=false k=16": true,
        "draft Q4 rescore fused t8 tail=false confidence=true k=16": true,
        "draft Q4 rescore fused t8 tail=true confidence=false k=16": true,
        "draft Q4 rescore fused t8 tail=true confidence=true k=16": true,
        "draft Q4 rescore fused panel_t1 vs t8 tail=false confidence=false k=16": false,
        "draft Q4 rescore fused panel_t1 vs t8 tail=false confidence=true k=16": false,
        "draft Q4 rescore fused panel_t1 vs t8 tail=true confidence=false k=16": false,
        "draft Q4 rescore fused panel_t1 vs t8 tail=true confidence=true k=16": false,
        "draft Q4 rescore fused sb20_t1 vs t8 tail=false confidence=false k=16": false,
        "draft Q4 rescore fused sb20_t1 vs t8 tail=false confidence=true k=16": false,
        "draft Q4 rescore fused sb20_t1 vs t8 tail=true confidence=false k=16": false,
        "draft Q4 rescore fused sb20_t1 vs t8 tail=true confidence=true k=16": false,
        "draft Q4 rescore fused sb20_t1 vs panel_t1 tail=false confidence=false k=16": false,
        "draft Q4 rescore fused sb20_t1 vs panel_t1 tail=true confidence=false k=16": false,
        "draft Q4 rescore fused sb20_t1 vs panel_t1 tail=true confidence=true k=16": false,
        "draft Q4 rescore fused sb20_t1 vs t1 tail=false confidence=false k=16": false,
        "draft Q4 rescore fused sb20_t1 vs t1 tail=false confidence=true k=16": false,
        "draft Q4 rescore fused panel_t1 vs t1 tail=true confidence=false k=16": true,
        "draft Q4 rescore fused panel_t1 vs t1 tail=true confidence=true k=16": true,
        "draft Q4 rescore fused panel_t1 vs t1 tail=false confidence=false k=16": false,
        "draft Q4 rescore fused panel_t1 vs t1 tail=false confidence=true k=16": false,
        "mtp fullseq direct sdpa W=1": true,
        "mtp fuse mlp_residual+final_hc T=1": true,
        // From `a389043d`: one launch fewer each. The race evaluates three samples together, so it hardly sees the wait between two launches.
        "mtp fuse embed+inputs T=1": true,
        "mtp fuse embed+inputs T=4": true,
        "index query norm+rope 0-tg fast vs baseline": true,
        // The race label carries the variant; the bare key above matches no label.
        "prompt tail 1-row head (coalesced)": true,
        "prompt tail 1-row head (legacy)": true,
        // Logged load outcomes (about 1,000 loads each). The 1-row HC fold race won
        // 87 % of loads at a 0.966 median and gates the fold for every width.
        "hc fold opt T=1 RPT=2 PFW": true,
        "hc fold opt T=2 RPT=4 guard": true,
        // Medians 0.995-1.012: the pick only changed from load to load. The
        // four-group candidates still race the original.
        "qsa qk fast L=4 qg=1 vs 0": false,
        "qsa qk fast L=8 qg=1 vs 0": false,
        "qsa qk fast L=8 qg=2 vs 0": false,
        "qsa qk fast pair8 qg=1 vs 0": false,
        "qsa qk fast pair8 qg=2 vs 0": false,
        "qsa qk fast L=512 qg=1 vs 0": false,
        "qsa qk fast L=512 qg=2 vs 0": false,
        "qsa qk fast L=512 qg=4 vs 0": false,
    ]

    /// Additional M5 Max whole-model calibrated pins (bit-checked before selection).
    /// Eliminates startup race flips across W=24..128 wide verify and rows=4 narrow MoE.
    /// Kill: `DARKBLOOM_QWEN4_S77_PINS=0`.
    private static let s77Calibrated: [String: Bool] = [
        // Wide PlaneHead direct scan (avoid falling back to 32-row slices).
        "plane head wide 64 direct vs 32-row slices": true,
        "plane head wide 96 direct vs 32-row slices": true,
        "plane head wide 128 direct vs 32-row slices": true,
        // Wide GDN deferred split (0.68-0.88x; losing W=128 split costs ~4.5 ms).
        "gdn wide split rows=24": true,
        "gdn wide split rows=32": true,
        "gdn wide split rows=64": true,
        "gdn wide split rows=96": true,
        "gdn wide split rows=104": true,
        "gdn wide split rows=128": true,
        // Wide grouped MoE tail (0.72-0.85x stock, 0.85-0.91x pkt_r4s2n8; avoid pkt_r4s1n8 flips).
        "wide grouped vs stock tail 24": true,
        "wide grouped vs stock tail 32": true,
        "wide grouped vs stock tail 64": true,
        "wide grouped vs stock tail 96": true,
        "wide grouped vs stock tail 104": true,
        "wide grouped vs stock tail 128": true,
        "wide grouped pkt_r4s2n8 vs incumbent tail 24": true,
        "wide grouped pkt_r4s2n8 vs incumbent tail 32": true,
        "wide grouped pkt_r4s2n8 vs incumbent tail 64": true,
        "wide grouped pkt_r4s2n8 vs incumbent tail 96": true,
        "wide grouped pkt_r4s2n8 vs incumbent tail 104": true,
        "wide grouped pkt_r4s2n8 vs incumbent tail 128": true,
        "wide grouped pkt_r4s1n8 vs incumbent tail 64": false,
        "wide grouped pkt_r4s1n8 vs incumbent tail 96": false,
        "wide grouped pkt_r4s1n8 vs incumbent tail 104": false,
        "wide grouped pkt_r4s1n8 vs incumbent tail 128": false,
        "wide grouped pkt_r4s4n8 vs incumbent tail 64": false,
        "wide grouped pkt_r4s4n8 vs incumbent tail 96": false,
        "wide grouped pkt_r4s4n8 vs incumbent tail 104": false,
        "wide grouped pkt_r4s4n8 vs incumbent tail 128": false,
        // Wide Q8 dense W=128 single-read + precomputed 8-col sums (-2 ms on submit_128).
        "wide Q8 128 2048x12352 single8_f32x": true,
        "wide Q8 128 2048x12352 single8_bf16": false,
        "wide Q8 128 2048x12352 stripe8": false,
        "wide Q8 128 2048x12352 stripe8_p2": false,
        "wide Q8 128 2048x12352 r8_t4_bf16 vs incumbent128": false,
        "wide Q8 128 2048x8192 single8_f32x": true,
        "wide Q8 128 2048x8192 single8_bf16": false,
        "wide Q8 128 2048x8192 stripe8": false,
        "wide Q8 128 2048x8192 stripe8_p2": false,
        "wide Q8 128 2048x8192 r8_t4_bf16 vs incumbent128": false,
        "wide Q8 128 4096x2048 single8_f32x": true,
        "wide Q8 128 4096x2048 single8_bf16": false,
        "wide Q8 128 4096x2048 stripe8": false,
        "wide Q8 128 4096x2048 stripe8_p2": false,
        "wide Q8 128 4096x2048 r8_t4_bf16 vs incumbent128": false,
        "wide Q8 sums128 2048x12352": true,
        "wide Q8 sums128 2048x8192": true,
        "wide Q8 sums128 4096x2048": true,
        "wide Q8 sums104 2048x12352": true,
        "wide Q8 sums104 2048x8192": true,
        "wide Q8 sums104 4096x2048": true,
        "wide Q8 sums96 2048x12352": true,
        "wide Q8 sums96 2048x8192": true,
        "wide Q8 sums96 4096x2048": true,
        "wide Q8 sums64 2048x12352": true,
        "wide Q8 sums64 2048x8192": true,
        "wide Q8 sums64 4096x2048": true,
        "wide Q8 sums32 2048x12352": true,
        "wide Q8 sums32 2048x8192": true,
        "wide Q8 sums32 4096x2048": true,
        "wide Q8 sums24 2048x12352": true,
        "wide Q8 sums24 2048x8192": true,
        // Narrow rows=4 MoE stability: avoid noisy flips that regress narrow_128 by ~4.5%.
        "expert front folded-lanes-prep-x vs folded-lanes rows=4": false,
        "expert front folded-lanes-prep-x vs folded-lanes-sums rows=4": false,
        "expert tail cold parallelR2+sb vs parallelR2 rows=4": false,
    ]

    /// Picks at 104 and 128 rows over 6 to 11 M5 Max loads. Most entries
    /// won (or lost) every load, the others all but one or two. The shared finish
    /// at 104 rows won 3 of 6 loads by its short race (0.969-1.009 around the
    /// 0.985 cutoff), and the 104-row decode was about 1 % faster in exactly those
    /// loads. Read after the bit comparison, like every pin.
    /// Kill: `DARKBLOOM_QWEN4_FRAGMENT_PINS=0`.
    private static let fragmentCalibrated: [String: Bool] = [
        // Shared-expert down: matrix fragments with the incumbent's fused finish.
        "shared fragments finish p1q4 vs incumbent tail 104": true,
        "shared fragments finish p2q2 vs incumbent tail 128": true,
        "shared fragments projection p1q4 vs incumbent tail 104": false,
        "shared fragments projection p2q2 vs incumbent tail 128": false,
        // Grouped routed front: interleaved coefficient table.
        "four gate/up coefficient pairs vs incumbent 104": true,
        "four gate/up coefficient pairs vs incumbent 128": true,
        // GDN rolling windows, first step.
        "gdn rolling rows=104 chunk=4 final=false": true,
        "gdn rolling rows=128 chunk=4 final=false": true,
        // Won 3 of 22 short races; forced on against off it was 0.28 % faster on a
        // whole 128-row decode (2+2 loads).
        "gdn paired rows=128": true,
        // The busy experts on the matrix units: forced on against off in whole decodes.
        "routed experts on the matrix units 104": true,
        "routed experts on the matrix units 128": true,
        // The same for their down projection. Replayed with each launch on its own layer's weights: 243 -> 220 us at 128
        // rows, 199 -> 193 at 104, against the packets with fractional codes.
        "routed down on the matrix units 104": true,
        "routed down on the matrix units 128": true,
        // Gate, up and activation of all routed experts in one launch: every check still runs, only the race is skipped.
        "routed front replay 104": true, "routed front replay 128": true,
        // Dense Q8 and KVI fragments: the default tile.
        "wide KVI fragments 104 p1q4": true,
        "wide KVI fragments 128 p2q2": true,
        "wide KVI fragments 128 p2q1": false,
        "wide Q8 104 2048x512 fragments p1q4": true,
        "wide Q8 104 2048x640 fragments p1q4": true,
        "wide Q8 128 2048x512 fragments p2q2": true,
        "wide Q8 128 2048x640 fragments p2q2": true,
        "wide Q8 128 2048x512 fragments p2q1": false,
        "wide Q8 128 2048x640 fragments p2q1": false,
        "wide Q8 sums104 2048x2048 fragments": true,
        "wide Q8 sums128 2048x2048 fragments": true,
        "wide Q8 sums104 2048x2048 fragments p1q2": false,
        "wide Q8 sums128 2048x2048 fragments p1q2": false,
    ]

    /// The remaining 24-, 104- and 128-row races, fixed as one set. Many of these
    /// kernels are within 2 % of each other, so six short pairs gave a different set
    /// per load and whole decodes moved by up to 1.4 %. The 24- and 104-row entries
    /// are the picks of one load, the 128-row entries those of another. Each set was
    /// forced in fresh loads and compared there (2+2 loads, whole decodes).
    /// Read after the bit comparison, like every pin.
    /// Kill: `DARKBLOOM_QWEN4_ROUND_PINS=0`.
    private static let roundCalibrated: [String: Bool] = [
        // The shared expert's tiles beside the routed front, 24 and 32 rows. The race runs four independent layers and can't show
        // that they fill the front's wait: forced on against off, a 24-row round took 0.4 ms less of 23.9 (1+1 loads).
        // One entry for each front that can lead when the tiles' turn comes.
        "wide32 front sep_route_sh4 vs fused": true,
        "wide32 front sep_route_sh4 vs sep_route": true,
        "wide32 front sep_route_sh4 vs sep_route_sums": true,
        "wide32 front sep_route_sh4 vs sep_route_shared8": true,
        "wide32 front sep_route_sh4 vs sep_route_sums_shared8": true,
        "compact grouped vs stock front 24": false,
        "folded router rows 104": true,
        "folded router rows 128": true,
        "folded router rows 24": false,
        "folded shared finish 104": false,
        "folded shared finish 128": false,
        "gdn opening pair rows=24": false,
        "gdn paired rows=104": false,
        "gdn paired rows=24": false,
        "gdn quad fold 24": true,
        "gdn rolling rows=104 chunk=8 final=false": false,
        "gdn rolling rows=104 chunk=8 final=true": false,
        "gdn rolling rows=128 chunk=8 final=false": false,
        "gdn rolling rows=128 chunk=8 final=true": true,
        "gdn rolling rows=24 chunk=4 final=false": true,
        "gdn rolling rows=24 chunk=8 final=false": true,
        "gdn rolling rows=24 chunk=8 final=true": false,
        "gdn rotated pair rows=104": true,
        "gdn rotated pair rows=128": false,
        "plane head wide 104 direct vs chunks": false,
        "plane head wide 104 scan n32_s4_four vs sg8": true,
        "plane head wide 104 scan n64_s4_four vs n32_s4_four": false,
        "plane head wide 128 scan n32_s4_four vs sg8": false,
        "plane head wide 128 scan n32_s8_four vs sg8": false,
        "plane head wide 128 scan n64_s4_four vs sg8": false,
        "plane head wide 24 scan n128_s4_simd vs n64_s2_simd": false,
        "plane head wide 24 scan n128_s8_simd vs n64_s4": false,
        "plane head wide 24 scan n64_s2_simd vs n64_s4": true,
        "plane head wide 24 scan n64_s4_simd vs n64_s4": false,
        "shared projection and reduction 104": false,
        "shared projection and reduction 128": false,
        "vector gate/up pairs vs incumbent 104": false,
        "vector gate/up pairs vs incumbent 128": false,
        "wide KVI 104 sg2": true,
        "wide KVI 104 sg26": false,
        "wide KVI 128 sg2": true,
        "wide KVI 128 sg32": true,
        "wide KVI 24 sg2": false,
        "wide KVI 24 sg6": false,
        "wide KVI sums 104 sg2": false,
        "wide KVI sums 104 sg26": false,
        "wide KVI sums 128 sg2": false,
        "wide KVI sums 128 sg32": false,
        "wide KVI sums 128 sg4": false,
        "wide KVI sums 128 sg8": false,
        "wide KVI sums 24 sg2": false,
        "wide KVI sums 24 sg6": false,
        "wide Q8 104 2048x12352 r8_t4_bf16 vs incumbent104": false,
        "wide Q8 104 2048x12352 single8_bf16": false,
        "wide Q8 104 2048x12352 single8_f32x": true,
        "wide Q8 104 2048x12352 stripe8": false,
        "wide Q8 104 2048x12352 wf_r4_t8_bf16 vs incumbent104": false,
        "wide Q8 104 2048x12352 wf_r4_t8_f32 vs incumbent104": false,
        "wide Q8 104 2048x128 narrow8": true,
        "wide Q8 104 2048x128 r4_t4_f32 vs incumbent104": false,
        "wide Q8 104 2048x128 wf_r4_t8_bf16 vs incumbent104": false,
        "wide Q8 104 2048x128 wf_r4_t8_f32 vs incumbent104": false,
        "wide Q8 104 2048x2048 r8_t4_bf16 vs incumbent104": false,
        "wide Q8 104 2048x2048 single8_bf16": false,
        "wide Q8 104 2048x2048 single8_f32x": true,
        "wide Q8 104 2048x2048 stripe8": true,
        "wide Q8 104 2048x2048 wf_r4_t8_bf16 vs incumbent104": false,
        "wide Q8 104 2048x2048 wf_r4_t8_f32 vs incumbent104": false,
        "wide Q8 104 2048x512 narrow8": false,
        "wide Q8 104 2048x512 r4_t4_f32 vs incumbent104": false,
        "wide Q8 104 2048x512 wf_r4_t8_bf16 vs incumbent104": false,
        "wide Q8 104 2048x512 wf_r4_t8_f32 vs incumbent104": false,
        "wide Q8 104 2048x640 narrow8": false,
        "wide Q8 104 2048x640 r4_t4_f32 vs incumbent104": false,
        "wide Q8 104 2048x640 wf_r4_t8_bf16 vs incumbent104": false,
        "wide Q8 104 2048x640 wf_r4_t8_f32 vs incumbent104": false,
        "wide Q8 104 2048x8192 r8_t4_bf16 vs incumbent104": false,
        "wide Q8 104 2048x8192 single8_bf16": false,
        "wide Q8 104 2048x8192 single8_f32x": true,
        "wide Q8 104 2048x8192 stripe8": false,
        "wide Q8 104 2048x8192 wf_r4_t8_bf16 vs incumbent104": false,
        "wide Q8 104 2048x8192 wf_r4_t8_f32 vs incumbent104": false,
        "wide Q8 104 4096x2048 r8_t4_bf16 vs incumbent104": true,
        "wide Q8 104 4096x2048 single8_bf16": false,
        "wide Q8 104 4096x2048 single8_f32x": true,
        "wide Q8 104 4096x2048 stripe8": true,
        "wide Q8 104 4096x2048 wf_r4_t8_bf16 vs incumbent104": false,
        "wide Q8 104 4096x2048 wf_r4_t8_f32 vs incumbent104": false,
        "wide Q8 128 2048x12352 wf_r4_t8_bf16 vs incumbent128": false,
        "wide Q8 128 2048x12352 wf_r4_t8_f32 vs incumbent128": false,
        "wide Q8 128 2048x128 narrow8": true,
        "wide Q8 128 2048x128 r4_t4_f32 vs incumbent128": true,
        "wide Q8 128 2048x128 wf_r4_t8_bf16 vs incumbent128": false,
        "wide Q8 128 2048x128 wf_r4_t8_f32 vs incumbent128": false,
        "wide Q8 128 2048x2048 r8_t4_bf16 vs incumbent128": false,
        "wide Q8 128 2048x2048 single8_bf16": false,
        "wide Q8 128 2048x2048 single8_f32x": true,
        "wide Q8 128 2048x2048 stripe8": true,
        "wide Q8 128 2048x2048 stripe8_p2": false,
        "wide Q8 128 2048x2048 wf_r4_t8_bf16 vs incumbent128": false,
        "wide Q8 128 2048x2048 wf_r4_t8_f32 vs incumbent128": false,
        "wide Q8 128 2048x512 narrow8": false,
        "wide Q8 128 2048x512 r4_t4_f32 vs incumbent128": false,
        "wide Q8 128 2048x512 wf_r4_t8_bf16 vs incumbent128": false,
        "wide Q8 128 2048x512 wf_r4_t8_f32 vs incumbent128": false,
        "wide Q8 128 2048x640 narrow8": false,
        "wide Q8 128 2048x640 r4_t4_f32 vs incumbent128": false,
        "wide Q8 128 2048x640 wf_r4_t8_bf16 vs incumbent128": false,
        "wide Q8 128 2048x640 wf_r4_t8_f32 vs incumbent128": false,
        "wide Q8 128 2048x8192 wf_r4_t8_bf16 vs incumbent128": false,
        "wide Q8 128 2048x8192 wf_r4_t8_f32 vs incumbent128": false,
        "wide Q8 128 4096x2048 wf_r4_t8_bf16 vs incumbent128": false,
        "wide Q8 128 4096x2048 wf_r4_t8_f32 vs incumbent128": false,
        "wide Q8 24 2048x12352 single8_bf16": true,
        "wide Q8 24 2048x12352 single8_f32x": false,
        "wide Q8 24 2048x12352 stripe8": false,
        "wide Q8 24 2048x128 narrow8": false,
        "wide Q8 24 2048x2048 single8_bf16": false,
        "wide Q8 24 2048x2048 single8_f32x": false,
        "wide Q8 24 2048x2048 stripe8": false,
        "wide Q8 24 2048x512 narrow8": false,
        "wide Q8 24 2048x640 narrow8": false,
        "wide Q8 24 2048x8192 single8_bf16": false,
        "wide Q8 24 2048x8192 single8_f32x": true,
        "wide Q8 24 2048x8192 stripe8": false,
        "wide Q8 24 4096x2048 single8_bf16": false,
        "wide Q8 24 4096x2048 single8_f32x": false,
        "wide Q8 24 4096x2048 stripe8": false,
        "wide Q8 sums104 2048x12352 affine tile": false,
        "wide Q8 sums104 2048x12352 expanded bytes": false,
        "wide Q8 sums104 2048x12352 four groups": false,
        "wide Q8 sums104 2048x12352 fragments": true,
        "wide Q8 sums104 2048x12352 mixed stripe": true,
        "wide Q8 sums104 2048x12352 row stripe": false,
        "wide Q8 sums104 2048x2048": true,
        "wide Q8 sums104 2048x2048 row stripe": false,
        "wide Q8 sums104 2048x8192 affine tile": false,
        "wide Q8 sums104 2048x8192 fragments": true,
        "wide Q8 sums104 2048x8192 mixed stripe": true,
        "wide Q8 sums104 2048x8192 row stripe": false,
        "wide Q8 sums104 4096x2048 8x4": false,
        "wide Q8 sums104 4096x2048 GDN native rows": true,
        "wide Q8 sums104 4096x2048 expanded bytes": false,
        "wide Q8 sums104 4096x2048 four groups": false,
        "wide Q8 sums104 4096x2048 fragments": true,
        "wide Q8 sums128 2048x12352 8x4": false,
        "wide Q8 sums128 2048x12352 affine tile": false,
        "wide Q8 sums128 2048x12352 expanded bytes": false,
        "wide Q8 sums128 2048x12352 fragments": true,
        "wide Q8 sums128 2048x12352 row stripe": true,
        "wide Q8 sums128 2048x2048": true,
        "wide Q8 sums128 2048x2048 8x4": false,
        "wide Q8 sums128 2048x2048 row stripe": true,
        "wide Q8 sums128 2048x8192 8x4": false,
        "wide Q8 sums128 2048x8192 affine tile": false,
        "wide Q8 sums128 2048x8192 fragments": true,
        "wide Q8 sums128 2048x8192 row stripe": true,
        "wide Q8 sums128 4096x2048 8x4": false,
        "wide Q8 sums128 4096x2048 GDN native rows": true,
        "wide Q8 sums128 4096x2048 expanded bytes": false,
        "wide Q8 sums128 4096x2048 fragments": true,
        "wide Q8 sums128 4096x2048 row stripe": false,
        "wide Q8 sums24 2048x12352 8x4": false,
        "wide Q8 sums24 2048x12352 affine tile": false,
        "wide Q8 sums24 2048x12352 fragments": true,
        "wide Q8 sums24 2048x12352 row stripe": false,
        "wide Q8 sums24 2048x2048": false,
        "wide Q8 sums24 2048x2048 8x4": false,
        "wide Q8 sums24 2048x2048 row stripe": false,
        "wide Q8 sums24 2048x8192 8x4": false,
        "wide Q8 sums24 2048x8192 affine tile": false,
        "wide Q8 sums24 2048x8192 fragments": true,
        "wide Q8 sums24 2048x8192 mixed stripe": false,
        "wide Q8 sums24 2048x8192 row stripe": false,
        "wide Q8 sums24 4096x2048": false,
        "wide Q8 sums24 4096x2048 8x4": true,
        "wide Q8 sums24 4096x2048 GDN native rows": true,
        "wide Q8 sums24 4096x2048 fragments": true,
        "wide QSA expanded 104": false,
        "wide QSA expanded 128": false,
        "wide QSA fragments 104": true,
        "wide QSA fragments 128": true,
        "wide front packet band sg16 rows 104": false,
        "wide front packet band sg16 rows 128": false,
        "wide front packet band sg8 rows 104": false,
        "wide front packet band sg8 rows 128": false,
        "wide front packet band sg8 rows 24": false,
        "wide front shared sum8 sg4 rows 104": false,
        "wide front shared sum8 sg4 rows 128": false,
        "wide front shared sum8 sg4 rows 24": false,
        "wide front shared sum8 sg8 rows 104": true,
        "wide front shared sum8 sg8 rows 128": true,
        "wide front shared sum8 sg8 rows 24": false,
        "wide grouped band_r2s4n16 vs incumbent tail 104": false,
        "wide grouped band_r2s4n16 vs incumbent tail 128": false,
        "wide grouped band_r2s4n8 vs incumbent tail 104": true,
        "wide grouped band_r2s4n8 vs incumbent tail 128": false,
        "wide grouped band_r2s4n8 vs incumbent tail 24": true,
        "wide grouped band_r4s2n8 vs incumbent tail 104": true,
        "wide grouped band_r4s2n8 vs incumbent tail 128": false,
        "wide grouped band_r4s2n8 vs incumbent tail 24": true,
        "wide grouped band_r4s4n8 vs incumbent tail 104": false,
        "wide grouped band_r4s4n8 vs incumbent tail 128": true,
        "wide grouped band_r4s4n8 vs incumbent tail 24": false,
        "wide grouped band_r4s8n8 vs incumbent tail 24": false,
        "wide grouped down fragments 104": true,
        "wide grouped down fragments 128": true,
        "wide grouped down fragments 24": false,
        "wide grouped gate/up fragments 104": true,
        "wide grouped gate/up fragments 128": true,
        "wide grouped gate/up fragments 24": false,
        "wide grouped pkt_r4s1n8 vs incumbent tail 24": false,
        "wide grouped pkt_r4s4n8 vs incumbent tail 24": false,
        "wide grouped rotated tail 104": false,
        "wide grouped rotated tail 128": true,
        // The race's made-up rows leave far more outputs undecided than the rows of a real window do, and forming those is what the sum pays for.
        "open outputs in the slot sum 104": true,
        "open outputs in the slot sum 128": true,
        "wide shared stream 104": false,
        "wide shared stream 128": false,
        "wide shared stream 24": false,
    ]

    /// The fixed choices from `f205f1dc` (bellum19) that go back to their race. `DARKBLOOM_QWEN4_QSA_KEYS_FIXED=0`: the key fragments;
    /// `DARKBLOOM_QWEN4_FRONT_DENSE_SHORT=0`: the coefficients of two and three rows.
    private static let unpinned: Set<String> = Set(
        (Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_QSA_KEYS_FIXED") ? [] : ["wide QSA accel 104 key fragments", "wide QSA accel 128 key fragments"])
            + (Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_DENSE_SHORT")
                ? [] : ["expert front sb20i vs dense rows=2 prep=none", "expert front sb20i vs dense rows=3 prep=none"]))

    static func preferAlternative(
        _ label: String, outputs: Int, timeGraphConstruction: Bool = true,
        trials customTrials: Int? = nil, cutoff: Double = 0.98,
        run: (Bool, Int) throws -> [MLXArray]
    ) throws -> Bool {
        if let force = forced.first(where: { label.hasPrefix($0.prefix) }) {
            FileHandle.standardError.write(
                Data("[qwen4-kernel-choice] \(label) forced \(force.pick ? "selected" : "original")\n".utf8))
            return force.pick
        }
        if let pinned = pins[label], !unpinned.contains(label) {
            FileHandle.standardError.write(
                Data("[qwen4-kernel-choice] \(label) pinned \(pinned ? "selected" : "original")\n".utf8))
            return pinned
        }
        let deep = deepTrials.first { label.hasPrefix($0.prefix) && label.hasSuffix($0.suffix) }
        let pairCount = max(
            customTrials.map { max(trials, min($0, 400)) } ?? trials, deep?.pairs ?? 0)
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
            + String(format: "%.4f", ratio) + (deep == nil ? "" : " pairs=\(pairCount)")
            + (chosen ? " selected\n" : " kept original\n")
        FileHandle.standardError.write(Data(message.utf8))
        return chosen
    }
}
