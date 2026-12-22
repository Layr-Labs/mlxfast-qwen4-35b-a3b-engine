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
			let loadOff = ["0", "false", "no", "off"].contains(
				Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LOAD_PINS"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
			)
			let filed = fragmentsOff ? rounds : rounds.merging(fragmentCalibrated) { _, new in new }
			// STEADY_PINS (866a0458) where LOAD_PINS (c1812df9) has no value; LOAD_PINS wins where both do.
			let all = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_STEADY_PINS") ? filed.merging(steadyCalibrated) { _, new in new } : filed
			return loadOff ? all : all.merging(loadCalibrated) { _, new in new }
		}
		var table = [String: Bool]()
		for entry in raw.split(separator: ";") {
			guard let at = entry.lastIndex(of: "=") else { continue }
			table[String(entry[..<at])] = entry[entry.index(after: at)...] == "1"
		}
		return table
	}()
	/// Choices that the noise of one short race at load could turn. `DARKBLOOM_QWEN4_STEADY_PINS=0`: raced. Read after the bit checks.
	private static let steadyCalibrated: [String: Bool] = [
		// The record's own. Switched from request to request inside one load, 3 and 4 rows of the first take 2.6 ms less of 619 (28 of 28 pairs).
		"HC window 4p rows=3": true,
		"HC window 4p rows=4": true,
		"paired routed down rows 24": false,
		"mtp fuse embed+inputs T=1": true,
		"index query norm+rope 0-tg fast vs baseline": true,
		// From `f209fc24` (Meganpark980320), about 300 loads: medians 0.973, 0.984, 0.993, 1.004, 1.007; 0.980 and 0.982; 0.982 and 0.972.
		"rotated fractional tail on uneven routes 104": true,
		"gdn paired store rows=128": true,
		"gdn paired store rows=24": true,
		"routed down tiles-first 104": false,
		"routed down tiles-first 128": false,
		"routed front unified nt64 104": true,
		"routed front unified nt64 128": true,
		"routed front unified nt32 104": false,
		"routed front unified nt32 128": false,
		"settled shared gate and up 104": true,
		"settled shared gate and up 128": true,
		// From `e682b63a` (bellum19), nine loads: the router at 128 rows 0.83, 2.09, 0.83; the fold split for 4 to 8 steps 0.92, once 2.20.
		"plane head wide 24 i4 vs i8": true,
		"gdn fold split k1-3/s4": true,
		"gdn fold split k4-8/s2": true,
		"gdn fold split k9-16/s2": true,
		"gdn quad fold 6": true,
		"settled router 104": true,
		"settled router 128": true,
		// Ours: the settled products against the launches before them, six to ten loads each, none lost; the query at 128 rows once 0.954 of 0.97.
		"settled GDN in 24": true,
		"settled GDN in 104": true,
		"settled GDN in 128": true,
		"settled query 24": true,
		"settled query 104": true,
		"settled query 128": true,
		"settled out 104": true,
		"settled out 128": true,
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
		// Three unrelated launches at once don't show what the smaller groups save at the barrier behind each mixer launch. Switched
		// from request to request inside one load, 3 and 4 rows this way take 2.6 ms less of 619 (28 of 28 pairs).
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
		// Median ratio 1.008 over 61 loads (0.972 to 1.042). A stray win keeps a packed bank of 5.6 GiB and gains nothing.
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
		// One tile a group hands the rescore a finer candidate set than eight, so the two draft
		// differently: about one narrow prompt in four then takes a round more or less. The race
		// kept eight tiles in 12 % of loads, in 32 % of loads without a pipeline cache.
		"draft Q4 rescore fused t1 vs t8 tail=true confidence=false k=16": true,
		"draft Q4 rescore fused t1 vs t8 tail=true confidence=true k=16": true,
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
		// One launch fewer each. The race evaluates three samples together, so it hardly sees the wait between two launches:
		// ratios of 0.98 and 0.977 around its line, won in half of 330 loads.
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
		// From `28eeea71`: gate, up and activation of all routed experts in one launch. Every check still runs, only the race is skipped.
		"routed front replay 104": true,
		"routed front replay 128": true,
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
		// From `b804bd2a` (akki-rock05): the race's rows are random, nearly every one with experts of its own, and the launch waits for memory; a copied
		// passage shares them. There, over 24 prompts with such a round, switched from prompt to prompt in one load: 0.27 ms less each.
		"wide32 front sep_route_sums_sh4 vs sep_route_sh4": false,
		"wide32 front sep_route_sh4_small vs sep_route_sh4": true,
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
		"plane head wide 104 turned vs i8": true,  // judged in whole rounds, where it wins; launched alone it loses
		"plane head wide 128 turned vs i8": true,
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
		// Medians over 299 to 310 loads on two machines, whose race noise alone turned the choice in 7 to 45 % of loads: 0.973, 0.984, 0.993;
		// the two orders of tiles and packets 1.004 and 1.007 over 132, won by noise in one load of four.
		"rotated fractional tail on uneven routes 104": true,
		"gdn paired store rows=128": true,
		"gdn paired store rows=24": true,
		"routed down tiles-first 104": false,
		"routed down tiles-first 128": false,
		// Of 300 loads the first won in 37 and the second in 20 of 213, at medians of 1.01 and 1.00 of the launches beside the older query. Then the
		// settled query of 24 rows, chosen after them, did not serve, or its keys did not. The third lost in 16, and without it there are no fragments.
		"wide QSA fragments 24": false,
		"wide QSA accel 24 key fragments": false,
		"wide QSA accel 24 keys": false,
		"wide KVI fragments 24 p3q1": true,
		// 0.980 and 0.982 over 155 loads, lost in 2 and 15. The tiles that close their own values need it; against it, 32 columns never won.
		"routed front unified nt64 104": true,
		"routed front unified nt64 128": true,
		"routed front unified nt32 104": false,
		"routed front unified nt32 128": false,
		// 0.982 and 0.972, faster in 20 loads of 20, the nearest to its cutoff of 0.993 at 0.988.
		"settled shared gate and up 104": true,
		"settled shared gate and up 128": true,
		"wide shared stream 104": false,
		"wide shared stream 128": false,
		"wide shared stream 24": false,
		// The recurrence's folds, after `e682b63a` (bellum19), who saw one of them lose a load at 2.2. Here they won 99 loads of 99, medians 0.931, 0.918,
		// 0.899, 0.910 and 0.795.
		"gdn fold split k1-3/s4": true,
		"gdn fold split k4-8/s2": true,
		"gdn fold split k9-16/s2": true,
		"gdn quad fold 6": true,
		"gdn quad fold 12": true,
		// Races whose noise turned the choice in 2 to 10 % of 99 loads: 0.898, 0.899, 0.932, 0.971, 0.971 and 1.030.
		"draft Q4 staged tail=true confidence=false vs stock": true,
		"draft Q4 staged tail=true confidence=true vs stock": true,
		"GDN prompt XOR T=512 lanes=ilp-k0-tg8 vs 8": true,
		"plane head v3 fp16+f16 rows=3": true,
		"rotated fractional tail on uneven routes 128": true,
		"expert tail cold parallelR2+sb20i vs parallelR2 rows=2": false,
		// 0.900 and 0.826, faster in 10 loads of 10.
		"settled router 104": true,
		"settled router 128": true,
	]

	/// So that one disturbed race at load can't leave a faster form out for the whole run. Read after the bit comparison, like every pin.
	/// Kill: `DARKBLOOM_QWEN4_LOAD_PINS=0`.
	private static let loadCalibrated: [String: Bool] = [
		// Below 0.90 in every load (35 to 104 each). The settled input and query need the accelerated plans; without its INT8 screen the head scans
		// with a slower one.
		"wide Q8 accel104 2048x12352": true, "wide Q8 accel128 2048x12352": true,
		"wide Q8 accel104 2048x8192": true, "wide Q8 accel128 2048x8192": true,
		"plane head wide 24 i8 vs fp4": true, "plane head wide 104 i8 vs fp4": true, "plane head wide 128 i8 vs fp4": true,
		"plane head wide 104 direct i8 vs chunks": true,
		"plane head pair8 nax vs 2x4": true,
		"prompt last layer 64 rows": true,
		"qsa prefill ascending topk vs topk+sort rows=512": true,
		// Faster in whole decodes, switched from request to request inside one load.
		"plane head wide 24 i4 vs i8": true,
		"plane head wide 104 i8 tiles8 vs sg8": true, "plane head wide 128 i8 tiles8 vs sg4": true, "plane head wide 128 i8 tiles8 vs sg8": true,
		"plane head wide 128 i8 tiles8 unrolled vs tiles8": false,
		// The pair on eight SIMD groups doesn't serve at 128 rows, the form before it stays.
		"gdn rotated sg8 pair rows=128": false,
		// One round of 128 rows, not 24 and 104. The race at load gives the head made-up rows, of which its screen leaves far more outputs open than
		// of a decode's: with columns left out it has read 1.01. A copied span took 47.5 ms in one round and 65.2 in two.
		"wide round 128 vs split": true,
	]

	/// The choice `label` has without a race, for a caller that takes its own times.
	static func fixed(_ label: String) -> Bool? {
		forced.first(where: { label.hasPrefix($0.prefix) })?.pick ?? pins[label]
	}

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
		if let pinned = pins[label] {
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
