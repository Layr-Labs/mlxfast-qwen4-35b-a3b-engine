// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Launch order of the dense 8-bit prompt projections, in bands of two columns
/// by default; `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=0` turns it off.
///
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=n` (1 to 1024): the threadgroups walk
///   all row tiles of n neighbouring 64-row weight blocks before the next n.
///   MLX walks every weight block of one row tile first, so the whole bank (9 to
///   27 MB) is gone through once per row tile. 0: today's path. 1024 is MLX's
///   order from this file's kernel (no bank has that many blocks), a control.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS`: which banks, a comma list of
///   `gdn_in`, `gdn_out`, `qsa_q`, `qsa_o`, `ple_key`, `ple_value`, `qsa_k`, `qsa_v` (default: all). `ple_key` and `ple_value` are
///   the per-layer embedding's projections; `DARKBLOOM_QWEN4_PREFILL_DENSE_PLE=0` leaves them on MLX's product. `qsa_k` and `qsa_v`
///   are the attention's keys and values: MLX takes two launches each there, the second behind a barrier, so the values' product ran
///   behind the query instead of beside it. `DARKBLOOM_QWEN4_PREFILL_DENSE_KV=0` leaves them on it.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BCF`: `0|off` keeps the 18.4 KiB staged
///   kernel; `auto` (default) bit-checks and cold-races bank-conflict-free
///   `r4_xor` 16 KiB (`DB=true`) and 8 KiB (`DB=false`) NAX kernels per bank
///   kind across distinct layers; `force16k` / `force8k` forces one variant
///   after bit verification.
///
/// Every bank is compared bit for bit with today's path at load, over the whole
/// 512-row window and over its two halves; a bank that differs, or whose launch
/// fails, keeps today's path.
enum Qwen4ExpPrefillDense {
	static let band: Int = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
			.trimmingCharacters(in: .whitespacesAndNewlines)
		return raw.flatMap { Int($0) }.flatMap { (0 ... 1024).contains($0) ? $0 : nil } ?? 2
	}()
	/// False with `BAND=0`: the only cost of the hooks then.
	static let active = band > 0

	/// Slice `final_hc` in MTP prefill to the last 64 rows (exact BM=64 NAX tile
	/// parity on row S-1 at 1/8th cost). Kill: `DARKBLOOM_QWEN4_PREFILL_FINAL_HC_TAIL=0`.
	static let finalHCTailEnabled: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_FINAL_HC_TAIL"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
		return !["0", "false", "off", "no"].contains(raw)
	}()

	private enum BCFMode { case off, auto, force16k, force8k }
	private static let bcfMode: BCFMode = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BCF"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
		if ["0", "false", "off", "no"].contains(raw) { return .off }
		if raw == "force16k" { return .force16k }
		if raw == "force8k" { return .force8k }
		return .auto
	}()

	/// Per-kind kernel variant: 0 = 18.4 KiB staged incumbent, 1 = 16 KiB BCF
	/// (`DB=true`, 82 GPR), 2 = 8 KiB BCF (`DB=false`, 76 GPR).
	private enum Variant: Int {
		case stock = 0, bcf16k = 1, bcf8k = 2
		var label: String { ["18k", "bcf16k", "bcf8k"][rawValue] }
	}

	enum Kind: Int, CaseIterable {
		case gdnIn, gdnOut, qsaQ, qsaO, pleKey, pleValue, qsaK, qsaV

		var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o", "ple_key", "ple_value", "qsa_k", "qsa_v"][rawValue] }
		var k: Int { [2048, 4096, 2048, 4096, 2048, 2048, 2048, 2048][rawValue] }
		var n: Int { [12352, 2048, 8192, 2048, 8192, 2048, 512, 512][rawValue] }
		/// The equal runs of K that MLX sums apart in fp32 and adds in a second launch: `qmm_nax_k_partitions` for 512 rows and 512
		/// columns. One run for the wider banks.
		var runs: Int { self == .qsaK || self == .qsaV ? 4 : 1 }
		/// Served by the launch over resident bf16 weights or not at all, so there is nothing to race.
		var residentOnly: Bool { rawValue >= Kind.pleKey.rawValue }
	}
	private static let kinds: Set<String> = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"]
			?? "gdn_in,gdn_out,qsa_q,qsa_o,ple_key,ple_value,qsa_k,qsa_v"
		let names = raw.lowercased().split(separator: ",").map {
			$0.trimmingCharacters(in: .whitespaces)
		}
		return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
	}()

	/// The whole window and its halves (`Qwen4ExpGDNPrefill`).
	private static let parts = [512, 256]

	private typealias Bank = (
		kind: Kind, bank: QuantizedLinear, variant: Variant, expanded: MLXArray?, panel: Panel?, outB: MLXArray?
	)
	private static let lock = NSLock()
	/// The bank object is kept with its entry, so its identity stays its own.
	nonisolated(unsafe) private static var table: [ObjectIdentifier: Bank] = [:]
	nonisolated(unsafe) private static var capturing = false
	nonisolated(unsafe) private static var captured: [Linear] = []

	private static func entry(for bank: AnyObject) -> Bank? {
		lock.withLock { table[ObjectIdentifier(bank)] }
	}

	// MARK: Hooks (called only when `active`)

	/// First statement of `Qwen4ExpAffineQMM.apply`. The DeltaNet
	/// out-projection of a part is MLX's split-K product there (other bits), so
	/// only its whole window is served here and the parts in `applyGDNOut`.
	static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
		if capturing {
			captured.append(linear)
			return nil
		}
		guard x.dtype == .bfloat16, x.ndim == 2 || (x.ndim == 3 && x.dim(0) == 1),
			x.dim(-2) >= 64, let e = entry(for: linear), x.dim(-1) == e.kind.k
		else { return nil }
		let rows = x.dim(-2)
		guard rows == 512 || (e.kind == .gdnIn && parts.contains(rows)) else { return nil }
		return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), variant: e.variant, expanded: e.expanded, panel: e.panel)
			.reshaped(Array(x.shape.dropLast()) + [e.kind.n])
	}

	/// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
	static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear, besideRecurrence: Bool, secondHalf: Bool) -> MLXArray? {
		guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
			x.dim(1) == e.kind.k, parts.contains(x.dim(0))
		else { return nil }
		if secondHalf, !besideRecurrence, x.dim(0) == 256, let order = e.outB, let w = e.expanded {
			return projectSecond(x, w, order)
		}
		return run(e.kind, e.bank, x, variant: e.variant, expanded: e.expanded, panel: e.panel,
			besideRecurrence: besideRecurrence)
	}

	// Only A's output projection overlaps B's recurrence. Give a threadgroup all
	// eight 32-row tiles of one column block there, retaining the K16 chain.
	private static let eightBesideRecurrence =
		delayZ

	private static let smallInputGroups =
		Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_INPUT_SG2"] == "1"

	/// `x` `[rows, K]` bf16 -> `[rows, N]`.
	private static func run(
		_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock,
		expanded: MLXArray? = nil, panel: Panel? = nil, besideRecurrence: Bool = false
	) -> MLXArray {
		let rows = x.dim(0)
		if let expanded {
			if let panel {
				let wide = besideRecurrence && eightBesideRecurrence && kind == .gdnOut && rows == 256 && panel == .rows64
				if wide, case let bytes = lock.withLock({ besideHeld }), bytes > 0 { return projectBeside(x, expanded, held: bytes) }
				return project(panel, kind, x, expanded, groups: wide ? 8 : panel.sg)
			}
			let sm = 32
			// Reduce rows per group on small input projections without changing K order.
			let small = smallInputGroups && kind == .gdnIn && rows <= 8 * sm
			let eight = besideRecurrence && eightBesideRecurrence && kind == .gdnOut && rows == 256
			let sg = eight ? 8 : (kind.k == 2048 && !small ? 4 : 2)
			if rows % (sm * sg) == 0 {
				if kind.runs > 1 {
					return directRuns(
						[x, expanded], template: [
							("T", x.dtype), ("K", kind.k), ("N", kind.n),
							("SM", sm), ("SN", 32), ("SG", sg), ("RUNS", kind.runs),
						], grid: (32 * sg * (kind.n / 32), rows / (sm * sg), 1),
						threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, kind.n]],
						outputDTypes: [x.dtype])[0]
				}
				if qsaBandsEnabled, kind == .qsaO || (kind == .qsaQ && !qsaWideBand) {
					return directBanded(
						[x, expanded], template: [
							("T", x.dtype), ("K", kind.k), ("N", kind.n),
							("SM", sm), ("SN", 32), ("SG", sg), ("BAND", kind == .qsaQ ? 2 : (qsaWideBand ? 8 : 4)),
						], grid: (32 * sg * (kind.n / 32), rows / (sm * sg), 1),
						threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, kind.n]],
						outputDTypes: [x.dtype])[0]
				}
				return direct(
					[x, expanded], template: [
						("T", x.dtype), ("K", kind.k), ("N", kind.n),
						("SM", sm), ("SN", 32), ("SG", sg),
					], grid: (32 * sg * (kind.n / 32), rows / (sm * sg), 1),
					threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, kind.n]],
					outputDTypes: [x.dtype])[0]
			}
		}
		if variant != .stock {
			return kernelBCF(
				[x, bank.weight, bank.scales, bank.biases!],
				template: [
					("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
					("DB", variant == .bcf16k),
				],
				grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
				threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
				outputDTypes: [x.dtype])[0]
		}
		return kernel(
			[x, bank.weight, bank.scales, bank.biases!],
			template: [
				("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
			],
			grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
			threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
			outputDTypes: [x.dtype])[0]
	}

	// MARK: Load

	static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention], ple: [Qwen4ExpPLELayer] = []) {
		guard active else { return }
		let start = DispatchTime.now().uptimeNanoseconds
		// The fused in-projection is private to its layer: a call of
		// `projectInputs` passes it through `apply`. Nothing is evaluated.
		var jobs = [(Kind, Linear)]()
		var inputs = [(Qwen35GatedDeltaNet, Linear)]()
		for layer in gdn {
			capturing = true
			captured = []
			_ = layer.projectInputs(
				MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
			capturing = false
			if captured.count == 1 {
				jobs.append((.gdnIn, captured[0]))
				inputs.append((layer, captured[0]))
			}
		}
		captured = []
		jobs += gdn.map { (.gdnOut, $0.outProj) }
		jobs += attention.map { (.qsaQ, $0.qProj) }
		jobs += attention.map { (.qsaO, $0.oProj) }
		if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_PLE") {
			jobs += ple.map { (.pleKey, $0.keyProj) }
			jobs += ple.map { (.pleValue, $0.valueProj) }
		}
		if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_KV") {
			jobs += attention.map { (.qsaK, $0.kProj) }
			jobs += attention.map { (.qsaV, $0.vProj) }
		}

		var next = [ObjectIdentifier: Bank]()
		var byKind = [Kind: [(Linear, QuantizedLinear)]]()
		var same = [Kind: Int]()
		var different = [Kind: Int]()
		for (kind, linear) in jobs where kinds.contains(kind.name) {
			guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
				q.weight.dim(1) * 4 == kind.k
			else { continue }
			byKind[kind, default: []].append((linear, q))
		}
		var chosenVariant = [Kind: Variant]()
		for kind in Kind.allCases {
			guard let list = byKind[kind], !list.isEmpty else { continue }
			if kind.residentOnly {
				for (linear, q) in list {
					if let expanded = predecode(kind, q, linear: linear) {
						next[ObjectIdentifier(linear)] = (kind, q, .stock, expanded, nil, nil)
						same[kind, default: 0] += 1
					} else {
						different[kind, default: 0] += 1
					}
				}
				continue
			}
			let picked = selectVariant(kind: kind, banks: list)
			chosenVariant[kind] = picked
			for (linear, q) in list {
				if verify(kind, linear, q, variant: picked) {
					let expanded = predecode(kind, q, linear: linear)
					next[ObjectIdentifier(linear)] = (kind, q, picked, expanded, nil, nil)
					same[kind, default: 0] += 1
				} else if picked != .stock, verify(kind, linear, q, variant: .stock) {
					next[ObjectIdentifier(linear)] = (kind, q, .stock, nil, nil, nil)
					same[kind, default: 0] += 1
				} else {
					different[kind, default: 0] += 1
				}
			}
			if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL") {
				let ids = list.map { ObjectIdentifier($0.0) }
				preparePanel(kind, ids: ids, table: &next)
			}
		}
		lock.withLock { table = next }
		preparePhases(inputs, banks: next)
		if delayZ { prepareDelayedZ(inputs, banks: next) }
		offerBesideHold(Array(next.values))
		let cached = next.values.filter { $0.expanded != nil }.count
		FileHandle.standardError.write(Data("[qwen4-prefill-dense] resident BF16 \(cached)/\(next.count)\n".utf8))
		let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
		let list = Kind.allCases.map { kind -> String in
			let bad = different[kind] ?? 0
			let v = chosenVariant[kind]?.label ?? "-"
			return "\(kind.name)[\(v)] \(same[kind] ?? 0) of \(jobs.filter { $0.0 == kind }.count)"
				+ (bad > 0 ? " (\(bad) DIFFERENT, stock)" : "")
		}
		FileHandle.standardError.write(
			Data(
				("[qwen4-prefill-dense] band \(band): "
					+ "bit-identical and served: " + list.joined(separator: ", ")
					+ String(format: "; %.0f ms\n", ms)).utf8))
	}

	/// Bit-checks and cold-races 16 KiB (`DB=true`) and 8 KiB (`DB=false`) BCF
	/// kernels against the 18.4 KiB staged incumbent across distinct layers.
	private static func selectVariant(
		kind: Kind, banks: [(Linear, QuantizedLinear)]
	) -> Variant {
		guard bcfMode != .off, let first = banks.first else { return .stock }
		let candidates: [Variant]
		switch bcfMode {
		case .off: return .stock
		case .force16k: candidates = [.bcf16k]
		case .force8k: candidates = [.bcf8k]
		case .auto: candidates = [.bcf16k, .bcf8k]
		}
		var verifiedCands: [Variant] = []
		for cand in candidates {
			if verify(kind, first.0, first.1, variant: cand) {
				verifiedCands.append(cand)
			}
		}
		guard !verifiedCands.isEmpty else { return .stock }
		if bcfMode == .force16k || bcfMode == .force8k {
			return verifiedCands[0]
		}
		// Cold-race across distinct layers (stride over up to 4 banks so 48 MB SLC stays cold).
		let raceCount = min(banks.count, kind.k * kind.n >= 16_000_000 ? 3 : 6)
		let raceBanks = (0 ..< raceCount).map { banks[$0 * banks.count / raceCount].1 }
		let x512 = MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8400 + kind.rawValue)))
			.asType(.bfloat16)
		eval(x512)
		var best: Variant = .stock
		var bestRatio = 1.0
		for cand in verifiedCands {
			let outcome = try? withError { error -> (Bool, Double) in
				let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
					let v: Variant = alt ? cand : .stock
					return raceBanks.map { run(kind, $0, x512, variant: v) }
				}
				try error.check()
				return r
			}
			if let (won, ratio) = outcome {
				FileHandle.standardError.write(
					Data(
						String(
							format: "[qwen4-prefill-dense-bcf] %@ %@ vs 18k: ratio=%.4f (%@)\n",
							kind.name, cand.label, ratio, won ? "faster" : "slower"
						).utf8))
				if won && ratio < bestRatio {
					best = cand
					bestRatio = ratio
				}
			}
		}
		return best
	}

	/// Today's path against this kernel, whole window and both parts.
	private static func verify(
		_ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, variant: Variant = .stock, expanded: MLXArray? = nil
	) -> Bool {
		(try? withError { error -> Bool in
			var want = [MLXArray]()
			var got = [MLXArray]()
			let h = 256
			for seed in 0 ..< 2 {
				let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
					* Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
				let stock = Qwen4ExpAffineQMM.apply(linear, flat.reshaped([1, 512, kind.k]))
					.reshaped([512, kind.n])
				want += [stock, stock]
				got += [
					run(kind, q, flat, variant: variant, expanded: expanded),
					concatenated(
						[
							run(kind, q, flat[..<h], variant: variant, expanded: expanded),
							run(kind, q, flat[h...], variant: variant, expanded: expanded),
						], axis: 0),
				]
			}
			try error.check()
			return try Qwen4ExpGDNPrefill.sameBits(got, want)
		}) ?? false
	}

	// Decode only immutable model weights. The same affine operation as
	// the staged loader produces one BF16 per byte. Keep the original
	// quantized bank and require bit equality on both full and half panels.
	private static func predecode(_ kind: Kind, _ q: QuantizedLinear, linear: Linear) -> MLXArray? {
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_RESIDENT"),
			let bias = q.biases, q.scales.dtype == .bfloat16, bias.dtype == .bfloat16,
			q.weight.dtype == .uint32, q.scales.size == kind.n * kind.k / 64,
			bias.size == q.scales.size,
			Memory.activeMemory + kind.n * kind.k * 2 + (16 << 30)
				< min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
		else { return nil }
		return try? withError { fault -> MLXArray? in
			let packed = expandBytes(
				[q.weight, q.scales, bias], template: [("T", DType.bfloat16)],
				grid: (kind.k * kind.n / 4, 1, 1), threadGroup: (256, 1, 1),
				outputShapes: [[kind.n, kind.k]], outputDTypes: [.bfloat16])[0]
			try checkedEval(packed)
			try fault.check()
			return verify(kind, linear, q, expanded: packed) ? packed : nil
		}
	}

	private static let expandBytes = MLXFast.metalKernel(
		name: "qwen4_prompt_decode_bytes", inputNames: ["w", "s", "b"], outputNames: ["d"],
		source: """
const uint i = thread_position_in_grid.x;
const float scale = float(s[i >> 4]), bias = float(b[i >> 4]);
const uchar4 bytes = as_type<uchar4>(w[i]);
for (int j = 0; j < 4; ++j) d[4u * i + j] = T(scale * float(bytes[j]) + bias);
""", header: "using namespace metal;\n", ensureRowContiguous: true)

	private static let directSource = """
using Frag=typename BaseNAXFrag::template dtype_frag_t<T>;
constexpr int BM=SM*SG;
const uint gy=threadgroup_position_in_grid.y, gx=threadgroup_position_in_grid.x;
const uint m0 = gy * BM + simdgroup_index_in_threadgroup * SM;
const uint n0 = gx * SN;
const short2 co = BaseNAXFrag::get_coord();
NAXTile<float, SM / 16, SN / 16> tile;
tile.clear();
#pragma clang loop unroll_count(4)
for (uint off=0; off<uint(K); off+=16u) {
  Frag a[SM/16];
  _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++) {
    _Pragma("clang loop unroll(full)") for(int v=0;v<2;v++){
      const uint base=(m0 + i*16u+uint(co.y)+v*8u)*K+off+uint(co.x);
      const vec<T,4> av=*(const device vec<T,4>*)(x+base);
      for(int t=0;t<4;t++)a[i][4*v+t]=av[t];
    }
  }
  _Pragma("clang loop unroll(full)") for(int j=0;j<SN/16;j+=2) {
    Frag b[2];
    _Pragma("clang loop unroll(full)") for(int l=0;l<2;l++)
    _Pragma("clang loop unroll(full)") for(int v=0;v<2;v++){
      const uint base=(n0 + (j+l)*16u+uint(co.y)+v*8u)*K+off+uint(co.x);
      const vec<T,4> bv=*(const device vec<T,4>*)(w+base);
      for(int t=0;t<4;t++)b[l][4*v+t]=bv[t];
    }
    _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++)
      BaseNAXFrag::mma(tile.frag_at(i,j),tile.frag_at(i,j+1),a[i], metal::bool_constant<false>{},b[0],b[1],metal::bool_constant<true>{});
  }
}
tile.store(y+m0*N+n0,N);
"""

	private static let direct = MLXFast.metalKernel(
		name: "qwen4_prompt_dense_direct", inputNames: ["x", "w"], outputNames: ["y"],
		source: directSource, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
		ensureRowContiguous: true)

	// The same tile with K in RUNS equal runs, each summed from zero and added in order: MLX's split product and its sum in one launch.
	// Without its two anchors in `directSource` it is that launch, whose bits differ, and the check at load keeps MLX's.
	private static let directRuns = MLXFast.metalKernel(
		name: "qwen4_prompt_dense_runs", inputNames: ["x", "w"], outputNames: ["y"],
		source: directSource.replacingOccurrences(of: """
tile.clear();
#pragma clang loop unroll_count(4)
for (uint off=0; off<uint(K); off+=16u) {
""", with: """
NAXTile<float, SM / 16, SN / 16> sum;
sum.clear();
for (uint run=0; run<uint(RUNS); run++) {
tile.clear();
#pragma clang loop unroll_count(4)
for (uint off=run*(uint(K)/RUNS); off<(run+1)*(uint(K)/RUNS); off+=16u) {
""").replacingOccurrences(of: "tile.store(y+m0*N+n0,N);", with: """
_Pragma("clang loop unroll(full)") for (int f=0; f<(SM/16)*(SN/16); f++) sum.val_frags[f] += tile.val_frags[f];
}
sum.store(y+m0*N+n0,N);
"""),
		header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
		ensureRowContiguous: true)

	// Preserve the flat BF16 weights and K loop. Only the order of output tiles changes:
	// column bands of BAND tiles, each covering every row tile (a bijection of the grid).
	// On by default for the QSA q (band 2) and o (band 4) projections;
	// `DARKBLOOM_QWEN4_PREFILL_QSA_BANDS=0` turns it off. Off as well when the tile-index
	// line is not in `directSource`.
	private static let bandAnchor = "const uint gy=threadgroup_position_in_grid.y, gx=threadgroup_position_in_grid.x;"
	/// The output in bands of 8 tiles, the query in no bands. `DARKBLOOM_QWEN4_PREFILL_QSA_BAND8=0`: bands of 4 and of 2, as before.
	private static let qsaWideBand = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_QSA_BAND8")
	private static let qsaBandsEnabled: Bool = {
		let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_QSA_BANDS"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
		if ["0", "off", "false", "no"].contains(r) { return false }
		guard directSource.components(separatedBy: bandAnchor).count == 2 else {
			FileHandle.standardError.write(Data("[qwen4-prefill-dense] qsa bands: tile index line not found, off\n".utf8))
			return false
		}
		return true
	}()
	private static let directBanded = MLXFast.metalKernel(
		name: "qwen4_prompt_dense_qsa_banded", inputNames: ["x", "w"], outputNames: ["y"],
		source: directSource.replacingOccurrences(of: bandAnchor, with: """
uint gx=threadgroup_position_in_grid.x, gy=threadgroup_position_in_grid.y;
if constexpr (BAND > 0) {
  const uint nx=threadgroups_per_grid.x, ny=threadgroups_per_grid.y;
  const uint idx=gy*nx+gx;
  const uint first=idx/(uint(BAND)*ny)*uint(BAND);
  const uint width=min(uint(BAND), nx-first);
  const uint rem=idx-first*ny;
  gx=first+rem%width;
  gy=rem/width;
}
"""),
		header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
		ensureRowContiguous: true)

	// Pack each 16x16 BF16 fragment in SIMD lane order. Keep only
	// one representation of a bank after the load-time comparison.
	// Banded (`BAND > 0`), multi-SG (`SG > 1`), and `SN = 64` variants reuse
	// the exact same interleaved layout and NAX K-order; disable with
	// `DARKBLOOM_QWEN4_DENSE_PANEL_BAND=0`.
	private static let panelBandEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL_BAND")
	/// The four large banks in this layout with the groups and bands their plain rows have, and 4 steps of K unrolled: with 16, as the
	/// raced forms had them, the same launch takes 1.5 to 3 times as long. Pinned after the bit check, no race: whole prompts are
	/// 0.128 ms (se 0.008) shorter. `DARKBLOOM_QWEN4_DENSE_PANEL_PINNED=0`: the raced forms, as before.
	private static let panelPinned = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL_PINNED")

	private enum Panel: Int, CaseIterable {
		case short, square, squareBand2, squareBand4, sg2Band2, wide64Band2, wide64Sg2Band2, tall64Band2
		case rows128, rows64, rows64Band8

		/// The served groups: 128 rows at K 2048, 64 at K 4096, attention's output in bands of 8 tiles.
		static func pinned(_ kind: Kind) -> Panel {
			if kind.k == 2048 { return .rows128 }
			return kind == .qsaO ? .rows64Band8 : .rows64
		}
		var isPinnedForm: Bool { self == .rows128 || self == .rows64 || self == .rows64Band8 }

		var sm: Int {
			switch self {
			case .short, .tall64Band2: 16
			default: 32
			}
		}
		var sn: Int {
			switch self {
			case .wide64Band2, .wide64Sg2Band2, .tall64Band2: 64
			default: 32
			}
		}
		var sg: Int {
			switch self {
			case .sg2Band2, .wide64Sg2Band2, .rows64, .rows64Band8: 2
			case .tall64Band2, .rows128: 4
			default: 1
			}
		}
		var band: Int {
			switch self {
			case .short, .square, .rows128, .rows64: 0
			case .squareBand4: 4
			case .rows64Band8: 8
			default: 2
			}
		}
		var isExtended: Bool { band > 0 }
		var rows: Int { sm * sg }
	}

	private static func interleave(_ kind: Kind, _ w: MLXArray) -> MLXArray {
		// lane = y[2], x[3], y[1:0], x[2]. The innermost eight
		// elements are the two four-element slices separated by y[3].
		contiguous(
			w.reshaped([kind.n / 16, 2, 2, 4, kind.k / 16, 2, 2, 4])
				.transposed(0, 4, 2, 5, 3, 6, 1, 7)
		).reshaped(kind.n, kind.k)
	}

	private static func project(
		_ panel: Panel, _ kind: Kind, _ x: MLXArray, _ w: MLXArray, groups: Int? = nil
	) -> MLXArray {
		let m = x.dim(0)
		let sg: Int = groups ?? panel.sg
		let bm = panel.sm * sg
		return Qwen4ExpPromptLayout.apply(m == 512 && kind == .qsaQ ? Qwen4ExpPromptLayout.query : nil, [x, w]) {
			directPanel(
				[x, w], template: [
					("T", x.dtype), ("K", kind.k), ("N", kind.n),
					("SM", panel.sm), ("SN", panel.sn), ("SG", sg), ("BAND", panel.band),
				], grid: (32 * sg * (kind.n / panel.sn), m / bm, 1),
				threadGroup: (32 * sg, 1, 1), outputShapes: [[m, kind.n]],
				outputDTypes: [x.dtype])
		}[0]
	}

	private static func agrees(
		_ panel: Panel, _ kind: Kind, _ x: MLXArray, _ bank: Bank, _ packed: MLXArray
	) throws -> Bool {
		guard let flat = bank.expanded else { return false }
		let rows = [x, x[..<256], x[256...]]
		var a = rows.map { project(panel, kind, $0, packed) }
		var b = rows.map { run(kind, bank.bank, $0, expanded: flat) }
		if panel == .rows64, kind == .gdnOut {
			a.append(project(panel, kind, rows[1], packed, groups: 8))
			b.append(b[1])
		}
		return try Qwen4ExpGDNPrefill.sameBits(a, b)
	}

	private static func choosePanel(
		_ kind: Kind, _ banks: [Bank]
	) -> Panel? {
		guard banks.count >= 3 else { return nil }
		let n = min(banks.count, kind.n >= 8192 ? 3 : 6)
		guard Memory.activeMemory + n * kind.k * kind.n * 2 + (16 << 30)
			< min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
		else { return nil }
		let sample = (0 ..< n).map { banks[$0 * banks.count / n] }
		let x = (0 ..< n).map {
			MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8570 + $0)))
				.asType(.bfloat16)
		}
		let packed = sample.compactMap { bank in bank.expanded.map { interleave(kind, $0) } }
		guard packed.count == n, (try? checkedEval(x + packed)) != nil else { return nil }
		var best: Panel?
		var limit = 0.985
		let candidates = Panel.allCases.filter {
			!$0.isPinnedForm && (!($0.isExtended) || panelBandEnabled) && kind.n % $0.sn == 0 && 256 % $0.rows == 0
		}
		// Check and time the read geometries on the current GPU.
		// The full panel and both half panels share a single layout.
		for panel in candidates {
			let result: Double? = try? withError { fault -> Double? in
				for i in 0 ..< n {
					if try !agrees(panel, kind, x[i], sample[i], packed[i]) { return nil }
				}
				try fault.check()
				let race = try Qwen4ExpHCPrefillNax.minRace(
					pairs: 10, warmup: 2, cutoff: limit
				) { alt in
					sample.indices.map { i in
						let b = sample[i]
						return alt ? project(panel, kind, x[i], packed[i])
							: run(kind, b.bank, x[i], expanded: b.expanded)
					}
				}
				try fault.check()
				guard race.won else { return nil }
				if kind == .gdnIn || kind == .gdnOut {
					let halves = x.map { $0[..<256] }
					let half = try Qwen4ExpHCPrefillNax.minRace(
						pairs: 8, warmup: 1, cutoff: 0.997
					) { alt in
						sample.indices.map { i in
							let b = sample[i]
							return alt ? project(panel, kind, halves[i], packed[i])
								: run(kind, b.bank, halves[i], expanded: b.expanded)
						}
					}
					try fault.check()
					guard half.won else { return nil }
				}
				return race.ratio
			}
			if let result, result < limit {
				best = panel
				limit = result
			}
		}
		return best
	}

	private static func preparePanel(
		_ kind: Kind, ids: [ObjectIdentifier], table: inout [ObjectIdentifier: Bank]
	) {
		func raced() -> Panel? { choosePanel(kind, ids.compactMap { table[$0] }.filter { $0.expanded != nil }) }
		let choice: Panel? = panelPinned ? Panel.pinned(kind) : raced()
		guard let picked = choice else { return }
		let order = kind == .gdnOut && picked == .rows64 && panelPinned && splitLastTiles ? secondOrder() : nil
		var served = 0, split = 0
		for (i, id) in ids.enumerated() {
			guard let bank = table[id], bank.panel == nil, let w = bank.expanded else { continue }
			let checked: MLXArray? = try? withError { fault -> MLXArray? in
				let packed = interleave(kind, w)
				let x = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8600 + i)))
					* Float(24)).asType(.bfloat16)
				let ok = try agrees(picked, kind, x, bank, packed)
				try fault.check()
				return ok ? packed : nil
			}
			// A bank with other bits keeps its plain rows and their launch.
			if let checked {
				var verified: MLXArray?
				if let order {
					let same = (try? withError { fault -> Bool in
						let x = MLXRandom.normal([256, kind.k], key: MLXRandom.key(UInt64(9700 + i))).asType(.bfloat16)
						let want = project(picked, kind, x, checked)
						let got = projectSecond(x, checked, order)
						let ok = try Qwen4ExpGDNPrefill.sameBits([want], [got])
						try fault.check()
						return ok
					}) ?? false
					if same { verified = order; split += 1 }
				}
				table[id] = (kind, bank.bank, bank.variant, checked, picked, verified)
				served += 1
			}
		}
		if order != nil {
			FileHandle.standardError.write(Data("[qwen4-prefill-dense] second output split tiles: \(split) of \(ids.count) banks\n".utf8))
		}
		let line: String = "[qwen4-prefill-dense] \(kind.name) in lane order (\(picked)): \(served) of \(ids.count) banks\n"
		FileHandle.standardError.write(Data(line.utf8))
	}

	private static let directPanelSource: String =
		panelPinned ? panelSource.replacingOccurrences(of: "unroll_count(16)", with: "unroll_count(4)") : panelSource
	private static let panelSource = """
using Frag=typename BaseNAXFrag::template dtype_frag_t<T>;
constexpr int BM=SM*SG;
uint gx=threadgroup_position_in_grid.x, gy=threadgroup_position_in_grid.y;
if constexpr (BAND > 0) {
  const uint nx=threadgroups_per_grid.x, ny=threadgroups_per_grid.y;
  const uint idx=gy*nx+gx;
  const uint first=idx/(uint(BAND)*ny)*uint(BAND);
  const uint width=min(uint(BAND), nx-first);
  const uint rem=idx-first*ny;
  gx=first+rem%width;
  gy=rem/width;
}
const uint m0 = gy * BM + simdgroup_index_in_threadgroup * SM;
const uint n0 = gx * SN;
const short2 co = BaseNAXFrag::get_coord();
\(rawPanelProduct)
"""

	private static let panelProduct = rawPanelProduct.replacingOccurrences(of: "unroll_count(16)", with: "unroll_count(4)")
	private static let rawPanelProduct = """
NAXTile<float, SM / 16, SN / 16> tile;
tile.clear();
#pragma clang loop unroll_count(16)
for (uint off=0; off<uint(K); off+=16u) {
  Frag a[SM/16];
  _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++) {
    _Pragma("clang loop unroll(full)") for(int v=0;v<2;v++){
      const uint base=(m0 + i*16u+uint(co.y)+v*8u)*K+off+uint(co.x);
      const vec<T,4> av=*(const device vec<T,4>*)(x+base);
      for(int t=0;t<4;t++)a[i][4*v+t]=av[t];
    }
  }
  _Pragma("clang loop unroll(full)") for(int j=0;j<SN/16;j+=2) {
    Frag b[2];
    const uint lane = thread_index_in_simdgroup;
    _Pragma("clang loop unroll(full)") for (int l=0; l<2; ++l) {
      const uint base=(n0+(j+l)*16u)*K+off*16u+lane*8u;
      const vec<T,8> bv=*(const device vec<T,8>*)(w+base);
      for (int t=0; t<8; ++t) b[l][t]=bv[t];
    }
    _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++)
      BaseNAXFrag::mma(tile.frag_at(i,j),tile.frag_at(i,j+1),a[i], metal::bool_constant<false>{},b[0],b[1],metal::bool_constant<true>{});
  }
}
tile.store(y+m0*N+n0,N);
"""

	private static let directPanel = MLXFast.metalKernel(
		name: "qwen4_prompt_dense_panel", inputNames: ["x", "w"], outputNames: ["y"],
		source: directPanelSource, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
		ensureRowContiguous: true)

	/// The first output beside the second half's recurrence, with threadgroup memory declared that no result reads: a core then holds fewer of
	/// its threadgroups. In bytes; 0 serves unless the rehearsal chooses another one.
	nonisolated(unsafe) private static var besideHeld = 0
	private static func projectBeside(_ x: MLXArray, _ w: MLXArray, held: Int) -> MLXArray {
		besidePanel(
			[x, w], template: [
				("T", x.dtype), ("K", 4096), ("N", 2048), ("SM", 32), ("SN", 32), ("SG", 8), ("BAND", 0), ("HELD", held / 4),
			], grid: (256 * 64, 1, 1), threadGroup: (256, 1, 1),
			outputShapes: [[256, 2048]], outputDTypes: [x.dtype])[0]
	}
	private static let besidePanel = MLXFast.metalKernel(
		name: "qwen4_prompt_dense_panel_beside_held", inputNames: ["x", "w"], outputNames: ["y"],
		source: heldText + directPanelSource, header: heldHeader, ensureRowContiguous: true)

	/// Offers the sizes that give the same bits on every bank to the rehearsal.
	private static func offerBesideHold(_ banks: [Bank]) {
		lock.withLock { besideHeld = 0 }
		let list = banks.filter { $0.kind == .gdnOut && $0.expanded != nil && $0.panel == .rows64 }
		guard Qwen4ExpRehearsal.enabled, eightBesideRecurrence, !list.isEmpty,
			list.count == banks.filter({ $0.kind == .gdnOut }).count
		else { return }
		let sizes = [0] + [24576, 31744].filter { bytes in
			let same = try? withError { fault -> Bool in
				for (i, bank) in list.enumerated() {
					let x = MLXRandom.normal([256, Kind.gdnOut.k], key: MLXRandom.key(UInt64(9900 + i))).asType(.bfloat16)
					let want = project(.rows64, .gdnOut, x, bank.expanded!, groups: 8)
					guard try Qwen4ExpGDNPrefill.sameBits([projectBeside(x, bank.expanded!, held: bytes)], [want]) else { return false }
				}
				try fault.check()
				return true
			}
			return same == true
		}
		FileHandle.standardError.write(Data("[qwen4-prefill-dense] first output with memory held: \(sizes.dropFirst()) bytes bit-identical on \(list.count) banks\n".utf8))
		Qwen4ExpRehearsal.offer("first output beside the recurrence, threadgroup memory", on: .prompt, sizes.map { $0 == 0 ? "none" : "\($0 / 1024) KB" }, ordered: true) { i in
			lock.withLock { besideHeld = sizes[i] }
		}
	}

	/// Only the second output runs alone. Keep 240 tiles whole and give the last 16 to two
	/// groups each. Their 16-row fragments have the same K loop and the same final store.
	private static let splitLastTiles = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_OUT_B_SPLIT")

	/// High bits name a 64 by 32 tile. Low bits select the whole tile, its first or second half,
	/// or a gap. After 224 full tiles, interleave the remaining tiles in groups of eight.
	private static func secondOrder() -> MLXArray {
		var order = (0 ..< 224).map { UInt32(4 * $0) }
		for band in 0 ..< 8 {
			if band < 4 {
				for i in 0 ..< 4 { order.append(UInt32(4 * (224 + 4 * band + i))) }
			} else if band > 4 {
				order += [3, 3, 3, 3]
			}
			for i in 0 ..< 2 {
				let tile = UInt32(4 * (240 + 2 * band + i))
				order += [tile + 1, tile + 2]
			}
		}
		return MLXArray(order)
	}

	private static func projectSecond(_ x: MLXArray, _ w: MLXArray, _ order: MLXArray) -> MLXArray {
		secondPanel(
			[x, w, order], template: [
				("T", x.dtype), ("K", 4096), ("N", 2048), ("SM", 32), ("SN", 32), ("SG", 2),
			], grid: (order.size * 64, 1, 1), threadGroup: (64, 1, 1),
			outputShapes: [[256, 2048]], outputDTypes: [x.dtype])[0]
	}

	private static let secondPanel = MLXFast.metalKernel(
		name: "qwen4_prompt_dense_panel_second", inputNames: ["x", "w", "order"], outputNames: ["y"],
		source: secondPanelSource, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
		ensureRowContiguous: true)

	private static let secondPanelSource = """
using Frag=typename BaseNAXFrag::template dtype_frag_t<T>;
constexpr int BM=SM*SG;
const uint entry = order[threadgroup_position_in_grid.x], kind = entry & 3u;
if (kind == 3u) return;
const uint gx = (entry >> 2u) % (N / SN), gy = (entry >> 2u) / (N / SN);
const uint n0 = gx * SN;
const short2 co = BaseNAXFrag::get_coord();
if (kind == 0u) {
  const uint m0 = gy * BM + simdgroup_index_in_threadgroup * SM;
  \(panelProduct)
} else {
  const uint m0 = gy * BM + (kind - 1u) * (BM / 2) + simdgroup_index_in_threadgroup * (SM / 2);
  \(panelProduct.replacingOccurrences(of: "SM", with: "(SM/2)"))
}
"""

	// The first projection has 8192 QKV, 1024 Z, 64 BA. In the middle,
	// B takes 8192 QKV, 2048 Z and 64 BA, with A's final 3072 Z before BA.
	// B's remaining 2048 Z run beside its recurrence and A's output.
	static let delayZ = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_DELAY_Z")
	/// The middle launch computes the first 1536 of B's 4096 z columns. The last launch computes the remaining 2560.
	/// `DARKBLOOM_QWEN4_GDN_DELAY_Z_BORDER`: 2048 for the original split, 1536 as in 0bb7ee1c.
	static let delayedBorder: Int = {
		let columns = Int(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_DELAY_Z_BORDER"] ?? "") ?? 1536
		return columns > 1024 && columns < 4096 && columns % 128 == 0 ? columns : 2048
	}()
	/// How many of A's 4096 Z the first launch makes, which runs beside nothing; the middle one makes the rest beside A's recurrence.
	/// `DARKBLOOM_QWEN4_GDN_DELAY_Z_FIRST`: that number, a multiple of 32 up to 1024. 704, as built, is from submission
	/// cb73d714-09bb-44fd-a247-c022137e1db1 (patternrecognition9-del).
	static let delayedFirst: Int = {
		let columns = Int(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_DELAY_Z_FIRST"] ?? "") ?? 704
		return columns >= 32 && columns <= 1024 && columns % 32 == 0 ? columns : 1024
	}()
	/// The columns of the three launches.
	static let delayedWidths: [Int] = [8256 + delayedFirst, 12352 + delayedBorder - delayedFirst, 4096 - delayedBorder]
	// The columns of all three launches begin at a multiple of 32, and the lane order moves values within 16 of them only.
	private static func delayedColumns(_ source: String) -> String {
		var text: String = source.replacingOccurrences(of: "const uint n0 = gx * SN;", with: """
			const uint col = gx * SN;
			const bool az = PHASE == 1 && col >= \(8192 + delayedBorder)u && col < \(12288 + delayedBorder - delayedFirst)u;
			const uint n0 = PHASE == 2 ? col + \(8192 + delayedBorder)u
				: col >= N - 64u ? col + 12352u - N : az ? col - \(delayedBorder - delayedFirst)u : col;
			const uint offx = PHASE == 0 || az ? 0u : 256u * K;
			""")
		text = text.replacingOccurrences(of: "(x+base)", with: "(x+offx+base)")
		return text.replacingOccurrences(of: "m0*N+n0,N", with: "m0*N+col,N")
	}
	private static let delayedKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_delayed_z", inputNames: ["x", "w"], outputNames: ["y"],
		source: delayedColumns(directSource), header: splitHeader, ensureRowContiguous: true)
	private static let delayedLaneKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_delayed_z_lanes", inputNames: ["x", "w"], outputNames: ["y"],
		source: delayedColumns(directPanelSource), header: splitHeader, ensureRowContiguous: true)

	// The second launch with threadgroup memory declared, so that a core holds fewer of its threadgroups at a time beside the recurrence.
	// No result reads that memory. `DARKBLOOM_QWEN4_GDN_DELAY_Z_HOLD`: its bytes, 0 for none. 28,672 with the border at 2048: 0.26 to
	// 0.32 ms a prompt less inside one load than 22,912; the border at 1280 does not add to it.
	private static let heldText: String = """
threadgroup volatile uint held[HELD];
if (thread_index_in_threadgroup == 0u) { const uint at = threadgroup_position_in_grid.x % uint(HELD); held[at] = threadgroup_position_in_grid.y; (void)held[at]; }

"""
	// The library's text with its loop over a tile's parts inlined, so that no function call stays in the launches that hold memory.
	static let heldHeader: String = splitHeader.replacingOccurrences(
		of: "constexpr void const_for_loop(F f) {", with: "[[clang::always_inline]] constexpr void const_for_loop(F f) {")
	private static let heldKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_delayed_z_held", inputNames: ["x", "w"], outputNames: ["y"],
		source: heldText + delayedColumns(directSource), header: heldHeader, ensureRowContiguous: true)
	private static let heldLaneKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_delayed_z_lanes_held", inputNames: ["x", "w"], outputNames: ["y"],
		source: heldText + delayedColumns(directPanelSource), header: heldHeader, ensureRowContiguous: true)

	// From 0bb7ee1c (Meganpark980320). The three launches with the addresses of a tile's rows and columns worked out once, before its loop, not in every step.
	// The products and their order are the same. `DARKBLOOM_QWEN4_GDN_DELAY_Z_NEAR=0`: disable.
	static let nearZ: Bool = panelPinned && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_DELAY_Z_NEAR"] != "0"
	private static let nearLoop: String = """
const uint lane = thread_index_in_simdgroup;
const device vec<T, 4>* rows[SM / 16][2];
const device vec<T, 8>* bank[SN / 16];
_Pragma("clang loop unroll(full)") for (int i = 0; i < SM / 16; i++) _Pragma("clang loop unroll(full)") for (int v = 0; v < 2; v++)
  rows[i][v] = (const device vec<T, 4>*)(x + offx + (m0 + i * 16u + uint(co.y) + v * 8u) * K + uint(co.x));
_Pragma("clang loop unroll(full)") for (int l = 0; l < SN / 16; l++) bank[l] = (const device vec<T, 8>*)(w + (n0 + l * 16u) * K + lane * 8u);
#pragma clang loop unroll_count(4)
for (uint off = 0; off < uint(K); off += 16u) {
  vec<T, 4> xv[SM / 16][2];
  vec<T, 8> wv[SN / 16];
  _Pragma("clang loop unroll(full)") for (int i = 0; i < SM / 16; i++) _Pragma("clang loop unroll(full)") for (int v = 0; v < 2; v++) xv[i][v] = rows[i][v][off / 4u];
  _Pragma("clang loop unroll(full)") for (int l = 0; l < SN / 16; l++) wv[l] = bank[l][off * 2u];
  _Pragma("clang loop unroll(full)") for (int j = 0; j < SN / 16; j += 2) {
    Frag b[2];
    _Pragma("clang loop unroll(full)") for (int l = 0; l < 2; ++l) for (int t = 0; t < 8; ++t) b[l][t] = wv[j + l][t];
    _Pragma("clang loop unroll(full)") for (int i = 0; i < SM / 16; i++) {
      Frag a;
      _Pragma("clang loop unroll(full)") for (int v = 0; v < 2; v++) for (int t = 0; t < 4; t++) a[4 * v + t] = xv[i][v][t];
      BaseNAXFrag::mma(tile.frag_at(i, j), tile.frag_at(i, j + 1), a, metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
    }
  }
}

"""
	private static func near(_ source: String) -> String {
		let start: Range<String.Index>? = source.range(of: "#pragma clang loop unroll_count(4)\nfor (uint off=0;")
		let end: Range<String.Index>? = source.range(of: "tile.store(")
		guard let start, let end, start.lowerBound < end.lowerBound else { return source }
		return source.replacingCharacters(in: start.lowerBound ..< end.lowerBound, with: nearLoop)
	}
	private static let nearLaneKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_delayed_z_lanes_near", inputNames: ["x", "w"], outputNames: ["y"],
		source: near(delayedColumns(directPanelSource)), header: splitHeader, ensureRowContiguous: true)
	private static let nearHeldKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_delayed_z_lanes_near_held", inputNames: ["x", "w"], outputNames: ["y"],
		source: heldText + near(delayedColumns(directPanelSource)), header: heldHeader, ensureRowContiguous: true)

	// The first launch dealt evenly. The GPU hands its four clusters of ten cores eight neighbouring threadgroups in turn, and the launch's 560 are 70
	// such runs: two clusters get 144, two 136, and the busiest core 15 where 14 would do. The first 544 stay as they are, the last 16 go four to a cluster,
	// with 12 empty places between them. No tile is cut, so the reads, the products and their order are those of `near`. Serves after its bit check in
	// every layer, a planted fault, if whole prompts are faster with it (`offerDealt`). `DARKBLOOM_QWEN4_GDN_DELAY_Z_DEAL=0`: not tried.
	private static let dealFirst: Bool = nearZ && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_DELAY_Z_DEAL")
	private static let dealtPlaces: String = """
constexpr uint Across = uint(N / SN), All = 2u * Across, Whole = All / 32u * 32u, Each = (All - Whole) / 4u;
static_assert(Each > 0u && All == Whole + 4u * Each, "an even rest");
uint tile_at = threadgroup_position_in_grid.x;
if (tile_at >= Whole) {
  const uint rest = tile_at - Whole;
  if (rest % 8u >= Each) return;
  tile_at = Whole + (WRONG ? 0u : rest / 8u * Each) + rest % 8u;
}
uint gx = tile_at % Across, gy = tile_at / Across;
"""
	private static let dealtKernel: MLXFast.MLXFastKernel? = {
		let source: String = near(delayedColumns(directPanelSource))
		let places: String = "uint gx=threadgroup_position_in_grid.x, gy=threadgroup_position_in_grid.y;"
		guard source.components(separatedBy: places).count == 2 else { return nil }
		return MLXFast.metalKernel(
			name: "qwen4_gdn_delayed_z_lanes_near_dealt", inputNames: ["x", "w"], outputNames: ["y"],
			source: source.replacingOccurrences(of: places, with: dealtPlaces), header: splitHeader, ensureRowContiguous: true)
	}()

	struct DelayedZ {
		let w: MLXArray
		/// The bank is in the lane order of `Panel`.
		let lanes: Bool
		static let heldBytes: Int = {
			let bytes = Int(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_DELAY_Z_HOLD"] ?? "") ?? 28672
			return bytes >= 16 && bytes <= 32768 && bytes % 16 == 0 ? bytes : 0
		}()
		/// Written while the model loads: every layer's product came out the same.
		nonisolated(unsafe) fileprivate(set) static var heldServes = false
		/// The same for the launches of `nearLoop`, all three in every layer.
		nonisolated(unsafe) fileprivate(set) static var nearServes = false
		private static func launch(_ kernel: MLXFast.MLXFastKernel, _ phase: Int, held: Int = 0) -> MLXFast.MLXFastKernel.Launch {
			let n: Int = delayedWidths[phase]
			let more: [(String, any KernelTemplateArg)] = held == 0 ? [] : [("HELD", held / 4)]
			return kernel.prepare(
				template: [
					("T", DType.bfloat16), ("K", 2048), ("N", n), ("PHASE", phase),
					("SM", 32), ("SN", 32), ("SG", 4), ("BAND", 0),
				] + more, grid: (4 * n, 2, 1), threadGroup: (128, 1, 1),
				outputShapes: [[1, 256, n]], outputDTypes: [.bfloat16])
		}
		nonisolated(unsafe) private static let plain: [MLXFast.MLXFastKernel.Launch] = (0 ..< 3).map { launch(delayedKernel, $0) }
		nonisolated(unsafe) private static let laned: [MLXFast.MLXFastKernel.Launch] = (0 ..< 3).map { launch(delayedLaneKernel, $0) }
		nonisolated(unsafe) private static let plainHeld: MLXFast.MLXFastKernel.Launch = launch(heldKernel, 1, held: heldBytes)
		nonisolated(unsafe) private static let lanedHeld: MLXFast.MLXFastKernel.Launch = launch(heldLaneKernel, 1, held: heldBytes)

		nonisolated(unsafe) private static let near: [MLXFast.MLXFastKernel.Launch] = (0 ..< 3).map { phase in
			let held: Bool = phase == 1 && heldBytes > 0
			return launch(held ? nearHeldKernel : nearLaneKernel, phase, held: held ? heldBytes : 0)
		}

		/// `dealtKernel` serves: the rehearsal's choice.
		nonisolated(unsafe) static var dealtServes = false
		/// nil: off, or the launch's threadgroups are dealt evenly as they are or leave a rest that four clusters cannot share. `wrong`: a planted fault,
		/// all four runs of the rest on the first one's tiles.
		private static func dealtLaunch(wrong: Bool) -> MLXFast.MLXFastKernel.Launch? {
			let n: Int = delayedWidths[0]
			let groups: Int = n / 32 * 2
			let rest: Int = groups % 32
			guard dealFirst, rest != 0, rest % 4 == 0, let kernel = dealtKernel else { return nil }
			let places: Int = groups - rest + 24 + rest / 4
			return kernel.prepare(
				template: [
					("T", DType.bfloat16), ("K", 2048), ("N", n), ("PHASE", 0),
					("SM", 32), ("SN", 32), ("SG", 4), ("BAND", 0), ("WRONG", wrong),
				], grid: (128 * places, 1, 1), threadGroup: (128, 1, 1),
				outputShapes: [[1, 256, n]], outputDTypes: [.bfloat16])
		}
		nonisolated(unsafe) private static let dealtFirst: MLXFast.MLXFastKernel.Launch? = dealtLaunch(wrong: false)
		/// The first launch dealt evenly.
		func dealt(_ x: MLXArray) -> MLXArray? { Self.dealtFirst.map { $0([x, w])[0] } }
		/// The comparison sees a launch that leaves tiles out. The product that ought to come is alive beside it, so no array of it can be handed out again.
		func dealtFaultSeen() throws -> Bool {
			guard let launch = Self.dealtLaunch(wrong: true) else { return false }
			let x: MLXArray = MLXRandom.normal([1, 512, 2048], key: MLXRandom.key(8069)).asType(.bfloat16)
			let want: MLXArray = near(x, 0)
			let got: MLXArray = launch([x, w])[0]
			try checkedEval([want, got])
			return try !Qwen4ExpGDNPrefill.sameBits([got], [want])
		}

		func project(_ x: MLXArray, _ phase: Int) -> MLXArray {
			if phase == 0, lanes, Self.dealtServes, let y = dealt(x) { return y }
			if lanes, Self.nearServes { return near(x, phase) }
			if phase == 1, Self.heldServes { return held(x) }
			let calls: [MLXFast.MLXFastKernel.Launch] = lanes ? Self.laned : Self.plain
			return calls[phase]([x, w])[0]
		}
		func near(_ x: MLXArray, _ phase: Int) -> MLXArray { Self.near[phase]([x, w])[0] }
		/// The second launch in its other form.
		func held(_ x: MLXArray) -> MLXArray {
			let call: MLXFast.MLXFastKernel.Launch = lanes ? Self.lanedHeld : Self.plainHeld
			return call([x, w])[0]
		}
	}

	/// The dealt launch gave the same bits in every layer and its planted fault was seen.
	nonisolated(unsafe) private static var dealtPassed = false
	static func offerDealt() {
		guard dealtPassed else { return }
		Qwen4ExpRehearsal.offer("recurrence's first input launch", on: .prompt, ["as it comes", "in even shares"]) { DelayedZ.dealtServes = $0 == 1 }
	}
	nonisolated(unsafe) private static var delayedBanks = [ObjectIdentifier: (Qwen35GatedDeltaNet, DelayedZ)]()

	static func delayedZ(_ layer: Qwen35GatedDeltaNet) -> DelayedZ? {
		lock.withLock { delayedBanks[ObjectIdentifier(layer)]?.1 }
	}

	private static func prepareDelayedZ(_ inputs: [(Qwen35GatedDeltaNet, Linear)], banks: [ObjectIdentifier: Bank]) {
		var ready = [ObjectIdentifier: (Qwen35GatedDeltaNet, DelayedZ)]()
		defer { lock.withLock { delayedBanks = ready } }
		DelayedZ.heldServes = false
		DelayedZ.nearServes = false
		DelayedZ.dealtServes = false
		dealtPassed = false
		var equal = 0, nearEqual = 0, dealtEqual = 0
		for (i, pair) in inputs.enumerated() {
			let (layer, linear) = pair
			guard layer.keyDim == 2048, layer.valueDim == 4096, layer.numVHeads == 32, layer.headVDim == 128,
				let bank = banks[ObjectIdentifier(linear)], bank.kind == .gdnIn,
				let w = bank.expanded, w.dtype == .bfloat16, w.shape == [12352, 2048]
			else { continue }
			let plan = DelayedZ(w: w, lanes: bank.panel != nil)
			let ok = try? withError { fault -> Bool in
				let x = MLXRandom.normal([1, 512, 2048], key: MLXRandom.key(UInt64(8070 + i))).asType(.bfloat16)
				let want = layer.projectInputs(x, B: 1, S: 512)
				let a = plan.project(x, 0), b = plan.project(x, 1), c = plan.project(x, 2)
				let qkv = concatenated([a[0..., 0..., ..<8192], b[0..., 0..., ..<8192]], axis: 1)
				let end = 8192 + delayedBorder, gates = delayedWidths[1] - 64, first = delayedWidths[0] - 64
				let za = concatenated([a[0..., 0..., 8192..<first], b[0..., 0..., end..<gates]], axis: 2)
				let zb = concatenated([b[0..., 0..., 8192..<end], c], axis: 2)
				let z = concatenated([za, zb], axis: 1).reshaped(1, 512, 32, 128)
				let ba = concatenated([a[0..., 0..., first...], b[0..., 0..., gates...]], axis: 1)
				let got = [qkv, z, ba[0..., 0..., ..<32], ba[0..., 0..., 32...]]
				let ref = [want.qkv, want.z, want.b, want.a]
				guard try Qwen4ExpGDNPrefill.sameBits(got, ref) else { return false }
				if DelayedZ.heldBytes > 0, try Qwen4ExpGDNPrefill.sameBits([plan.held(x)], [b]) { equal += 1 }
				if nearZ, plan.lanes, try Qwen4ExpGDNPrefill.sameBits((0 ..< 3).map { plan.near(x, $0) }, [a, b, c]) { nearEqual += 1 }
				if dealFirst, plan.lanes, let y = plan.dealt(x), try Qwen4ExpGDNPrefill.sameBits([y], [a]) { dealtEqual += 1 }
				try fault.check()
				return true
			}
			if ok == true { ready[ObjectIdentifier(layer)] = (layer, plan) }
		}
		if DelayedZ.heldBytes > 0 {
			DelayedZ.heldServes = !inputs.isEmpty && equal == inputs.count && ready.count == inputs.count
			let verdict: String = DelayedZ.heldServes ? "same bits in \(equal) layers, served" : "same bits in \(equal) of \(inputs.count) layers, off"
			FileHandle.standardError.write(Data("[qwen4-gdn-delay-z] the second launch with \(DelayedZ.heldBytes) bytes held: \(verdict)\n".utf8))
		}
		if nearZ {
			DelayedZ.nearServes = !inputs.isEmpty && nearEqual == inputs.count && ready.count == inputs.count
			let verdict: String = DelayedZ.nearServes ? "served" : "off"
			FileHandle.standardError.write(Data("[qwen4-gdn-delay-z] addresses once a tile: same bits in \(nearEqual) of \(inputs.count) layers, \(verdict)\n".utf8))
		}
		if dealFirst {
			let layers: [(Qwen35GatedDeltaNet, DelayedZ)] = inputs.compactMap { ready[ObjectIdentifier($0.0)] }
			let same: Bool = DelayedZ.nearServes && dealtEqual == inputs.count && layers.count == inputs.count
			let seen: Bool = same && ((try? withError { fault -> Bool in
				let seen: Bool = try layers[0].1.dealtFaultSeen()
				try fault.check()
				return seen
			}) ?? false)
			dealtPassed = seen
			let verdict: String = seen ? "a planted fault seen, to be offered" : (same ? "a planted fault not seen, off" : "off")
			FileHandle.standardError.write(Data("[qwen4-gdn-delay-z] first launch dealt evenly: same bits in \(dealtEqual) of \(inputs.count) layers, \(verdict)\n".utf8))
		}
		FileHandle.standardError.write(Data("[qwen4-gdn-delay-z] projections \(ready.count)/\(inputs.count), \(delayedWidths) columns\n".utf8))
	}

	// The input product of half a prompt in two launches: q k v with both gates, and z. The delayed z is from #818.
	// The first one steps over z's 4096 rows of the resident bank, so no second copy of the weights is kept.
	private static func withoutZ(_ source: String) -> String {
		let columns: String = """
static_assert(SN==32 || SN==64, "whole column groups");
const uint col = gx * SN;
const uint n0 = col < 8192u ? col : col + 4096u;
"""
		let skipped: String = source.replacingOccurrences(of: "const uint n0 = gx * SN;", with: columns)
		return skipped.replacingOccurrences(of: "tile.store(y+m0*N+n0,N);", with: "tile.store(y+m0*N+col,N);")
	}
	private static let splitHeader: String =
		MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
	private static let directWithoutZ = MLXFast.metalKernel(
		name: "qwen4_prompt_gdn_qkv_gates", inputNames: ["x", "w"], outputNames: ["y"],
		source: withoutZ(directSource), header: splitHeader, ensureRowContiguous: true)
	private static let panelWithoutZ = MLXFast.metalKernel(
		name: "qwen4_prompt_gdn_qkv_gates_panel", inputNames: ["x", "w"], outputNames: ["y"],
		source: withoutZ(directPanelSource), header: splitHeader, ensureRowContiguous: true)

	struct SplitInput {
		let bank: MLXArray
		let zBank: MLXArray
		let main: MLXFast.MLXFastKernel.Launch
		let late: MLXFast.MLXFastKernel.Launch

		/// `half` `[256, 2048]` -> `[1, 256, 8256]`: q k v, then b and a (32 columns each).
		func qkvGates(_ half: MLXArray) -> MLXArray {
			let y: [MLXArray] = main([half, bank])
			return y[0].reshaped(1, 256, 8256)
		}
		func z(_ half: MLXArray) -> MLXArray {
			let y: [MLXArray] = late([half, zBank])
			return y[0].reshaped(1, 256, 32, 128)
		}
	}

	nonisolated(unsafe) private static var preparedPhases = [ObjectIdentifier: (Qwen35GatedDeltaNet, SplitInput)]()
	static func splitInput(_ layer: Qwen35GatedDeltaNet) -> SplitInput? {
		lock.withLock { preparedPhases[ObjectIdentifier(layer)]?.1 }
	}

	private static func preparePhases(_ inputs: [(Qwen35GatedDeltaNet, Linear)], banks: [ObjectIdentifier: Bank]) {
		var verified = [ObjectIdentifier: (Qwen35GatedDeltaNet, SplitInput)]()
		defer { lock.withLock { preparedPhases = verified } }
		// `=0`: the whole product per half, as before.
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PHASES") else { return }
		for (i, pair) in inputs.enumerated() {
			let (layer, linear) = pair
			guard layer.keyDim == 2048, layer.valueDim == 4096, layer.numVHeads == 32, layer.headVDim == 128,
				let bank = banks[ObjectIdentifier(linear)], bank.kind == .gdnIn,
				let w = bank.expanded, w.shape == [12352, 2048], w.dtype == .bfloat16
			else { continue }
			let checked = try? withError { fault -> SplitInput? in
				let panel = bank.panel
				let sg = panel?.sg ?? 4, sm = panel?.sm ?? 32, sn = panel?.sn ?? 32
				func part(_ kernel: MLXFast.MLXFastKernel, _ n: Int) -> MLXFast.MLXFastKernel.Launch {
					let band: Int = panel?.band ?? 0
					let columns: Int = 32 * sg * (n / sn)
					let rows: Int = 256 / (sm * sg)
					return kernel.prepare(
						template: [
							("T", DType.bfloat16), ("K", 2048), ("N", n),
							("SM", sm), ("SN", sn), ("SG", sg), ("BAND", band),
						], grid: (columns, rows, 1),
						threadGroup: (32 * sg, 1, 1), outputShapes: [[256, n]], outputDTypes: [.bfloat16])
				}
				let zBank: MLXArray = w[8192..<12288]
				try checkedEval([zBank])
				let main = part(panel == nil ? directWithoutZ : panelWithoutZ, 8256)
				let late = part(panel == nil ? direct : directPanel, 4096)
				let plan = SplitInput(bank: w, zBank: zBank, main: main, late: late)
				for scale: Float in [0.125, 1.5] {
					let x = (MLXRandom.normal([512, 2048], key: MLXRandom.key(UInt64(7632 + i))) * scale)
						.asType(.bfloat16)
					let reference = layer.projectInputs(x.reshaped(1, 512, 2048), B: 1, S: 512)
					let xA: MLXArray = x[..<256]
					let xB: MLXArray = x[256...]
					let main: MLXArray = concatenated([plan.qkvGates(xA), plan.qkvGates(xB)], axis: 1)
					let z: MLXArray = concatenated([plan.z(xA), plan.z(xB)], axis: 1)
					let qkv: MLXArray = main[0..., 0..., ..<8192]
					let b: MLXArray = main[0..., 0..., 8192..<8224]
					let a: MLXArray = main[0..., 0..., 8224...]
					let want: [MLXArray] = [reference.qkv, reference.z, reference.b, reference.a]
					guard try Qwen4ExpGDNPrefill.sameBits([qkv, z, b, a], want) else { return nil }
					try fault.check()
				}
				return plan
			}
			if let checked { verified[ObjectIdentifier(layer)] = (layer, checked) }
		}
	}

	private static let kernel = MLXFast.metalKernel(
		name: "qwen4_prefill_dense",
		inputNames: ["x", "w", "scales", "biases"],
		outputNames: ["y"],
		source: """
threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
uint3 tid = threadgroup_position_in_grid;
// Cell i of the grid, counted along x: bands of `width` columns,
// row-major inside a band. The last band may be narrower.
const uint gx = threadgroups_per_grid.x;
const uint gy = threadgroups_per_grid.y;
const uint i = tid.y * gx + tid.x;
const uint first = i / (uint(BAND) * gy) * uint(BAND);
const uint width = min(uint(BAND), gx - first);
const uint j = i - first * gy;
tid.x = first + j % width;
tid.y = j / width;
qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(
    w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
    tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""",
		header: MiMoV26NAXMetalSources.mlxHeader
			+ "\nusing namespace metal;\nusing namespace mlx::steel;\n"
			+ Qwen4ExpGDNHalfOut.staged + "\n",
		ensureRowContiguous: true)

	// Bank-conflict-free `r4_xor` W8 NAX kernel: 16,384 B TGP (`DB=true`, 82 GPR)
	// or 8,192 B TGP (`DB=false`, 76 GPR), 0 B spill, 2x packed_uint4 weight loads.
	private static let kernelBCF = MLXFast.metalKernel(
		name: "qwen4_prefill_dense_bcf",
		inputNames: ["x", "w", "scales", "biases"],
		outputNames: ["y"],
		source: #"""
static_assert(sizeof(T) == 2 && (K % 64) == 0 && (N % 64) == 0, "W8 dense 64x64");
constexpr int tile = 64 * 64;
threadgroup T Ws[(DB ? 2 : 1) * tile];
uint3 tid = threadgroup_position_in_grid;
const uint gx = threadgroups_per_grid.x;
const uint gy = threadgroups_per_grid.y;
const uint i = tid.y * gx + tid.x;
const uint first = i / (uint(BAND) * gy) * uint(BAND);
const uint width = min(uint(BAND), gx - first);
const uint j = i - first * gy;
tid.x = first + j % width;
tid.y = j / width;
const uint t = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const short2 fc = hcn_frag_coord(ushort(thread_index_in_simdgroup));
const int lane_off = hcn_bcf_lane_off(fc);
const int y0 = int(tid.y) * 64;
const int n0 = int(tid.x) * 64;
const int m = y0 + int(sg) * 16;
const int M = int(x_shape[0]);
const device T* xa = x + size_t(m) * size_t(K);
const int bi = int(t) >> 1, bj = int(t) & 1;
const int row = n0 + bi;
const int g = row * (K / 64);
const device uint32_t* src = w + size_t(row) * size_t(K / 4) + bj * 8;
const int off0 = ((bi >> 2) & 1) * 32, off1 = off0 ^ 32;
threadgroup T* dst = Ws + bj * 2048 + (bi >> 2) * 64 + (bi & 3) * 8;
HcnStage8BCF loader;
loader.fetch(src, float(scales[g]), float(biases[g]));
if (DB) loader.store(dst, off0, off1);
hcn_acc C[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
const bool full_m = (m + 16) <= M;
const int m_rem = M - m;
_Pragma("clang loop unroll(disable)")
for (int step = 0; step < K / 64; step++) {
  if (!DB) loader.store(dst, off0, off1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int next = step + 1;
  const bool more = next < K / 64;
  if (more) loader.fetch(src + next * 16, float(scales[g + next]), float(biases[g + next]));
  const threadgroup T* wcur = Ws + (DB ? (step & 1) * tile : 0) + lane_off;
  _Pragma("clang loop unroll(disable)")
  for (short s = 0; s < 4; s++) {
    const vec<T, 8> av = full_m
        ? hcn_load_a<T, true>(xa + step * 64 + s * 16, K, fc, 16)
        : hcn_load_a<T, false>(xa + step * 64 + s * 16, K, fc, m_rem);
    const threadgroup T* ps = wcur + s * 1024;
    hcn_mma<T>(C[0], C[1], av, hcn_load_b_bcf<T>(ps), hcn_load_b_bcf<T>(ps + 256));
    hcn_mma<T>(C[2], C[3], av, hcn_load_b_bcf<T>(ps + 512), hcn_load_b_bcf<T>(ps + 768));
  }
  if (more) {
    if (DB) loader.store(dst + (next & 1) * tile, off0, off1);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
_Pragma("clang loop unroll(full)")
for (short q = 0; q < 4; q++) {
  const int col = n0 + int(q) * 16 + int(fc.x);
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const int outRow = m + int(fc.y) + int(r) * 8;
    if (full_m || outRow < M) {
      vec<T, 4> out;
      _Pragma("clang loop unroll(full)")
      for (short c = 0; c < 4; c++) out[c] = static_cast<T>(C[q][r * 4 + c]);
      *(device vec<T, 4>*)(y + size_t(outRow) * size_t(N) + col) = out;
    }
  }
}
"""#,
		header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillNax.stagedHeader,
		ensureRowContiguous: true)
}

extension Qwen4ExpTextModel {
	/// `Qwen4ExpPrefillDense`'s load-time comparison; nothing with it off.
	func preparePrefillDenseBanks() {
		guard Qwen4ExpPrefillDense.active else { return }
		Qwen4ExpPrefillDense.prepare(
			gdn: model.layers.compactMap(\.linearAttn),
			attention: model.layers.compactMap(\.selfAttn),
			ple: model.layers.compactMap(\.ple))
	}
}
