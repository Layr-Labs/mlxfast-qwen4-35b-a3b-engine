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
///   the per-layer embedding's projections; they stay on MLX's product unless `DARKBLOOM_QWEN4_PREFILL_DENSE_PLE=1`. `qsa_k` and `qsa_v`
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
		kind: Kind, bank: QuantizedLinear, variant: Variant, expanded: MLXArray?, panel: Panel?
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
	/// `besideRecurrence`: half a prompt in groups of eight SIMD groups (patternrecognition9-del, c70f08aa).
	static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear, besideRecurrence: Bool = false) -> MLXArray? {
		guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
			x.dim(1) == e.kind.k, parts.contains(x.dim(0))
		else { return nil }
		if besideRecurrence, x.dim(0) == 256, let panel = e.panel, panel == .rows64, let w = e.expanded {
			return project(panel, e.kind, x, w, groups: 8)
		}
		return run(e.kind, e.bank, x, variant: e.variant, expanded: e.expanded, panel: e.panel)
	}

	private static let smallInputGroups =
		Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_INPUT_SG2"] == "1"

	/// `x` `[rows, K]` bf16 -> `[rows, N]`.
	private static func run(
		_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock,
		expanded: MLXArray? = nil, panel: Panel? = nil, even: Bool? = nil
	) -> MLXArray {
		let rows = x.dim(0)
		if let expanded {
			if let panel { return project(panel, kind, x, expanded) }
			let sm = 32
			// Reduce rows per group on small input projections without changing K order.
			let small = smallInputGroups && kind == .gdnIn && rows <= 8 * sm
			let sg = kind.k == 2048 && !small ? 4 : 2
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
				if rows == 256, even ?? lock.withLock({ evenKinds.contains(kind) }), let directEven {
					let count = kind.n / 32 * (rows / (sm * sg)), whole = count - count / 8
					return directEven(
						[x, expanded], template: [
							("T", x.dtype), ("K", kind.k), ("N", kind.n),
							("SM", sm), ("SN", 32), ("SG", sg), ("WHOLE", whole),
						], grid: (32 * sg * (2 * count - whole), 1, 1),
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
		if ["1", "on", "true"].contains(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_PLE"] ?? "") {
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
						next[ObjectIdentifier(linear)] = (kind, q, .stock, expanded, nil)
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
					next[ObjectIdentifier(linear)] = (kind, q, picked, expanded, nil)
					same[kind, default: 0] += 1
				} else if picked != .stock, verify(kind, linear, q, variant: .stock) {
					next[ObjectIdentifier(linear)] = (kind, q, .stock, nil, nil)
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
		prepareEven(Array(next.values))
		preparePhases(inputs, banks: next)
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

	// Half windows only. Seven eighths of the tiles as in `direct`, the others with half the rows, last: equal
	// tiles leave cores idle in the last round (256 on 40 cores: seven rounds for 6.4). Every output keeps its
	// product and K order. `DARKBLOOM_QWEN4_PREFILL_DENSE_EVEN=0`: off, `force`: without the race.
	nonisolated(unsafe) private static var evenKinds = Set<Kind>()
	private static let directEven: MLXFast.MLXFastKernel? = {
		let rows = "const uint m0 = gy * BM + "
		guard directSource.components(separatedBy: bandAnchor).count == 2,
			directSource.components(separatedBy: rows).count == 2
		else { return nil }
		func block(_ tile: String, _ text: String) -> String {
			text.replacingOccurrences(of: bandAnchor, with: "const uint gx=(\(tile))%uint(N/SN), gy=(\(tile))/uint(N/SN);")
		}
		let half = directSource.replacingOccurrences(of: rows, with: "const uint m0 = (gy * 2u + ((g - uint(WHOLE)) & 1u)) * BM + ")
			.replacingOccurrences(of: "SM", with: "(SM/2)")
		return MLXFast.metalKernel(
			name: "qwen4_prompt_dense_even", inputNames: ["x", "w"], outputNames: ["y"],
			source: "const uint g = threadgroup_position_in_grid.x;\nif (g < uint(WHOLE)) {\n" + block("g", directSource)
				+ "\n} else {\n" + block("uint(WHOLE) + (g - uint(WHOLE)) / 2u", half) + "\n}\n",
			header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
			ensureRowContiguous: true)
	}()

	/// Every bank of a kind bit for bit, then a chain of launches that wait for each other, as in the pass.
	private static func prepareEven(_ banks: [Bank]) {
		let setting = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_EVEN"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
		lock.withLock { evenKinds = [] }
		guard setting != "0", directEven != nil else { return }
		for kind in [Kind.gdnIn, .gdnOut] {
			let list = banks.filter { $0.kind == kind && $0.expanded != nil && $0.panel == nil }
			guard !list.isEmpty else { continue }
			var ratio = 1.0, same = false
			let serves = (try? withError { fault -> Bool in
				let xs = (0 ..< 2).map { i in
					(MLXRandom.normal([256, kind.k], key: MLXRandom.key(UInt64(8470 + i))) * Float(i == 0 ? 1 : 24)).asType(.bfloat16)
				}
				for b in list {
					let got = xs.map { run(kind, b.bank, $0, expanded: b.expanded, even: true) }
					let want = xs.map { run(kind, b.bank, $0, expanded: b.expanded, even: false) }
					guard try Qwen4ExpGDNPrefill.sameBits(got, want) else { return false }
					try fault.check()
				}
				same = true
				if setting == "force" { return true }
				let zero = MLXArray(Float(0)).asType(.bfloat16)
				let r = try Qwen4ExpPrefillMoEAhead.coldRace(pairs: 30, cutoff: 0.995) { alternate in
					var x = xs[0]
					var y = x
					for b in list.prefix(12) {
						y = run(kind, b.bank, x, expanded: b.expanded, even: alternate)
						x = xs[0] + y[0, 0] * zero
					}
					return [y]
				}
				try fault.check()
				ratio = r.ratio
				return r.won
			}) ?? false
			if serves { lock.withLock { _ = evenKinds.insert(kind) } }
			FileHandle.standardError.write(Data(("[qwen4-prefill-dense] even shares \(kind.name): "
				+ (same ? "\(list.count) banks bit-identical" : "DIFFERENT")
				+ String(format: ", ratio %.4f, ", ratio) + (serves ? "served" : "stays out") + "\n").utf8))
		}
	}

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
		let bm: Int = panel.sm * sg
		// The whole prompt's query in the served groups; the halves of the check and the other forms go without.
		let room: Bool = roomy && kind == .qsaQ && panel == .rows128 && m == 512
		return (room ? roomPanel : directPanel)(
			[x, w], template: [
				("T", x.dtype), ("K", kind.k), ("N", kind.n),
				("SM", panel.sm), ("SN", panel.sn), ("SG", sg), ("BAND", panel.band),
			], grid: (32 * sg * (kind.n / panel.sn), m / bm, 1),
			threadGroup: (32 * sg, 1, 1), outputShapes: [[m, kind.n]],
			outputDTypes: [x.dtype])[0]
	}

	/// From `12ec9c9b` (iwantaname21): each threadgroup of the attention's query declares 16 KB of memory that no result reads, so that a core holds
	/// fewer of them at a time. Same sums, order and bits. `DARKBLOOM_QWEN4_PROMPT_QUERY_ROOM=0`: without.
	private static let queryRoom = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PROMPT_QUERY_ROOM")
	/// Cleared at load for every layer once one of them differs with it (`preparePanel`).
	nonisolated(unsafe) private static var roomy = queryRoom

	/// Ahead of a launch's text: threadgroup memory of that many words, written once and read by nobody who writes a result.
	private static func roomText(_ words: Int) -> String {
		"""
threadgroup volatile uint occupancy[\(words)];
if (thread_index_in_threadgroup == 0u) {
  const uint slot = threadgroup_position_in_grid.x % \(words)u;
  occupancy[slot] = threadgroup_position_in_grid.y;
  (void)occupancy[slot];
}

"""
	}
	/// The library's text with its loop over a tile's parts inlined, so that no function call stays in a launch that holds memory.
	private static let roomHeader: String = splitHeader.replacingOccurrences(
		of: "constexpr void const_for_loop(F f) {", with: "[[clang::always_inline]] constexpr void const_for_loop(F f) {")
	private static let roomPanel = MLXFast.metalKernel(
		name: "qwen4_prompt_dense_panel_room", inputNames: ["x", "w"], outputNames: ["y"],
		source: roomText(4096) + directPanelSource, header: roomHeader, ensureRowContiguous: true)

	private static func agrees(
		_ panel: Panel, _ kind: Kind, _ x: MLXArray, _ bank: Bank, _ packed: MLXArray
	) throws -> Bool {
		guard let flat = bank.expanded else { return false }
		let rows = [x, x[..<256], x[256...]]
		let a = rows.map { project(panel, kind, $0, packed) }
		let b = rows.map { run(kind, bank.bank, $0, expanded: flat) }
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
		let before = table
		attempt(kind, ids: ids, table: &table)
		guard kind == .qsaQ, panelPinned, roomy else { return }
		// Every layer that has the lane order without the room has to have it with it.
		if ids.allSatisfy({ table[$0]?.panel != nil || before[$0]?.expanded == nil }) {
			FileHandle.standardError.write(Data("[qwen4-prefill-dense] qsa_q with room beside: bit-exact, serves\n".utf8))
			return
		}
		roomy = false
		table = before
		FileHandle.standardError.write(Data("[qwen4-prefill-dense] qsa_q with room beside: differs or failed, off\n".utf8))
		attempt(kind, ids: ids, table: &table)
	}

	private static func attempt(
		_ kind: Kind, ids: [ObjectIdentifier], table: inout [ObjectIdentifier: Bank]
	) {
		func raced() -> Panel? { choosePanel(kind, ids.compactMap { table[$0] }.filter { $0.expanded != nil }) }
		let choice: Panel? = panelPinned ? Panel.pinned(kind) : raced()
		guard let picked = choice else { return }
		var served = 0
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
				table[id] = (kind, bank.bank, bank.variant, checked, picked)
				served += 1
			}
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
		var delayed: DelayedInput? = nil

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

	/// The input product in three launches with a finer cut in z (patternrecognition9-del's GDN_DELAY_Z, c70f08aa), from the lane-order bank, borders ours.
	/// Launch 0: A's q k v, the first `ownA` columns of A's z, both gates. 1, beside recurrence A: B's q k v, `ownB` columns of
	/// B's z, both gates, the rest of A's z. 2, beside recurrence B: the rest of B's z. `DARKBLOOM_QWEN4_GDN_DELAY_Z=0`: two launches a half.
	struct DelayedInput {
		static let ownA: Int = 1984
		/// 1,280 against 1,024: 0.103 ms a prompt (standard error 0.012, 236 visits, eight texts, lower on each).
		static let ownB: Int = 1280
		static let width0: Int = 8192 + ownA + 64
		static let width1: Int = 8192 + ownB + 64 + 4096 - ownA
		static let width2: Int = 4096 - ownB
		static let served: Bool = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_DELAY_Z")
		let bank: MLXArray
		let launches: [MLXFast.MLXFastKernel.Launch]

		/// `x` `[512, 2048]`, the whole prompt.
		func project(_ x: MLXArray, _ stage: Int) -> MLXArray {
			// The first of these layers writes into arrays of ours, if a set is open (`Qwen4ExpKeptPrompt`).
			let slots: [Qwen4ExpKeptPrompt.Slot] = [.input0, .input1, .input2], slot = slots[stage]
			if let own = Qwen4ExpKeptPrompt.take(slot, slot.shape) {
				let mark: [MLXArray] = Self.keptLaunches[isHeld ? 1 : 0][stage]([x, bank, own])
				return Qwen4ExpKept.written([own], mark[0])[0]
			}
			let y: [MLXArray] = launches[stage]([x, bank])
			return y[0]
		}

		/// From `12ec9c9b` (iwantaname21): launch 1 declares threadgroup memory that no result reads, so that a core holds fewer of its threadgroups at
		/// a time beside recurrence A. Same sums, order and bits. `DARKBLOOM_QWEN4_GDN_DELAY_Z_HOLD`: its bytes, 0 for none.
		static let heldBytes: Int = {
			let bytes = Int(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_DELAY_Z_HOLD"] ?? "") ?? 22_912
			return bytes >= 16 && bytes <= 32_768 && bytes % 16 == 0 ? bytes : 0
		}()

		init(bank: MLXArray, held: Bool = false) {
			self.bank = bank
			isHeld = held
			launches = Self.three(own: false, held: held)
		}

		private let isHeld: Bool
		private static let keptLaunches: [[MLXFast.MLXFastKernel.Launch]] = [three(own: true, held: false), three(own: true, held: true)]
		private static func three(own: Bool, held: Bool) -> [MLXFast.MLXFastKernel.Launch] {
			let first0: Int = 8192 + ownA
			let first1: Int = 8192 + ownB
			return [
				launch(width0, e0: first0, b0: 0, h0: 0, e1: first0 + 64, b2: 0, own: own),
				launch(width1, e0: first1, b0: 0, h0: 1, e1: first1 + 64, b2: first0, own: own, held: held),
				launch(width2, e0: width2, b0: first1, h0: 1, e1: width2, b2: 0, own: own),
			]
		}

		/// Columns [0, e0) are the bank's rows from b0 on, [e0, e1) the gates, both of half h0 of the prompt; from e1 on rows from b2, half 0.
		/// `own`: the columns go into an array the launch is given.
		private static func launch(
			_ n: Int, e0: Int, b0: Int, h0: Int, e1: Int, b2: Int, own: Bool, held: Bool = false
		) -> MLXFast.MLXFastKernel.Launch {
			(held ? heldKernels : kernels)[own ? 1 : 0].prepare(
				template: [
					("T", DType.bfloat16), ("K", 2048), ("N", n), ("SM", 32), ("SN", 32), ("SG", 4), ("BAND", 0),
					("E0", e0), ("B0", b0), ("H0", h0), ("E1", e1), ("B2", b2),
				], grid: (4 * n, 2, 1), threadGroup: (128, 1, 1),
				outputShapes: [own ? [1] : [1, 256, n]], outputDTypes: [own ? .uint32 : .bfloat16])
		}

		private static let kernels: [MLXFast.MLXFastKernel] = [makeKernel(own: false, "", "", splitHeader), makeKernel(own: true, "", "", splitHeader)]
		private static let heldKernels: [MLXFast.MLXFastKernel] = {
			let room: String = roomText(max(4, heldBytes / 4))
			return [makeKernel(own: false, "_held", room, roomHeader), makeKernel(own: true, "_held", room, roomHeader)]
		}()
		private static func makeKernel(own: Bool, _ suffix: String, _ room: String, _ header: String) -> MLXFast.MLXFastKernel {
			let columns: String = """
const uint col = gx * SN;
uint n0, window;
if (col < uint(E0)) { n0 = col + uint(B0); window = uint(H0); }
else if (col < uint(E1)) { n0 = col - uint(E0) + 12288u; window = uint(H0); }
else { n0 = col - uint(E1) + uint(B2); window = 0u; }
"""
			var text: String = directPanelSource
			text = text.replacingOccurrences(of: "const uint n0 = gx * SN;", with: columns)
			text = text.replacingOccurrences(
				of: "const vec<T,4> av=*(const device vec<T,4>*)(x+base);",
				with: "const vec<T,4> av=*(const device vec<T,4>*)(x+size_t(window)*256u*uint(K)+base);")
			text = text.replacingOccurrences(of: "tile.store(y+m0*N+n0,N);", with: "tile.store(y+m0*N+col,N);")
			let given: [String] = own ? ["y"] : [], results: [String] = own ? ["mark"] : ["y"]
			return MLXFast.metalKernel(
				name: own ? "qwen4_prompt_gdn_delayed_z_kept\(suffix)" : "qwen4_prompt_gdn_delayed_z\(suffix)",
				inputNames: ["x", "w"] + given, outputNames: results,
				source: room + text, header: header, ensureRowContiguous: true, mutableInputs: given)
		}

		/// The three launches against the layer's own input projection, bit for bit.
		func agrees(_ x: MLXArray, qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray) throws -> Bool {
			let y: [MLXArray] = [project(x, 0), project(x, 1), project(x, 2)]
			let first0: Int = 8192 + Self.ownA
			let first1: Int = 8192 + Self.ownB
			func columns(_ i: Int, _ from: Int, _ to: Int) -> MLXArray { y[i][0..., 0..., from ..< to] }
			func halves(_ a: MLXArray, _ b: MLXArray) -> MLXArray { concatenated([a, b], axis: 1) }
			let restA: MLXArray = columns(1, first1 + 64, Self.width1)
			let zA: MLXArray = Self.ownA == 0 ? restA : concatenated([columns(0, 8192, first0), restA], axis: 2)
			let zB: MLXArray = Self.ownB == 0 ? y[2] : concatenated([columns(1, 8192, first1), y[2]], axis: 2)
			let gotQKV: MLXArray = halves(columns(0, 0, 8192), columns(1, 0, 8192))
			let gotZ: MLXArray = halves(zA, zB).reshaped(z.shape)
			let gotB: MLXArray = halves(columns(0, first0, first0 + 32), columns(1, first1, first1 + 32))
			let gotA: MLXArray = halves(columns(0, first0 + 32, first0 + 64), columns(1, first1 + 32, first1 + 64))
			return try Qwen4ExpGDNPrefill.sameBits([gotQKV, gotZ, gotB, gotA], [qkv, z, b, a])
		}
	}
	static func delayedInput(_ layer: Qwen35GatedDeltaNet) -> DelayedInput? { splitInput(layer)?.delayed }
	/// Layers with the three launches, layers with the two.
	static var delayedLayers: (Int, Int) {
		lock.withLock { (preparedPhases.values.filter { $0.1.delayed != nil }.count, preparedPhases.count) }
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
				var plan = SplitInput(bank: w, zBank: zBank, main: main, late: late)
				var delayed: DelayedInput? = DelayedInput.served && panel == .rows128 ? DelayedInput(bank: w) : nil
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
					if let cut = delayed, try !cut.agrees(x, qkv: reference.qkv, z: reference.z, b: reference.b, a: reference.a) {
						delayed = nil
					}
					try fault.check()
				}
				plan.delayed = delayed
				return plan
			}
			if let checked { verified[ObjectIdentifier(layer)] = (layer, checked) }
		}
		holdSecond(&verified)
	}

	/// `DelayedInput.heldBytes` where every layer with the three launches gives the same bits with it, by itself: a launch that fails here costs
	/// nothing else.
	private static func holdSecond(_ layers: inout [ObjectIdentifier: (Qwen35GatedDeltaNet, SplitInput)]) {
		let cut = layers.filter { $0.value.1.delayed != nil }
		guard DelayedInput.heldBytes > 0, !cut.isEmpty else { return }
		let same: Bool = (try? withError { fault -> Bool in
			for (i, (layer, plan)) in cut.values.enumerated() {
				let held = DelayedInput(bank: plan.bank, held: true)
				for scale: Float in [0.125, 1.5] {
					let x = (MLXRandom.normal([512, 2048], key: MLXRandom.key(UInt64(7732 + i))) * scale).asType(.bfloat16)
					let want = layer.projectInputs(x.reshaped(1, 512, 2048), B: 1, S: 512)
					guard try held.agrees(x, qkv: want.qkv, z: want.z, b: want.b, a: want.a) else { return false }
					try fault.check()
				}
			}
			return true
		}) ?? false
		if same { for (id, (_, plan)) in cut { layers[id]?.1.delayed = DelayedInput(bank: plan.bank, held: true) } }
		let line: String = "[qwen4-prefill-dense] gdn_in second launch with \(DelayedInput.heldBytes) bytes beside: "
			+ (same ? "bit-exact on \(cut.count) layers, serves\n" : "differs or failed, off\n")
		FileHandle.standardError.write(Data(line.utf8))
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
