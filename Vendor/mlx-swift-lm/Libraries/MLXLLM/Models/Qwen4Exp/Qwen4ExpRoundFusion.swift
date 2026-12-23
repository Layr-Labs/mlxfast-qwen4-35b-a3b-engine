// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXLMCommon

/// Check the actual dispatch pair before installing its replacement. All arrays,
/// including the factors used by later decisions, are compared by storage bits.
enum Qwen4ExpRoundFusion {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	static func enabled(_ name: String) -> Bool { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_" + name) }

	static func check(_ name: String, _ w: Int, _ body: () throws -> Bool) -> Bool {
		let ok: Bool = (try? withError { fault -> Bool in
			let same: Bool = try body()
			try fault.check()
			return same
		}) ?? false
		Qwen4ExpWideWindows.report("\(name) W=\(w)", ok ? "bit-exact, selected" : "kept original")
		return ok
	}

	static func normal(_ shape: [Int], _ seed: Int, _ scale: Float = 1) -> MLXArray {
		let values: MLXArray = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x6530_0000 + seed)))
		return (values * scale).asType(.bfloat16)
	}

	/// Sixteen SIMD groups still normalize sixteen heads. After the bf16 rounding,
	/// eight of them pick up 256 adjacent channels each for the rows pass.
	static func gatedRows(_ w: Int, steps: Int) -> Launch? {
		guard let norm = Qwen4ExpGDNWideSplit.valuesSource,
			let pack: String = Qwen4ExpWideWindows.edited(Qwen4ExpSettledQ8.rowsSource, [
				("thread_position_in_grid.x, m = thread_position_in_grid.y",
				 "threadgroup_position_in_grid.y * 256u + local, m = threadgroup_position_in_grid.z"),
				("m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u)",
				 "as_type<uint4>(pair[local])"),
			]),
			let write: String = Qwen4ExpWideWindows.edited(norm, [
				("4 * lane) = result;", "4 * lane) = result;\n    heads[32u * simdgroup_index_in_threadgroup + lane] = result;")
			])
		else { return nil }
		let source: String = "threadgroup bfloat4 heads[512];\n{\n" + write + """

		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint local = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
		if (local >= 256u) return;
		const threadgroup uint4* pair = (const threadgroup uint4*)heads;
		\(pack)
		// At W=104 the last matrix tile also reads eight padded rows.
		if (m + uint(W) < uint(PAD)) {
		  const uint padBlock = (m + uint(W)) / 16u, padT = (m + uint(W)) % 16u;
		  *(device uint4*)(xp + (padBlock * G + g) * 1024u + (o / 4u) * 512u + padT * 32u + (o % 4u) * 8u) = uint4(0u);
		  if (o == 0u) gx[(padBlock * G + g) * 16u + padT] = 0.0f;
		  if (lane == 0u) wild[(m + uint(W)) * 16u + i] = 0;
		}
		"""
		let rows: Int = (w + 15) / 16 * 16
		let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
			name: "qwen4_gdn_gated_rows", inputNames: ["yr", "zg", "nw", "eps"],
			outputNames: ["y", "xp", "gx", "lim", "sp", "wild"], source: source,
			header: Qwen4ExpGDNWideSplit.header, ensureRowContiguous: true)
		return kernel.prepare(
			template: [("T", DType.bfloat16), ("K", 4096), ("W", w), ("R", 16), ("STEPS", steps), ("JOIN", 2), ("PAD", rows)],
			grid: (32, 32, w), threadGroup: (32, 16, 1),
			outputShapes: [[1, w, 32, 128], [rows * 4096], [rows * 64], [rows * 128], [w, 512], [rows, 16]],
			outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .uint8])
	}

	static func gatedMatches(_ w: Int, _ launch: Launch, values: Launch, rows: Launch) throws -> Bool {
		let dims: [Int] = [1, w, 32, 128]
		for i in 0 ..< 4 {
			let scale: Float = [1, 0.001, 12, 0][i]
			let input: [MLXArray] = [
				normal(dims, i, scale), normal(dims, 16 + i, Float(i + 1)), normal([128], 32 + i), MLXArray([Float(1e-6)])]
			guard let y = values(input).first else { return false }
			let want: [MLXArray] = [y] + rows([y.reshaped(1, w, 4096)])
			var got: [MLXArray] = launch(input)
			guard got.count == 6 else { return false }
			// Only the live rows of lim are initialized or read in either graph.
			got[3] = got[3][0 ..< (w * 128)]
			var live: [MLXArray] = want
			live[3] = live[3][0 ..< (w * 128)]
			guard try Qwen4ExpWideWindows.bitEqual(live, got) else { return false }
		}
		return true
	}
}

extension Qwen4ExpRoundFusion {
	typealias HC = Qwen4ExpHCFront
	typealias Tail = Qwen4ExpWideGroupTail.MatrixFinish
	typealias Settled = Qwen4ExpSettledQ8

	/// One row per group. No stream may start its reductions until the complete
	/// branch is visible. The 8 SIMD groups within each stream retain their order.
	struct Plan: @unchecked Sendable {
		let width: Int, groups: Int, gains: DType
		let launch: Launch
		var count: Int { width == 128 ? 5 : 6 }
		var name: String { groups == 0 ? "OUT_HC" : "TAIL_HC" }
	}

	/// Lives for a single producer and consumer in one graph construction.
	/// Even a declined consumer can still read the ordinary rounded branch.
	final class Joint: @unchecked Sendable {
		let plan: Plan, extra: [MLXArray]
		private(set) var made: [MLXArray] = []
		private var hyper: MLXArray?, injection: MLXArray?
		func record(_ result: [MLXArray], _ hyper: MLXArray, _ injection: MLXArray) {
			made = result
			self.hyper = hyper
			self.injection = injection
		}
		func take(_ y: MLXArray, _ h: MLXArray, _ i: MLXArray, _ weight: MLXArray) -> [MLXArray]? {
			guard made.count == plan.count, made[0] === y, hyper === h, injection === i, extra[0] === weight else { return nil }
			return Array(made.dropFirst())
		}
		init(_ plan: Plan, _ extra: [MLXArray]) {
			self.plan = plan
			self.extra = extra
		}
		func run(_ a: [MLXArray]) -> MLXArray? {
			guard made.isEmpty else { return nil }
			let result: [MLXArray] = plan.launch(a + extra)
			guard result.count == plan.count else { return nil }
			let slot: Int = plan.groups > 0 ? 5 : 7
			record(result, a[slot], a[slot + 1])
			return result[0]
		}
	}

	/// All 32 SIMD groups drain the same list. Its order across outputs
	/// doesn't matter. Each dot keeps the original lane and octet order.
	private static var repair: String? {
		let text: String = Settled.againListSource
		guard let at = text.range(of: "// a value outside 2^-93 ... 2^60: codes"),
			let rest: String = Qwen4ExpWideWindows.edited(String(text[at.lowerBound...]), [
				("b0 += 4u * uint(BATCH)", "b0 += 32u * uint(BATCH)")])
		else { return nil }
		return """
#define ALL _Pragma("clang loop unroll(full)")
#define PAIRS 1
#define TURNS 1
#define BATCH 2
#define SLOT(o) (o)
#define COLUMN(o) (o)
#define K 4096
#define N 2048
{
  const uint lane = thread_index_in_simdgroup, m = threadgroup_position_in_grid.z;
  const uint sid = simdgroup_index_in_threadgroup, me = thread_position_in_threadgroup.x;
  constexpr uint P = 16u, From = 0u;
  const device uint4* xt = (const device uint4*)(x + m * 4096u);
  const device float* st = sp + m * 512u;
  threadgroup ushort list[2048];
  threadgroup uint opened;
  threadgroup bfloat* y = staged;
  ((threadgroup bfloat2*)y)[me] = ((const device bfloat2*)y1)[m * 1024u + me];
  if (sid == 0u) {
    const uint2 words = ((const device uint2*)open)[m * 32u + lane];
    const uint n = popcount(words.x) + popcount(words.y);
    uint pos = simd_prefix_exclusive_sum(n);
    const uint count = simd_sum(n);
    if (lane == 0u) opened = count;
    for (uint j = 0u; j < 2u; ++j) {
      for (uint bits = words[j]; bits != 0u; bits &= bits - 1u)
        list[pos++] = ushort(64u * lane + 32u * j + ctz(bits));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total = opened;
  \(rest)
}
#undef K
#undef N

"""
	}

	static func candidate(_ w: Int, groups: Int, gains: DType) -> Plan? {
		guard w == 128 || w == 104, [0, 4, 8].contains(groups),
			let norm: String = Qwen4ExpWideWindows.edited(HC.pairedNormSource, [
				("stream = threadgroup_position_in_grid.y", "stream = simdgroup_index_in_threadgroup / 8u"),
				("2u * simdgroup_index_in_threadgroup", "2u * (simdgroup_index_in_threadgroup % 8u)"),
				("threadgroup float shared[32];", "threadgroup float sums4[64]; threadgroup float* shared = sums4 + 16u * stream;"),
				("branch[branch_base + i]", "staged[lid * 4u + i]"),
			])
		else { return nil }
		let tail: Bool = groups > 0
		let header: String = tail ? Qwen4ExpMoEFrontDedup.frontDedupHeader + Settled.absorbedSource : "using namespace metal;\n"
		let defines: String = "#define HC_WIDE_SUMS 1\n#define HC_PAIR_RUNS 1\n" + (w == 128 ? "#define HC_WIDE_FACTORS 1\n" : "")
		let body: String, inputs: [String]
		if tail {
			guard let close: String = Qwen4ExpWideWindows.edited(Tail.closingSource, [
				("threadgroup_position_in_grid.x * simdgroups_per_threadgroup", "threadgroup_position_in_grid.z * 16u"),
				("*(device bfloat4*)(y + base) = sum;", "*(threadgroup bfloat4*)(staged + col) = sum;"),
			]) else { return nil }
			body = "if (simdgroup_index_in_threadgroup < 16u) {\n" + close.replacingOccurrences(of: "uint(G)", with: "uint(GROUPS)") + "\n}\n"
			inputs = ["yp", "gate", "lower", "marks", "upper", "hyper", "inject", "x", "w", "sc", "bi"]
		} else {
			guard let repair else { return nil }
			body = repair
			inputs = ["y1", "open", "wild", "sp", "x", "co", "codes", "hyper", "inject"]
		}
		let copy: String = """
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx = thread_position_in_threadgroup.x;
((device bfloat2*)result)[threadgroup_position_in_grid.z * 1024u + idx] = ((threadgroup bfloat2*)staged)[idx];

"""
		let source: String = "threadgroup bfloat staged[2048];\n" + body + copy + norm + HC.runsRowsSource
		let outputs: [String] = ["result", "hidden", "normed", "grp", "lim"] + (w == 128 ? [] : ["octets"])
		let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
			name: tail ? "qwen4_tail_hc" : "qwen4_out_hc", inputNames: inputs + ["weight", "eps", "inv"],
			outputNames: outputs, source: source, header: header + "\n" + defines + HC.layout, ensureRowContiguous: true)
		let rows: Int = (w + 15) / 16 * 16
		let branch: [Int] = tail ? [w, 2048] : [1, w, 2048]
		var shapes: [[Int]] = [branch, [1, w, 8192], [1, w, 8192], [rows, 128], [rows, w == 128 ? 96 : 384]]
		var types: [DType] = [.bfloat16, .bfloat16, .bfloat16, .float32, .bfloat16]
		if w == 104 {
			shapes.append([w, 1152])
			types.append(.float32)
		}
		let launch: Launch = kernel.prepare(
			template: [("T", DType.bfloat16), ("WT", gains), ("H", 2048), ("RESIDUAL", true), ("K", 8192), ("W", w), ("GROUPS", groups)],
			grid: (1024, 1, w), threadGroup: (1024, 1, 1), outputShapes: shapes, outputDTypes: types)
		return Plan(width: w, groups: groups, gains: gains, launch: launch)
	}
}

extension Qwen4ExpRoundFusion {
	/// The incomplete tile puts its eight rows in the high half of every
	/// sixteen-row strip. Neither kernel initializes the low half.
	static func live(_ a: [MLXArray], _ w: Int) -> [MLXArray] {
		guard w == 104, a.count == 6 else { return a }
		let grp: MLXArray = a[3].reshaped(7, 128, 16)
		let lim: MLXArray = a[4].reshaped(7, 4, 16, 96)
		return [a[0], a[1], a[2], grp[0 ..< 6], grp[6, 0..., 8...], lim[0 ..< 6], lim[6, 0..., 8..., 0...], a[5]]
	}

	/// Build the inputs outside the race. Include empty, dense, odd-count and
	/// high-bit lists in the fourth (correctness-only) case.
	static func sample(_ plan: Plan, _ i: Int) -> [MLXArray] {
		let w: Int = plan.width, g: Int = plan.groups
		let dims: [Int] = [1, w, 2048]
		let seed: Int = 100 + i * 32
		let hyper: MLXArray = normal([1, w, 8192], seed, [1, 0.01, 4, 0][i])
		let inject: MLXArray = normal([1, w, 4], seed + 1)
		let weight: MLXArray = normal([8192], seed + 2).asType(plan.gains)
		let extra: [MLXArray] = [weight, MLXArray([Float(1e-6)]), MLXArray([Float(1.0 / 2048)])]
		var words: [UInt32] = []
		for j in 0 ..< (w * 64) {
			let bit: UInt32 = 1 << ((j * 17 + j / 64) % 32)
			switch i {
			case 0: words.append(j % 3 == 0 ? bit : 0)
			case 1: words.append(bit)
			case 2: words.append(bit | (1 << ((j * 7) % 32)))
			default: words.append([0, UInt32.max, 0x80000001, 1, 7, 0, 0, 0][(j / 64) % 8])
			}
		}
		let marks: MLXArray = MLXArray(words, [w, 64])
		let y: MLXArray = normal(dims, seed + 3)
		if g > 0 {
			let yp: MLXArray = normal([8 * w, 2048], seed + 4)
			let gate: MLXArray = normal([1, w, 1], seed + 5)
			let upper: MLXArray = (y + Float(0.0078125)).asType(.bfloat16).reshaped(w, 2048)
			let x: MLXArray = normal([1, w, 512], seed + 6)
			let codes: MLXArray = normal([2048, 256], seed + 7).view(dtype: .uint32)
			let scales: MLXArray = normal([2048, g], seed + 8, 0.001)
			let biases: MLXArray = normal([2048, g], seed + 9, 0.1)
			return [yp, gate, y, marks, upper, hyper, inject, x, codes, scales, biases] + extra
		}
		let x: MLXArray = normal([1, w, 4096], seed + 4)
		let sp: MLXArray = normal([w, 512], seed + 5).asType(.float32)
		let co: MLXArray = normal([2048 * 64 * 4], seed + 6, 0.001)
		let codes: MLXArray = normal([2048, 2048], seed + 7).view(dtype: .uint32)
		var flags: [UInt8] = Array(repeating: 0, count: w * 16)
		if i == 3 { for j in stride(from: 0, to: flags.count, by: 31) { flags[j] = 1 } }
		let wild: MLXArray = MLXArray(flags)
		return [y, marks, wild, sp, x, co, codes, hyper, inject] + extra
	}

	static func qualify(
		_ plan: Plan, norm: Launch, original: Launch, placed: Launch?, race: Bool
	) throws -> Bool {
		let tail: Bool = plan.groups > 0
		func baseline(_ a: [MLXArray], inPlace: Bool) -> [MLXArray] {
			let read: [MLXArray] = Array(a.prefix(tail ? 11 : 7))
			let y: MLXArray
			if inPlace, let placed {
				let done: [MLXArray] = placed(read)
				guard done.count == 1 else { return [] }
				y = depends(input: read[0], dependencies: done)
			} else {
				guard let branch = original(read).first else { return [] }
				y = branch
			}
			let h: Int = tail ? 5 : 7
			let inputs: [MLXArray] = [a[h], y.reshaped(1, plan.width, 2048), a[h + 1]] + Array(a.suffix(3))
			return [y] + norm(inputs)
		}
		var samples: [[MLXArray]] = []
		for i in 0 ..< 4 {
			let a: [MLXArray] = sample(plan, i)
			try checkedEval(a)
			let expected: [MLXArray] = baseline(a, inPlace: false)
			let got: [MLXArray] = plan.launch(a)
			guard got.count == plan.count, try Qwen4ExpWideWindows.bitEqual(live(expected, plan.width), live(got, plan.width)) else { return false }
			if placed != nil {
				let active: [MLXArray] = baseline(a, inPlace: true)
				guard try Qwen4ExpWideWindows.bitEqual(live(active, plan.width), live(got, plan.width)) else { return false }
			}
			if i < 3 { samples.append(a) }
		}
		guard race else { return true }
		let label: String = "row mixer \(plan.name) W=\(plan.width)"
		guard Qwen4ExpKernelChoice.fixed(label) == nil else { return false }
		// In the placed arm only open entries are overwritten. Each subsequent
		// trial re-forms all of them from the same x, codes and coefficients.
		return try Qwen4ExpKernelChoice.preferAlternative(label, outputs: plan.count, timeGraphConstruction: false, trials: 16) { alt, i in
			alt ? plan.launch(samples[i]) : baseline(samples[i], inPlace: true)
		}
	}
}

extension Qwen4ExpRoundFusion {
	// Installed once during model preparation. The trace holds only its
	// immutable plan. All layer-specific tensors are explicit arguments.
	nonisolated(unsafe) private static var selected: [Int: Plan] = [:]
	// Form scalar inputs once, outside graph construction. No layer weights
	// are kept here and each consumer still supplies its own gains.
	nonisolated(unsafe) private static var constants: [UInt32: (MLXArray, MLXArray)] = [:]
	static func reset() {
		selected = [:]
		constants = [:]
	}

	static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
		guard let first = layers.first, Qwen4ExpWideWindow.hcChunks else { return }
		for w in [128, 104] {
			guard let hc = Qwen4ExpHCFused.jointNorm(w) else { continue }
			func consider(_ g: Int, _ original: Launch, _ placed: Launch?) {
				guard let plan = candidate(w, groups: g, gains: hc.gains) else { return }
				let ok: Bool = check(plan.name, w) {
					try qualify(plan, norm: hc.norm, original: original, placed: placed, race: true)
				}
				if ok { selected[g == 0 ? w : -w] = plan }
			}
			if enabled("OUT_HC"), let repair = Settled.outputPlan(w)?.jointRepair {
				consider(0, repair.copy, repair.placed)
			}
			if enabled("TAIL_HC"), Qwen4ExpWideGroupTail.absorbs(w),
				let down: Qwen4ExpMoEDecodeFolds.Packed = Qwen4ExpMoEDecodeFolds.qmvPacking(first.mlp.sharedExpert.downProj, rows: 4)
			{
				let groups: Int = down.scales.dim(1)
				consider(groups, Tail.closingSum(rows: w, groups: groups), nil)
			}
		}
		guard !selected.isEmpty else { return }
		for layer in layers {
			for mixer in [layer.attnHyperConnection, layer.mlpHyperConnection] {
				let eps: Float = mixer.hcNorm.eps
				if constants[eps.bitPattern] == nil {
					constants[eps.bitPattern] = Qwen4ExpHCFused.decodeConstants(hidden: 2048, eps: eps, short: false)
				}
			}
		}
	}

	static func joint(_ mixer: Qwen4ExpGatedResidual, width: Int, tail: Bool) -> Joint? {
		guard let plan = selected[tail ? -width : width], mixer.hcNorm.weight.dtype == plan.gains,
			mixer.hcNorm.weight.size == 8192, Qwen4ExpWideWindow.rows == width,
			let pair: (MLXArray, MLXArray) = constants[mixer.hcNorm.eps.bitPattern] else { return nil }
		return Joint(plan, [mixer.hcNorm.weight, pair.1, pair.0])
	}
}
