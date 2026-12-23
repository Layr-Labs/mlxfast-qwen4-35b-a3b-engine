// Copyright © 2026 Eigen Labs.
//
// The routed experts' gate, up and activation for 104 and 128 rows in ONE launch, with nothing left to compute again.
//
// The present front rounds the activations onto a grid, bounds the error of whole sums on the matrix units and repairs what stays open. Here the
// matrix units add only what they can add exactly, and the shader makes every later rounding itself, in the packets' order.
//
// A lane of the packets' launch (`Qwen4ExpWideGroupFront.packetHeader`) adds 16 products x c in each of its four steps, x bf16, c = 0 ... 15. Let u be
// the lowest bit in use among the 16 x, P and N the sums of their positive and negative parts. A product has at most 12 bits, and every partial sum, in
// any order, is a whole multiple of u between -15 N and 15 P. With 15 max(P, N) < 2^24 u each of them is an FP32 number: whatever order the matrix unit
// takes, its sum is the packets' `q`. All that follows is the packets' own sequence on the same numbers: scale and bias, four steps, the tree over
// 32 lanes, one rounding to bf16, the activation.
//
// `prep` tests that for each token and 16 columns. Sums that fail are marked, and formed in the shader by the packets' own expression from the same
// numbers. A token with a nonzero |x| outside 2^-60 ... 2^60 is marked whole: with every other token all intermediate values are 0 or at least 2^-106
// (scales and biases are 0 or 2^-40 ... 2^8, `Qwen4ExpAccelFront.Tables`), so nothing underflows, no lane's sum is ever -0, and the sign of a zero sum
// cannot matter.
//
// The packets multiply x, x / 16, x / 256, x / 4096 by c, 16 c, 256 c, 4096 c. Here `prep` makes their four numbers and takes the last two times 256, and
// the codes are c, 16 c, c, 16 c: each product is the same x c before anything is added, for tiny and huge x too, as no such factor overflows or rounds
// (|x| / 256 * 256 <= |x|). As FP16 the codes are 0 or 1 ... 240, and where nothing is marked the others are 0 or at least 2^-64: no subnormal number
// goes into the matrix units there.
//
// Left to the machine, and measured at load: that a sum which fits is exact, and where the sixteen columns and rows lie in the registers, by the served
// launch itself with accumulators that count wrong sums (`machineFault`); that every bf16 number times every code at every place is the packets'
// product, bit for bit; that both texts join the scaled sum to the bias alike, on `tellingInputs`; then whole fronts, every output, bit for bit on every
// layer. A NaN has to stand where the packets have one; its payload is not compared. The weights are the
// prompt's gate/up panels: no new memory, and no replay without them.
//
// Checked and raced at load for each width, on top of the front as it serves otherwise. `DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY=0`: off.
//
// S = 8 W slots, slot = 8 token + rank.
//   route:  ids u32 [W, 8] -> frags u32 [F, 3]: expert, first place, rows 1 ... 16; list u32 [S]: slot by place; frag_count u32 [1]
//   prep:   x bf16 [1, W, 2048] -> xs, sums: as the packets' prep writes them; marks u32 [W, 4]: a bit for each step and lane
//   tiles:  xs, sums, marks, panel, coef (and pairs, keys), frags, list, frag_count -> y bf16 [S, 512]
//
// Scale and bias in 20 bits (`Small`): 7 of the scale, 7 of the bias, the scale's sign (the bias has the other one) and 5 for both exponents, one of the
// layer's 32 commonest pairs. An expert with a pair that does not fit is read from `coef`. Every pair is compared with the bank at load. In the tile eight
// lanes and both halves of a group use the same pairs: each lane unpacks one block, once, and all read it in threadgroup memory. More of that memory than
// before costs far more than the reads save, so a SIMD group adds its two halves itself, in the same order, and `hold` is half as large.
// `DARKBLOOM_QWEN4_REPLAY_PAIRS_20`: the widths that use it, "104,128" by default; "0": none.
import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpReplayFront {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY")
	/// The codes once more in the order in which `tiles` reads them, so that its four SIMD groups read on without gaps: one copy for both widths, 1 GiB for
	/// four layers, compared with the bank bit by bit at load. Without room for it the panel serves. `DARKBLOOM_QWEN4_REPLAY_STREAM_CODES=0`: the panel.
	/// From submission 7427d922-1402-4e12-9fdc-936f59fb3e10 (patternrecognition9-del).
	private static let streamCodes = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_STREAM_CODES")
	static let widths = [104, 128]
	/// Layers that keep the front beside it. Layer 0's activations span so many powers of two that 6 % of its sums of sixteen fail `prep`'s test (0.05 to
	/// 0.3 % in the next eleven layers), and the shader forms those itself: its `tiles` took 1.12 ms at 128 rows where the other layers' took 0.36.
	/// `DARKBLOOM_QWEN4_REPLAY_SKIPS`: their numbers, "0" by default; "": none.
	static let skips = Set((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_SKIPS"] ?? "0").split(separator: ",")
		.compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })

	static let smallWidths = Set((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_PAIRS_20"] ?? "104,128").split(separator: ",")
		.compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })

	// MARK: Banks

	/// One layer's weights: the prompt's gate/up panels and the front's scale and bias table.
	struct Bank {
		let panel: MLXArray  // [256][32 stripes of 16 gate and 16 up rows][32 groups of 64 columns][288]
		let coef: MLXArray  // `Qwen4ExpAccelFront.Table.coef`
		var small: Small?
		var stream: Stream?
	}

	/// A layer's copy of the codes with the order it lies in: `units`, that of the matrix units. A tile of the other order gets nothing to read.
	struct Stream {
		let codes: MLXArray
		let units: Bool
	}

	/// A layer's gate and up scales and biases, 20 bits a pair, in the order of use.
	struct Small {
		let pairs: MLXArray  // u32 [experts][32 blocks of 16 outputs][4 SIMD groups][32 lanes x 4 low words, 32 high words]
		let keys: MLXArray  // u32 [40]: 32 pairs of exponents, then a bit for each expert that is read from `coef`
		let full: [Int]  // those experts
		static let bytesPerExpert = 32 * 4 * 160 * 4

		/// nil when a pair comes back as another one, or a launch fails.
		static func make(_ s: MLXArray, _ b: MLXArray) throws -> Small? {
			guard s.ndim == 3, s.dtype == .bfloat16, b.dtype == .bfloat16, b.shape == s.shape, s.dim(1) == 1024, s.dim(2) == 32, s.dim(0) <= 256 else { return nil }
			let experts = s.dim(0), exponent = MLXArray(UInt16(255))
			let es: MLXArray = (s.view(dtype: .uint16) >> MLXArray(UInt16(7))) & exponent, eb: MLXArray = (b.view(dtype: .uint16) >> MLXArray(UInt16(7))) & exponent
			let both: MLXArray = (es.asType(.int32) * 256 + eb.asType(.int32)).flattened()
			let counts = MLXArray.zeros([65_536], dtype: .int32).at[both].add(MLXArray(Int32(1)))
			try checkedEval(counts)
			let number = counts.asArray(Int32.self), present = number.indices.filter { number[$0] > 0 }
			let common = present.sorted { number[$0] == number[$1] ? $0 < $1 : number[$0] > number[$1] }.prefix(32)
			var keys = [UInt32](repeating: 0x8000_0000, count: 32) + [UInt32](repeating: 0, count: 8)
			for (i, pair) in common.enumerated() { keys[i] |= UInt32(pair >> 8) << 7 | UInt32(pair & 255) << 23 }
			func launch(_ kernel: MLXFast.MLXFastKernel, _ inputs: [MLXArray], _ shapes: [[Int]]) -> [MLXArray] {
				kernel(
					inputs, grid: (32, 128, experts), threadGroup: (32, 1, 1), outputShapes: shapes,
					outputDTypes: [DType](repeating: .uint32, count: shapes.count), initValue: 0xFFFF)
			}
			let packed = launch(packKernel, [s, b, MLXArray(keys)], [[experts * 128 * 160], [experts, 128]])
			guard packed.count == 2 else { return nil }
			let outside = packed[1].max(axis: 1)
			try checkedEval([packed[0], outside])
			let full = outside.asArray(UInt32.self).enumerated().filter { $0.element != 0 }.map { $0.offset }
			for e in full { keys[32 + e / 32] |= UInt32(1) << UInt32(e % 32) }
			let final = MLXArray(keys)
			guard let wrong = launch(unpackKernel, [s, b, packed[0], final], [[experts, 128]]).first?.max() else { return nil }
			try checkedEval([wrong, final])
			return wrong.item(UInt32.self) == 0 ? Small(pairs: packed[0], keys: final, full: full) : nil
		}
	}

	struct Banks {
		var streamed: Bool { entries.values.first?.stream != nil }
		let tables: Qwen4ExpAccelFront.Tables  // holds the sources, so that an identity stays its own
		private var entries: [Qwen4ExpWideWindow.MatrixBank.Key: Bank]
		let held: Bool  // the pairs are those of the prompt's panels

		func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Bank? {
			guard tables.lookup(w, s, b) != nil, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b) else { return nil }
			return entries[id]
		}

		/// A layer's codes in the order of the matrix units (`units`) or in the one before, made from its panel and compared with the bank bit by bit.
		func codes(_ a: ArraySlice<MLXArray>, units: Bool) throws -> Stream? {
			let b: [MLXArray] = Array(a)
			guard b.count == 3, let bank = lookup(b[0], b[1], b[2]) else { return nil }
			guard let made = units ? packUnits(bank.panel) : pack(bank.panel) else { return nil }
			let check: MLXFast.MLXFastKernel = units ? unitCheck : streamCheck, experts: Int = bank.panel.dim(0)
			let wrong = check(
				b + [made, bank.coef], grid: (32, 1024, experts), threadGroup: (32, 1, 1), outputShapes: [[experts, 1024]], outputDTypes: [.uint32])
			guard let count = wrong.first?.sum() else { return nil }
			try checkedEval([made, count])
			return count.item(UInt32.self) == 0 ? Stream(codes: made, units: units) : nil
		}

		/// `codes` in place of the layer's copy, which goes with its last holder.
		mutating func exchange(_ a: ArraySlice<MLXArray>, _ codes: Stream) -> Bool {
			let b: [MLXArray] = Array(a)
			guard b.count == 3, let id = Qwen4ExpWideWindow.MatrixBank.key(b[0], b[1], b[2]), entries[id] != nil else { return false }
			entries[id]?.stream = codes
			return true
		}

		/// nil without a panel for every layer in the plain layout, or when one code, scale or bias differs from the layer's own. `small`: also without room
		/// for the 20-bit pairs; `known`: the other width's banks, whose pairs and copies serve here too. nil as well if those copies have changed their order
		/// (`Qwen4ExpWideGroupFront.changeOrder`): the kernels a load starts with can not read them.
		static func make(
			_ banks: [[MLXArray]], panels: [Qwen4ExpPrefillMoEAhead.Panel?], tables: Qwen4ExpAccelFront.Tables, small: Bool = false, known: Banks? = nil
		) throws -> Banks? {
			guard !banks.isEmpty, banks.count == panels.count else { return nil }
			let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
			let room = Memory.activeMemory + (banks.count + 8) * 256 * Small.bytesPerExpert + min(25 << 30, cap / 3) < cap
			// The prompt's panels may hold these very pairs already (`Qwen4ExpPanelPairs`), in the dictionary's form and counted as active.
			let held = small && zip(banks, panels).allSatisfy { bank, panel in
				guard bank.count == 12, let panel, panel.pairs?.small != nil,
					let own = Qwen4ExpWideWindow.MatrixBank.key(bank[9], bank[10], bank[11]) else { return false }
				return Qwen4ExpWideWindow.MatrixBank.key(panel.bank.weight, panel.bank.scales, panel.bank.biases) == own
			}
			guard !small || known != nil || held || room else { return nil }
			let extra = (held ? 0 : (banks.count + 8) * 256 * Small.bytesPerExpert) + (banks.count << 28)
			let fits = Memory.activeMemory + extra + min(25 << 30, cap / 3) < cap
			let stream = small && streamCodes && (known?.streamed ?? fits)
			let check = stream ? streamCheck : bankKernel
			var entries = [Qwen4ExpWideWindow.MatrixBank.Key: Bank]()
			for (bank, found) in zip(banks, panels) {
				guard bank.count == 12, let panel = found, panel.gateUp, !panel.bytePairs, !panel.sb20,
					panel.data.dtype == .uint32, panel.data.shape == [256, 1024, 288],
					let table = tables.lookup(bank[9], bank[10], bank[11]),
					let id = Qwen4ExpWideWindow.MatrixBank.key(bank[9], bank[10], bank[11])
				else { return nil }
				let before: Stream? = stream ? known?.lookup(bank[9], bank[10], bank[11])?.stream : nil
				guard before?.units != true else { return nil }
				let packed: MLXArray? = stream ? (before?.codes ?? pack(panel.data)) : nil
				guard !stream || packed != nil else { return nil }
				let wrong = check(
					[bank[9], bank[10], bank[11], packed ?? panel.data, table.coef],
					grid: (32, 1024, 256), threadGroup: (32, 1, 1), outputShapes: [[256, 1024]], outputDTypes: [.uint32])
				guard wrong.count == 1 else { return nil }
				let count = wrong[0].sum()
				try checkedEval(count)
				guard count.item(UInt32.self) == 0 else { return nil }
				var made: Small?
				if small {
					made = try known?.lookup(bank[9], bank[10], bank[11])?.small ?? (held ? panel.pairs?.small : Small.make(bank[10], bank[11]))
					guard made != nil else { return nil }
				}
				entries[id] = Bank(panel: panel.data, coef: table.coef, small: made, stream: packed.map { Stream(codes: $0, units: false) })
			}
			return Banks(tables: tables, entries: entries, held: held)
		}
	}

	// MARK: One width

	struct Plan {
		let rows: Int
		let small: Bool
		let route, prep, tiles: Launch
		/// The tail's cut where the front holds none of its own: by the tail's constant, whatever the present front cuts by.
		let tail: Launch
		let banks: Banks
		/// Resolved before a trace, where arrays have no identity.
		var bound: Bank?
		/// The blocks of `skips`.
		var without = Set<ObjectIdentifier>()
		/// Unit codes multiply the original BF16 inputs. Packed rows reorder those bits during preparation.
		var units = false
		var scheduling: Schedule = []
		var joint: Launch?

		func bank(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Bank? { bound ?? banks.lookup(w, s, b) }

		/// `made`: `prep`'s three outputs; `x`: what it made them of.
		func rowsOut(_ made: [MLXArray], x: MLXArray, _ bank: Bank, _ frags: MLXArray, _ list: MLXArray, _ count: MLXArray) -> MLXArray? {
			let scaled: [MLXArray] = units && !scheduling.contains(.packedRows) ? [x] + made.dropFirst() : made
			guard small else { return tiles(scaled + [bank.panel, bank.coef, frags, list, count]).first }
			guard !banks.streamed || bank.stream?.units == units, let codes = banks.streamed ? bank.stream?.codes : bank.panel else { return nil }
			return bank.small.flatMap { tiles(scaled + [codes, bank.coef, $0.pairs, $0.keys, frags, list, count]).first }
		}
	}

	/// `filled`, for the comparison at load: every output holds a value of its own before the launch writes, 0 for route and prep and -2^30 for y. What a
	/// launch leaves out cannot pass as what an earlier one left in the same memory.
	static func makePlan(rows w: Int, banks: Banks, filled: Bool = false, small: Bool = false, units: UnitForm? = nil) -> Plan? {
		guard enabled, widths.contains(w), let kernel = small ? (banks.streamed ? streamTiles : smallTilesKernel) : tilesKernel else { return nil }
		let own: MLXFast.MLXFastKernel? = units.flatMap { unitKernel($0) }
		guard units == nil || (small && banks.streamed && own != nil) else { return nil }
		let s = 8 * w, frags = mostFragments(w)
		return Plan(
			rows: w, small: small,
			route: routeKernel.prepare(
				template: [("W", w)], grid: (256, 1, 1), threadGroup: (256, 1, 1),
				outputShapes: [[frags, 3], [s], [1]], outputDTypes: [.uint32, .uint32, .uint32], initValue: filled ? 0 : nil),
			prep: (small && markWord ? wordPrepKernel : prepKernel).prepare(
				grid: (128, w, 1), threadGroup: (128, 1, 1),
				outputShapes: [[w, 2048], [w, 128], [w, 4]], outputDTypes: [.bfloat16, .float32, .uint32], initValue: filled ? 0 : nil),
			tiles: tilesLaunch(own ?? kernel, rows: w, filled: filled),
			tail: Qwen4ExpAccelFront.routeLaunch(rows: w, Qwen4ExpAccelFront.tailCut(rows: w)), banks: banks, units: units != nil)
	}

	/// Fragments of 16 rows, the replay's own cut. An expert's last one may be short: at most one for each expert beyond the full ones.
	private static func mostFragments(_ w: Int) -> Int { 8 * w / 16 + 256 }

	private static func tilesLaunch(_ kernel: MLXFast.MLXFastKernel, rows w: Int, filled: Bool) -> Launch {
		kernel.prepare(
			grid: (32 * 128, mostFragments(w), 1), threadGroup: (128, 1, 1), outputShapes: [[8 * w, 512]], outputDTypes: [.bfloat16],
			initValue: filled ? -0x1p30 : nil)
	}

	// MARK: Kernels

	static let plainHeader = """
using namespace metal;
#define EACH(i, n) _Pragma("clang loop unroll(full)") for (uint i = 0; i < uint(n); ++i)

"""

	static let matrixHeader = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define EACH(i, n) _Pragma("clang loop unroll(full)") for (uint i = 0; i < uint(n); ++i)

"""

	static let activation = """
// `Qwen4SharedSigmoid` for four values: exp in FP32, each result rounded to bf16.
inline bfloat4 front_sigmoid(bfloat4 x) {
  const bfloat4 e = bfloat4(precise::exp(abs(float4(x)))); const bfloat4 y = bfloat4(1) / (bfloat4(1) + e);
  return select(bfloat4(1) - y, y, x < bfloat4(0));
}

"""

	/// `Panel.data` and `coef` against the bank they stand for: all codes, scales and biases of a layer.
	static let bankSource = """
const uint l = thread_index_in_simdgroup, g = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
const uint stripe = g / 32u, kb = g % 32u, column = (l & 1u) + ((l >> 2) & 2u);
const uint base = stripe * 16u + ((l >> 1) & 3u) + ((l >> 2) & 4u);
#ifdef STREAM_CODES
const uint step = (kb >> 3u) + (kb & 1u) * 8u, sid = (kb >> 1u) & 3u;
const device uint* p = panel + (e * 32u + stripe) * 8192u + step * 512u + sid * 128u + 4u * l;
constexpr uint hop = 2048u;
#else
const device uint* p = panel + (e * 1024u + g) * 288u + 32u + 4u * l;
constexpr uint hop = 128u;
#endif
bool bad = false;
for (uint r = 0; r < 4u; ++r) {                 // gate, gate + 8, up, up + 8
  const uint n = base + (r & 1u) * 8u + (r >> 1) * 512u, group = (e * 1024u + n) * 32u + kb;
  for (uint i = 0; i < 4u; ++i) {
    const uint want = (w_r[group * 8u + 2u * i + column / 2u] >> (16u * (column & 1u))) & 65535u;
    const uint got = (p[(i / 2u) * hop + 2u * (i & 1u) + r / 2u] >> (16u * (r & 1u))) & 65535u;
    bad = bad || want != got;
  }
  const uint at = ((e * 32u + (n >> 5u)) * 32u + kb) * 64u + (n & 31u);
  bad = bad || coef[at] != as_type<ushort>(s_r[group]) || coef[at + 32u] != as_type<ushort>(b_r[group]);
}
const uint any_bad = uint(simd_any(bad));
if (l == 0u) wrong[e * 1024u + g] = any_bad;
"""
	private static let bankKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_bank", inputNames: ["w_r", "s_r", "b_r", "panel", "coef"], outputNames: ["wrong"],
		source: bankSource, header: plainHeader, ensureRowContiguous: true)
	private static let streamCheck = MLXFast.metalKernel(
		name: "qwen4_replay_stream_check", inputNames: ["w_r", "s_r", "b_r", "panel", "coef"], outputNames: ["wrong"],
		source: bankSource, header: plainHeader + "#define STREAM_CODES 1\n", ensureRowContiguous: true)

	// Each step puts four SIMD groups side by side. Group s takes groups 2s and 2s+1
	// at each of four offsets. The two halves of a group are four steps apart.
	static let streamPackSource = """
const uint s = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.z * 32u + threadgroup_position_in_grid.y;
EACH(j, 16) {
  const uint g = (j & 3u) * 8u + 2u * s + (j >> 3u);
  const uint i = (t * 32u + g) * 288u + 32u + ((j >> 2u) & 1u) * 128u;
  ((device uint4*)codes)[((t * 16u + j) * 4u + s) * 32u + l] = ((const device uint4*)(panel + i))[l];
}
"""
	private static let streamPack = MLXFast.metalKernel(
		name: "qwen4_replay_stream_pack", inputNames: ["panel"], outputNames: ["codes"], source: streamPackSource, header: plainHeader, ensureRowContiguous: true)

	private static func pack(_ panel: MLXArray) -> MLXArray? {
		let n = panel.dim(0)
		return streamPack([panel], grid: (128, 32, n), threadGroup: (128, 1, 1),
			outputShapes: [[n, 32, 8192]], outputDTypes: [.uint32]).first
	}

	// The tail already takes an atomic ticket per slot. That ticket and its
	// expert's starting slot also describe the replay's 16-row fragments.
	// The low half of the slot prefix cannot carry (at most 1,024 slots).
	static let jointSource = Qwen4ExpWideWindows.edited(Qwen4ExpAccelFront.routeSource, [
		("4u, count, (kept +", "4u, count | (((count + 15u) >> 4u) << 16u), (kept +"),
		("const uint4 first = simd_broadcast(before, ushort(sg)) + offset;", """
const uint4 packedPrefix = simd_broadcast(before, ushort(sg)) + offset;
const uint4 first = uint4(packedPrefix.x, packedPrefix.y & 65535u, packedPrefix.zw);
"""),
		("job_count[0] = before.x;", "frag_count[0] = before.y >> 16u; job_count[0] = before.x;"),
		("place[at] = to;", "place[at] = to; list[b.y + pos[q]] = at;"),
		("base[tid] = first;", """
base[tid] = first;
for (uint q = 0; q < (here.y >> 16u); ++q) {
  const uint i = 3u * ((packedPrefix.y >> 16u) + q);
  frags[i] = tid; frags[i + 1u] = first.y + q * 16u; frags[i + 2u] = min(16u, count - q * 16u);
}
"""),
	])

	static func jointRoute(_ w: Int) -> Launch? {
		let cut = Qwen4ExpAccelFront.tailCut(rows: w)
		guard widths.contains(w), cut.valid, let text = jointSource else { return nil }
		let s = 8 * w, jobs = (s + 768) / 4
		let kernel = MLXFast.metalKernel(
			name: "qwen4_replay_joint_route", inputNames: ["ids"],
			outputNames: ["frags", "list", "frag_count", "jobs", "slots", "job_count", "jobs2", "slots2", "count2", "tiles32", "tiles16", "tile_count", "place"],
			source: text, header: "using namespace metal;\n", ensureRowContiguous: true)
		return kernel.prepare(
			template: [("W", w), ("R", cut.least), ("CUT", cut.split)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
			outputShapes: [[mostFragments(w), 3], [s], [1], [jobs], [2 * jobs], [1], [jobs], [2 * jobs], [1], [w / 2, 2], [w, 2], [2], [s]],
			outputDTypes: Array(repeating: .uint32, count: 13))
	}

	static let routeSource = """
// One threadgroup of 256 threads, one for each expert. A slot's place in its expert is an atomic ticket.
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup atomic_uint counts[256];
threadgroup uint start[256];
threadgroup uint2 totals[8];
const uint tid = sg * 32u + lane, slots = 8u * uint(W);
atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
uint expert[4] = {}, pos[4] = {};
EACH(q, 4) { const uint at = tid + 256u * q; if (at < slots) { expert[q] = ids[at] & 255u; pos[q] = atomic_fetch_add_explicit(&counts[expert[q]], 1u, memory_order_relaxed); } }
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint count = atomic_load_explicit(&counts[tid], memory_order_relaxed);
const uint2 here = uint2(count, (count + 15u) / 16u), offset = simd_prefix_exclusive_sum(here);
if (lane == 31u) totals[sg] = offset + here;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint2 before = simd_prefix_exclusive_sum(lane < 8u ? totals[lane] : uint2(0u));
const uint2 first = simd_broadcast(before, ushort(sg)) + offset;
if (tid == 8u) frag_count[0] = before.y;
start[tid] = first.x;
threadgroup_barrier(mem_flags::mem_threadgroup);
EACH(q, 4) { const uint at = tid + 256u * q; if (at < slots) list[start[expert[q]] + pos[q]] = at; }
for (uint q = 0; q < here.y; ++q) { frags[3u * (first.y + q)] = tid; frags[3u * (first.y + q) + 1u] = first.x + 16u * q; frags[3u * (first.y + q) + 2u] = min(16u, count - 16u * q); }
"""
	private static let routeKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_route", inputNames: ["ids"], outputNames: ["frags", "list", "frag_count"],
		source: routeSource, header: plainHeader, ensureRowContiguous: true)

	/// The numbers of four neighbouring columns: the packets' own, then two of them times 256. What a tiny number loses there it loses here.
	static let numbers = """
inline bfloat4 replay_numbers(float4 v) {
  const bfloat4 z = bfloat4(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f));
  return bfloat4(float4(z) * float4(1.0f, 1.0f, 256.0f, 256.0f));
}

"""

	/// The eight codes of a word as c, 16 c, c, 16 c in FP16, without a conversion: under the exponent of 1024 a code n < 1024 is 1024 + n.
	static let codes = """
inline half2 replay_code(uint n) { return as_type<half2>(n | 0x64006400u) - 1024.0h; }
struct Codes { half2 a, b, c, d; };                   // columns 0 and 4, 1 and 5, 2 and 6, 3 and 7
inline Codes replay_codes(uint lo) {
  const uint hi = lo >> 8u;
  return {replay_code(lo & 0x000F000Fu), replay_code(lo & 0x00F000F0u), replay_code(hi & 0x000F000Fu), replay_code(hi & 0x00F000F0u)};
}

"""

	/// A lane's block of pairs: four outputs of gate, then of up, scales before biases. q = 16 half + 4 step + block.
	static let unpack = """
inline bool small_has(const device uint* keys, uint e) { return ((keys[32u + (e >> 5u)] >> (e & 31u)) & 1u) == 0u; }
inline void small_pairs(const device uint* pairs, const device uint* keys, uint unit, uint q, thread uint4* mine) {
  const uint4 low = ((const device uint4*)pairs)[unit * 40u + q]; const uint high = pairs[unit * 160u + 128u + q];
  EACH(g, 2) {
    const ushort4 f = as_type<ushort4>(g == 0u ? low.xy : low.zw), t = ushort4(uint4(high >> (16u * g)) >> uint4(0u, 4u, 8u, 12u)) & ushort4(15);
    const ushort4 key = (f >> ushort4(14)) | ((t & ushort4(7)) << ushort4(2)), sign = (t >> ushort4(3)) << ushort4(15);
    ushort4 ks, kb;
    EACH(j, 4) { const ushort2 v = as_type<ushort2>(keys[key[j]]); ks[j] = v.x; kb[j] = v.y; }
    mine[g] = uint4(as_type<uint2>(ushort4((ks | (f & ushort4(127))) ^ sign)), as_type<uint2>(ushort4((kb | ((f >> ushort4(7)) & ushort4(127))) ^ sign)));
  }
}

"""
	private static let blockOf = """
const uint q = thread_index_in_simdgroup, unit = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
const uint n = (unit >> 2u) * 16u + (q & 3u) * 4u, group = ((q >> 2u) & 3u) * 8u + 2u * (unit & 3u) + (q >> 4u);
ushort4 s[2], b[2];
EACH(g, 2) EACH(j, 4) {
  const uint at = (e * 1024u + g * 512u + n + j) * 32u + group;
  s[g][j] = as_type<ushort>(s_r[at]); b[g][j] = as_type<ushort>(b_r[at]);
}

"""
	private static let packKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_pack", inputNames: ["s_r", "b_r", "keys"], outputNames: ["pairs", "outside"],
		source: blockOf + """
uint4 low = 0u; uint high = 0u; bool out = false;
EACH(g, 2) EACH(j, 4) {
  const uint sv = s[g][j], bv = b[g][j], want = (sv & 0x7f80u) | ((bv & 0x7f80u) << 16u) | 0x80000000u;
  uint key = 32u;
  EACH(i, 32) if (keys[i] == want) key = min(key, i);
  out = out || key == 32u || ((sv ^ bv) & 0x8000u) == 0u; key &= 31u;
  low[2u * g + (j >> 1u)] |= ((sv & 127u) | ((bv & 127u) << 7u) | ((key & 3u) << 14u)) << (16u * (j & 1u));
  high |= ((key >> 2u) | ((sv >> 15u) << 3u)) << (16u * g + 4u * j);
}
const uint base = (e * 128u + unit) * 160u;
((device uint4*)(pairs + base))[q] = low; pairs[base + 128u + q] = high;
const uint any_out = uint(simd_any(out));
if (q == 0u) outside[e * 128u + unit] = any_out;
""", header: plainHeader, ensureRowContiguous: true)
	/// Each pair as the tile unpacks it against the bank's.
	private static let unpackKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_unpack", inputNames: ["s_r", "b_r", "pairs", "keys"], outputNames: ["wrong"],
		source: blockOf + """
uint4 mine[2]; bool bad = false;
if (small_has(keys, e)) {
  small_pairs(pairs, keys, e * 128u + unit, q, mine);
  EACH(g, 2) bad = bad || any(as_type<ushort4>(mine[g].xy) != s[g]) || any(as_type<ushort4>(mine[g].zw) != b[g]);
}
const uint any_bad = uint(simd_any(bad));
if (q == 0u) wrong[e * 128u + unit] = any_bad;
""", header: plainHeader + unpack, ensureRowContiguous: true)

	static let prepSource = """
// One token a threadgroup, 512 columns a SIMD group, 16 a lane: what a lane of the packets adds in one step.
const uint token = threadgroup_position_in_grid.y, step = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint at = token * 2048u + step * 512u + lane * 16u;
threadgroup uint wild[4];
float sum = 0.0f, up = 0.0f, down = 0.0f; int low = 1000, high = 0;
EACH(h, 4) {
  const bfloat4 b = *(const device bfloat4*)(x + at + 4u * h);
  const float4 v = float4(b), p = max(v, 0.0f), n = max(-v, 0.0f);
  sum += v[0] + v[1] + v[2] + v[3];
  up += (p.x + p.y) + (p.z + p.w); down += (n.x + n.y) + (n.z + n.w);
  const uint4 m = uint4(as_type<ushort4>(b)) & 0x7fffu, e = m >> 7u, sig = (m & 127u) | select(uint4(0u), uint4(128u), e != 0u);
  const int4 bit = select(int4(max(e, 1u) + ctz(sig | 256u)) - 134, int4(1000), sig == 0u);
  low = min(low, min(min(bit.x, bit.y), min(bit.z, bit.w))); high = max(high, int(max(max(e.x, e.y), max(e.z, e.w))));
  *(device bfloat4*)(xs + at + 4u * h) = replay_numbers(v);
}
sums[token * 128u + step * 32u + lane] = sum;
// Outside 2^-60 ... 2^60 nothing is claimed, for the whole token. (low = 1000: sixteen zeros.) The factor's 2^-18 covers the roundings of up and down.
const bool tame = low == 1000 || (low > -60 && high < 187);
const bool exact = low == 1000 || (max(up, down) * (15.0f * (1.0f + 0x1p-18f)) < as_type<float>(uint(clamp(low, -60, 60) + 24 + 127) << 23));
const uint word = simd_or(uint(!exact) << lane), outside = simd_or(uint(!tame));
if (lane == 0u) wild[step] = outside;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u) marks[token * 4u + step] = (wild[0] | wild[1] | wild[2] | wild[3]) != 0u ? 0xffffffffu : word;
"""
	private static let prepKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_prep", inputNames: ["x"], outputNames: ["xs", "sums", "marks"],
		source: prepSource, header: plainHeader + numbers, ensureRowContiguous: true)
	/// `prepSource` with the marks by SIMD group: word s of a token has byte k for step k.
	private static let wordPrepSource = """
// One token a threadgroup, 512 columns a SIMD group, 16 a lane: what a lane of the packets adds in one step.
const uint token = threadgroup_position_in_grid.y, step = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint at = token * 2048u + step * 512u + lane * 16u;
threadgroup uint wild[4], words[4];
float sum = 0.0f, up = 0.0f, down = 0.0f; int low = 1000, high = 0;
EACH(h, 4) {
  const bfloat4 b = *(const device bfloat4*)(x + at + 4u * h);
  const float4 v = float4(b), p = max(v, 0.0f), n = max(-v, 0.0f);
  sum += v[0] + v[1] + v[2] + v[3];
  up += (p.x + p.y) + (p.z + p.w); down += (n.x + n.y) + (n.z + n.w);
  const uint4 m = uint4(as_type<ushort4>(b)) & 0x7fffu, e = m >> 7u, sig = (m & 127u) | select(uint4(0u), uint4(128u), e != 0u);
  const int4 bit = select(int4(max(e, 1u) + ctz(sig | 256u)) - 134, int4(1000), sig == 0u);
  low = min(low, min(min(bit.x, bit.y), min(bit.z, bit.w))); high = max(high, int(max(max(e.x, e.y), max(e.z, e.w))));
  *(device bfloat4*)(xs + at + 4u * h) = replay_numbers(v);
}
sums[token * 128u + step * 32u + lane] = sum;
// Outside 2^-60 ... 2^60 nothing is claimed, for the whole token. (low = 1000: sixteen zeros.) The factor's 2^-18 covers the roundings of up and down.
const bool tame = low == 1000 || (low > -60 && high < 187);
const bool exact = low == 1000 || (max(up, down) * (15.0f * (1.0f + 0x1p-18f)) < as_type<float>(uint(clamp(low, -60, 60) + 24 + 127) << 23));
const uint word = simd_or(uint(!exact) << lane), outside = simd_or(uint(!tame));
if (lane == 0u) { wild[step] = outside; words[step] = word; }
threadgroup_barrier(mem_flags::mem_threadgroup);
// Each output word now collects one SIMD group's byte from all four steps.
if (lane == 0u) {
  uint mask = 0u;
  EACH(k, 4) mask |= ((words[k] >> (8u * step)) & 255u) << (8u * k);
  marks[token * 4u + step] = (wild[0] | wild[1] | wild[2] | wild[3]) != 0u ? 0xffffffffu : mask;
}
"""
	private static let wordPrepKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_prep_words", inputNames: ["x"], outputNames: ["xs", "sums", "marks"],
		source: wordPrepSource, header: plainHeader + numbers, ensureRowContiguous: true)

	static let tileHeader = """
// LIVE: rows a lane holds. 1 for up to 8 rows, 2 for up to 16. A 16 x 16 fragment gives a lane four columns from kx on and rows ry, ry + 8.
template <int LIVE>
inline void replay_tile(
    const device bfloat* xs, const device float* sums, const device uint* marks, const device uint* panel, const device ushort* coef,
    const device uint* list, device bfloat* y, threadgroup float4* hold, threadgroup float* spare, uint3 f, uint cb, uint sid, uint lane) {
  const uint e = f.x, own = f.z;
  const uint kx = 4u * ((lane & 1u) + ((lane >> 2) & 2u)), ry = ((lane >> 1) & 3u) + ((lane >> 2) & 4u);
  const uint ic = (e * 32u + (cb >> 1u)) * 2048u + (cb & 1u) * 16u + kx;
#ifdef STREAM_CODES
  const device uint* codes = panel + (e * 32u + cb) * 8192u + sid * 128u + 4u * lane;
#else
  const device uint* codes = panel + ((e * 32u + cb) * 32u + 2u * sid) * 288u + 32u + 4u * lane;
#endif
  uint4 next = *(const device uint4*)codes;            // asked for before anything is waited for
  uint slot[LIVE], tok[LIVE], own_marks[LIVE], evs = 0u;
  EACH(r, LIVE) {
    const uint at = ry + 8u * r; slot[r] = list[f.y + min(at, own - 1u)]; tok[r] = slot[r] >> 3u;
    const uint4 b = (*(const device uint4*)(marks + tok[r] * 4u) >> (8u * sid)) & 255u;
    own_marks[r] = at < own ? (b.x | (b.y << 8u)) | ((b.z << 16u) | (b.w << 24u)) : 0u;
    evs |= own_marks[r];
  }
  evs = simd_or(evs);
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto cw = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto q = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>, remove_addrspace_t<decltype(cw)>, float>();
  if (LIVE == 1) EACH(j, 4) ca[4 + j] = bfloat(0);      // the row it has not, once for all products
  _Pragma("clang loop unroll(disable)")
  for (uint pair = 0; pair < 4u; ++pair) {            // packets' lanes 8 sid + 2 pair and the next one
    const uint h = 2u * sid + (pair >> 1u), pr = pair & 1u;
    float4 acc[2][2 * LIVE];
    EACH(s, 2) EACH(v, 2 * LIVE) acc[s][v] = 0.0f;
    // The loop twice: a pair of lanes in which no sum is marked runs the copy without the marked path.
    auto steps = [&](auto marked) {
    constexpr bool MARKED = decltype(marked)::value;
    _Pragma("clang loop unroll(disable)")
    for (uint k = 0; k < 4u; ++k) {
      const uint4 w4 = next;
      const uint after = 4u * pair + k + 1u;  // the next step's codes, into the next pair too
      if (after < 16u) {
#ifdef STREAM_CODES
        next = *(const device uint4*)(codes + after * 512u);
#else
        next = *(const device uint4*)(codes + ((after & 3u) * 8u + (after >> 3u)) * 288u + ((after >> 2u) & 1u) * 128u);
#endif
      }
      const device bfloat* c = (const device bfloat*)coef + ic + (8u * k + h) * 64u;
      const float4 sg = float4(*(const device bfloat4*)c), bg = float4(*(const device bfloat4*)(c + 32));
      const float4 su = float4(*(const device bfloat4*)(c + 16u * 2048u)), bu = float4(*(const device bfloat4*)(c + 16u * 2048u + 32u));
      float2 m[LIVE];
      EACH(r, LIVE) m[r] = *(const device float2*)(sums + tok[r] * 128u + k * 32u + 4u * h + 2u * pr);
      EACH(s, 2) {
        const uint l = 4u * h + 2u * pr + s;
        const uint2 w = s == 0u ? w4.xy : w4.zw;
        EACH(p, 2) {
          const Codes n = replay_codes(w[p]);
          cw[8 * p + 0] = n.a.x; cw[8 * p + 1] = n.b.x; cw[8 * p + 2] = n.c.x; cw[8 * p + 3] = n.d.x;
          cw[8 * p + 4] = n.a.y; cw[8 * p + 5] = n.b.y; cw[8 * p + 6] = n.c.y; cw[8 * p + 7] = n.d.y;
        }
        EACH(r, LIVE) {
          const bfloat4 a = *(const device bfloat4*)(xs + tok[r] * 2048u + k * 512u + 16u * l + kx);
          EACH(j, 4) ca[4 * r + j] = a[j];
        }
        op.run(ca, cw, q);
        float4 d[2 * LIVE];
        EACH(r, LIVE) EACH(j, 4) { d[r][j] = q[4 * r + j]; d[LIVE + r][j] = q[8 + 4 * r + j]; }
        const uint bit = 2u * pair + s;               // of the eight lanes this SIMD group has
        if (MARKED && ((evs >> (8u * k + bit)) & 1u) != 0u) {
          // The packets' own sums: their scaled inputs, their code numbers, four products in order, then the fours in order, from +0. The 32 lanes
          // share a row's 32 outputs and hand them on through threadgroup memory.
          uint left = 0u;                             // rows of this fragment whose sum is marked
          EACH(r, LIVE) left |= ((own_marks[r] >> (8u * k + bit)) & 1u) << (ry + 8u * r);
          left = simd_or(left);
          _Pragma("clang loop unroll(disable)")
          while (left != 0u) {
            const uint row = ctz(left), r8 = row & 7u; left &= left - 1u;
            const uint t = simd_broadcast(LIVE == 2 && row >= 8u ? tok[LIVE - 1] : tok[0], ushort(((r8 & 3u) << 1u) | ((r8 & 4u) << 2u)));
            const float4 a = float4(*(const device bfloat4*)(xs + t * 2048u + k * 512u + 16u * l + kx));
            EACH(i, 4) {                              // weight rows ry and ry + 8 of gate, then of up
              const float4 z = float4(float(half(cw[4 * i])), float(half(cw[4 * i + 1])), float(half(cw[4 * i + 2])), float(half(cw[4 * i + 3])));
              spare[(ry + 8u * i) * 4u + (kx >> 2u)] = (a.x * z.x + a.y * z.y + a.z * z.z + a.w * z.w);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float4 four = *(const threadgroup float4*)(spare + 4u * lane);
            float whole = 0.0f + four.x; whole += four.y; whole += four.z; whole += four.w;
            spare[128u + lane] = whole;               // a lane an output: 16 of gate, 16 of up
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float4 g0 = *(const threadgroup float4*)(spare + 128u + kx), g1 = *(const threadgroup float4*)(spare + 144u + kx);
            EACH(r, LIVE) { const bool4 here = bool4(row == ry + 8u * r); d[r] = select(d[r], g0, here); d[LIVE + r] = select(d[LIVE + r], g1, here); }
          }
        }
        EACH(r, LIVE) {
          acc[s][r] += sg * d[r] + m[r][s] * bg;
          acc[s][LIVE + r] += su * d[LIVE + r] + m[r][s] * bu;
        }
      }
    }
    };
    if ((evs & (0x03030303u << (2u * pair))) == 0u) steps(false_type()); else steps(true_type());
    EACH(v, 2 * LIVE) {
      threadgroup float4& to = hold[(h * 2u * LIVE + v) * 32u + lane];
      const float4 two = acc[0][v] + acc[1][v];
      to = pr == 0u ? two : to + two;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sid >= uint(LIVE) || ry + 8u * sid >= own) return;
  float4 out[2];
  EACH(g, 2) {
    float4 n[8];
    EACH(h, 8) n[h] = hold[(h * 2u * LIVE + g * LIVE + sid) * 32u + lane];
    out[g] = ((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7]));
  }
  const bfloat4 a = bfloat4(out[0]), u = bfloat4(out[1]);
  const bfloat4 v = a * front_sigmoid(a);
  *(device bfloat4*)(y + slot[sid] * 512u + cb * 16u + kx) = v * u;
}

"""

	static let tilesSource = """
// 32 blocks of 16 output columns across, a fragment of up to 16 rows of one expert down.
threadgroup float4 hold[8 * 32 * 4], spare[4 * 40];
const uint3 tg = threadgroup_position_in_grid;
const uint3 f = uint3(frags[3u * tg.y], frags[3u * tg.y + 1u], frags[3u * tg.y + 2u]);  // three words for every row of the grid
if (tg.y >= frag_count[0]) return;
if (f.z <= 8u) replay_tile<1>(xs, sums, marks, panel, coef, list, y, hold, (threadgroup float*)spare + 160u * simdgroup_index_in_threadgroup, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
else replay_tile<2>(xs, sums, marks, panel, coef, list, y, hold, (threadgroup float*)spare + 160u * simdgroup_index_in_threadgroup, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
	/// Three savings of the tile with 20-bit pairs, each its own switch: `sumLate`: a row's sum is read where it is added; `rowShare`: a SIMD
	/// group reads each row's slot and marks once; `markWord`: the marks a SIMD group needs lie in one word. The order of all FP32 steps stays.
	/// `DARKBLOOM_QWEN4_REPLAY_SUM_LATE=0`, `..._ROW_SHARE=0`, `..._MARK_WORD=0`; all three off: the tile without them.
	private static let sumLate = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_SUM_LATE")
	private static let rowShare = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_ROW_SHARE")
	private static let markWord = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_MARK_WORD")

	/// The streamed tile keeps the marks with the lane that read the ticket. `DARKBLOOM_QWEN4_REPLAY_LOCAL_MARKS=0`: not.
	static let localMarks = sumLate && rowShare && markWord && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_LOCAL_MARKS")
	/// A pair's first sum stays in its lane until the second is there. `DARKBLOOM_QWEN4_REPLAY_HOLD_PAIRS=0`: it goes through shared memory.
	static let holdPairs = localMarks && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_HOLD_PAIRS")

	/// `DARKBLOOM_QWEN4_REPLAY_SCALES_FIRST=0`: no. A tile asks for its 20-bit pairs at once: before it knows whether its expert has them, and before the
	/// rows' places and marks; the marks are joined across the SIMD group last. An expert without pairs then overwrites them from `coef`. The pairs are
	/// there for every expert and a key has five bits, so all reads stay inside. Only the order of the reads changes, no arithmetic.
	static let scalesFirst = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_SCALES_FIRST")
	static func scalesAhead(_ text: String) -> String? {
		let join = "  evs = simd_or(evs);\n", stored = "  simdgroup_barrier(mem_flags::mem_threadgroup);\n  float4 first"
		guard let out = changed(text, [
			(join, ""), (stored, stored.replacingOccurrences(of: "  float4 first", with: join + "  float4 first")),
			("  if (small_has(keys, e)) small_pairs(", "  small_pairs("), (", mine);\n  else {\n", ", mine);\n  if (!small_has(keys, e)) {\n"),
		]), let rows = out.range(of: "  uint slot[LIVE], tok[LIVE]"), let from = out.range(of: "  // Lane (kx, ry) has the pairs"),
			let to = out.range(of: "  EACH(g, 2) share[2u"), rows.lowerBound < from.lowerBound, from.lowerBound < to.lowerBound
		else { return nil }
		let before: String = String(out[..<rows.lowerBound]), pairs: String = String(out[from.lowerBound ..< to.lowerBound])
		let marks: String = String(out[rows.lowerBound ..< from.lowerBound]), rest: String = String(out[to.lowerBound...])
		return before + pairs + marks + rest
	}

	/// For each row, four lanes have the same ry and differ in bits 0 and 3 (kx / 4).
	/// Each takes both sums of one step. At step k all four read that lane, even for
	/// the last padded row. The shuffle is outside the marked-sum repair loop.
	private static let sharedSumChanges: [(from: String, to: String)] = [
		("    float4 acc[2][2 * LIVE];", """
    float2 pairSum[LIVE];
    EACH(r, LIVE) {
      const uint start = tok[r] * 128u + sid * 32u + pair * 8u;
      pairSum[r] = *(const device float2*)(sums + start + (kx >> 1u));
    }
    float4 acc[2][2 * LIVE];
"""),
		("      const uint4 w4 = next;", """
      const ushort owner = ushort((lane & 22u) | (k & 1u) | ((k & 2u) << 2u));
      const uint4 w4 = next;
"""),
		("const float ms = sums[tok[r] * 128u + k * 32u + l];",
		 "const float ms = simd_shuffle(pairSum[r][s], owner);"),
	]

	/// Pair-major instead of step-major, keeping the scalar sum and the marks unchanged.
	/// Use only with the matching tile, after the load has chosen its code order.
	static func scheduled(_ base: Plan, _ schedule: Schedule) -> Plan? {
		let store: String = "sums[token * 128u + step * 32u + lane] = sum;"
		let paired: String = "sums[token * 128u + (lane >> 1u) * 8u + step * 2u + (lane & 1u)] = sum;"
		guard base.small, sumLate, markWord, widths.contains(base.rows),
			let sumsText: String = changed(wordPrepSource, schedule.contains(.sharedSums) ? [(store, paired)] : []),
			let prepText = schedule.preparedRows(sumsText, units: base.units),
			let small: String = changed(tileHeader, smallChanges),
			let tile: String = base.units ? changed(small, unitChanges) : small
		else { return nil }
		let stream: Bool = base.banks.streamed
		let prefix: String = (stream ? "#define STREAM_CODES 1\n" : "") + (base.units ? numbers + unitCodes : "")
		let name: String = base.units ? "units" : stream ? "stream" : "panel"
		guard let kernel: MLXFast.MLXFastKernel = makeTiles(
			"qwen4_replay_schedule_\(schedule.rawValue)_" + name, prefix + tile, small: true,
			keepMarks: stream && localMarks, shareSums: schedule.contains(.sharedSums), schedule: schedule)
		else { return nil }
		let w: Int = base.rows
		let prep: Launch = MLXFast.metalKernel(
			name: "qwen4_replay_prep_layout_\(schedule.rawValue & 33)" + (base.units ? "_raw" : ""), inputNames: ["x"], outputNames: ["xs", "sums", "marks"],
			source: prepText, header: plainHeader + numbers, ensureRowContiguous: true
		).prepare(
			grid: (128, w, 1), threadGroup: (128, 1, 1),
			outputShapes: [[w, 2048], [w, 128], [w, 4]], outputDTypes: [.bfloat16, .float32, .uint32])
		return Plan(
			rows: w, small: true, route: base.route, prep: prep, tiles: tilesLaunch(kernel, rows: w, filled: false),
			tail: base.tail, banks: base.banks, bound: base.bound, without: base.without, units: base.units, scheduling: schedule)
	}

	/// `text`: `tileHeader`, or for `small` the one with `smallChanges`.
	private static func makeTiles(_ name: String, _ text: String, small: Bool = false, keepMarks: Bool = false, shareSums: Bool = false, schedule: Schedule = []) -> MLXFast.MLXFastKernel? {
		guard var body = small ? changed(tilesSource, smallSource) : tilesSource else { return nil }
		var head = matrixHeader + activation + codes + (small ? unpack : "") + text
		var label = name
		if small {
			if scalesFirst {
				guard let ahead = scalesAhead(head) else { return nil }
				head = ahead
				label += "_a"
			}
			if sumLate || rowShare || markWord {
				// The codes stay live across steps. Keep the tile and all of its helpers in the kernel.
				head = head.replacingOccurrences(of: "inline ", with: "[[clang::always_inline]] inline ")
				head = head.replacingOccurrences(of: "[&](auto marked)", with: "[&] [[clang::always_inline]] (auto marked)")
			}
			func replace(_ source: inout String, _ before: String, _ after: String, _ count: Int) -> Bool {
				guard source.components(separatedBy: before).count == count + 1 else { return false }
				source = source.replacingOccurrences(of: before, with: after)
				return true
			}
			label += (sumLate ? "_s1" : "_s0") + (rowShare ? "r1" : "r0") + (markWord ? "m1" : "m0")
			if sumLate {
				guard replace(&head, """
      float2 m[LIVE];
      EACH(r, LIVE) m[r] = *(const device float2*)(sums + tok[r] * 128u + k * 32u + 4u * h + 2u * pr);

""", "", 1) else { return nil }
				guard replace(&head, "          acc[s][r] += ", "          const float ms = sums[tok[r] * 128u + k * 32u + l];\n          acc[s][r] += ", 1) else { return nil }
				guard replace(&head, "m[r][s]", "ms", 2) else { return nil }
			}
			if shareSums {
				guard let shared: String = changed(head, sharedSumChanges) else { return nil }
				head = shared
			}
			if rowShare && markWord {
				guard replace(&head, """
  EACH(r, LIVE) {
    const uint at = ry + 8u * r; slot[r] = list[f.y + min(at, own - 1u)]; tok[r] = slot[r] >> 3u;
    const uint4 b = (*(const device uint4*)(marks + tok[r] * 4u) >> (8u * sid)) & 255u;
    own_marks[r] = at < own ? (b.x | (b.y << 8u)) | ((b.z << 16u) | (b.w << 24u)) : 0u;
    evs |= own_marks[r];
  }

""", """
  // Lanes 0 through own-1 each read one slot and one vector of marks.
  uint ticket = 0u, packed = 0u;
  if (lane < own) {
    ticket = list[f.y + lane];
    packed = marks[(ticket >> 3u) * 4u + sid];
  }
  EACH(r, LIVE) {
    const uint at = ry + 8u * r;
    slot[r] = simd_shuffle(ticket, ushort(min(at, own - 1u)));
    tok[r] = slot[r] >> 3u;
    own_marks[r] = simd_shuffle(packed, ushort(at));
    evs |= own_marks[r];
  }

""", 1) else { return nil }
			} else if rowShare {
				guard replace(&head, """
  EACH(r, LIVE) {
    const uint at = ry + 8u * r; slot[r] = list[f.y + min(at, own - 1u)]; tok[r] = slot[r] >> 3u;
    const uint4 b = (*(const device uint4*)(marks + tok[r] * 4u) >> (8u * sid)) & 255u;
    own_marks[r] = at < own ? (b.x | (b.y << 8u)) | ((b.z << 16u) | (b.w << 24u)) : 0u;
    evs |= own_marks[r];
  }

""", """
  // Lanes 0 through own-1 each read one slot and one vector of marks.
  uint ticket = 0u, packed = 0u;
  if (lane < own) {
    ticket = list[f.y + lane];
    const uint4 b = (((const device uint4*)marks)[ticket >> 3u] >> (8u * sid)) & 255u;
    packed = (b.x | (b.y << 8u)) | ((b.z << 16u) | (b.w << 24u));
  }
  EACH(r, LIVE) {
    const uint at = ry + 8u * r;
    slot[r] = simd_shuffle(ticket, ushort(min(at, own - 1u)));
    tok[r] = slot[r] >> 3u;
    own_marks[r] = simd_shuffle(packed, ushort(at));
    evs |= own_marks[r];
  }

""", 1) else { return nil }
			} else if markWord {
				guard replace(&head, """
    const uint4 b = (*(const device uint4*)(marks + tok[r] * 4u) >> (8u * sid)) & 255u;
    own_marks[r] = at < own ? (b.x | (b.y << 8u)) | ((b.z << 16u) | (b.w << 24u)) : 0u;

""", "    own_marks[r] = at < own ? marks[tok[r] * 4u + sid] : 0u;\n", 1) else { return nil }
			}
			if keepMarks {
				guard let local = changed(head, localChanges) else { return nil }
				head = local
				label += "_local_marks"
				if holdPairs {
					guard let adjusted = changed(head, holdPairsChanges) else { return nil }
					head = adjusted
					label += "_hold_pairs"
				}
			}
		}
		if !schedule.isEmpty {
			guard small, let edited = schedule.rewrite(header: head, source: body) else { return nil }
			(head, body) = edited
		}
		return MLXFast.metalKernel(
			name: label, inputNames: ["xs", "sums", "marks", "panel", "coef"] + (small ? ["pairs", "keys"] : []) + ["frags", "list", "frag_count"], outputNames: ["y"],
			source: body, header: head, ensureRowContiguous: true)
	}
	private static let tilesKernel = makeTiles("qwen4_replay_front_tiles", tileHeader)
	private static let smallTilesKernel = changed(tileHeader, smallChanges).flatMap { makeTiles("qwen4_replay_front_tiles_20", $0, small: true) }
	private static let streamTiles = changed(tileHeader, smallChanges).flatMap {
		makeTiles("qwen4_replay_front_stream", "#define STREAM_CODES 1\n" + $0, small: true, keepMarks: localMarks)
	}

	/// Keep the first sum of each pair in this lane. Only the second and fourth iterations
	/// write to shared memory. Both halves still use (a + b) + (c + d).
	private static let holdPairsChanges: [(from: String, to: String)] = [
		("  float4 first[2 * LIVE];                             // the first half's sum, while `hold` takes the second's", "  float4 first[2 * LIVE];"),
		(#"""
      if (pair == 2u) first[v] = to;
      to = pr == 0u ? two : pair == 1u ? to + two : first[v] + (to + two);
"""#, #"""
      if (pr == 0u) first[v] = two;
      else to = pair == 1u ? first[v] + two : to + (first[v] + two);
"""#),
	]

	/// Lane i reads row i and unused lanes have zero marks. The OR of the words therefore gives the same union as the
	/// four copies per row in the matrix layout. For a marked bit, lane i contributes bit i, still visited in row order.
	private static let localChanges: [(from: String, to: String)] = [
		("own_marks[LIVE], ", ""),
		("    own_marks[r] = simd_shuffle(packed, ushort(at));\n    evs |= own_marks[r];\n", ""),
		("  evs = simd_or(evs);\n", "  evs = simd_or(packed);\n"),
		("""
          uint left = 0u;                             // rows of this fragment whose sum is marked
          EACH(r, LIVE) left |= ((own_marks[r] >> (8u * k + bit)) & 1u) << (ry + 8u * r);
          left = simd_or(left);
          _Pragma("clang loop unroll(disable)")
          while (left != 0u) {
            const uint row = ctz(left), r8 = row & 7u; left &= left - 1u;
            const uint t = simd_broadcast(LIVE == 2 && row >= 8u ? tok[LIVE - 1] : tok[0], ushort(((r8 & 3u) << 1u) | ((r8 & 4u) << 2u)));
""", """
          uint left = simd_or(((packed >> (8u * k + bit)) & 1u) << lane);
          _Pragma("clang loop unroll(disable)")
          while (left != 0u) {
            const uint row = ctz(left); left &= left - 1u;
            const uint t = simd_broadcast(ticket, ushort(row)) >> 3u;
"""),
	]

	private static let smallSource: [(from: String, to: String)] = [
		("hold[8 * 32 * 4], spare[4 * 40];", "hold[4 * 32 * 4], spare[4 * 40]; threadgroup uint4 share[4 * 64];"),
		("replay_tile<1>(xs, sums, marks, panel, coef, list, y, hold,", "replay_tile<1>(xs, sums, marks, panel, coef, pairs, keys, list, y, hold, share + 64u * simdgroup_index_in_threadgroup,"),
		("replay_tile<2>(xs, sums, marks, panel, coef, list, y, hold,", "replay_tile<2>(xs, sums, marks, panel, coef, pairs, keys, list, y, hold, share + 64u * simdgroup_index_in_threadgroup,"),
	]
	/// The tile with `Small`: the pairs from `share`, and `hold` with one place a SIMD group for the sum of its two halves.
	static let smallChanges: [(from: String, to: String)] = [
		("const device ushort* coef,", "const device ushort* coef, const device uint* pairs, const device uint* keys,"),
		("threadgroup float4* hold,", "threadgroup float4* hold, threadgroup uint4* share,"),
		("  _Pragma(\"clang loop unroll(disable)\")\n  for (uint pair = 0;", """
  // Lane (kx, ry) has the pairs of half ry / 4 and step ry % 4 for its four columns; every lane writes its own place and reads those of its columns.
  uint4 mine[2];
  if (small_has(keys, e)) small_pairs(pairs, keys, (e * 32u + cb) * 4u + sid, 4u * ry + (kx >> 2u), mine);
  else {
    const device ushort* c = coef + ic + ((ry & 3u) * 8u + 2u * sid + (ry >> 2u)) * 64u;
    EACH(g, 2) mine[g] = uint4(*(const device uint2*)(c + g * 16u * 2048u), *(const device uint2*)(c + g * 16u * 2048u + 32u));
  }
  EACH(g, 2) share[2u * (4u * ry + (kx >> 2u)) + g] = mine[g];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float4 first[2 * LIVE];                             // the first half's sum, while `hold` takes the second's
  _Pragma("clang loop unroll(disable)")
  for (uint pair = 0;
"""),
		("""
      const device bfloat* c = (const device bfloat*)coef + ic + (8u * k + h) * 64u;
      const float4 sg = float4(*(const device bfloat4*)c), bg = float4(*(const device bfloat4*)(c + 32));
      const float4 su = float4(*(const device bfloat4*)(c + 16u * 2048u)), bu = float4(*(const device bfloat4*)(c + 16u * 2048u + 32u));
""", """
      const threadgroup uint4* c = share + 2u * (4u * (4u * (pair >> 1u) + k) + (kx >> 2u));
      const uint4 c0 = c[0], c1 = c[1];
      const float4 sg = float4(as_type<bfloat4>(c0.xy)), bg = float4(as_type<bfloat4>(c0.zw)), su = float4(as_type<bfloat4>(c1.xy)), bu = float4(as_type<bfloat4>(c1.zw));
"""),
		("hold[(h * 2u * LIVE + v) * 32u + lane];", "hold[(sid * 2u * LIVE + v) * 32u + lane];"),
		("      to = pr == 0u ? two : to + two;", "      if (pair == 2u) first[v] = to;\n      to = pr == 0u ? two : pair == 1u ? to + two : first[v] + (to + two);"),
		("    float4 n[8];\n    EACH(h, 8) n[h]", "    float4 n[4];\n    EACH(h, 4) n[h]"),
		("((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7]))", "(n[0] + n[1]) + (n[2] + n[3])"),
	]

	// MARK: What the proof takes from the machine

	/// xorshift: the same inputs at every load.
	struct Draw {
		var state: UInt64
		mutating func next(_ n: Int) -> Int {
			state ^= state << 13
			state ^= state >> 7
			state ^= state << 17
			return Int((state >> 11) % UInt64(n))
		}
	}

	/// Fourteen experts made for the checks below. Sixteen neighbouring codes are one of 118 patterns, 102 of them different, in turn from row to row and from group to group:
	/// for each place b, beta at b and alpha everywhere else, (alpha, beta) = (0, 1) (0, 15) (1, 15) (15, 1) (15, 15) (0, 8) (8, 1); or all 0, 1, 2, 4, 8,
	/// 15. Every 64th row has only zeros. `count_wrong` has the same rule.
	struct Built {
		static let experts = 14
		let bank: [MLXArray]  // weights, scales and biases as a layer has them
		var replay: Bank

		init() {
			let (w, s, b, panel, coef) = Built.weights(), count = Built.experts
			bank = [
				MLXArray(w, [count, 1024, 256]), MLXArray(s, [count, 1024, 32]).view(dtype: .bfloat16),
				MLXArray(b, [count, 1024, 32]).view(dtype: .bfloat16),
			]
			let p = MLXArray(panel, [count, 1024, 288])
			replay = Bank(panel: p, coef: MLXArray(coef), small: (try? Small.make(bank[1], bank[2])) ?? nil, stream: (streamCodes ? pack(p) : nil).map { Stream(codes: $0, units: false) })
		}

		static func weights() -> (w: [UInt32], s: [UInt16], b: [UInt16], panel: [UInt32], coef: [UInt16]) {
			var patterns = [[UInt32]](repeating: [0, 0], count: 119)  // the last one: zeros
			for p in 0 ..< 118 {
				for i in 0 ..< 16 {
					let alpha = p < 112 ? 0x80F_F100 >> (4 * (p % 7)) : 0xF8_4210 >> (4 * (p - 112))
					let code = p < 112 && i == p / 7 ? 0x18F_1FF1 >> (4 * (p % 7)) : alpha
					patterns[p][i / 8] |= UInt32(code & 15) << UInt32(4 * (i % 8))
				}
			}
			let count = Built.experts
			var draw = Draw(state: 0x9E37_79B9_7F4A_7C15), w = [UInt32](repeating: 0, count: count * 1024 * 256)
			var s = [UInt16](repeating: 0, count: count * 1024 * 32), b = s
			var panel = [UInt32](repeating: 0, count: count * 1024 * 288), coef = [UInt16](repeating: 0, count: count * 1024 * 64)
			for e in 0 ..< count {
				for n in 0 ..< 1024 {
					let row = e * 1024 + n
					for g in 0 ..< 128 {
						let words = patterns[n % 64 == 63 ? 118 : (n + 37 * g + 11 * e) % 118]
						w[row * 256 + 2 * g] = words[0]
						w[row * 256 + 2 * g + 1] = words[1]
					}
					for g in 0 ..< 32 {
						// Scales of 2^-8 ... 2^-5 and biases some -7 times them; in the first half of the experts now and then a zero or an end of the
						// allowed range, more pairs of exponents than `Small` has keys for: those experts are read from `coef`, the others are not.
						let any = draw.next(32), odd = e < Built.experts / 2 ? any : 31, sign = UInt16(draw.next(2)) << 15
						let size = UInt16((119 + draw.next(4)) << 7 + draw.next(128))
						s[row * 32 + g] = (odd == 0 ? 0 : (odd == 1 ? 0x2B80 : (odd == 2 ? 0x4380 : size))) | sign
						b[row * 32 + g] = (odd == 3 ? 0 : (odd == 4 ? 0x2B80 : (odd == 5 ? 0x4380 : size + 0x0160))) | (sign ^ 0x8000)
						let at = ((e * 32 + n / 32) * 32 + g) * 64 + n % 32
						coef[at] = s[row * 32 + g]
						coef[at + 32] = b[row * 32 + g]
					}
				}
				for g in 0 ..< 1024 {  // as `bankSource` reads it
					for lane in 0 ..< 32 {
						let column = (lane & 1) + ((lane >> 2) & 2), base = g / 32 * 16 + ((lane >> 1) & 3) + ((lane >> 2) & 4)
						let at = (e * 1024 + g) * 288 + 32 + 4 * lane
						for r in 0 ..< 4 {
							let group = ((e * 1024 + base + (r & 1) * 8 + (r >> 1) * 512) * 32 + g % 32) * 8
							for i in 0 ..< 4 {
								let word: UInt32 = w[group + 2 * i + column / 2]
								let half: UInt32 = (word >> UInt32(16 * (column & 1))) & 0xFFFF
								let slot: Int = at + (i / 2) * 128 + 2 * (i & 1) + r / 2
								panel[slot] |= half << UInt32(16 * (r & 1))
							}
						}
					}
				}
			}
			return (w, s, b, panel, coef)
		}
	}

	private static func power(_ e: Int) -> Float { Float(sign: .plus, exponent: e, significand: 1) }
	/// The bf16 number with these bits in front; every number below has at most eight.
	private static func bits(_ v: Float) -> UInt16 { UInt16(truncatingIfNeeded: v.bitPattern >> 16) }
	private static let large: Float = 1_114_112  // 0x110000

	/// Sixteen activations in units of u, u, for `count_wrong`. 0 ..< 4320: for each ordered pair (a, b) of places, d a third one, six rows at three sizes:
	/// a large number beside a small one, which only a sum of 24 bits holds and which lie 33 bits apart as they are stored. Then one number of 1.5 * 2^59 on
	/// each place, times 15 the highest exponent there is, 63. Then the largest sum that `prep` lets pass. Then sixteen numbers of one sign, fifteen
	/// or all of them the same, whose sum lies up to four bits above its largest product and up to 2^67.9.
	static func rowForSums(_ q: Int) -> (whole: [Float], unit: Float) {
		var v = [Float](repeating: 0, count: 16)
		if q >= 4352 {
			if q == 4384 || q == 4400 { return ([Float](repeating: q == 4384 ? 255 : -255, count: 16), power(52)) }
			let kind = (q - 4352) / 16, sign: Float = kind % 2 == 0 ? 1 : -1
			v = [Float](repeating: sign * 69_632, count: 16)
			v[q % 16] = sign * [255, 1, 255, 17][kind / 2]
			return (v, power([-67, -20, 43, -40][kind / 2]))
		}
		if q >= 4320 {
			let a = q % 16
			guard q >= 4336 else {
				v[a] = 786_432
				return (v, power(40))
			}
			for (i, n) in [large, 4352, 11, 1].enumerated() { v[(a + 5 * i) % 16] = n }
			return (v, power(-20))
		}
		let size = q % 3, kind = q / 3 % 6, pair = q / 18, a = pair / 15, b = (a + 1 + pair % 15) % 16
		var d = (a + 5) % 16
		if d == b { d = (a + 6) % 16 }
		v[a] = kind == 3 ? -large : large
		v[b] = [255, 17, -255, 129, 255, 1][kind]
		if kind == 1 { v[d] = 4352 }
		if kind == 4 { v[d] = -large }
		return (v, power([[-67, -64, -67, -67, -67, -60][kind], -20, 39][size]))
	}

	/// Those rows as `rows` tokens, with neighbours of different size, each twice and more at different places; the last token has an infinity, a NaN
	/// or 1e38 in every group, and nothing is asked of it. The slots in fragments of every length from 1 to 16.
	static func sumsInput(rows: Int) -> (x: [UInt16], unit: [Float], frags: [UInt32], list: [UInt32]) {
		var x = [UInt16](repeating: 0, count: rows * 2048), unit = [Float](repeating: 0, count: rows * 128)
		for t in 0 ..< rows {
			for g in 0 ..< 128 {
				let at = t * 2048 + 16 * ((g + 43 * (t / 35)) % 128)
				if t == rows - 1 {
					x[at + g % 16] = [0x7F80, 0x7FC0, 0x7E96, 0xFF80][g % 4]
					x[at + (g + 7) % 16] = 0x3F80
					continue
				}
				let row = rowForSums(t % 35 + 35 * g)
				for i in 0 ..< 16 { x[at + i] = bits(row.whole[i] * row.unit) }
				unit[at / 16] = row.unit
			}
		}
		let list = (0 ..< 8 * rows).map { UInt32(8 * ($0 % rows) + $0 / rows) }, lengths = [16, 8, 13, 4, 16, 1, 10, 6, 3, 15, 2, 12, 5, 16, 9, 7, 14, 11]
		var frags = [UInt32](), first = 0
		while first < list.count {
			let count = frags.count / 3, length = min(lengths[count % lengths.count], list.count - first)
			frags += [UInt32(count % Built.experts), UInt32(first), UInt32(length)]
			first += length
		}
		return (x, unit, frags, list)
	}

	/// Marks for the same rows: in every token one sum of each pair of lanes, so that every pair of every tile runs the loop with the marked path. Those
	/// sums come from the shader, the others from the matrix units, and all of them fit but the last token's, of which nothing is asked.
	static func marksForSums(rows: Int, byGroup: Bool) -> [UInt32] {
		var marks = [UInt32](repeating: 0, count: 4 * rows)
		for t in 0 ..< rows {
			for pair in 0 ..< 16 {
				let word: Int = 4 * t + (t + pair) % 4
				let bit: Int = 2 * pair + (t / 70) % 2
				if byGroup {
					let place = 8 * (word % 4) + bit % 8
					marks[4 * t + bit / 8] |= UInt32(1) << UInt32(place)
				} else {
					marks[word] |= UInt32(1) << UInt32(bit)
				}
			}
		}
		return marks
	}

	/// Whole fronts on the built experts against the packets: rows whose totals are zeros of either sign, rows at the limit of `prep`'s test, then the
	/// numbers real activations never have. `marked`: what `prep` has to say to the first eleven, all groups or none.
	static func edgeInput(rows: Int) -> (x: [UInt16], ids: [UInt32], marked: [Bool]) {
		var draw = Draw(state: 0xD1B5_4A32_D192_ED03), x = [UInt16](repeating: 0, count: rows * 2048), ids = [UInt32]()
		func number(_ from: Int, _ to: Int) -> UInt16 {  // eight bits, an exponent of from ... to, either sign
			let size: Float = Float(128 + draw.next(128)) * power(from + draw.next(to - from + 1) - 7)
			return bits(draw.next(2) == 0 ? size : -size)
		}
		// The first passes, with 1,118,476 units. The others are marked: `prep` keeps back 2^-18 for its own roundings, so up to 1,118,481 units, which
		// would still fit, take the shader's way.
		let limits: [[Float]] = [[large, 4352, 11, 1], [large, 4352, 11, 2], [large, 4352, 17], [large, 4352, 17, 1]]
		for t in 0 ..< rows {
			for g in 0 ..< 128 {
				let at = t * 2048 + 16 * g, unit = power(-24 + (g + t) % 12)
				switch t {
				case 0: for i in 0 ..< 16 { x[at + i] = 0x8000 }
				case 1: for i in 0 ..< 16 { x[at + i] = number(-3, 1) | 0x8000 }
				case 2:
					x[at + g % 16] = bits(large * unit)
					x[at + (g + 1 + g / 16) % 16] = bits(-large * unit)
				case 3 ..< 11:
					for (i, n) in limits[(t - 3) % 4].enumerated() { x[at + (g + 5 * i) % 16] = bits(t < 7 ? n * unit : -n * unit) }
				case _ where (t + t / 16) % 4 == 3:  // ordinary neighbours of the others, not always a full fragment's last row
					for i in 0 ..< 16 { x[at + i] = number(-6, 0) }
				default:
					let kind = t / 4 % 12
					for i in 0 ..< 16 {
						switch kind {
						case 0: x[at + i] = number(-30, 4)
						case 1: x[at + i] = number(-132, -110)
						case 2: x[at + i] = number(-75, -62)
						case 3: x[at + i] = number(18, 24)
						case 4: x[at + i] = number(100, 100)
						case 5: x[at + i] = (16 * g + i) % 2048 == 17 * t % 2048 ? number(5, 6) : 0x8000
						default: x[at + i] = number(-6, 0)
						}
					}
					let odd: [[UInt16]] = [[0x7F80], [0xFF80], [0x7FC1], [0x7F80, 0xFF80], [0x7F7F, 0xFF7F], [0x7F00, 0xFF00]]
					if kind >= 6, g == 9 * t % 128 { for (i, v) in odd[kind - 6].enumerated() { x[at + 4 * (t % 4) + i] = v } }
				}
			}
			// Seven experts have every row, the others 1, 3, 5, 8, 12, 15 and what is left: short, full and partly filled tiles.
			var last = 0, end = 1
			while last < 6, t >= end {
				last += 1
				end += [3, 5, 8, 12, 15, rows][last - 1]
			}
			ids += (0 ..< 7).map { UInt32($0) } + [UInt32(7 + last)]
		}
		return (x, ids, (0 ..< 11).map { [4, 5, 6, 8, 9, 10].contains($0) })
	}

	/// In front of `tiles`' text: how many sums of sixteen products are not what whole numbers give, x in units of `unit`, for four outputs from row n on.
	/// A zero may have either sign. unit = 0: nothing is asked.
	static let countHeader = """
inline float4 count_wrong(const device bfloat* xs, float unit, uint e, uint n, uint g, float4 sums) {
  float4 wrong = 0.0f;
  if (unit == 0.0f) return wrong;
  _Pragma("clang loop unroll(disable)")
  for (uint j = 0; j < 4u; ++j) {
    const uint row = n + j, p = (row + 37u * g + 11u * e) % 118u, alpha = p < 112u ? 0x80FF100u >> (4u * (p % 7u)) : 0xF84210u >> (4u * (p - 112u));
    int sum = 0;
    _Pragma("clang loop unroll(disable)")
    for (uint i = 0; i < 16u; ++i) {
      const uint code = (p < 112u && i == p / 7u ? 0x18F1FF1u >> (4u * (p % 7u)) : alpha) & 15u;
      sum += int(float(xs[i]) * float(1u << (4u * (i & 1u))) / unit) * int(row % 64u == 63u ? 0u : code);
    }
    wrong[j] = float(!(sums[j] == float(sum) * unit));
  }
  return wrong;
}

"""
	/// The served launch, with accumulators that count instead: every other line of `tileHeader` stays, down to the tree that adds up the lanes.
	static let countChanges: [(from: String, to: String)] = [
		("acc[s][r] += sg * d[r] + m[r][s] * bg;",
		 "acc[s][r] += count_wrong(xs + tok[r] * 2048u + k * 512u + 16u * l, m[r][s], e, cb * 16u + kx, k * 32u + l, d[r]);"),
		("acc[s][LIVE + r] += su * d[LIVE + r] + m[r][s] * bu;",
		 "acc[s][LIVE + r] += count_wrong(xs + tok[r] * 2048u + k * 512u + 16u * l, m[r][s], e, 512u + cb * 16u + kx, k * 32u + l, d[LIVE + r]);"),
		("const bfloat4 v = a * front_sigmoid(a);", "const bfloat4 v = a + u;"),
		("+ cb * 16u + kx) = v * u;", "+ cb * 16u + kx) = v;"),
	]

	/// gate times its sigmoid for all 65,536 bf16 numbers, as `replay_tile` makes it (FOUR = 1) or as the packets do. Two launches: in one kernel the
	/// compiler finds both forms equal and drops the comparison.
	static let activationSource = """
const uint i = thread_position_in_grid.x;
bfloat v;
if (FOUR != 0) {
  const bfloat4 a = as_type<bfloat4>(ushort4(ushort(i & ~3u)) + ushort4(0, 1, 2, 3));
  v = bfloat4(a * front_sigmoid(a))[i & 3u];
} else {
  const bfloat a = as_type<bfloat>(ushort(i));
  v = a * Qwen4SharedSigmoid()(a);
}
value[i] = v;
"""

	/// Every bf16 number times each of the 16 codes at each of the 8 places of a word, as the replay makes both factors (OWN = 1) or as the packets do.
	static let productSource = """
const uint x = thread_position_in_grid.x, code = thread_position_in_grid.y & 15u, place = thread_position_in_grid.y >> 4u;
const float4 v = float4(as_type<bfloat>(ushort(x)));
const uint word = (code << (4u * place)) | (~(15u << (4u * place)) & (x * 0x9E3779B1u));   // the other seven codes: any
float product;
if (OWN != 0) {
  const Codes n = replay_codes(word);
  const half4 low = half4(n.a.x, n.b.x, n.c.x, n.d.x), high = half4(n.a.y, n.b.y, n.c.y, n.d.y);
  product = float(replay_numbers(v)[place & 3u]) * float((place < 4u ? low : high)[place & 3u]);
} else {
  const bfloat4 z = bfloat4(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f));
  product = float(z[place & 3u]) * float(half(ushort((word >> (16u * (place >> 2u))) & (15u << (4u * (place & 3u))))));
}
value[thread_position_in_grid.y * 65536u + x] = isnan(product) ? 0x7FC00000u : as_type<uint>(product);
"""

	/// Any NaN as one number: a NaN has to stand in the same place, its payload is not compared.
	static func plain(_ outputs: [MLXArray]) -> [MLXArray] {
		outputs.map { v in
			guard v.dtype == .bfloat16 else { return v }
			let bits = v.view(dtype: .uint16)
			return which(isNaN(v), MLXArray(UInt16(0x7FC0)), bits)
		}
	}

	/// Everything that does not depend on a layer, at one width; nil, or what is wrong. `packets` and `whole`: the five outputs of the front with all slots in
	/// packets and of the replay on this bank.
	static func machineFault(
		rows w: Int, plan: Plan, built: Built, packets: (_ x: MLXArray, _ ids: [UInt32]) -> [MLXArray]?,
		whole: (_ x: MLXArray, _ ids: [UInt32]) -> [MLXArray]?
	) throws -> String? {
		let stream = plan.small && plan.banks.streamed
		let prefix = (stream ? "#define STREAM_CODES 1\n" : "") + (plan.units ? numbers + unitCodes : "")
		let label: String = plan.units ? "_units" : stream ? "_stream" : plan.small ? "_20" : ""
		guard let base = Qwen4ExpExpertFront.wideGroupedHeader(), let base20 = plan.small ? changed(tileHeader, smallChanges) : tileHeader,
			let served = plan.units ? changed(base20, unitChanges) : base20, let text = changed(served, countChanges),
			let counting = plan.units ? changed(countHeader, unitCounts) : countHeader, let ownProducts = plan.units ? changed(productSource, unitProducts) : productSource,
			let countKernel = makeTiles("qwen4_replay_front_count" + label, prefix + counting + text, small: plan.small, keepMarks: stream && localMarks),
			let panel = stream ? built.replay.stream?.codes : built.replay.panel
		else { return "a text is not there" }
		let coefs = [panel, built.replay.coef] + (plan.small ? built.replay.small.map { [$0.pairs, $0.keys] } ?? [] : [])
		if plan.small, !(0 < (built.replay.small?.full.count ?? 0) && (built.replay.small?.full.count ?? 0) < Built.experts) { return "the made bank does not have both kinds of experts" }
		func input(_ x: [UInt16]) -> MLXArray { MLXArray(x, [1, w, 2048]).view(dtype: .bfloat16) }
		let sums = sumsInput(rows: w), edge = edgeInput(rows: w), count = sums.frags.count / 3, room = 3 * mostFragments(w) - sums.frags.count
		guard room >= 0 else { return "too many fragments" }
		let xs = plan.prep([input(sums.x)]), marks = plan.prep([input(edge.x)])
		guard xs.count == 3, marks.count == 3 else { return "a launch failed" }
		// The unit's own sums; the unit u stands where the sums of x are. Once without a mark, for the loop that has no marked path, and once for the other.
		let counter = tilesLaunch(countKernel, rows: w, filled: true)
		let unit = MLXArray(sums.unit, [w, 128]), list = MLXArray(sums.list), number = MLXArray([UInt32(count)])
		let frags = MLXArray(sums.frags + [UInt32](repeating: 0, count: room), [room / 3 + count, 3])
		let wrong = [[UInt32](repeating: 0, count: 4 * w), marksForSums(rows: w, byGroup: plan.small && markWord)].flatMap {
			counter([plan.units ? input(sums.x) : xs[0], unit, MLXArray($0, [w, 4])] + coefs + [frags, list, number])
		}
		let kernel = MLXFast.metalKernel(
			name: "qwen4_replay_front_activation", inputNames: ["none"], outputNames: ["value"],
			source: activationSource, header: base + "\n" + activation, ensureRowContiguous: true)
		let values = [1, 0].compactMap { four in
			kernel(
				[MLXArray([UInt32(0)])], template: [("FOUR", four)], grid: (65_536, 1, 1), threadGroup: (256, 1, 1),
				outputShapes: [[65_536]], outputDTypes: [.bfloat16]).first
		}
		let multiply = MLXFast.metalKernel(
			name: "qwen4_replay_front_products" + (plan.units ? "_units" : ""), inputNames: ["none"], outputNames: ["value"],
			source: ownProducts, header: plainHeader + numbers + codes + (plan.units ? unitCodes : ""), ensureRowContiguous: true)
		let products = [1, 0].compactMap { own in
			multiply(
				[MLXArray([UInt32(0)])], template: [("OWN", own)], grid: (65_536, 128, 1), threadGroup: (256, 1, 1),
				outputShapes: [[128, 65_536]], outputDTypes: [.uint32]).first
		}
		// x and x / 16 in turn, apart from `prep`: what both the unit and the whole numbers beside it read.
		var scaled = sums.x
		for i in scaled.indices { scaled[i] = bits(Float(bitPattern: UInt32(scaled[i]) << 16) * power(-4 * (i % 2))) }
		let asked = MLXArray(edge.marked.flatMap { [UInt32](repeating: $0 ? .max : 0, count: 4) }, [11, 4])
		guard wrong.count == 2, values.count == 2, products.count == 2, let want = packets(input(edge.x), edge.ids), let got = whole(input(edge.x), edge.ids) else {
			return "a launch failed"
		}
		let apart: [MLXArray] = [
			(stacked(wrong) .!= MLXArray(Float(0)).asType(.bfloat16)).asType(.int32).sum(),
			notEqual(plain([values[0]])[0], plain([values[1]])[0]).asType(.int32).sum(),
			notEqual(marks[2][0 ..< 11], asked).asType(.int32).sum(), notEqual(plain(want)[2], plain(got)[2]).asType(.int32).sum(),
			notEqual(plain([xs[0]])[0], plain([input(scaled).reshaped([w, 2048])])[0]).asType(.int32).sum(),
			notEqual(products[0], products[1]).asType(.int32).sum(),
		]
		try checkedEval(apart)
		let found = apart.map { $0.item(Int.self) }
		return found == [0, 0, 0, 0, 0, 0] ? nil : "the matrix units, the activation, prep or the products differ: \(found)"
	}

	/// `text` with each change made, or nil if one of them is not there exactly once.
	static func changed(_ text: String, _ changes: [(from: String, to: String)]) -> String? {
		var out = text
		for change in changes {
			guard out.components(separatedBy: change.from).count == 2 else { return nil }
			out = out.replacingOccurrences(of: change.from, with: change.to)
		}
		return out
	}

	/// Rows of their own for `tellingInputs`: (column, bf16 number). 1 and 2^-19 fit; 1 and 2^-21 are marked, also with the 1 in column 7, the last code of a
	/// half word; the third has numbers in four groups of lanes, for the order of the additions.
	static let known: [[(column: Int, bits: UInt16)]] = [
		[(0, 0x3F80), (1, 0x3600)], [(0, 0x3F80), (1, 0x3500)],
		[(0, 0x3F80), (1, 0x3600), (2, 0xBF80), (64, 0x3F80), (128, 0xBF80), (192, 0x3580)], [(0, 0x3500), (7, 0x3F80)],
	]

	/// Rows of two or three numbers each, in which another way to round shows in many results: x [rows, 2048] as bf16 numbers and ids [rows, 8]. By turns:
	/// 1 and 2^-20 in one group of 16 columns (the sum fits, scaled it does not) and 1 and 2^-23 (marked), for how the scaled sum is joined to the bias;
	/// 1, -1 and 2^-24 in three groups of lanes, for the order of the additions; the same with 2^-25 in one group, for a marked sum. Over the layers every
	/// step, lane and one of its 16 columns comes up, marked and not, in short and in full tiles. An expert has 1, 2, 3, 4, 8 or 16 rows: every length of a
	/// packet.
	static func tellingInputs(rows: Int, layer: Int) -> (x: [UInt16], ids: [UInt32]) {
		var draw = Draw(state: 0xA076_1D64_78BD_642F &+ UInt64(layer)), x = [UInt16](repeating: 0, count: rows * 2048)
		for t in 0 ..< rows {
			let row = t * 2048
			if t % 13 == 0 {
				for number in known[(t / 13 + layer) % known.count] { x[row + number.column] = number.bits }
				continue
			}
			let kind = (t + t / 34) % 4, group = (37 * t + layer) % 128, sign: UInt16 = draw.next(2) == 0 ? 0 : 0x8000
			var at = [16 * group + (5 * t + 3 * layer) % 16]
			while at.count < 3 {
				let next = kind == 2 ? (at[0] + 64 * (1 + draw.next(7)) + draw.next(64)) % 512 + at[0] / 512 * 512 : 16 * group + draw.next(16)
				if !at.contains(next) { at.append(next) }
			}
			x[row + at[0]] = 0x3F80
			x[row + at[1]] = [0x3580, 0x3400, 0x3380, 0x3300][kind] | sign
			if kind >= 2 { x[row + at[2]] = 0xBF80 }
		}
		var ids = [UInt32](), set = 0
		while ids.count < 8 * rows {
			for _ in 0 ..< min([1, 2, 3, 4, 8, 16][set % 6], rows - ids.count / 8) { ids += (0 ..< 8).map { UInt32((8 * (set + layer) + $0) % 256) } }
			set += 1
		}
		return (x, ids)
	}
}

// MARK: - The codes in the order of the matrix units

/// The copy of the codes (`streamCodes`) with the bits inside each word in another order: byte j has the code of column j for output r in its low half and
/// for output r + 8 in its high half. No word moves and no read changes. Two masks and a shift give the eight codes as bytes, all of them c, never 16 c; the
/// matrix units take them as INT8 and convert them, which the shader cores did before, and x goes in as it is. A product is the same x c: the packets'
/// (x / 16) (16 c) and the like are that number for every token `prep` lets pass, whose bits lie above 2^-60, and so is each sum that fits. A marked sum
/// makes the packets' own factors again.
///
/// Nothing here knows how the units' registers lie; the text puts column kx + j of output ry + 8 h in place 8 p + 4 h + j, as the one before does with halves.
/// The load has to show that an INT8 operand lies there too (`machineFault`). 104 and 128 rows use the same tile, so one order serves both, and it serves
/// both or neither: one copy is all there is room for.
///
/// Off by default: timed on an M5 Max at 128 rows it cost about 0.18 ms (bellum19, 4e3cdad2). `DARKBLOOM_QWEN4_REPLAY_UNIT_CODES=1`: offered.
extension Qwen4ExpReplayFront {
	static let unitCodesEnabled = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_UNIT_CODES"] == "1"

	/// The tile that serves, and two with a planted fault: the two outputs of a byte change places; a marked sum takes x for x / 16.
	enum UnitForm: String, CaseIterable { case served, swapped, plain }

	static let unitCodes = """
template <typename T> inline T unit_spread(T v) { v = (v | (v << 8u)) & 0x00FF00FFu; return (v | (v << 4u)) & 0x0F0F0F0Fu; }
template <typename T> inline T unit_word(T w) { return unit_spread(w & 0xFFFFu) | (unit_spread(w >> 16u) << 4u); }
inline uint unit_half(uint w, uint high) {               // the way back
  uint v = (w >> (4u * high)) & 0x0F0F0F0Fu; v = (v | (v >> 4u)) & 0x00FF00FFu; return (v | (v >> 8u)) & 0xFFFFu;
}
inline void unit_codes(uint w, thread char4& low, thread char4& high) {
  low = as_type<char4>(w & 0x0F0F0F0Fu); high = as_type<char4>((w >> 4u) & 0x0F0F0F0Fu);
}

"""

	/// `tileHeader` with `smallChanges`, for codes in this order and x itself in the place of `prep`'s numbers.
	static let unitChanges: [(from: String, to: String)] = [
		("get_left_input_cooperative_tensor<bfloat, half, float>", "get_left_input_cooperative_tensor<bfloat, int8_t, float>"),
		("get_right_input_cooperative_tensor<bfloat, half, float>", "get_right_input_cooperative_tensor<bfloat, int8_t, float>"),
		("const Codes n = replay_codes(w[p]);", "char4 low, high; unit_codes(w[p], low, high);"),
		("cw[8 * p + 0] = n.a.x; cw[8 * p + 1] = n.b.x; cw[8 * p + 2] = n.c.x; cw[8 * p + 3] = n.d.x;", "EACH(j, 4) cw[8 * p + j] = low[j];"),
		("cw[8 * p + 4] = n.a.y; cw[8 * p + 5] = n.b.y; cw[8 * p + 6] = n.c.y; cw[8 * p + 7] = n.d.y;", "EACH(j, 4) cw[8 * p + 4 + j] = high[j];"),
		(
			"const float4 a = float4(*(const device bfloat4*)(xs + t * 2048u + k * 512u + 16u * l + kx));",
			"const float4 a = float4(replay_numbers(float4(*(const device bfloat4*)(xs + t * 2048u + k * 512u + 16u * l + kx))));"
		),
		(
			"float4(float(half(cw[4 * i])), float(half(cw[4 * i + 1])), float(half(cw[4 * i + 2])), float(half(cw[4 * i + 3])))",
			"float4(float(char(cw[4 * i])), 16.0f * float(char(cw[4 * i + 1])), float(char(cw[4 * i + 2])), 16.0f * float(char(cw[4 * i + 3])))"
		),
	]
	private static let unitSwapped: [(from: String, to: String)] = [("unit_codes(w[p], low, high);", "unit_codes(w[p], high, low);")]
	private static let unitPlain: [(from: String, to: String)] = [
		("float4(replay_numbers(float4(*(const device bfloat4*)(xs + t * 2048u", "float4((float4(*(const device bfloat4*)(xs + t * 2048u")
	]
	/// `countHeader` for x itself: no column is scaled.
	static let unitCounts: [(from: String, to: String)] = [(" * float(1u << (4u * (i & 1u)))", "")]
	/// `productSource`: codes put into this order and taken out as the tile does, times x itself. Numbers that `prep` never lets pass count as 0.
	static let unitProducts: [(from: String, to: String)] = [
		("const Codes n = replay_codes(word);", "char4 low, high; unit_codes(unit_word(word), low, high);"),
		("  const half4 low = half4(n.a.x, n.b.x, n.c.x, n.d.x), high = half4(n.a.y, n.b.y, n.c.y, n.d.y);\n", ""),
		("float(replay_numbers(v)[place & 3u])", "v[place & 3u]"),
		(
			"value[thread_position_in_grid.y",
			"""
			const uint m = x & 0x7fffu, e = m >> 7u, sig = (m & 127u) | (e != 0u ? 128u : 0u);
			if (sig != 0u && !(int(max(e, 1u) + ctz(sig)) - 134 > -60 && e < 187u)) product = 0.0f;
			value[thread_position_in_grid.y
			"""
		),
	]

	private static func unitKernel(_ form: UnitForm) -> MLXFast.MLXFastKernel? {
		let edits: [(from: String, to: String)] = unitChanges + (form == .swapped ? unitSwapped : form == .plain ? unitPlain : [])
		guard let small = changed(tileHeader, smallChanges), let text = changed(small, edits) else { return nil }
		let head: String = "#define STREAM_CODES 1\n" + numbers + unitCodes + text
		return makeTiles("qwen4_replay_front_units_" + form.rawValue, head, small: true, keepMarks: localMarks)
	}

	private static let unitPack: MLXFast.MLXFastKernel? = changed(streamPackSource, [
		("= ((const device uint4*)(panel + i))[l];", "= unit_word(((const device uint4*)(panel + i))[l]);")
	]).map {
		MLXFast.metalKernel(
			name: "qwen4_replay_unit_pack", inputNames: ["panel"], outputNames: ["codes"], source: $0, header: plainHeader + unitCodes, ensureRowContiguous: true)
	}
	static func packUnits(_ panel: MLXArray) -> MLXArray? {
		let n = panel.dim(0)
		return unitPack?([panel], grid: (128, 32, n), threadGroup: (128, 1, 1), outputShapes: [[n, 32, 8192]], outputDTypes: [.uint32]).first
	}
	/// Every code of a layer against its bank, read back out of the new order. A text that is not there refuses all.
	private static let unitCheck = MLXFast.metalKernel(
		name: "qwen4_replay_unit_check", inputNames: ["w_r", "s_r", "b_r", "panel", "coef"], outputNames: ["wrong"],
		source: changed(bankSource, [
			("(p[(i / 2u) * hop + 2u * (i & 1u) + r / 2u] >> (16u * (r & 1u))) & 65535u", "unit_half(p[(i / 2u) * hop + 2u * (i & 1u) + r / 2u], r & 1u)")
		]) ?? "wrong[threadgroup_position_in_grid.z * 1024u + threadgroup_position_in_grid.y] = 1u;",
		header: plainHeader + unitCodes + "#define STREAM_CODES 1\n", ensureRowContiguous: true)
}


// Every thread of a replay SIMD group belongs to an 8 by 4 grid. Bits 1, 2,
// and 4 are the row. Bits 0 and 3 identify one of four adjacent column
// groups. These alternatives change how lanes exchange values, never the
// reduction tree, the input format on disk, or the acceptance policy.
extension Qwen4ExpReplayFront {
	struct Schedule: OptionSet, Sendable {
		let rawValue: Int
		static let sharedSums = Schedule(rawValue: 1)
		static let registerScales = Schedule(rawValue: 2)
		static let unrollUnits = Schedule(rawValue: 4)
		static let lookahead = Schedule(rawValue: 8)
		static let neighbour = Schedule(rawValue: 16)
		static let packedRows = Schedule(rawValue: 32)
		static let pairedProducts = Schedule(rawValue: 64)

		/// Write sixteen values together, in the order in which a SIMD
		/// group consumes them. Each of 4 groups owns 4 pairs of 4 steps.
		func preparedRows(_ input: String, units: Bool) -> String? {
			guard contains(.packedRows) else { return input }
			let place = "token * 2048u + (lane >> 3u) * 512u + ((lane >> 1u) & 3u) * 128u + step * 32u + (lane & 1u) * 16u"
			// The unit tensor reads b directly. Only the half-code tensor
			// undoes the power-of-two scaling through its weight mantissas.
			let value = units ? "b" : "replay_numbers(v)"
			return changed(input, [("xs + at + 4u * h) = replay_numbers(v);", "xs + " + place + " + 4u * h) = " + value + ";")])
		}

		/// For short fragments, put the two sets of eight rows in the diagonal
		/// blocks of one 16 by 32 input, with zero off-diagonal blocks. The
		/// two dots keep separate marks and packet accumulators. Each row
		/// still has only its original sixteen terms that can be nonzero.
		private func paired(_ input: String) -> String? {
			let start = "      EACH(s, 2) {\n        const uint l = 4u * h + 2u * pr + s;\n"
			let end = "        op.run(ca, cw, q);"
			guard let a = input.range(of: start), let b = input.range(of: end, range: a.upperBound ..< input.endIndex),
				let form = changed(input, [
					("matmul2d_descriptor(16, 32, 16,", "matmul2d_descriptor(16, 32, LIVE == 1 ? 32 : 16,"),
					("if (LIVE == 1) EACH(j, 4) ca[4 + j]", "if (LIVE == 1) EACH(j, 8) ca[4 + j]"),
					(String(input[a.lowerBound ..< b.upperBound]), """
      auto loadPair = [&] [[clang::always_inline]] (uint s) {
        const uint l = 4u * h + 2u * pr + s;
\(input[a.upperBound ..< b.lowerBound])      };
      if constexpr (LIVE == 1) {
        loadPair(0u); loadPair(1u);
        op.run(ca, cw, q);
      }
      EACH(s, 2) {
        const uint l = 4u * h + 2u * pr + s;
        if constexpr (LIVE == 2) { loadPair(s); op.run(ca, cw, q); }
"""),
					("ca[4 * r + j] = a[j]", "ca[(LIVE == 1 ? 12u * s : 4u * r) + j] = a[j]"),
					("q[4 * r + j]", "q[4u * (LIVE == 1 ? s : r) + j]"),
					("q[8 + 4 * r + j]", "q[8u + 4u * (LIVE == 1 ? s : r) + j]")
				]), [3, 9].contains(form.components(separatedBy: "cw[8 * p").count),
				form.components(separatedBy: "cw[4 * i").count == 5 else { return nil }
			let offset = "(LIVE == 1 ? 16u * s : 0u) + "
			return form.replacingOccurrences(of: "cw[8 * p", with: "cw[" + offset + "8 * p")
				.replacingOccurrences(of: "cw[4 * i", with: "cw[" + offset + "4 * i")
		}

		/// Change a matrix tile only when all expected pieces match. Both the
		/// old and new plans remain available until the load checks finish.
		func rewrite(header: String, source: String) -> (String, String)? {
			var h = header, b = source
			if contains(.unrollUnits) {
				// Issue the four steps together only for the integer operand.
				// The pair loop and both correction paths keep their order.
				let loop = "\n    for (uint k = 0; k < 4u; ++k) {"
				guard h.contains("get_right_input_cooperative_tensor<bfloat, int8_t, float>"),
					let head = changed(h, [("_Pragma(\"clang loop unroll(disable)\")" + loop,
						"_Pragma(\"clang loop unroll_count(4)\")" + loop)]) else { return nil }
				h = head
			}
			if contains(.packedRows) {
				let old = "k * 512u + 16u * l + kx"
				guard h.components(separatedBy: old).count == 3 else { return nil }
				h = h.replacingOccurrences(of: old, with: "512u * sid + 128u * pair + 32u * k + 16u * s + kx")
			}
			if contains(.registerScales) {
				// A lane has eight packed words in mine. The row of the lane
				// that produced its step is 4*(pair/2)+k. The column is ours.
				guard let head = changed(h, [
					("threadgroup uint4* share,", ""),
					("""
  EACH(g, 2) share[2u * (4u * ry + (kx >> 2u)) + g] = mine[g];
  simdgroup_barrier(mem_flags::mem_threadgroup);
""", ""),
					("""
      const threadgroup uint4* c = share + 2u * (4u * (4u * (pair >> 1u) + k) + (kx >> 2u));
      const uint4 c0 = c[0], c1 = c[1];
""", """
      const ushort producer = ushort((lane & 9u) | (k << 1u) | ((pair & 2u) << 3u));
      uint4 c0, c1;
      EACH(m, 4) {
        c0[m] = simd_shuffle(mine[0][m], producer);
        c1[m] = simd_shuffle(mine[1][m], producer);
      }
""")
				]), let body = changed(b, [("threadgroup uint4 share[4 * 64];", "")]) else { return nil }
				h = head
				b = body.replacingOccurrences(of: "share + 64u * simdgroup_index_in_threadgroup,", with: "")
			}
			if contains(.lookahead) {
				// Stream order is [step][SIMD group][lane]. Keep the codes
				// for two iterations in flight. The last two ask for nothing.
				guard h.contains("#define STREAM_CODES 1"), let head = changed(h, [
					("uint4 next = *(const device uint4*)codes;", "uint4 next = *(const device uint4*)codes, later = *(const device uint4*)(codes + 512u);"),
					("const uint after = 4u * pair + k + 1u;  // the next step's codes, into the next pair too\n      if (after < 16u) {", "const uint after = 4u * pair + k + 2u;\n      next = later;\n      if (after < 16u) {"),
					("next = *(const device uint4*)(codes + after * 512u);", "later = *(const device uint4*)(codes + after * 512u);")
				]) else { return nil }
				h = head
			}
			if contains(.neighbour) {
				// Reorder groups inside a pair of adjacent fragments. When both
				// belong to one expert they can read the same 32 KiB panel close
				// together. The grid has an even number of rows at both widths.
				guard let body = changed(b, [
					("const uint3 tg = threadgroup_position_in_grid;", """
const uint3 pos = threadgroup_position_in_grid;
const uint3 tg = uint3((pos.x >> 1u) + ((pos.y & 1u) << 4u), (pos.y & ~1u) + (pos.x & 1u), pos.z);
""")
				]) else { return nil }
				b = body
			}
			if contains(.pairedProducts) {
				guard let joined = paired(h) else { return nil }
				h = joined
			}
			return (h, b)
		}
	}
}
