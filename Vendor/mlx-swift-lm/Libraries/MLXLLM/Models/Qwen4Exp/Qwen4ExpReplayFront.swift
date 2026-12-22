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
// The numbers are the packets' own: x, x / 16, x / 256, x / 4096, made once by `prep`, times c, 16 c, 256 c, 4096 c, the nibbles as they lie in the weight
// words. Each product is x c before anything is added. As FP16 the codes are 0 or 1 ... 61440, and where nothing is marked the others are 0 or at least
// 2^-71 as bf16: no subnormal number goes into the matrix units there.
//
// Left to the machine, and measured at load: that a sum which fits is exact, and where the sixteen columns and rows lie in the registers, by the served
// launch itself with accumulators that count wrong sums (`machineFault`); that both texts join the scaled sum to the bias alike, on `tellingInputs`; then
// whole fronts, every output, bit for bit on every layer. A NaN has to stand where the packets have one; its payload is not compared. The weights are the
// prompt's gate/up panels: no new memory, and no replay without them.
//
// Checked and raced at load for each width, on top of the front as it serves otherwise. `DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY=0`: off.
//
// THE SETTLED FORM (`DARKBLOOM_QWEN4_WIDE_FRONT_SETTLE`, tried first; where it does not serve, the form above is tried as before). The shader's sums for the
// marked groups cost more than they are worth: few sums fail the test, and hardly any of them changes an output. Here the tiles take the units' sum for every
// group. Groups that pass the test stay exact as above. For the others `prep` adds up, for each token, how far the units' way can end from the packets',
// and a value whose bf16 this could change is formed again in the packets' order by the same tile (`replay_again`). Every output has the packets' bits.
//
// The bound. eps = 2^-23, so a spacing of a number z is at most eps |z|. M = 15 max(P, N) of a group bounds every partial sum of its 16 products.
//   1. One sum. Each result is a whole multiple of its own spacing. If an addition rounds at spacing v, one of its two numbers is no multiple of v, and so
//      is one of the products below it, along a path of results that are none either: those had smaller spacings. Charge the rounding to that product. It
//      is charged once at most for each spacing, and only if its own lowest bit is below the largest spacing there is, eps M. The spacings double, so
//      it pays less than 2 eps M in all where an addition loses at most one spacing, and half of it where it rounds to nearest. The packets round to
//      nearest: n eps M for n such products. For the units one whole spacing is allowed: 2 n eps M. Together 3 n eps M; or, by counting all 15
//      additions on both sides, 22.5 eps M. `prep` takes the smaller.
//   2. Behind it both ways do the same operations on numbers that differ by d. Rounded to nearest the results differ by at most d and one spacing. Counted
//      once each: scale times sum of a marked group, which is rounded by itself if the compiler joins the other product to the addition; its sum with the
//      bias; the lane's additions from the first marked step on, the pair of lanes, by |scale| M + |bias| |sum of x|
//      with the largest scale and bias of the output's row; the four lanes' last addition and the tree by the numbers themselves, which the tile has.
//   3. The packets' value lies in [v - D, v + D]. Rounding to bf16 never falls, so if both ends give the same bits, sign included, it has them too.
// A token marked whole has D = infinity: all its values are formed again. The tests' own roundings are covered by a factor of 1 + 2^-6 on D.
// Proved: 1 to 3, given that every addition of the units gives a multiple of its spacing and loses no more than one. Measured at load, by the served text:
// that, on sums that do not fit (`farInput`); that sums which fit are exact; whole fronts on every layer, once with every single value formed again.
//
// S = 8 W slots, slot = 8 token + rank.
//   route:  ids u32 [W, 8] -> frags u32 [F, 3]: expert, first place, rows 1 ... 16; list u32 [S]: slot by place; frag_count u32 [1]
//   prep:   x bf16 [1, W, 2048] -> xs, sums: as the packets' prep writes them; marks u32 [W, 4]: a bit for each step and lane
//   tiles:  xs, sums, marks, panel, coef, frags, list, frag_count -> y bf16 [S, 512]
// Settled: prep gives err f32 [W, 2] for marks, and tiles read top u32 [256, 1024] last: the largest |scale| and |bias| of a row, two bf16.
import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpReplayFront {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY")
	static let settleEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_SETTLE")
	/// Native 32-row fragments (LIVE=1..4) and half-TGP 4-slot pre-reduction on settled replay front. Kill: `DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY32=0`.
	static let replay32Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY32")
	static let widths = [104, 128]
	/// Layers that keep the front beside it. Layer 0's activations span many powers of two.
	/// `DARKBLOOM_QWEN4_REPLAY_SKIPS`: their numbers, "0" by default; "": none.
	static let skips = Set((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_SKIPS"] ?? "0").split(separator: ",")
		.compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })

	// MARK: Banks

	/// One layer's weights: the prompt's gate/up panels and the front's scale and bias table.
	struct Bank {
		let panel: MLXArray  // [256][32 stripes of 16 gate and 16 up rows][32 groups of 64 columns][288]
		let coef: MLXArray  // `Qwen4ExpAccelFront.Table.coef`
		var top: MLXArray?  // for the settled form
	}

	struct Banks {
		let tables: Qwen4ExpAccelFront.Tables  // holds the sources, so that an identity stays its own
		private let entries: [Qwen4ExpWideWindow.MatrixBank.Key: Bank]

		func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Bank? {
			guard tables.lookup(w, s, b) != nil, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b) else { return nil }
			return entries[id]
		}

		/// nil without a panel for every layer in the plain layout, or when one code, scale or bias differs from the layer's own.
		static func make(
			_ banks: [[MLXArray]], panels: [Qwen4ExpPrefillMoEAhead.Panel?], tables: Qwen4ExpAccelFront.Tables, settled: Bool
		) throws -> Banks? {
			guard !banks.isEmpty, banks.count == panels.count else { return nil }
			var entries = [Qwen4ExpWideWindow.MatrixBank.Key: Bank]()
			for (bank, found) in zip(banks, panels) {
				guard bank.count == 12, let panel = found, panel.gateUp, !panel.bytePairs, !panel.sb20,
					panel.data.dtype == .uint32, panel.data.shape == [256, 1024, 288],
					let table = tables.lookup(bank[9], bank[10], bank[11]),
					let id = Qwen4ExpWideWindow.MatrixBank.key(bank[9], bank[10], bank[11])
				else { return nil }
				let wrong = bankKernel(
					[bank[9], bank[10], bank[11], panel.data, table.coef],
					grid: (32, 1024, 256), threadGroup: (32, 1, 1), outputShapes: [[256, 1024]], outputDTypes: [.uint32])
				guard wrong.count == 1 else { return nil }
				let count = wrong[0].sum()
				try checkedEval(count)
				guard count.item(UInt32.self) == 0 else { return nil }
				var top: MLXArray?
				if settled {
					guard let made = topOf(bank[10], bank[11], rows: 256 * 1024) else { return nil }
					try checkedEval(made)
					top = made
				}
				entries[id] = Bank(panel: panel.data, coef: table.coef, top: top)
			}
			return Banks(tables: tables, entries: entries)
		}
	}

	// MARK: One width

	struct Plan {
		let rows: Int, settled: Bool
		let route, prep, tiles: Launch
		/// For the comparison at load: the settled form with every value formed again.
		var everything = false
		/// The tail's cut where the front holds none of its own: by the tail's constant, whatever the present front cuts by.
		let tail: Launch
		let banks: Banks
		/// Resolved before a trace, where arrays have no identity.
		var bound: Bank?
		/// The blocks of `skips`.
		var without = Set<ObjectIdentifier>()

		func bank(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Bank? { bound ?? banks.lookup(w, s, b) }

		/// The launch of the routed experts. `scaled`: what `prep` gave.
		func front(_ scaled: [MLXArray], _ bank: Bank, frags: MLXArray, list: MLXArray, count: MLXArray) -> MLXArray? {
			guard scaled.count == 3 else { return nil }
			guard settled else { return tiles([scaled[0], scaled[1], scaled[2], bank.panel, bank.coef, frags, list, count]).first }
			guard let top = bank.top else { return nil }
			let err = everything ? MLXArray([Float](repeating: .infinity, count: 2 * rows), [rows, 2]) : scaled[2]
			return tiles([scaled[0], scaled[1], err, bank.panel, bank.coef, frags, list, count, top]).first
		}
	}

	/// `filled`, for the comparison at load: every output holds a value of its own before the launch writes, 0 for route and prep and -2^30 for y. What a
	/// launch leaves out cannot pass as what an earlier one left in the same memory.
	static func makePlan(rows w: Int, banks: Banks, settled: Bool, filled: Bool = false, maxRows: Int = 16, fast: Bool = false) -> Plan? {
		guard enabled, widths.contains(w), maxRows == 16 || maxRows == 32 else { return nil }
		let s = 8 * w, frags = maxRows == 32 ? (8 * w / 32 + 256) : mostFragments(w)
		let rKernel = maxRows == 32 ? routeKernel32 : routeKernel
		let tKernel: MLXFast.MLXFastKernel
		if settled && fast {
			tKernel = maxRows == 32 ? settledTilesKernel32 : settledTilesKernelFast16
		} else {
			tKernel = settled ? settledTilesKernel : tilesKernel
		}
		return Plan(
			rows: w, settled: settled,
			route: rKernel.prepare(
				template: [("W", w)], grid: (256, 1, 1), threadGroup: (256, 1, 1),
				outputShapes: [[frags, 3], [s], [1]], outputDTypes: [.uint32, .uint32, .uint32], initValue: filled ? 0 : nil),
			prep: (settled ? settledPrepKernel : prepKernel).prepare(
				grid: (128, w, 1), threadGroup: (128, 1, 1),
				outputShapes: [[w, 2048], [w, 128], [w, settled ? 2 : 4]], outputDTypes: [.bfloat16, .float32, settled ? .float32 : .uint32], initValue: filled ? 0 : nil),
			tiles: tKernel.prepare(
				grid: (32 * 128, frags, 1), threadGroup: (128, 1, 1), outputShapes: [[8 * w, 512]], outputDTypes: [.bfloat16],
				initValue: filled ? -0x1p30 : nil),
			tail: Qwen4ExpAccelFront.routeLaunch(rows: w, Qwen4ExpAccelFront.tailCut), banks: banks)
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
		const device uint* p = panel + (e * 1024u + g) * 288u + 32u + 4u * l;
		bool bad = false;
		for (uint r = 0; r < 4u; ++r) {                 // gate, gate + 8, up, up + 8
		  const uint n = base + (r & 1u) * 8u + (r >> 1) * 512u, group = (e * 1024u + n) * 32u + kb;
		  for (uint i = 0; i < 4u; ++i) {
			const uint want = (w_r[group * 8u + 2u * i + column / 2u] >> (16u * (column & 1u))) & 65535u;
			const uint got = (p[(i / 2u) * 128u + 2u * (i & 1u) + r / 2u] >> (16u * (r & 1u))) & 65535u;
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
	private static let routeKernel32 = MLXFast.metalKernel(
		name: "qwen4_replay_front_route32", inputNames: ["ids"], outputNames: ["frags", "list", "frag_count"],
		source: routeSource
			.replacingOccurrences(of: "(count + 15u) >> 4u", with: "(count + 31u) >> 5u")
			.replacingOccurrences(of: "for (uint k = 0; k < count; k += 16u)", with: "for (uint k = 0; k < count; k += 32u)")
			.replacingOccurrences(of: "min(16u, count - k)", with: "min(32u, count - k)"),
		header: plainHeader, ensureRowContiguous: true)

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
		  *(device bfloat4*)(xs + at + 4u * h) = bfloat4(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f));
		}
		sums[token * 128u + step * 32u + lane] = sum;
		// Outside 2^-60 ... 2^60 nothing is claimed, for the whole token. (low = 1000: sixteen zeros.) The factor's 2^-18 covers the roundings of up and down.
		const bool tame = low == 1000 || (low > -60 && high < 187);
		const bool exact = low == 1000 || (max(up, down) * (15.0f * (1.0f + 0x1p-18f)) < as_type<float>(uint(clamp(low, -60, 60) + 24 + 127) << 23));
		#if SETTLED
		threadgroup float side[128], total[128], charge[128];
		{
		  // 3 n of the bound's step 1, n the values with a bit below eps M; at most 22.5. The 2^-12 covers the roundings of up and down.
		  const float most = max(up, down), spacing = most * (15.0f * 0x1p-23f * (1.0f + 0x1p-12f));
		  uint fine = 0u;
		  EACH(h, 4) {
			const uint4 m = uint4(as_type<ushort4>(*(const device bfloat4*)(x + at + 4u * h))) & 0x7fffu, e = m >> 7u;
			const uint4 sig = (m & 127u) | select(uint4(0u), uint4(128u), e != 0u);
			const int4 bit = int4(max(e, 1u) + ctz(sig | 256u)) - 134;
			const uint4 one = select(uint4(0u), uint4(1u), sig != 0u && as_type<float4>(uint4(clamp(bit, -126, 127) + 127) << 23u) < spacing);
			fine += one.x + one.y + one.z + one.w;
		  }
		  side[step * 32u + lane] = most; total[step * 32u + lane] = fabs(sum);
		  charge[step * 32u + lane] = exact ? 0.0f : min(22.5f, 3.0f * float(fine));
		}
		const uint outside = simd_or(uint(!tame));
		#else
		const uint word = simd_or(uint(!exact) << lane), outside = simd_or(uint(!tame));
		#endif
		if (lane == 0u) wild[step] = outside;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		#if SETTLED
		// The first SIMD group adds up steps 1 and 2 for the token: what goes with 15 |scale| and what goes with |bias|.
		if (step != 0u) return;
		float ea = 0.0f, eb = 0.0f, a = 0.0f, b = 0.0f;
		bool hit = false;
		EACH(k, 4) {
		  const float m = side[k * 32u + lane], t = total[k * 32u + lane], c = charge[k * 32u + lane];
		  a += m; b += t;
		  if (c != 0.0f) { hit = true; ea += (c + 2.0f) * m; eb += t; }   // scale times sum, then its sum with the bias
		  if (k > 0u && hit) { ea += a; eb += b; }           // the lane's addition; the first one is to 0
		}
		if (hit || simd_shuffle_xor(uint(hit), 1) != 0u) { ea += a; eb += b; }     // the pair's addition: each lane its half
		ea = simd_sum(ea) * (15.0f * 0x1p-23f); eb = simd_sum(eb) * 0x1p-23f;
		if (lane == 0u) *(device packed_float2*)(err + 2u * token) = (wild[0] | wild[1] | wild[2] | wild[3]) != 0u ? float2(INFINITY) : float2(ea, eb);
		#else
		if (lane == 0u) marks[token * 4u + step] = (wild[0] | wild[1] | wild[2] | wild[3]) != 0u ? 0xffffffffu : word;
		#endif
		"""
	private static let prepKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_prep", inputNames: ["x"], outputNames: ["xs", "sums", "marks"],
		source: prepSource, header: plainHeader + "#define SETTLED 0\n", ensureRowContiguous: true)
	private static let settledPrepKernel = MLXFast.metalKernel(
		name: "qwen4_replay_front_prep_settled", inputNames: ["x"], outputNames: ["xs", "sums", "err"],
		source: prepSource, header: plainHeader + "#define SETTLED 1\n", ensureRowContiguous: true)

	/// The largest |scale| and |bias| of each row of a bank.
	static func topOf(_ s: MLXArray, _ b: MLXArray, rows: Int) -> MLXArray? {
		MLXFast.metalKernel(
			name: "qwen4_replay_front_top", inputNames: ["s_r", "b_r"], outputNames: ["top"],
			source: """
				const uint at = thread_position_in_grid.x;
				float s = 0.0f, b = 0.0f;
				for (uint g = 0; g < 32u; ++g) { s = max(s, fabs(float(s_r[at * 32u + g]))); b = max(b, fabs(float(b_r[at * 32u + g]))); }
				top[at] = (as_type<uint>(s) >> 16u) | (as_type<uint>(b) & 0xffff0000u);
				""", header: plainHeader, ensureRowContiguous: true
		)([s, b], grid: (rows, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[rows / 1024, 1024]], outputDTypes: [.uint32]).first
	}

	static let tileHeader = """
		// LIVE: rows a lane holds. 1 for up to 8 rows, 2 for up to 16. A 16 x 16 fragment gives a lane four columns from kx on and rows ry, ry + 8.
		template <int LIVE>
		inline void replay_tile(
			const device bfloat* xs, const device float* sums,
		#if SETTLED
			const device float* err, const device uint* top,
		#else
			const device uint* marks,
		#endif
			const device uint* panel, const device ushort* coef,
			const device uint* list, device bfloat* y, threadgroup float4* hold, uint3 f, uint cb, uint sid, uint lane) {
		  const uint e = f.x, own = f.z;
		  const uint kx = 4u * ((lane & 1u) + ((lane >> 2) & 2u)), ry = ((lane >> 1) & 3u) + ((lane >> 2) & 4u);
		  uint slot[LIVE], tok[LIVE], evs = 0u;
		  EACH(r, LIVE) {
			const uint at = ry + 8u * r; slot[r] = list[f.y + min(at, own - 1u)]; tok[r] = slot[r] >> 3u;
		#if !SETTLED
			if (at < own) EACH(k, 4) evs |= ((marks[tok[r] * 4u + k] >> (8u * sid)) & 255u) << (8u * k);
		#endif
		  }
		  evs = simd_or(evs);
		  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
		  matmul2d<desc, execution_simdgroup> op;
		  auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
		  auto cw = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
		  auto q = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>, remove_addrspace_t<decltype(cw)>, float>();
		  const uint ic = (e * 32u + (cb >> 1u)) * 2048u + (cb & 1u) * 16u + kx;
		  _Pragma("clang loop unroll(disable)")
		  for (uint pair = 0; pair < 4u; ++pair) {            // packets' lanes 8 sid + 2 pair and the next one
			const uint h = 2u * sid + (pair >> 1u), pr = pair & 1u;
			float4 acc[2][2 * LIVE];
			EACH(s, 2) EACH(v, 2 * LIVE) acc[s][v] = 0.0f;
			const device uint* src = panel + ((e * 32u + cb) * 32u + h) * 288u + 32u + pr * 128u + 4u * lane;

			_Pragma("clang loop unroll(disable)")
			for (uint k = 0; k < 4u; ++k) {
			  const uint4 w4 = *(const device uint4*)(src + k * 8u * 288u);
			  const device bfloat* c = (const device bfloat*)coef + ic + (8u * k + h) * 64u;
			  const float4 sg = float4(*(const device bfloat4*)c), bg = float4(*(const device bfloat4*)(c + 32));
			  const float4 su = float4(*(const device bfloat4*)(c + 16u * 2048u)), bu = float4(*(const device bfloat4*)(c + 16u * 2048u + 32u));
			  float2 m[LIVE];
			  EACH(r, LIVE) m[r] = *(const device float2*)(sums + tok[r] * 128u + k * 32u + 4u * h + 2u * pr);
			  EACH(s, 2) {
				const uint l = 4u * h + 2u * pr + s;
				const uint2 w = s == 0u ? w4.xy : w4.zw;
				EACH(p, 2) {
				  const uint lo = w[p];                       // nibbles in place, as whole FP16 numbers: c, 16 c, 256 c, 4096 c
				  const half2 n0 = half2(as_type<ushort2>(lo & 0x000F000Fu)), n1 = half2(as_type<ushort2>(lo & 0x00F000F0u));
				  const half2 n2 = half2(as_type<ushort2>(lo & 0x0F000F00u)), n3 = half2(as_type<ushort2>(lo & 0xF000F000u));
				  cw[8 * p + 0] = n0.x; cw[8 * p + 1] = n1.x; cw[8 * p + 2] = n2.x; cw[8 * p + 3] = n3.x;
				  cw[8 * p + 4] = n0.y; cw[8 * p + 5] = n1.y; cw[8 * p + 6] = n2.y; cw[8 * p + 7] = n3.y;
				}
				EACH(r, 2) {
				  const bfloat4 a = r < uint(LIVE) ? *(const device bfloat4*)(xs + tok[min(r, uint(LIVE) - 1u)] * 2048u + k * 512u + 16u * l + kx) : bfloat4(0);
				  EACH(j, 4) ca[4 * r + j] = a[j];
				}
				op.run(ca, cw, q);
				float4 d[2 * LIVE];
				EACH(r, LIVE) EACH(j, 4) { d[r][j] = q[4 * r + j]; d[LIVE + r][j] = q[8 + 4 * r + j]; }
		#if !SETTLED
				const uint bit = 2u * pair + s;               // of the eight lanes this SIMD group has
				if (__builtin_expect(((evs >> (8u * k + bit)) & 1u) != 0u, 0)) {
				  // The packets' own sums: their scaled inputs, their code numbers, four products in order, then the fours in order, from +0.
				  _Pragma("clang loop unroll(disable)")
				  for (uint row = 0; row < min(own, 8u * uint(LIVE)); ++row) {
					const uint t = list[f.y + row] >> 3u;
					if (((marks[t * 4u + k] >> (8u * sid + bit)) & 1u) == 0u) continue;
					const float4 a = float4(*(const device bfloat4*)(xs + t * 2048u + k * 512u + 16u * l + kx));
					float4 four;                              // weight rows ry and ry + 8 of gate, then of up
					EACH(i, 4) {
					  const float4 z = float4(float(half(cw[4 * i])), float(half(cw[4 * i + 1])), float(half(cw[4 * i + 2])), float(half(cw[4 * i + 3])));
					  four[i] = (a.x * z.x + a.y * z.y + a.z * z.z + a.w * z.w);
					}
					const uint base = lane & ~9u;             // bits 0 and 3 of a lane say which four columns it has
					float4 whole = 0.0f + simd_shuffle(four, ushort(base));
					whole += simd_shuffle(four, ushort(base | 1u)); whole += simd_shuffle(four, ushort(base | 8u)); whole += simd_shuffle(four, ushort(base | 9u));
					EACH(j, 4) {
					  const uint col = kx + j, cy = col & 7u;
					  const float4 got = simd_shuffle(whole, ushort(((cy & 3u) << 1u) | ((cy & 4u) << 2u)));
					  if (row % 8u == ry) { const uint r = row >> 3u; d[r][j] = got[col >> 3u]; d[LIVE + r][j] = got[2u + (col >> 3u)]; }
					}
				  }
				}
		#endif
				EACH(r, LIVE) {
				  acc[s][r] += sg * d[r] + m[r][s] * bg;
				  acc[s][LIVE + r] += su * d[LIVE + r] + m[r][s] * bu;
				}
			  }
			}
			EACH(v, 2 * LIVE) {
			  threadgroup float4& to = hold[(h * 2u * LIVE + v) * 32u + lane];
			  const float4 two = acc[0][v] + acc[1][v];
			  to = pr == 0u ? two : to + two;
			}
		  }
		  threadgroup_barrier(mem_flags::mem_threadgroup);
		#if SETTLED
		  if (sid >= uint(LIVE)) return;
		  const bool live = ry + 8u * sid < own;                // lanes without a row stay: `replay_again` needs all of them
		#else
		  if (sid >= uint(LIVE) || ry + 8u * sid >= own) return;
		  constexpr bool live = true;
		#endif
		  float4 out[2];
		  EACH(g, 2) {
			float4 n[8];
			EACH(h, 8) n[h] = hold[(h * 2u * LIVE + g * LIVE + sid) * 32u + lane];
			out[g] = ((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7]));
		  }
		  bfloat4 a = bfloat4(out[0]), u = bfloat4(out[1]);
		#if SETTLED
		  const float2 far = float2(err[2u * tok[sid]], err[2u * tok[sid] + 1u]);
		  uint open = 0u;
		  if (live && far.x != 0.0f) {
			EACH(g, 2) {
			  const uint4 t = *(const device uint4*)(top + e * 1024u + g * 512u + cb * 16u + kx);
			  float4 all = 0.0f;
			  EACH(h, 8) all += fabs(hold[(h * 2u * LIVE + g * LIVE + sid) * 32u + lane]);
			  // Step 2's last part: the four lanes' own last addition, two levels of the tree, its top, and the additions of D themselves.
			  const float4 v = out[g], D = (as_type<float4>(t << 16u) * far.x + as_type<float4>(t & 0xffff0000u) * far.y
				+ (3.0f * all + 2.0f * fabs(v)) * 0x1p-23f) * (1.0f + 0x1p-6f);
			  const bool4 same = as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D)) && D < INFINITY;
			  EACH(j, 4) open |= same[j] ? 0u : 1u << (4u * g + j);
			}
		  }
		  if (__builtin_expect(simd_any(open != 0u), 0)) {
			_Pragma("clang loop unroll(disable)")
			while (true) {
			  const uint next = simd_min(open != 0u ? lane * 8u + ctz(open) : 256u);
			  if (next == 256u) break;
			  const uint of = next >> 3u, j = next & 3u, g = (next >> 2u) & 1u;
			  const uint col = 4u * ((of & 1u) + ((of >> 2) & 2u)) + j, row = ((of >> 1) & 3u) + ((of >> 2) & 4u) + 8u * sid;
			  const bfloat right = replay_again(xs, sums, panel, coef, e, list[f.y + row] >> 3u, cb, g, col, lane);
			  if (of == lane) { if (g == 0u) a[j] = right; else u[j] = right; open &= open - 1u; }
			}
		  }
		#endif
		  const bfloat4 v = a * front_sigmoid(a);
		  if (live) *(device bfloat4*)(y + slot[sid] * 512u + cb * 16u + kx) = v * u;
		}

		"""

	static let againHeader = """
		// One gate or up value in the packets' order, by a SIMD group: four products, the fours of a lane, scale and bias, four steps, 32 lanes.
		__attribute__((noinline)) bfloat replay_again(
			const device bfloat* xs, const device float* sums, const device uint* panel, const device ushort* coef,
			uint e, uint token, uint cb, uint g, uint col, uint lane) {
		  const uint h = lane >> 2u, pr = (lane >> 1u) & 1u, s = lane & 1u, row = g * 512u + cb * 16u + col;
		  const uint base = ((col & 3u) << 1u) | ((col & 4u) << 2u);    // where the panel has a code: see `bankSource`
		  float acc = 0.0f;
		  _Pragma("clang loop unroll(disable)")
		  for (uint k = 0; k < 4u; ++k) {
			const uint kb = 8u * k + h;
			const device ushort* p = (const device ushort*)(panel + ((e * 32u + cb) * 32u + kb) * 288u + 32u + pr * 128u + 2u * s + g) + ((col >> 3u) & 1u);
			float q = 0.0f;
			EACH(i, 4) {
			  const uint c = p[(base | (i & 1u) | ((i & 2u) << 2u)) * 8u];
			  const float4 z = float4(float(half(ushort(c & 0x000Fu))), float(half(ushort(c & 0x00F0u))), float(half(ushort(c & 0x0F00u))), float(half(ushort(c & 0xF000u))));
			  const float4 a = float4(*(const device bfloat4*)(xs + token * 2048u + k * 512u + 16u * lane + 4u * i));
			  q += (a.x * z.x + a.y * z.y + a.z * z.z + a.w * z.w);
			}
			const device bfloat* c = (const device bfloat*)coef + ((e * 32u + (row >> 5u)) * 32u + kb) * 64u + (row & 31u);
			acc += float(c[0]) * q + sums[token * 128u + k * 32u + lane] * float(c[32]);
		  }
		  acc += simd_shuffle_xor(acc, 1); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 4);
		  acc += simd_shuffle_xor(acc, 8); acc += simd_shuffle_xor(acc, 16);
		  return bfloat(acc);
		}

		"""

	static let tilesSource = """
		// 32 blocks of 16 output columns across, a fragment of up to 16 rows of one expert down.
		threadgroup float4 hold[8 * 32 * 4];
		const uint3 tg = threadgroup_position_in_grid;
		if (tg.y >= frag_count[0]) return;
		const uint3 f = uint3(frags[3u * tg.y], frags[3u * tg.y + 1u], frags[3u * tg.y + 2u]);
		if (f.z <= 8u) replay_tile<1>(xs, sums, MARKS, panel, coef, list, y, hold, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
		else replay_tile<2>(xs, sums, MARKS, panel, coef, list, y, hold, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
		"""
	private static func makeTiles(_ name: String, _ text: String) -> MLXFast.MLXFastKernel {
		MLXFast.metalKernel(
			name: name, inputNames: ["xs", "sums", "marks", "panel", "coef", "frags", "list", "frag_count"], outputNames: ["y"],
			source: tilesSource, header: matrixHeader + "#define SETTLED 0\n#define MARKS marks\n" + activation + text, ensureRowContiguous: true)
	}
	private static func makeSettledTiles(_ name: String, _ text: String) -> MLXFast.MLXFastKernel {
		MLXFast.metalKernel(
			name: name, inputNames: ["xs", "sums", "err", "panel", "coef", "frags", "list", "frag_count", "top"], outputNames: ["y"],
			source: tilesSource, header: matrixHeader + "#define SETTLED 1\n#define MARKS err, top\n" + activation + againHeader + text, ensureRowContiguous: true)
	}
	private static let settledTilesKernel = makeSettledTiles("qwen4_replay_front_tiles_settled", tileHeader)

	/// Settled Replay32 header: 4-slot half-TGP pre-reduction (n[2*sid]+n[2*sid+1] exact FP32 + UP16 conservative abs bound)
	/// and native 32-row fragments (LIVE=1..4) reusing unpacked cw (half[16]) and sg/bg/su/bu across both 16-row NAX passes.
	static let settledFastHeader = """
		#define UP16_F4(v) bfloat4(as_type<bfloat>(ushort((as_type<uint>((v).x) + 0xffffu) >> 16)), \
		  as_type<bfloat>(ushort((as_type<uint>((v).y) + 0xffffu) >> 16)), \
		  as_type<bfloat>(ushort((as_type<uint>((v).z) + 0xffffu) >> 16)), \
		  as_type<bfloat>(ushort((as_type<uint>((v).w) + 0xffffu) >> 16)))

		template <int LIVE>
		inline void replay_tile_settled_fast(
			const device bfloat* xs, const device float* sums, const device float* err, const device uint* top,
			const device uint* panel, const device ushort* coef, const device uint* list, device bfloat* y,
			threadgroup float4* hold, threadgroup bfloat4* holdAbs, uint3 f, uint cb, uint sid, uint lane) {
		  const uint e = f.x, own = f.z;
		  const uint kx = 4u * ((lane & 1u) + ((lane >> 2) & 2u)), ry = ((lane >> 1) & 3u) + ((lane >> 2) & 4u);
		  uint slot[LIVE], tok[LIVE];
		  EACH(r, LIVE) {
			const uint at = ry + 8u * r; slot[r] = list[f.y + min(at, own - 1u)]; tok[r] = slot[r] >> 3u;
		  }
		  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
		  matmul2d<desc, execution_simdgroup> op;
		  auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
		  auto cw = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
		  auto q = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>, remove_addrspace_t<decltype(cw)>, float>();
		  const uint ic = (e * 32u + (cb >> 1u)) * 2048u + (cb & 1u) * 16u + kx;
		  constexpr uint PASSES = (LIVE + 1) / 2;
		  float4 pairSum[2 * LIVE];
		  float4 pairAbs[2 * LIVE];
		  _Pragma("clang loop unroll(disable)")
		  for (uint pair = 0; pair < 4u; ++pair) {
			const uint h = 2u * sid + (pair >> 1u), pr = pair & 1u;
			float4 acc[2][2 * LIVE];
			EACH(s, 2) EACH(v, 2 * LIVE) acc[s][v] = 0.0f;
			const device uint* src = panel + ((e * 32u + cb) * 32u + h) * 288u + 32u + pr * 128u + 4u * lane;
			_Pragma("clang loop unroll(disable)")
			for (uint k = 0; k < 4u; ++k) {
			  const uint4 w4 = *(const device uint4*)(src + k * 8u * 288u);
			  const device bfloat* c = (const device bfloat*)coef + ic + (8u * k + h) * 64u;
			  const float4 sg = float4(*(const device bfloat4*)c), bg = float4(*(const device bfloat4*)(c + 32));
			  const float4 su = float4(*(const device bfloat4*)(c + 16u * 2048u)), bu = float4(*(const device bfloat4*)(c + 16u * 2048u + 32u));
			  float2 m[LIVE];
			  EACH(r, LIVE) m[r] = *(const device float2*)(sums + tok[r] * 128u + k * 32u + 4u * h + 2u * pr);
			  EACH(s, 2) {
				const uint l = 4u * h + 2u * pr + s;
				const uint2 w = s == 0u ? w4.xy : w4.zw;
				EACH(p, 2) {
				  const uint lo = w[p];
				  const half2 n0 = half2(as_type<ushort2>(lo & 0x000F000Fu)), n1 = half2(as_type<ushort2>(lo & 0x00F000F0u));
				  const half2 n2 = half2(as_type<ushort2>(lo & 0x0F000F00u)), n3 = half2(as_type<ushort2>(lo & 0xF000F000u));
				  cw[8 * p + 0] = n0.x; cw[8 * p + 1] = n1.x; cw[8 * p + 2] = n2.x; cw[8 * p + 3] = n3.x;
				  cw[8 * p + 4] = n0.y; cw[8 * p + 5] = n1.y; cw[8 * p + 6] = n2.y; cw[8 * p + 7] = n3.y;
				}
				EACH(pass, PASSES) {
				  const uint r0 = 2u * pass;
				  EACH(r, 2) {
					const uint rr = r0 + r;
					const bfloat4 a = rr < uint(LIVE) ? *(const device bfloat4*)(xs + tok[min(rr, uint(LIVE) - 1u)] * 2048u + k * 512u + 16u * l + kx) : bfloat4(0);
					EACH(j, 4) ca[4 * r + j] = a[j];
				  }
				  op.run(ca, cw, q);
				  EACH(r, 2) {
					const uint rr = r0 + r;
					if (rr < uint(LIVE)) {
					  const float4 dg = float4(q[4 * r], q[4 * r + 1], q[4 * r + 2], q[4 * r + 3]);
					  const float4 du = float4(q[8 + 4 * r], q[8 + 4 * r + 1], q[8 + 4 * r + 2], q[8 + 4 * r + 3]);
					  acc[s][rr] += sg * dg + m[rr][s] * bg;
					  acc[s][LIVE + rr] += su * du + m[rr][s] * bu;
					}
				  }
				}
			  }
			}
			if (pair == 0u) {
			  EACH(v, 2 * LIVE) pairSum[v] = acc[0][v] + acc[1][v];
			} else if (pair == 1u) {
			  EACH(v, 2 * LIVE) { pairSum[v] += acc[0][v] + acc[1][v]; pairAbs[v] = fabs(pairSum[v]); }
			} else if (pair == 2u) {
			  EACH(v, 2 * LIVE) hold[(sid * 2u * LIVE + v) * 32u + lane] = acc[0][v] + acc[1][v];
			} else {
			  EACH(v, 2 * LIVE) {
				const uint idx = (sid * 2u * LIVE + v) * 32u + lane;
				const float4 n1 = hold[idx] + (acc[0][v] + acc[1][v]);
				hold[idx] = pairSum[v] + n1;
				holdAbs[idx] = UP16_F4(pairAbs[v] + fabs(n1));
			  }
			}
		  }
		  threadgroup_barrier(mem_flags::mem_threadgroup);
		  if (sid >= uint(LIVE)) return;
		  const bool live = ry + 8u * sid < own;
		  float4 out[2];
		  EACH(g, 2) {
			const float4 p0 = hold[(0u * 2u * LIVE + g * LIVE + sid) * 32u + lane];
			const float4 p1 = hold[(1u * 2u * LIVE + g * LIVE + sid) * 32u + lane];
			const float4 p2 = hold[(2u * 2u * LIVE + g * LIVE + sid) * 32u + lane];
			const float4 p3 = hold[(3u * 2u * LIVE + g * LIVE + sid) * 32u + lane];
			out[g] = (p0 + p1) + (p2 + p3);
		  }
		  bfloat4 a = bfloat4(out[0]), u = bfloat4(out[1]);
		  const float2 far = float2(err[2u * tok[sid]], err[2u * tok[sid] + 1u]);
		  uint open = 0u;
		  if (live && far.x != 0.0f) {
			EACH(g, 2) {
			  const uint4 t = *(const device uint4*)(top + e * 1024u + g * 512u + cb * 16u + kx);
			  float4 all = 0.0f;
			  EACH(p, 4) all += float4(holdAbs[(p * 2u * LIVE + g * LIVE + sid) * 32u + lane]);
			  const float4 v = out[g], D = (as_type<float4>(t << 16u) * far.x + as_type<float4>(t & 0xffff0000u) * far.y
				+ (3.0f * all + 2.0f * fabs(v)) * 0x1p-23f) * (1.0f + 0x1p-6f);
			  const bool4 same = as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D)) && D < INFINITY;
			  EACH(j, 4) open |= same[j] ? 0u : 1u << (4u * g + j);
			}
		  }
		  if (__builtin_expect(simd_any(open != 0u), 0)) {
			_Pragma("clang loop unroll(disable)")
			while (true) {
			  const uint next = simd_min(open != 0u ? lane * 8u + ctz(open) : 256u);
			  if (next == 256u) break;
			  const uint of = next >> 3u, j = next & 3u, g = (next >> 2u) & 1u;
			  const uint col = 4u * ((of & 1u) + ((of >> 2) & 2u)) + j, row = ((of >> 1) & 3u) + ((of >> 2) & 4u) + 8u * sid;
			  const bfloat right = replay_again(xs, sums, panel, coef, e, list[f.y + row] >> 3u, cb, g, col, lane);
			  if (of == lane) { if (g == 0u) a[j] = right; else u[j] = right; open &= open - 1u; }
			}
		  }
		  const bfloat4 v = a * front_sigmoid(a);
		  if (live) *(device bfloat4*)(y + slot[sid] * 512u + cb * 16u + kx) = v * u;
		}
		"""

	private static let settledTilesKernelFast16 = MLXFast.metalKernel(
		name: "qwen4_replay_front_tiles_settled_fast16",
		inputNames: ["xs", "sums", "err", "panel", "coef", "frags", "list", "frag_count", "top"], outputNames: ["y"],
		source: """
			threadgroup float4 hold[4 * 32 * 4];
			threadgroup bfloat4 holdAbs[4 * 32 * 4];
			const uint3 tg = threadgroup_position_in_grid;
			if (tg.y >= frag_count[0]) return;
			const uint3 f = uint3(frags[3u * tg.y], frags[3u * tg.y + 1u], frags[3u * tg.y + 2u]);
			if (f.z <= 8u) replay_tile_settled_fast<1>(xs, sums, err, top, panel, coef, list, y, hold, holdAbs, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
			else replay_tile_settled_fast<2>(xs, sums, err, top, panel, coef, list, y, hold, holdAbs, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
			""",
		header: matrixHeader + activation + againHeader + settledFastHeader, ensureRowContiguous: true)

	private static let settledTilesKernel32 = MLXFast.metalKernel(
		name: "qwen4_replay_front_tiles_settled_32",
		inputNames: ["xs", "sums", "err", "panel", "coef", "frags", "list", "frag_count", "top"], outputNames: ["y"],
		source: """
			threadgroup float4 hold[4 * 32 * 8];
			threadgroup bfloat4 holdAbs[4 * 32 * 8];
			const uint3 tg = threadgroup_position_in_grid;
			if (tg.y >= frag_count[0]) return;
			const uint3 f = uint3(frags[3u * tg.y], frags[3u * tg.y + 1u], frags[3u * tg.y + 2u]);
			if (f.z <= 8u) replay_tile_settled_fast<1>(xs, sums, err, top, panel, coef, list, y, hold, holdAbs, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
			else if (f.z <= 16u) replay_tile_settled_fast<2>(xs, sums, err, top, panel, coef, list, y, hold, holdAbs, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
			else if (f.z <= 24u) replay_tile_settled_fast<3>(xs, sums, err, top, panel, coef, list, y, hold, holdAbs, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
			else replay_tile_settled_fast<4>(xs, sums, err, top, panel, coef, list, y, hold, holdAbs, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
			""",
		header: matrixHeader + activation + againHeader + settledFastHeader, ensureRowContiguous: true)
	private static let tilesKernel = makeTiles("qwen4_replay_front_tiles", tileHeader)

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

	/// Fourteen experts made for the checks below. Sixteen neighbouring codes are one of 118 patterns, in turn from row to row and from group to group:
	/// for each place b, beta at b and alpha everywhere else, (alpha, beta) = (0, 1) (0, 15) (1, 15) (15, 1) (15, 15) (0, 8) (8, 1); or all 0, 1, 2, 4, 8,
	/// 15. Every 64th row has only zeros. `count_wrong` has the same rule.
	struct Built {
		static let experts = 14
		let bank: [MLXArray]  // weights, scales and biases as a layer has them
		let replay: Bank

		init() {
			let (w, s, b, panel, coef) = Built.weights(), count = Built.experts
			bank = [
				MLXArray(w, [count, 1024, 256]), MLXArray(s, [count, 1024, 32]).view(dtype: .bfloat16),
				MLXArray(b, [count, 1024, 32]).view(dtype: .bfloat16),
			]
			replay = Bank(
				panel: MLXArray(panel, [count, 1024, 288]), coef: MLXArray(coef), top: Qwen4ExpReplayFront.topOf(bank[1], bank[2], rows: count * 1024))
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
						// Scales of 2^-8 ... 2^-5 and biases some -7 times them; now and then a zero or an end of the allowed range.
						let odd = draw.next(32), sign = UInt16(draw.next(2)) << 15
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
								let half = (w[group + 2 * i + column / 2] >> UInt32(16 * (column & 1))) & 0xFFFF
								panel[at + (i / 2) * 128 + 2 * (i & 1) + r / 2] |= half << UInt32(16 * (r & 1))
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
	/// each place, times 15 the highest exponent there is, 63. Then the largest sum that `prep` lets pass.
	static func rowForSums(_ q: Int) -> (whole: [Float], unit: Float) {
		var v = [Float](repeating: 0, count: 16)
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

	/// Those rows as `rows` tokens, with neighbours of different size, each three times and more at different places; the last token has an infinity, a NaN
	/// or 1e38 in every group, and nothing is asked of it. The slots in fragments of every length from 1 to 16.
	static func sumsInput(rows: Int) -> (x: [UInt16], unit: [Float], frags: [UInt32], list: [UInt32]) {
		var x = [UInt16](repeating: 0, count: rows * 2048), unit = [Float](repeating: 0, count: rows * 128)
		for t in 0 ..< rows {
			for g in 0 ..< 128 {
				let at = t * 2048 + 16 * ((g + 43 * (t / 34)) % 128)
				if t == rows - 1 {
					x[at + g % 16] = [0x7F80, 0x7FC0, 0x7E96, 0xFF80][g % 4]
					x[at + (g + 7) % 16] = 0x3F80
					continue
				}
				let row = rowForSums(t % 34 + 34 * g)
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
				case _ where t % 4 == 3:  // ordinary neighbours of the others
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
			  sum += int(float(xs[i]) * float(1u << (4u * (i & 3u))) / unit) * int(row % 64u == 63u ? 0u : code);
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

	/// As `sumsInput`, for sums that do NOT fit: a large number and up to fifteen that end below its spacing, sizes over 2^25 at random, large numbers that
	/// cancel over small ones, and fifteen at or beside half a spacing that pull one way.
	static func farInput(rows: Int) -> (x: [UInt16], unit: [Float]) {
		var draw = Draw(state: 0xE703_7ED1_A0B4_28DB), x = [UInt16](repeating: 0, count: rows * 2048), unit = [Float](repeating: 0, count: rows * 128)
		for q in 0 ..< rows * 128 {
			let u = power([-52, -20, 18][q % 3]), large = draw.next(16), kind = q / 3 % 4
			func odd() -> Float { Float(129 + 2 * draw.next(63)) * (draw.next(2) == 0 ? 1 : -1) }
			for i in 0 ..< 16 {
				let v: Float
				switch kind {
				case 0: v = i == large ? odd() * power(23) : (draw.next(4) == 0 ? odd() * power(draw.next(3)) : 0)
				case 1: v = odd() * power(draw.next(25))
				case 2: v = i / 2 == large / 2 ? (i % 2 == 0 ? 1 : -1) * 255 * power(24) : odd() * power(draw.next(6))
				default: v = i == large ? 255 * power(23) : Float(128 + q / 12 % 2) * power(q / 24 % 4)
				}
				x[q * 16 + i] = bits(v * u)
			}
			unit[q] = u
		}
		return (x, unit)
	}

	/// How many of four sums are further from the whole numbers' than `prep` charges the units: 2 n spacings, or 15.
	static let farHeader = """
		inline float4 count_far(const device bfloat* xs, float unit, uint e, uint n, uint g, float4 sums) {
		  float4 wrong = 0.0f;
		  _Pragma("clang loop unroll(disable)")
		  for (uint j = 0; j < 4u; ++j) {
			const uint row = n + j, p = (row + 37u * g + 11u * e) % 118u, alpha = p < 112u ? 0x80FF100u >> (4u * (p % 7u)) : 0xF84210u >> (4u * (p - 112u));
			long sum = 0, up = 0, down = 0;
			_Pragma("clang loop unroll(disable)")
			for (uint i = 0; i < 16u; ++i) {
			  const uint code = (p < 112u && i == p / 7u ? 0x18F1FF1u >> (4u * (p % 7u)) : alpha) & 15u;
			  const long v = long(float(xs[i]) * float(1u << (4u * (i & 3u))) / unit);
			  sum += v * long(row % 64u == 63u ? 0u : code);
			  if (v > 0) up += v; else down -= v;
			}
			const float spacing = float(max(up, down)) * (15.0f * 0x1p-23f * (1.0f + 0x1p-12f));
			uint fine = 0u;
			for (uint i = 0; i < 16u; ++i) {
			  const long v = long(float(xs[i]) * float(1u << (4u * (i & 3u))) / unit);
			  fine += uint(v != 0 && float(v & -v) < spacing);
			}
			const long apart = long(sums[j] / unit) - sum;
			wrong[j] = float(!(fabs(float(apart)) <= min(15.0f, 2.0f * float(fine)) * spacing));
		  }
		  return wrong;
		}

		"""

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
		value[i] = (i & 0x7fffu) > 0x7f80u ? bfloat(0) : v;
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
		guard let base = Qwen4ExpExpertFront.wideGroupedHeader(), let text = changed(tileHeader, countChanges) else { return "a text is not there" }
		func input(_ x: [UInt16]) -> MLXArray { MLXArray(x, [1, w, 2048]).view(dtype: .bfloat16) }
		let sums = sumsInput(rows: w), edge = edgeInput(rows: w), count = sums.frags.count / 3, room = 3 * mostFragments(w) - sums.frags.count
		guard room >= 0 else { return "too many fragments" }
		let xs = plan.prep([input(sums.x)]), marks = plan.prep([input(edge.x)])
		guard xs.count == 3, marks.count == 3 else { return "a launch failed" }
		// The unit's own sums, no slot left to the shader: marks are zero, the unit u stands where the sums of x are.
		let wrong = tilesLaunch(makeTiles("qwen4_replay_front_count", countHeader + text), rows: w, filled: true)([
			xs[0], MLXArray(sums.unit, [w, 128]), MLXArray.zeros([w, 4], dtype: .uint32), built.replay.panel, built.replay.coef,
			MLXArray(sums.frags + [UInt32](repeating: 0, count: room), [room / 3 + count, 3]), MLXArray(sums.list), MLXArray([UInt32(count)]),
		])
		let kernel = MLXFast.metalKernel(
			name: "qwen4_replay_front_activation", inputNames: ["none"], outputNames: ["value"],
			source: activationSource, header: base + "\n" + activation, ensureRowContiguous: true)
		let values = [1, 0].compactMap { four in
			kernel(
				[MLXArray([UInt32(0)])], template: [("FOUR", four)], grid: (65_536, 1, 1), threadGroup: (256, 1, 1),
				outputShapes: [[65_536]], outputDTypes: [.bfloat16]).first
		}
		let asked = MLXArray(edge.marked.flatMap { [UInt32](repeating: $0 ? .max : 0, count: 4) }, [11, 4])
		guard wrong.count == 1, values.count == 2, let want = packets(input(edge.x), edge.ids), let got = whole(input(edge.x), edge.ids) else {
			return "a launch failed"
		}
		let apart: [MLXArray] = [
			(wrong[0] .!= MLXArray(Float(0)).asType(.bfloat16)).asType(.int32).sum(),
			notEqual(values[0].view(dtype: .uint16), values[1].view(dtype: .uint16)).asType(.int32).sum(),
			notEqual(marks[2][0 ..< 11], asked).asType(.int32).sum(), notEqual(plain(want)[2], plain(got)[2]).asType(.int32).sum(),
		]
		try checkedEval(apart)
		let found = apart.map { $0.item(Int.self) }
		return found == [0, 0, 0, 0] ? nil : "the matrix units or the activation differ: \(found)"
	}

	/// For the settled form: whether the units stay within what it charges, on the sums of `farInput`, by its own text with accumulators that count.
	static func farFault(rows w: Int, plan: Plan, built: Built) throws -> String? {
		let changes = countChanges.map { ($0.from, $0.to.replacingOccurrences(of: "count_wrong", with: "count_far")) }
		guard plan.settled, let text = changed(tileHeader, changes), let top = built.replay.top else { return "a text is not there" }
		let far = farInput(rows: w), sums = sumsInput(rows: w), count = sums.frags.count / 3, room = 3 * mostFragments(w) - sums.frags.count
		let xs = plan.prep([MLXArray(far.x, [1, w, 2048]).view(dtype: .bfloat16)])
		guard room >= 0, xs.count == 3 else { return "a launch failed" }
		let wrong = tilesLaunch(makeSettledTiles("qwen4_replay_front_count_far", farHeader + text), rows: w, filled: true)([
			xs[0], MLXArray(far.unit, [w, 128]), MLXArray.zeros([w, 2]), built.replay.panel, built.replay.coef,
			MLXArray(sums.frags + [UInt32](repeating: 0, count: room), [room / 3 + count, 3]), MLXArray(sums.list), MLXArray([UInt32(count)]), top,
		])
		guard wrong.count == 1 else { return "a launch failed" }
		let apart = (wrong[0] .!= MLXArray(Float(0)).asType(.bfloat16)).asType(.int32).sum()
		let unmarked = (xs[2][0..., 0] .== MLXArray(Float(0))).asType(.int32).sum()  // every token has sums that do not fit
		try checkedEval(apart, unmarked)
		let found = [apart.item(Int.self), unmarked.item(Int.self)]
		return found == [0, 0] ? nil : "the matrix units are further off than the bound has it: \(found)"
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
