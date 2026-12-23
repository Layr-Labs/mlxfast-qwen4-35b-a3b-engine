// Copyright © 2026 Eigen Labs.
//
// The routed experts' down projection for 104 and 128 rows, with the busy experts on the GPU's matrix units. It takes the
// slots as `Qwen4ExpAccelFront` cut them and gives the same bf16 values as the present packets. One launch does it all:
// the packets and the tiles, optionally interleaved. A sum of the matrix units carries an allowance for
// their order of addition; where that could change the bf16 value, the same launch adds it again in the packets' order.
//
// `DARKBLOOM_QWEN4_WIDE_TAIL_ACCEL=0` turns it off.
//
//   rows:  xr bf16 [S, 512], place -> rounded bf16 [S + 32, 512], grp f32 [S + 32, 8, 4], by place
//   main:  rounded, grp, w_r, sb_r, code, scores, xr, slots, jobs2, slots2, count2, tiles32, tiles16, tile_count
//          -> yp bf16 [S, 2048], by slot, times the slot's score
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelTail {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_ACCEL")
	static let tilesFirst = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_TILES_FIRST")
	/// From `fe3935ed` (akki-rock05): the rows pass tests a packet slot's exponents once, instead of each of the packets' 32 strips by itself.
	/// `DARKBLOOM_QWEN4_WIDE_TAIL_SLOT_TEST=0`: the strips do.
	private static let slotTest = "#define SLOT_TEST \(Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_SLOT_TEST") ? 1 : 0)\n"

	/// The rounding of the activations is held against centered codes (at most 8 instead of 15): 8 times its signed sum goes into the
	/// result. Fewer values have to be computed again. `DARKBLOOM_QWEN4_WIDE_TAIL_CENTER=0`: the codes as stored.
	static let center = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_CENTER")

	/// What the allowance counts (`COUNTED` in the kernels). 0: the activations rounded to a grid. 1: the tiles take them as they are, and each rounding
	/// that can happen is counted (`countedSource`); on real inputs 1.3 % of the values are formed again instead of 3.0 %. It rests on what `Counted.holds`
	/// measures at load. 2: one rounding less, 0.9 %, where the packets form s q + b x in one fused step. The language allows that and does not promise
	/// it, so `Qwen4ExpWideGroupTail.stepIsFused` asks the packets at load. `DARKBLOOM_QWEN4_TAIL_COUNTED`: the highest one to try, 2.
	static let count = !interleave ? 0 : highest("DARKBLOOM_QWEN4_TAIL_COUNTED") { Counted.held }
	static func highest(_ name: String, _ holds: () -> Bool) -> Int {
		let most = Int(Qwen4ExpEnvironment.snapshot[name] ?? "") ?? 2
		return most > 0 && holds() ? min(most, 2) : 0
	}
	static let names = ["", "_counted", "_fused"]
	private static let forms = (0 ... 2).map { Form($0) }
	private static let briefForms = (0 ... 2).map { Form($0, brief: true) }  // a declaration of its own: in one `let` with `forms`, swiftc 6.4.4 gives both the first value
	private struct Form: @unchecked Sendable {
		let rows: MLXFast.MLXFastKernel
		let main, retry, joined: MLXFast.MLXFastKernel?
		init(_ count: Int, brief: Bool = false) {
			(rows, joined) = (makeRows(count, brief: brief), brief ? nil : makeJoined(count))
			(main, retry) = (makeMain(count, lists: false, brief: brief), makeMain(count, lists: true, brief: brief))
		}
	}

	/// From `28eeea71` (iwantaname21), here with the counted allowance: the tiles take the largest norm of an expert's codes in a group of 64 columns, not
	/// each output's own. The rows pass knows a row's expert and puts that norm into the group's one number, so the tiles read no table: 64 KB an expert
	/// beside 576 KB of codes and scales. The allowance is a little wider. `DARKBLOOM_QWEN4_TAIL_BY_EXPERT=0`: the table's words.
	static let brief = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_BY_EXPERT")
	private static func briefly(_ brief: Bool) -> String { "#define BRIEF \(brief ? 1 : 0)\n" }

	/// `DARKBLOOM_QWEN4_ACCEL_TAIL_OPT=0` (iwantaname21, cc4a68d3): the matrix-unit tail on two SIMD groups a threadgroup, packets
	/// then tiles. Otherwise four SIMD groups a threadgroup, strips of packet and tile work interleaved.
	private static let interleave = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_ACCEL_TAIL_OPT"] != "0"

	/// From `77d09dd8` (akki-rock05), by way of `98495755` (iwantaname21): how many threadgroups of packets, then of tiles, follow each other: 4 at 128
	/// rows, 2 at 104, so that both kinds run side by side to the end. `DARKBLOOM_QWEN4_TAIL_SHORT_RUNS=0`: 32.
	private static let shortRuns = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_SHORT_RUNS")

	// MARK: Tables

	/// One word for each output row and 64 columns of every layer's bank: the sum of the codes and two norms. `brief`: in its place, FP32 [256, 8], the
	/// largest norm of c + b / s, in halves, of an expert's outputs, by group.
	struct Tables {
		private struct Entry { let w, sb, code: MLXArray }
		let columnsPerLane: Int, brief: Bool
		private let stream: StreamOrDevice
		private let entries: [ObjectIdentifier: Entry]

		/// Some layer's, for the rows pass by itself at load.
		var some: MLXArray? { entries.values.first?.code }
		func lookup(_ w: MLXArray, _ sb: MLXArray) -> MLXArray? {
			guard stream == .default, let e = entries[ObjectIdentifier(w)], e.w === w, e.sb === sb else { return nil }
			return e.code
		}

		/// `banks`: each layer's `w_r, sb_r`. nil when a layer is outside the range the allowance was derived for, or without room.
		static func make(_ banks: [[MLXArray]], brief: Bool = false) throws -> Tables? {
			let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)), each = 256 * 2048 * 8 * 4
			guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
				Memory.activeMemory + (banks.count + 2) * each + min(25 << 30, cap / 3) < cap,
				let columnsPerLane = try vectorWidth()
			else { return nil }
			var entries = [ObjectIdentifier: Entry]()
			for bank in banks {
				guard bank.count == 2, bank[0].dtype == .uint32, bank[0].shape == [256, 2048, 64],
					bank[1].dtype == .uint32, bank[1].shape == [256, 2048, 8], entries[ObjectIdentifier(bank[0])] == nil,
					let code = table(bank).first
				else { return nil }
				let inside = all(code .!= MLXArray(UInt32.max))
				try checkedEval([code, inside])
				guard inside.item(Bool.self) else { return nil }
				var kept = code
				if brief {
					kept = ((code >> MLXArray(UInt32(18))) & MLXArray(UInt32(255))).max(axis: 1).asType(.float32)
					try checkedEval([kept])
					guard kept.shape == [256, 8] else { return nil }
				}
				entries[ObjectIdentifier(bank[0])] = Entry(w: bank[0], sb: bank[1], code: kept)
			}
			return Tables(columnsPerLane: columnsPerLane, brief: brief, stream: .default, entries: entries)
		}
	}

	// The partial sums on this grid must preserve even the low bits of the
	// integer dot. Check the tail descriptor independently from the front.
	private static func vectorWidth(local: Bool = false, fixed: Bool = false) throws -> Int? {
		let columns = local ? 16 : 64, groups = local ? "1" : "TAIL_PROBE_SG"
		let weights = local ? "w + simdgroup_index_in_threadgroup * 16u * 64u" : "w"
		let offset = local ? "simdgroup_index_in_threadgroup * 16u + " : ""
		let probe = MLXFast.metalKernel(
			name: fixed ? "qwen4_accel_tail_fixed_layout" : local ? "qwen4_accel_tail_local_layout" : interleave ? "qwen4_accel_tail_layout_4" : "qwen4_accel_tail_layout", inputNames: ["x", "w"], outputNames: ["places"],
			source: """
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X(const_cast<device bfloat*>(x), dextents<int32_t, 2>(512, 16));
tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(\(weights)), dextents<int32_t, 2>(512, \(columns)));
constexpr auto a = matmul2d_descriptor(16, \(columns), 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<a, execution_simdgroups<\(groups)>> op;
auto v = Y.template slice<64, \(columns)>(0, 0);
#if \(fixed ? 1 : 0)
auto u = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
bool good = u.get_capacity() == 32;
if (good) {
  for (uint16_t i = 0; i < 32; ++i) {
    if (!u.is_valid_element(i)) { good = false; break; }
    const auto at = u.get_multidimensional_index(i);
    const auto start = u.get_multidimensional_index(uint16_t(i & ~3u));
    if (uint(at[0]) >= 64u || uint(at[1]) >= 16u || (uint(start[0]) & 3u) != 0u ||
        uint(at[0]) != uint(start[0]) + (i & 3u) || at[1] != start[1]) { good = false; break; }
    u[i] = x[uint(at[1]) * 512u + uint(at[0])];
  }
}
if (!simd_all(good)) {
  for (uint i = 0; i < 8; ++i) places[thread_position_in_grid.x * 8u + i] = 0xffffffffu;
  return;
}
using Left = metal::remove_addrspace_t<decltype(u)>;
#else
auto u = X.template slice<64, 16>(0, 0);
using Left = decltype(u);
#endif
auto y = op.template get_destination_cooperative_tensor<Left, decltype(v), float>();
op.run(u, v, y);
for (uint16_t i = 0; i < 32 / TAIL_PROBE_SG; ++i) {
  uint index = 0xffffffffu;
  if (uint(y.get_capacity()) == 32u / TAIL_PROBE_SG && y.is_valid_element(i)) {
    const auto dest = y.get_multidimensional_index(i);
    const uint n = \(offset)uint(dest[0]), m = uint(dest[1]);
    if (\(local ? "uint(dest[0])" : "n") < \(columns)u && m < 16u) {
      int dot = 0;
      for (uint j = 0; j < 64u; ++j) {
        const uint word = w[n * 64u + (j >> 3u)];
        dot += int(float(x[m * 512u + j])) * int((word >> (4u * (j & 7u))) & 15u);
      }
      if (float(y[i]) == float(dot)) index = m * 64u + n;
    }
  }
  places[thread_position_in_grid.x * (32u / TAIL_PROBE_SG) + i] = index;
}
""", header: Qwen4ExpAccelFront.header + "#define TAIL_PROBE_SG \(interleave ? 4 : 2)\n", ensureRowContiguous: true)
		var x = [Float](repeating: 0, count: 16 * 512)
		var w = [UInt32](repeating: 0, count: 64 * 64)
		for i in 0 ..< 64 {
			for j in 0 ..< 64 {
				if i < 16 {
					let sign: Float = (i + j) % 3 == 0 ? -1 : 1
					x[i * 512 + j] = sign * (j == i * 4 ? 1_040_384 : Float(1 + (7 * j + 19 * i) % 31))
				}
				let code = i == 0 ? 15 : ((i * 13 + j * 7) & 15)
				w[i * 64 + j / 8] |= UInt32(code) << (4 * (j % 8))
			}
		}
		let inputs = [MLXArray(x, [16, 512]).asType(.bfloat16), MLXArray(w, [64, 64])]
		let out = probe(inputs, grid: (interleave ? 128 : 64, 1, 1), threadGroup: (interleave ? 128 : 64, 1, 1),
						outputShapes: [[1024]], outputDTypes: [.uint32])
		guard out.count == 1 else { return nil }
		try checkedEval(out)
		let map = out[0].asArray(UInt32.self)
		guard map.count == 1024, Set(map).count == 1024, map.allSatisfy({ $0 < 1024 }) else { return nil }
		func linear(_ count: Int) -> Bool {
			for j in map.indices {
				let first = map[j - j % count]
				if first % UInt32(count) != 0 || map[j] != first + UInt32(j % count) { return false }
			}
			return true
		}
		guard linear(2) else { return nil }
		return linear(4) ? 4 : 2
	}

	// MARK: One width

	struct Plan {
		let rows, count: Int
		let prep, main: Launch
		let kept: (prep: Launch, main: Launch)?  // the same two, writing into `Qwen4ExpKept`'s arrays
		let tables: Tables
		let first: Bool  // tiles before packets
		/// `main` with the scales and biases in 20 bits, where every layer has them.
		var short: Short.Served?

		/// The rows pass by itself, for a race at load.
		func rowsAlone(_ xr: MLXArray, _ place: MLXArray) -> [MLXArray] { prep([xr, place] + (tables.brief ? [tables.some].compactMap { $0 } : [])) }

		/// `beside`: what else to launch with the rows pass, behind the given output of it.
		func callAsFunction(
			_ xr: MLXArray, _ w: MLXArray, _ sb: MLXArray, scores: MLXArray, _ r: Qwen4ExpAccelFront.Routed, beside: ((MLXArray) -> MLXArray?)? = nil
		) -> MLXArray? {
			guard let code = tables.lookup(w, sb) else { return nil }
			let keeps: Bool = kept != nil && (short == nil || short?.kept != nil)
			let own: Qwen4ExpKept.Tail? = keeps ? Qwen4ExpKept.open?.tail(rows: rows) : nil
			func rowsPass(_ a: [MLXArray]) -> [MLXArray] {
				guard let kept, let own else { return prep(a) }
				let rest: [MLXArray] = kept.prep(a + [own.rounded])
				guard let mark = rest.first else { return [] }
				return Qwen4ExpKept.written([own.rounded], mark) + rest
			}
			var v = tables.brief ? rowsPass([xr, r.place, code]) : r.prepared.isEmpty ? rowsPass([xr, r.place]) : r.prepared
			guard v.count == 3 else { return nil }
			if let beside {
				guard let other = beside(v[0]) else { return nil }
				v[0] = depends(input: v[0], dependencies: [other])
			}
			Qwen4ExpServedLog.note(.tail, "matrix units and packets", (512, 2048, rows))
			let bank: [MLXArray] = [w, sb] + (tables.brief ? [] : [code])
			let args: [MLXArray] = v + bank + [scores, xr, r.all[1]] + r.left + [r.tiles32, r.tiles16, r.count]
			guard let kept, let own else {
				if let short { return short(args, w) }
				return main(args).first
			}
			let marks: [MLXArray]? = short != nil ? short?.into(own.products, args, w) : kept.main(args + [own.products])
			guard let mark = marks?.first else { return nil }
			return Qwen4ExpKept.written([own.products], mark).first
		}
	}

	static func makePlan(rows w: Int, tables: Tables, tilesFirst: Bool = false, count: Int) -> Plan? {
		guard enabled, Qwen4ExpAccelFront.widths.contains(w), !tables.brief || count > 0, case let form = tables.brief ? briefForms[count] : forms[count],
			case let lists = (w == 104 || retryLists128) && interleave && retryLists, let mainKernel = lists ? form.retry : form.main else { return nil }
		let s = 8 * w
		let threads = interleave ? 128 : 64
		let run: Int = shortRuns ? (w == 128 ? 4 : 2) : 32
		func prep(_ kernel: MLXFast.MLXFastKernel, own: Bool = false) -> Launch {
			let large: [[Int]] = own ? [] : [[s + 32, 512]], types: [DType] = own ? [] : [.bfloat16]
			return kernel.prepare(
				grid: (32 * s, 1, 1), threadGroup: (128, 1, 1),
				outputShapes: large + [[s + 32, 8, 4], [s]], outputDTypes: types + [.float32, .uint32])
		}
		// One threadgroup for each piece of work: at most (S + 3 * 256) / 4 packets of 16 pieces, and a tile has no more
		// than the packets of its rows would.
		func main(_ kernel: MLXFast.MLXFastKernel, own: Bool = false) -> Launch {
			let output: [Int] = own ? [1] : [s, 2048]
			return kernel.prepare(
				template: [("VEC", tables.columnsPerLane), ("TILES_FIRST", tilesFirst ? 1 : 0), ("RUN", run)],
				grid: (threads * 4 * (s + 768), 1, 1), threadGroup: (threads, 1, 1),
				outputShapes: [output], outputDTypes: [own ? .uint32 : .bfloat16])
		}
		var kept: (prep: Launch, main: Launch)?
		if Qwen4ExpKept.enabled, Qwen4ExpKept.Groups.wanted.contains(.tail), let own = makeMain(count, lists: lists, brief: tables.brief, own: true) {
			kept = (prep: prep(makeRows(count, brief: tables.brief, own: true), own: true), main: main(own, own: true))
		}
		return Plan(rows: w, count: count, prep: prep(form.rows), main: main(mainKernel), kept: kept, tables: tables, first: tilesFirst)
	}

	// MARK: Kernels

	/// The packets' own header first: the redo and the packets use its functions.
	private static let header: String? = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false).map {
		$0 + "\n" + slotTest + "#define GT_FORM 1\n" + Qwen4ExpWideGroupTail.groupHeader + "\n#define GT_ROTATE 1\n"
			+ Qwen4ExpWideGroupTail.splitPacketHeader + "\n" + (interleave ? "#define QWEN4_TAIL_INTERLEAVE 1\n" : "") + own + "\n"
	}
	static let own = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define TAIL_UP16(v) ushort((as_type<uint>(v) + 0xffffu) >> 16)   // v >= 0 rounded up to bf16
// 16 rows of one expert against 64 of its outputs, on the matrix units:
// Use a single product after rounding each group onto a common power-of-two grid.
// Every partial integer dot is below 2^24. Include the full residual in the uncertainty.
// The matrix units add in their own order. `run` collects how far this and the packets' result can lie apart; where that could change the
// bf16 value, the value is computed again below as the packets compute it. Rows past `own` belong to the next expert: read, never written.
template<int VEC>
inline void tail_tile(
    const device bfloat* rounded, const device float4* grp, const device uint* w_r, const device uint* sb_r,
    #if !BRIEF
    const device uint* code,
    #endif
    const device bfloat* scores, const device bfloat* xr, const device ushort* slot, device bfloat* yp, uint e, uint p0, uint own, uint n0,
    uint lane, uint sid, threadgroup ushort* open, threadgroup atomic_uint* tally) {
#ifdef QWEN4_TAIL_INTERLEAVE
  constexpr int MT = 16, NT = 64; constexpr uint C = 8u;
#else
  constexpr int MT = 16, NT = 64; constexpr uint C = 16u;
#endif
  const uint row0 = e * 2048u + n0;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rounded) + p0 * 512u, dextents<int32_t, 2>(512, MT));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w_r + row0 * 64u), dextents<int32_t, 2>(512, NT));
  constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
#ifdef QWEN4_TAIL_INTERLEAVE
  matmul2d<desc, execution_simdgroups<4>> op;
#else
  matmul2d<desc, execution_simdgroups<2>> op;
#endif
  auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
  auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
  // Require contiguous aligned columns within each vector.
using Real = vec<float, VEC>;
using Word = vec<bfloat, VEC>;
using Bits = vec<uint, VEC>;
using Flags = vec<bool, VEC>;
Real tot[C / VEC], run[C / VEC]; ushort mi[C / VEC], ni[C / VEC];
  bool placed = uint(il.get_capacity()) == C;
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / VEC; ++c) {
    const auto at = il.get_multidimensional_index(uint16_t(VEC * c));
    tot[c] = 0.0f; run[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
    placed = placed && (ni[c] & uint(VEC - 1)) == 0u;
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 0; j < VEC; ++j) {
      const uint16_t i = VEC * c + j;
      placed = placed && il.is_valid_element(i);
      const auto a = il.get_multidimensional_index(i);
      placed = placed && uint(a[0]) == uint(ni[c]) + j && uint(a[1]) == uint(mi[c]);
    }
  }
  _Pragma("clang loop unroll(disable)")
  for (int g = 0; g < 8; ++g) {
    auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
      op.run(ls, ys, il);
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C / VEC; ++c) {
      const uint r = (row0 + ni[c]) * 8u + uint(g);
      Bits pr, info;
    _Pragma("clang loop unroll(full)")
    #if BRIEF
    for (uint16_t j = 0; j < VEC; ++j) pr[j] = sb_r[r + j * 8u];
    #else
    for (uint16_t j = 0; j < VEC; ++j) { pr[j] = sb_r[r + j * 8u]; info[j] = code[r + j * 8u]; }
    #endif
    const Real sv = as_type<Real>(pr << 16u), bv = as_type<Real>(pr & 0xffff0000u);
      const uint4 gx = ((const device uint4*)grp)[(p0 + mi[c]) * 8u + uint(g)];
      Real pv;
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 0; j < VEC; ++j) {
      pv[j] = il[VEC * c + j];
    }
    #if COUNTED
    // In units of 2^-25, two for a rounding to nearest. |t|: its own, the packets' sum of the group and of two groups. |tot|: this addition; at the
    // fourth and the eighth group also the packets' sums of four groups (the second four: |tot| now and then) and of eight.
    const Real t = fma(pv, sv, as_type<float>(gx.y) * bv);
      tot[c] += t;
    #if BRIEF
      run[c] += abs(sv) * as_type<float>(gx.x) + abs(bv) * as_type<float>(gx.w)
    #else
      run[c] += abs(sv) * (as_type<float>(gx.x) + as_type<float>(gx.z) * Real((info >> 18u) & 255u)) + abs(bv) * as_type<float>(gx.w)
    #endif
        + 6.0f * abs(t) + ((g & 3) == 3 ? 6.0f : 2.0f) * abs(tot[c]);
    #else
    // The one rounding of `whole` is counted below, with the first |s|.
    const Real whole = pv + 8.0f * as_type<float>(gx.w & 0xffff0000u);
    const Real t = fma(whole, sv, as_type<float>(gx.y) * bv);
      tot[c] += t;
      run[c] += abs(sv) * (4.0f * abs(whole) + as_type<float>(gx.x) + as_type<float>(gx.z << 16u) * Real((info >> 10u) & 255u) + as_type<float>(gx.z & 0xffff0000u) * Real((info >> 18u) & 255u))
        + 2.0f * (abs(bv) * as_type<float>(gx.w << 16u) + 16.0f * abs(t));
    #endif
    }
  }
  if (sid == 0u && lane == 0u) atomic_store_explicit(tally, 0u, memory_order_relaxed);
  #ifdef TAIL_RETRY_LISTS
  uint waiting = 0u;
  #endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!placed) atomic_fetch_or_explicit(tally, 1u << 31, memory_order_relaxed);
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / VEC; ++c) {
    const uint r = mi[c], n = ni[c];
    if (!placed || r >= own) continue;
    const Real d = ((1.0f + 0x1p-6f) * 0x1p-25f) * run[c];       // the norms in the table are in halves
    const Word a = Word(tot[c] - d), b = Word(tot[c] + d);
    // The routed down result is rounded once, multiplied by a fixed
    // score and rounded again. Finite rounded multiplication is
    // monotone for a fixed score (reversed for a negative score).
    // Both ends must agree down to the sign bit of a zero.
    const float score = float(scores[slot[r]]);
    const Word values = Word(Real(a) * score);
    const Word upper = Word(Real(b) * score);
    using Raw = vec<ushort, VEC>;
    const Flags same = (as_type<Raw>(values) == as_type<Raw>(upper))
        && isfinite(d) && isfinite(a) && isfinite(b) && isfinite(values)
        && abs(tot[c]) > 0x1p-60f;
    device bfloat* dest = yp + uint(slot[r]) * 2048u + n0 + n;
    *(device Word*)dest = values;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < uint(VEC); ++i)
      #ifdef TAIL_RETRY_LISTS
      if (!same[i]) waiting |= 1u << (c * uint(VEC) + i);
      #else
      if (!same[i]) open[atomic_fetch_add_explicit(tally, 1u, memory_order_relaxed) & 1023u] = ushort(r * uint(NT) + n + i);
      #endif
  }
  #ifdef TAIL_RETRY_LISTS
  // One addition a lane for all its open values, which then lie next to each other. A tile has 1,024 values, so none lands past the
  // list. The high bit of the count still asks for all of them.
  if (waiting) {
    uint at = atomic_fetch_add_explicit(tally, popcount(waiting), memory_order_relaxed) & 1023u;
    for (; waiting != 0u; waiting &= waiting - 1u) {
      const uint j = ctz(waiting), c = j / uint(VEC);
      open[at++] = ushort(mi[c] * uint(NT) + ni[c] + j % uint(VEC));
    }
  }
  #endif
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);   // yp: an open value is written again below, by another thread
  // Four open values at a time, in the packets' order: fours, the fours of a lane, scale and bias, 32 lanes.
  const uint seen = atomic_load_explicit(tally, memory_order_relaxed);
  const bool every = (seen >> 31) != 0u;
  const uint total = every ? own * uint(NT) : seen;
  _Pragma("clang loop unroll(disable)")
#ifdef QWEN4_TAIL_INTERLEAVE
  for (uint k = sid * 4u; k < total; k += 16u) {
#else
  for (uint k = sid * 4u; k < total; k += 8u) {
#endif
    float acc[4]; uint to[4]; float score[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4u; ++i) {
      const uint at = min(k + i, total - 1u), id = every ? at : uint(open[at]), sl = slot[id / uint(NT)], n = n0 + id % uint(NT);
      to[i] = sl * 2048u + n; score[i] = float(scores[sl]);
      const device bfloat4* src = (const device bfloat4*)(xr + sl * 512u + lane * 16u);
      #ifdef TAIL_RETRY_LISTS
      const uint2 pw = *(const device uint2*)(w_r + (e * 2048u + n) * 64u + lane * 2u);
      #else
      const uint2 pw = uint2(*(const device packed_uint2*)(w_r + (e * 2048u + n) * 64u + lane * 2u));
      #endif
      const ushort2 pr = as_type<ushort2>(sb_r[(e * 2048u + n) * 8u + (lane >> 2)]);
      const float sc = float(as_type<bfloat>(pr.x)), bi = float(as_type<bfloat>(pr.y));
      float xsum = 0.0f, q = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint h = 0u; h < 2u; ++h) {
        const uint v = pw[h];
        const half2 da = as_type<half2>((v & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), db = as_type<half2>(((v >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 dc = as_type<half2>(((v >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), dd = as_type<half2>(((v >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const bfloat4 b0 = src[2u * h], b1 = src[2u * h + 1u];
        const bfloat s0 = ((b0[0] + b0[1]) + b0[2]) + b0[3], s1 = ((b1[0] + b1[1]) + b1[2]) + b1[3];
        xsum += float(s0); xsum += float(s1);
        q += (float(b0[0]) * float(da.x) + float(b0[1]) * float(db.x) + float(b0[2]) * float(dc.x) + float(b0[3]) * float(dd.x));
        q += (float(b1[0]) * float(da.y) + float(b1[1]) * float(db.y) + float(b1[2]) * float(dc.y) + float(b1[3]) * float(dd.y));
      }
#if COUNTED == 2
      acc[i] = fma(sc, q, xsum * bi);
#else
      acc[i] = sc * q + xsum * bi;
#endif
    }
    const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
    if (lane < 4u && k + lane < total) yp[to[lane]] = bfloat(float(value) * score[lane]);
  }
}
"""

	static let tableSource = """
// Load only: per output row and 64-column group one word: the sum of the codes (10 bits), then two norms in halves, rounded up, 8 bits each:
// of the codes c, and of c + bias / scale. All ones where the allowance was not derived: the caller then keeps the present tail.
const uint g = thread_position_in_grid.x, row = thread_position_in_grid.z * 2048u + thread_position_in_grid.y;
uint s1 = 0u, s2 = 0u;
for (uint i = 0; i < 8u; ++i) {
  const uint v = w_r[row * 64u + g * 8u + i];
  const uint4 a = (uint4(v) >> uint4(0, 4, 8, 12)) & 15u, b = (uint4(v) >> uint4(16, 20, 24, 28)) & 15u;
  s1 += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
  const uint4 q = a * a + b * b; s2 += q.x + q.y + q.z + q.w;
}
const ushort2 pair = as_type<ushort2>(sb_r[row * 8u + g]);
const float s = float(as_type<bfloat>(pair.x)), b = float(as_type<bfloat>(pair.y));
const bool inside = (s == 0.0f && b == 0.0f) || (abs(s) >= 0x1p-40f && abs(s) <= 256.0f && (b == 0.0f || (abs(b) >= 0x1p-40f && abs(b) <= 256.0f)));
const float z = s == 0.0f ? 0.0f : b / s, own = float(s2), cross = 2.0f * z * float(s1), flat = 64.0f * z * z;
const float both = max(own + cross + flat, 0.0f) + 0x1p-18f * (own + abs(cross) + flat);
const float n1 = ceil(sqrt(own) * (2.0f + 0x1p-10f)), n2 = ceil(sqrt(both) * (2.0f + 0x1p-10f));
code[row * 8u + g] = inside && n1 < 256.0f && n2 < 256.0f ? (s1 | (uint(n1) << 10u) | (uint(n2) << 18u)) : 0xffffffffu;
"""
	private static func table(_ bank: [MLXArray]) -> [MLXArray] {
		MLXFast.metalKernel(
			name: "qwen4_accel_tail_table", inputNames: ["w_r", "sb_r"], outputNames: ["code"],
			source: tableSource, header: "using namespace metal;\n", ensureRowContiguous: true
		)(bank, grid: (8, 2048, 256), threadGroup: (8, 32, 1), outputShapes: [[256, 2048, 8]], outputDTypes: [.uint32])
	}

	static let rowsSource = """
// One slot per SIMD group, 16 columns a lane (one lane of the packets), four lanes to a 64-column group. Slots on a tile are written at their place.
const uint slot = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint pl = place[slot];
#if SLOT_TEST
// The packets' test over all 512 entries of a slot; this SIMD group has the whole slot.
if ((pl >> 31) == 0u) {
  const device ushort4* p = (const device ushort4*)(xr + slot * 512u + lane * 16u);
  ushort4 largest = ushort4(0);
  _Pragma("clang loop unroll(full)")
  for (uint k = 0; k < 4u; ++k) largest = max(largest, ushort4((p[k] & ushort4(0x7fff)) - ushort4(34u << 7)));
  const bool bad = simd_any(any(largest >= ushort4(202u << 7)));
  if (lane == 0u) unsafeSlot[slot] = bad ? 1u : 0u;
  return;
}
#endif
if (lane == 0u) unsafeSlot[slot] = 0u;
if ((pl >> 31) == 0u) return;
const uint q = pl & 0xffffu;
const device bfloat4* src = (const device bfloat4*)(xr + slot * 512u + lane * 16u);
#if COUNTED

""" + countedSource + """

#else
float4 x[4]; float sum = 0.0f, l1 = 0.0f, sq = 0.0f, big = 0.0f, low = INFINITY, wq = 0.0f, plus = 0.0f, minus = 0.0f;
const float4 inner(3.0f, 3.0f, 2.0f, 1.0f);
_Pragma("clang loop unroll(full)")
for (int j = 0; j < 4; ++j) {
  const bfloat4 v = src[j];
  const bfloat s4 = ((v[0] + v[1]) + v[2]) + v[3];
  sum += float(s4);                                   // the packets' own sum of 16, in its order and types
  x[j] = float4(v);
  const float4 a = abs(x[j]), wt = a * (inner + inner[j]), nz = select(a, float4(INFINITY), a == 0.0f);
  const float4 p = max(x[j], 0.0f), n = max(-x[j], 0.0f);
  plus += (p.x + p.y) + (p.z + p.w); minus += (n.x + n.y) + (n.z + n.w);
  l1 += (a.x + a.y) + (a.z + a.w); sq += dot(a, a); wq += dot(wt, wt);
  big = max(big, max(max(a.x, a.y), max(a.z, a.w)));
  low = min(low, min(min(nz.x, nz.y), min(nz.z, nz.w)));
}
// A lane's sum of 16 products x c, c <= 15, is exact while it fits 24 bits above the lowest bit in use. Otherwise every product
// is counted once for each addition it goes through.
const bool exact = l1 == 0.0f || (low > 0x1p-100f && l1 * 15.5f < as_type<float>((as_type<uint>(low) & 0x7f800000u) + (17u << 23)));
const float m = quad_max(big);
const bool usable = m == 0.0f || (m > 0x1p-40f && m < 0x1p60f);
// For a group whose L1 norm has exponent e, binary step 2^(e-19)
// leaves fewer than 2^20 units before rounding. Check the actual
// rounded mass too. At most 15 * 1048640 units in any partial dot.
const float total = quad_sum(l1);
// SIDES: at most 2^20 units of positive and of negative mass each, see the front's rows.
const int e = int(as_type<uint>(SIDES ? max(quad_sum(plus), quad_sum(minus)) * (1.0f + 0x1p-13f) : total) >> 23) - 127;
const bool active = usable && m > 0.0f && e > -60 && e < 80;
const float unit = active ? as_type<float>(uint(e - 19 + 127) << 23) : 1.0f;
const float inv = active ? as_type<float>(uint(19 - e + 127) << 23) : 0.0f;
float rq = 0.0f, units = 0.0f, rest = 0.0f;
_Pragma("clang loop unroll(full)")
for (int j = 0; j < 4; ++j) {
  const float4 t = active ? rint(x[j] * inv) : float4(0.0f);
  const float4 r = t * unit, left = abs(x[j] - r), u = abs(t);
  rq += (left.x + left.y) + (left.z + left.w);
  const float4 lost = x[j] * inv - t;
  rest += (lost.x + lost.y) + (lost.z + lost.w);
  units += (u.x + u.y) + (u.z + u.w);
  ((device bfloat4*)(rounded + q * 512u + lane * 16u))[j] = bfloat4(r);
}
const float mass = quad_sum(units);
const bool ok = usable && (m == 0.0f || active) && mass <= (SIDES ? 2097152.0f : 1048640.0f);
const float up = 1.0f + 0x1p-9f;
// CENTER: sum((x - rounded) c) = 8 sum(x - rounded) + sum((x - rounded) (c - 8)). The first part goes into the result, as a bf16
// number whose own error joins the second, which costs at most 8 times the absolute scale times the sum of discarded magnitudes.
const float whole = CENTER && active ? quad_sum(rest) * unit : 0.0f, kept = float(bfloat(whole));
const float slack = CENTER ? abs(whole - kept) + (active ? 0x1p-16f * unit : 0.0f) : 0.0f;
// Otherwise uncentered codes, so the absolute residual costs at most 15
// times the absolute scale times the sum of discarded magnitudes.
// run is in units of 2^-25. The old packet allowances stay intact.
const float err = (quad_sum(rq) + slack + 0x1p-74f) * (CENTER ? 8.0f : 15.0f) * 0x1p25f * up;
const float nx = sqrt(quad_sum(sq)) * up, nw = sqrt(quad_sum(exact ? 0.0f : wq)) * up;
float x4 = sum; x4 += quad_shuffle_xor(x4, 1); x4 += quad_shuffle_xor(x4, 2);   // two additions deep, whichever lane reads it
const float lx = quad_sum(abs(sum)), all = total;
if ((lane & 3u) == 0u) {
  // absolute residual allowance; sum of x; the allowance's factors of the norm of c and of the norm of c + b / s; its factor of |b| (low half) and `kept` (high half). NaN: every value is computed again.
  const float a0 = nw, a1 = 3.0f * nx;
  ((device uint4*)grp)[q * 8u + (lane >> 2u)] = uint4(as_type<uint>(err), as_type<uint>(ok ? x4 : NAN),
    usable ? uint(TAIL_UP16(a0)) | (uint(TAIL_UP16(a1)) << 16u) : 0u,
    uint(TAIL_UP16(usable ? (4.0f * lx + 2.0f * abs(x4) + 0x1.4p-5f * all) * up : 0.0f)) | (uint(as_type<ushort>(bfloat(kept))) << 16u));
}
#endif
"""
	/// Behind `rowsSource`'s first lines: x as it is, and by group of 64 columns the factors of the allowance: of |s|, the sum of x, of |s| times the norm
	/// of c + b / s, of |b|.
	/// A sum of products x c in any order: an addition that rounds at spacing v uses up a value that is no multiple of v, for its result is one, and
	/// additions at other spacings make no new ones. So at most as many round at v as there are products off v's grid, and each loses v / 2 at most. The
	/// largest v is that of 15 times the larger side; all smaller ones together lose no more than the next one would alone, twice.
	private static let countedSource = """
float sum = 0.0f, l1 = 0.0f, sq = 0.0f, big = 0.0f, plus = 0.0f, minus = 0.0f; ushort4 key[4];
_Pragma("clang loop unroll(full)")
for (int j = 0; j < 4; ++j) {
  const bfloat4 v = src[j];
  ((device bfloat4*)(rounded + q * 512u + lane * 16u))[j] = v;
  const bfloat s4 = ((v[0] + v[1]) + v[2]) + v[3];
  sum += float(s4);                                   // the packets' own sum of 16, in its order and types
  const float4 x = float4(v), a = abs(x), p = max(x, 0.0f), n = max(-x, 0.0f);
  plus += (p.x + p.y) + (p.z + p.w); minus += (n.x + n.y) + (n.z + n.w);
  l1 += (a.x + a.y) + (a.z + a.w); sq += dot(a, a);
  big = max(big, max(max(a.x, a.y), max(a.z, a.w)));
  const ushort4 bits = as_type<ushort4>(v) & ushort4(0x7fff);   // x, and so x c, is a multiple of 2^(key - 134)
  key[j] = select((bits >> ushort4(7)) + ctz(bits | ushort4(0x80)), ushort4(0x7000), bits == ushort4(0));
}
const float m = quad_max(big), up = 1.0f + 0x1p-9f;
const bool usable = m == 0.0f || (m > 0x1p-40f && m < 0x1p60f);
// Once for a lane's 16 products as the packets add them, once for the 64 of the matrix units. 2^(el - 150), 2^(eg - 150): the largest spacings.
const uint el = as_type<uint>(max(plus, minus) * (15.0f * (1.0f + 0x1p-10f))) >> 23u;
const uint eg = as_type<uint>(max(quad_sum(plus), quad_sum(minus)) * (15.0f * (1.0f + 0x1p-10f))) >> 23u;
ushort4 cl = ushort4(0), cg = ushort4(0);
_Pragma("clang loop unroll(full)")
for (int j = 0; j < 4; ++j) {
  cl += select(ushort4(0), ushort4(1), key[j] + ushort4(16) < ushort4(el)) + select(ushort4(0), ushort4(1), key[j] + ushort4(17) < ushort4(el));
  cg += select(ushort4(0), ushort4(1), key[j] + ushort4(16) < ushort4(eg)) + select(ushort4(0), ushort4(1), key[j] + ushort4(17) < ushort4(eg));
}
const uint nl = uint(cl.x + cl.y + cl.z + cl.w), ng = uint(cg.x + cg.y + cg.z + cg.w);
const float err = (2.0f * (quad_sum(nl == 0u ? 0.0f : float(nl) * as_type<float>(el << 23u))
  + quad_sum(ng == 0u ? 0.0f : float(ng) * as_type<float>(eg << 23u))) + 0x1p-46f) * up;
// The sum of x, two additions deep, whichever lane reads it, and what each of them loses.
const float o1 = quad_shuffle_xor(sum, 1), s1 = sum + o1, t1 = s1 - sum, lost1 = abs((sum - (s1 - t1)) + (o1 - t1));
const float o2 = quad_shuffle_xor(s1, 2), x4 = s1 + o2, t2 = x4 - s1, lost2 = abs((s1 - (x4 - t2)) + (o2 - t2));
// Of |b|: a lane's sum once (not where the step is fused), once more where its product with b (8 bits) can round, three times what its own bf16 additions lost; the same for
// the group's product; what the two additions above lost.
const float off = abs(sum - (plus - minus)) + 0x1p-18f * l1;
const float beta = quad_sum((COUNTED == 2 ? 0.0f : abs(sum)) + ((as_type<uint>(sum) & 255u) != 0u ? abs(sum) : 0.0f) + 3.0f * off)
  + ((as_type<uint>(x4) & 255u) != 0u ? abs(x4) : 0.0f) + (quad_sum(lost1) + lost2) * 0x1p24f;
const float norm = (COUNTED == 2 ? 2.0f : 3.0f) * sqrt(quad_sum(sq)) * up;    // here, with all four lanes: behind the `if` a quad has only one
// NaN: every value is computed again.
#if BRIEF
const float whole = (err + norm * most[((pl >> 16u) & 255u) * 8u + (lane >> 2u)] * up) * up;
if ((lane & 3u) == 0u) ((device float4*)grp)[q * 8u + (lane >> 2u)] = float4(whole, usable ? x4 : NAN, 0.0f, 2.0f * beta * up);
#else
if ((lane & 3u) == 0u) ((device float4*)grp)[q * 8u + (lane >> 2u)] = float4(err, usable ? x4 : NAN, norm, 2.0f * beta * up);
#endif
"""
	/// `own`: the rounded rows go into an array the launch is given.
	private static func makeRows(_ count: Int, brief: Bool = false, own: Bool = false) -> MLXFast.MLXFastKernel {
		let inputs: [String] = ["xr", "place"] + (brief ? ["most"] : []) + (own ? ["rounded"] : [])
		let outputs: [String] = (own ? [] : ["rounded"]) + ["grp", "unsafeSlot"]
		return MLXFast.metalKernel(
			name: "qwen4_accel_tail_rows" + names[count] + (brief ? "_brief" : "") + (own ? "_kept" : ""), inputNames: inputs, outputNames: outputs,
			source: rowsSource, header: "using namespace metal;\n" + slotTest + briefly(brief) + rowsHeader(count) + "\n", ensureRowContiguous: true,
			mutableInputs: own ? ["rounded"] : [])
	}
	/// The front's last launch where its tiles close (`Qwen4ExpAccelFront.Closing.finish`) with the rows pass behind it: a SIMD group has a slot's
	/// 512 values from the packets or the tiles, writes them, and goes on with them. Outputs: `finish`'s, then the rows pass's three.
	/// `DARKBLOOM_QWEN4_FRONT_JOINS_TAIL_ROWS=0`: two launches.
	static func joinedRows(rows w: Int, count: Int) -> Launch? {
		guard Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FRONT_JOINS_TAIL_ROWS"] != "0", let joinedKernel = forms[count].joined else { return nil }
		let s = 8 * w
		return joinedKernel.prepare(
			grid: (32 * s, 1, 1), threadGroup: (128, 1, 1), outputShapes: [[s, 512], [s + 32, 512], [s + 32, 8, 4], [s]],
			outputDTypes: [.bfloat16, .bfloat16, .float32, .uint32])
	}
	private static func makeJoined(_ count: Int) -> MLXFast.MLXFastKernel? {
		var text = rowsSource
		for (from, to) in [
			("const uint pl = place[slot];\n", """
const uint pl = place[slot], fp = front_place[slot];
bfloat4 held[4];
if ((fp >> 31) == 0u) {
  _Pragma("clang loop unroll(full)")
  for (uint k = 0; k < 4u; ++k) held[k] = ((const device bfloat4*)(packed + slot * 512u + lane * 16u))[k];
} else {
  const device bfloat4* gate = (const device bfloat4*)(tiled + (fp & 0xffffu) * 1024u + lane * 16u);
  _Pragma("clang loop unroll(full)")
  for (uint k = 0; k < 4u; ++k) {
    const bfloat4 a = gate[k], b = gate[k + 128u];
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < 4u; ++c) {
      const bfloat sv = accel_front_sigmoid(a[c]);
      const bfloat v = a[c] * sv;
      held[k][c] = v * b[c];
    }
  }
}
_Pragma("clang loop unroll(full)")
for (uint k = 0; k < 4u; ++k) ((device bfloat4*)(y + slot * 512u + lane * 16u))[k] = held[k];

"""),
			("const device ushort4* p = (const device ushort4*)(xr + slot * 512u + lane * 16u);",
			 "ushort4 p[4]; _Pragma(\"clang loop unroll(full)\") for (uint k = 0; k < 4u; ++k) p[k] = as_type<ushort4>(held[k]);"),
			("const device bfloat4* src = (const device bfloat4*)(xr + slot * 512u + lane * 16u);", "const thread bfloat4* src = held;"),
		] {
			guard text.components(separatedBy: from).count == 2 else { return nil }
			text = text.replacingOccurrences(of: from, with: to)
		}
		return MLXFast.metalKernel(
			name: "qwen4_accel_front_finish_tail_rows" + names[count], inputNames: ["front_place", "packed", "tiled", "place"],
			outputNames: ["y", "rounded", "grp", "unsafeSlot"], source: text,
			header: Qwen4ExpAccelFront.header + "\n" + slotTest + briefly(false) + rowsHeader(count) + "\n", ensureRowContiguous: true)
	}
	private static func rowsHeader(_ count: Int) -> String {
		"""
#define TAIL_UP16(v) ushort((as_type<uint>(v) + 0xffffu) >> 16)
""" + "\n#define SIDES \(Qwen4ExpAccelFront.sides)\n#define CENTER \(center)\n#define COUNTED \(count)\n"
	}

	/// Load only. What the counted allowance takes from the hardware: that the matrix units form the products exactly and round every addition to nearest
	/// (`Qwen4ExpAccelQ8.checkNearest`, for this shape), and that the shader's additions, products and fused ones do. Then the count itself, on inputs made to round (`hardRows`).
	enum Counted {
		/// Activations for S slots, by group of 64 columns: exponents 30 apart in a lane; pairs that cancel; one large value and many beside half a
		/// spacing of its products; zeros of both signs and denormals; all alike and full; one sign; ordinary. Every eighth slot is at an end of the range, for
		/// its values would hide the others.
		static func hardRows(_ slots: Int) -> MLXArray {
			var seed: UInt32 = 1_221, bits = [UInt16](repeating: 0, count: slots * 512)
			func next(_ n: Int) -> Int { seed = seed &* 1_664_525 &+ 1_013_904_223; return Int(seed >> 8) % n }
			func value(_ e: Int, _ mantissa: Int) -> UInt16 { UInt16(next(2) << 15 | (127 + e) << 7 | mantissa) }
			for group in 0 ..< slots * 8 {
				let slot = group / 8, wild = slot % 8 == 3, large = next(64), kind = wild ? 4 : [0, 1, 2, 3, 5, 6, 7][(slot * 5 + group) % 7], sign = UInt16(next(2) << 15)
				for c in 0 ..< 64 {
					let v: UInt16
					switch kind {
					case 0: v = value(-next(30), next(128))
					case 1: v = c % 2 == 1 && next(16) != 0 ? bits[group * 64 + c - 1] ^ 0x8000 : value(next(3), next(128))
					case 2: v = c == large ? value(0, 127 - next(2)) : value(-17 - next(6), [0, 0, 1, 127, 64][next(5)])
					case 3: v = c == large && group % 3 != 0 ? value(-next(40), next(128)) : UInt16(next(2) << 15 | (next(2) == 0 ? 0 : next(128)))
					case 4: v = c == large ? value(slot % 16 == 3 ? 59 : -39, next(128)) : value((slot % 16 == 3 ? 58 : -39) - next(40), next(128))
					case 5: v = sign | UInt16(127 << 7 | 127)
					case 6: v = sign | (value(-next(12), next(128)) & 0x7fff)
					default: v = value(-next(4), next(128))
					}
					bits[group * 64 + c] = v
				}
			}
			return MLXArray(bits, [slots, 512]).view(dtype: .bfloat16)
		}

		/// The counted rows pass over S slots, each at its own place.
		static func rows(_ x: MLXArray, _ slots: Int, _ count: Int) -> [MLXArray] {
			makeRows(count)(
				[x, MLXArray((0 ..< UInt32(slots)).map { $0 | 1 << 31 })], grid: (32 * slots, 1, 1), threadGroup: (128, 1, 1),
				outputShapes: [[slots, 512], [slots, 8, 4], [slots]], outputDTypes: [.bfloat16, .float32, .uint32])
		}
		/// One line in the load's log for a refusal: the grid serves then.
		static func no(_ test: String, _ at: Int, _ have: Float, _ want: Double) -> Bool {
			FileHandle.standardError.write(Data("[qwen4-counted] refused by \(test) at \(at): \(have), wanted \(want)\n".utf8))
			return false
		}
		static let held = holds()
		private static func holds() -> Bool {
			guard Qwen4ExpAccelQ8.checkNearest(16, 64, 64, 4, nibbles: true) else { return no("rounding to nearest", 0, 0, 0) }
			let slots = 64
			let sums = MLXFast.metalKernel(
				name: "qwen4_accel_tail_counted_check", inputNames: ["x", "w"], outputNames: ["units", "lanes", "products", "fused"], source: """
const uint tile = threadgroup_position_in_grid.x >> 3u, g = threadgroup_position_in_grid.x & 7u;
const uint sid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X(const_cast<device bfloat*>(x) + tile * 8192u, dextents<int32_t, 2>(512, 16));
tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w + tile * 4096u), dextents<int32_t, 2>(512, 64));
constexpr auto d = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<d, execution_simdgroups<4>> op;
auto a = X.template slice<64, 16>(int(g) * 64, 0); auto b = Y.template slice<64, 64>(int(g) * 64, 0);
auto y = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
op.run(a, b, y);
for (uint16_t j = 0; j < y.get_capacity(); ++j) if (y.is_valid_element(j)) {
  const auto at = y.get_multidimensional_index(j);
  const uint z = ((tile * 16u + uint(at[1])) * 8u + g) * 64u + uint(at[0]);
  const float p = y[j], o = as_type<float>(0x3f800000u + z * 40503u % 8388608u), r = float(as_type<bfloat>(ushort(0x3d00u + z % 509u)));
  units[z] = p; products[z] = o * p; fused[z] = fma(p, r, o * r);
}
for (uint m = 0; m < 16u; ++m) for (uint n = sid * 8u + (lane >> 2u); n < 64u; n += 32u) {
  const uint c = g * 64u + (lane & 3u) * 16u; float q = 0.0f;
  for (uint i = 0; i < 16u; i += 4u) {
    const bfloat4 v = *(const device bfloat4*)(x + (tile * 16u + m) * 512u + c + i);
    const uint4 k = (uint4(w[(tile * 64u + n) * 64u + (c + i) / 8u]) >> (uint4(0, 4, 8, 12) + 4u * (i & 4u))) & 15u;
    q += float(v[0]) * float(k[0]) + float(v[1]) * float(k[1]) + float(v[2]) * float(k[2]) + float(v[3]) * float(k[3]);
  }
  lanes[(((tile * 16u + m) * 8u + g) * 64u + n) * 4u + (lane & 3u)] = q;
}
""", header: Qwen4ExpAccelFront.header, ensureRowContiguous: true)
			return (try? withError { fault -> Bool in
				var seed: UInt32 = 77, code = [UInt32](repeating: 0, count: slots * 4 * 64)
				for i in code.indices {
					seed = seed &* 1_664_525 &+ 1_013_904_223
					let high = seed >> 16
					seed = seed &* 1_664_525 &+ 1_013_904_223
					code[i] = [UInt32.max, 0x1111_1111, high << 16 | seed >> 16][min(i / 64 % 16, 2)]
				}
				let x = hardRows(slots), w = MLXArray(code, [slots * 4, 64])
				let rows = Self.rows(x, slots, 1), less = Self.rows(x, slots, 2)
				let out = sums([x, w], grid: (128 * 8 * slots / 16, 1, 1), threadGroup: (128, 1, 1),
					outputShapes: [[slots * 512], [slots * 2048], [slots * 512], [slots * 512]], outputDTypes: [.float32, .float32, .float32, .float32])
				guard rows.count == 3, less.count == 3, out.count == 4 else { return false }
				let values = x.asType(.float32)
				try checkedEval(rows + less + out + [values])
				try fault.check()
				let v = values.asArray(Float.self), grp = rows[1].asArray(Float.self), units = out[0].asArray(Float.self), lanes = out[1].asArray(Float.self)
				let products = out[2].asArray(Float.self), fused = out[3].asArray(Float.self)
				var told = 0
				func near(_ x: Float) -> Float { Float(bitPattern: (x.bitPattern + 0x7fff + (x.bitPattern >> 16 & 1)) & 0xffff_0000) }  // to bf16, ties to even
				// The factors of the norm and of |b| against all 64 values of a group: a lane left out would show. 2^-100: the shader's denormals are 0,
				// and the allowance has 2^-46 for them (`err`).
				for (count, grp) in [(1, grp), (2, less[1].asArray(Float.self))] {
					for group in 0 ..< slots * 8 where !grp[group * 4 + 1].isNaN {
						let x = v[group * 64 ..< group * 64 + 64].map(Double.init), norm = Double(4 - count) * x.reduce(0, { $0 + $1 * $1 }).squareRoot()
						var bias = 0.0
						for lane in 0 ..< 4 {
							var sum: Float = 0
							for c in stride(from: group * 64 + lane * 16, to: group * 64 + lane * 16 + 16, by: 4) { sum += near(near(near(v[c] + v[c + 1]) + v[c + 2]) + v[c + 3]) }
							let exact: Double = x[lane * 16 ..< lane * 16 + 16].reduce(0, +), size = Double(abs(sum))
							bias += 3 * abs(Double(sum) - exact) + (count == 1 ? size : 0) + (sum.bitPattern & 255 != 0 ? size : 0)
						}
						guard Double(grp[group * 4 + 2]) >= norm - 0x1p-100 else { return no("norm \(count)", group, grp[group * 4 + 2], norm) }
						guard Double(grp[group * 4 + 3]) >= 2 * bias - 0x1p-100 else { return no("bias \(count)", group, grp[group * 4 + 3], 2 * bias) }
					}
				}
				for group in 0 ..< slots * 8 { for n in 0 ..< 64 {
					let row = (group / 128 * 64 + n) * 64 + group % 8 * 8, at = group * 64 + n
					let o = Float(bitPattern: 0x3f80_0000 + UInt32(at) * 40503 % 8_388_608), r = Float(bitPattern: UInt32(0x3d00 + at % 509) << 16)
					guard abs(units[at]) < 0x1p-100 || products[at] == o * units[at] else { return no("product", group, products[at], Double(o * units[at])) }
					let step = (o * r).addingProduct(units[at], r)
					guard abs(units[at]) < 0x1p-100 || fused[at] == step else { return no("fused product", group, fused[at], Double(step)) }
					var truth = 0.0, lost = 0.0, largest: Float = 0
					for l in 0 ..< 4 {
						var exact = 0.0, q: Float = 0
						for i in 0 ..< 4 {
							var four: Float = 0
							for j in 0 ..< 4 {
								let c = l * 16 + i * 4 + j, k = Float(code[row + c / 8] >> UInt32(4 * (c % 8)) & 15), p = v[group * 64 + c] * k
								four += p
								exact += Double(p)
								largest = max(largest, abs(v[group * 64 + c]))
							}
							q += four
						}
						// The shader's additions; denormals may go.
						guard abs(Double(lanes[at * 4 + l]) - Double(q)) <= 0x1p-110 else { return no("a lane's sum", group, lanes[at * 4 + l], Double(q)) }
						lost += abs(Double(lanes[at * 4 + l]) - exact)
						truth += exact
					}
					if grp[group * 4 + 1].isNaN {  // outside the range: every value is formed again
						guard largest > 0, largest <= 0x1p-40 else { return no("range", group, largest, 0x1p-40) }
						continue
					}
					lost += abs(Double(units[at]) - truth)
					guard lost <= Double(grp[group * 4]) * 0x1p-25 else { return no("sums' loss", group, grp[group * 4], lost * 0x1p25) }
					if lost > 0 { told += 1 }
				} }
				return told > slots * 8 * 64 / 8 || no("sums that round", 0, Float(told), Double(slots * 8 * 64 / 8))
			}) ?? no("the launches", 0, 0, 0)
		}
	}

	static let mainSource = """
#ifdef QWEN4_TAIL_INTERLEAVE
// Alternate complete strips of packet and matrix work. The remaining packet items
// follow the last complete pair, then the remaining matrix items.
#else
// The routed down projection: the packets of the experts with few slots, then the tiles of the busy ones, in one list of work items.
// A packet has 16 items of 128 outputs (64 for each SIMD group), a tile of 16 rows 32 items of 64 outputs; a tile of 32 rows is two of 16.
#endif
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
#ifdef QWEN4_TAIL_INTERLEAVE
const uint P = count2[0] * 8u, wide = 2u * tile_count[0], totalTiles = wide + tile_count[1], items = totalTiles * 32u;
const uint idx = threadgroup_position_in_grid.x;
if (idx >= P + items) return;
// idx is in dispatch order. at indexes the original packet-then-tile list.
const uint L = uint(RUN), blocks = min(P / L, items / L);
const uint i = idx / (2u * L), j = idx % (2u * L);
uint at;
if (TILES_FIRST != 0) {
  // Tile blocks first, then packet blocks, alternating; remaining tiles, then remaining packets.
  if (i < blocks) {
    at = j < L ? P + i * L + j : i * L + (j - L);
  } else {
    const uint rest = idx - 2u * L * blocks, remTiles = items - L * blocks;
    at = rest < remTiles ? P + L * blocks + rest : L * blocks + (rest - remTiles);
  }
} else {
  at = i < blocks ? (j < L ? i * L + j : P + i * L + j - L)
    : (idx < P + blocks * L ? idx - blocks * L : idx);
}
const bool is_pkt = at < P;
const uint tat = at - P;
#else
const uint P = count2[0] * 16u, wide = 2u * tile_count[0], TILES = (wide + tile_count[1]) * 32u, ALL = P + TILES;
// One threadgroup an item. 4 (8 W + 768) threadgroups cover every route: tiles and packets together, an expert with c slots takes at most
// 4 c + 12 items in either form of the packets, with tiles from 8 slots or more; over 256 experts and 8 W slots that is the grid.
const uint raw_at = threadgroup_position_in_grid.x;
if (raw_at >= ALL) return;
const bool is_pkt = (TILES_FIRST != 0) ? (raw_at >= TILES) : (raw_at < P);
const uint at = (TILES_FIRST != 0) ? (raw_at >= TILES ? raw_at - TILES : raw_at) : raw_at;
const uint tat = (TILES_FIRST != 0) ? raw_at : (raw_at - P);
#endif
if (is_pkt) {
  // one strip of outputs over up to 64 packets, then the next strip
#ifdef QWEN4_TAIL_INTERLEAVE
  const uint band = at / 512u, in = at % 512u, size = min(64u, count2[0] - 64u * band), job = 64u * band + in % size, part = in / size;
  const uint info = jobs2[job], cnt = info & 255u, ebase = (info >> 8) * 2048u, nb = (part * 4u + sid) * 64u;
#else
  const uint band = at / 1024u, in = at % 1024u, size = min(64u, count2[0] - 64u * band), job = 64u * band + in % size, part = in / size;
  const uint info = jobs2[job], cnt = info & 255u, ebase = (info >> 8) * 2048u, nb = (part * 2u + sid) * 64u;
#endif
  const uint2 ps(slots2[2u * job], slots2[2u * job + 1u]);
  const uint sl[4] = {ps.x & 65535u, ps.x >> 16u, ps.y & 65535u, ps.y >> 16u};
  // Codes as FP16 fractions (code * 2^-24, the scale takes 2^24) where the exponents of all activations of the SIMD group allow it, see `splitRoutedSource`.
  bool odd = false;
  #if SLOT_TEST
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 4u; ++j) if (j < cnt) odd = odd || unsafeSlot[sl[j]] != 0u;
  #else
  ushort4 largest = ushort4(0);
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 4u; ++j) {
    if (j < cnt) {
      const device ushort4* p = (const device ushort4*)(xr + sl[j] * 512u + lane * 16u);
      _Pragma("clang loop unroll(full)")
      for (uint k = 0; k < 4u; ++k) largest = max(largest, ushort4((p[k] & ushort4(0x7fff)) - ushort4(34u << 7)));
    }
  }
  odd = simd_any(any(largest >= ushort4(202u << 7)));
  #endif
  if (!odd) {
#ifdef QWEN4_TAIL_INTERLEAVE
    if (cnt == 4u) gt_routed_packet<bfloat, 4, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 3u) gt_routed_packet<bfloat, 3, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 2u) gt_routed_packet<bfloat, 2, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else gt_routed_packet<bfloat, 1, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
#else
    if (cnt == 4u) gt_routed_packet<bfloat, 4, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 3u) gt_routed_packet<bfloat, 3, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 2u) gt_routed_packet<bfloat, 2, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else gt_routed_packet<bfloat, 1, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
#endif
  } else {
#ifdef QWEN4_TAIL_INTERLEAVE
    if (cnt == 4u) gt_routed_packet<bfloat, 4, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 3u) gt_routed_packet<bfloat, 3, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 2u) gt_routed_packet<bfloat, 2, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else gt_routed_packet<bfloat, 1, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
#else
    if (cnt == 4u) gt_routed_packet<bfloat, 4, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 3u) gt_routed_packet<bfloat, 3, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else if (cnt == 2u) gt_routed_packet<bfloat, 2, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
    else gt_routed_packet<bfloat, 1, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
#endif
  }
  return;
}
const uint tile = tat >> 5u, part = tat & 31u, skip = tile < wide ? 16u * (tile & 1u) : 0u;
threadgroup ushort open[1024]; threadgroup atomic_uint tally;
const device uint2* list = (const device uint2*)(tile < wide ? tiles32 : tiles16);
const uint2 d = list[tile < wide ? tile >> 1u : tile - wide];           // expert | its first packet << 8, first place | rows << 16
tail_tile<VEC>(rounded, (const device float4*)grp, w_r, sb_r,
  #if !BRIEF
  code,
  #endif
  scores, xr, (const device ushort*)slots + 4u * (d.x >> 8u) + skip, yp,
  d.x & 255u, (d.y & 0xffffu) + skip, min(16u, (d.y >> 16u) - skip), part * 64u, lane, sid, open, &tally);
"""
	/// From `32cabb39` (akki-rock05), at 104 rows: a lane lists all its open values with one addition to the shared count instead of one for each.
	/// The same values are formed again in the same way. `DARKBLOOM_QWEN4_TAIL_RETRY_LISTS=0`: one addition a value.
	private static let retryLists = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_RETRY_LISTS")
	/// The same at 128 rows, as in `2ff96666` (iwantaname21). About 0.02 ms of a 128-row round, near the error. `DARKBLOOM_QWEN4_TAIL_RETRY_LISTS_128=0`: off.
	private static let retryLists128 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_RETRY_LISTS_128")
	/// `own`: the products go into an array the launch is given; its output is a mark for those who read them.
	private static func makeMain(_ count: Int, lists: Bool, brief: Bool = false, own: Bool = false) -> MLXFast.MLXFastKernel? {
		header.map {
			MLXFast.metalKernel(
				name: (lists ? "qwen4_accel_tail_retry_lists" : interleave ? "qwen4_accel_tail_interleave" : "qwen4_accel_tail_main") + names[count] + (brief ? "_brief" : "") + (own ? "_kept" : ""),
				inputNames: ["rounded", "grp", "unsafeSlot", "w_r", "sb_r"] + (brief ? [] : ["code"]) + [
					"scores", "xr", "slots", "jobs2", "slots2", "count2", "tiles32", "tiles16", "tile_count",
				] + (own ? ["yp"] : []),
				outputNames: [own ? "written" : "yp"], source: mainSource,
				header: (lists ? "#define TAIL_RETRY_LISTS 1\n" : "") + briefly(brief) + "#define COUNTED \(count)\n" + $0, ensureRowContiguous: true,
				mutableInputs: own ? ["yp"] : [])
		}
	}
}

// MARK: Scale and bias in 20 bits

extension Qwen4ExpAccelTail {
	/// The rounds' routed down reads a scale and a bias in 20 bits, from the table that the prompt's down panels read (`Qwen4ExpPanelPairs`): 40 KB an
	/// expert in place of 64 beside 512 of codes. A tile's 128 lanes unpack its 512 pairs once, four each, into threadgroup memory, for the product and for
	/// the values that are formed again; in a packet a lane unpacks four outputs of its group every 16 and gets the others from its three neighbours. Same
	/// values, allowance and order. An expert with a pair that does not fit is read from `sb_r`.
	enum Short {
		struct Served {
			struct Table {
				let w, pairs, keys: MLXArray
				var marks: MLXArray? = nil  // `Qwen4ExpLeanFront`
			}
			let launch: Launch
			var tables: [ObjectIdentifier: Table]
			/// `launch` with its products in an array it is given (`Qwen4ExpKept`).
			var kept: Launch? = nil
			var lean: Launch? = nil

			/// `wild`: which rows `lean` may not take as they are; without it `launch` runs.
			func callAsFunction(_ args: [MLXArray], _ w: MLXArray, wild: MLXArray? = nil) -> MLXArray? {
				guard let table = tables[ObjectIdentifier(w)], table.w === w else { return nil }
				if let lean, let marks = table.marks, let wild { return lean(args + [table.pairs, marks, wild]).first }
				return launch(args + [table.pairs, table.keys]).first
			}

			/// The products into `own`; the output is a mark for those who read them.
			func into(_ own: MLXArray, _ args: [MLXArray], _ w: MLXArray) -> [MLXArray]? {
				guard let kept, let table = tables[ObjectIdentifier(w)], table.w === w else { return nil }
				return kept(args + [table.pairs, table.keys, own])
			}
		}
		typealias Edits = [(from: String, to: String, times: Int)]

		/// nil when the text above has moved: the launch is then not offered.
		static func edited(_ text: String, _ edits: Edits) -> String? {
			var out = text
			for edit in edits {
				guard out.components(separatedBy: edit.from).count == edit.times + 1 else { return nil }
				out = out.replacingOccurrences(of: edit.from, with: edit.to)
			}
			return out
		}

		/// Packets and tiles as `plan` launches them. `own`: the products go into an array the launch is given.
		static func launch(_ plan: Plan, local: Bool = false, staged: Bool = false, tickets: Bool = false, own: Bool = false, hand: Hand? = nil, fixed: Bool = false) -> Launch? {
			guard plan.tables.brief, plan.count > 0, interleave, let header, var head = edited(header, packetEdits + tileEdits),
				var body = edited(mainSource, callEdits + bodyEdits) else { return nil }
			let w = plan.rows, s = 8 * w, lists = (w == 104 || retryLists128) && retryLists
			if local {
				guard w == 104 || w == 128, lists, plan.count == 2, plan.tables.columnsPerLane == 4,
					let text = localHeader(head) else { return nil }
				head = text
			}
			if staged {
				guard local, let changed = edited(head, [(packetLoop, stagedLoop, 1)]),
					let larger = edited(body, [
						("threadgroup uint4 store[256];", "threadgroup uint4 store[512];", 1),
						("store + sid * 64u, scores, sl", "store + sid * 128u, scores, sl", 16),
					]) else { return nil }
				head = changed
				body = larger
			}
			if tickets {
				guard local, let changed = edited(head, ticketEdits) else { return nil }
				head = changed
			}
			if let hand {
				guard local, let changed = hand.header(head) else { return nil }
				head = changed
			}
			if fixed {
				guard tickets, hand == nil, let changed = edited(head, fixedEdits) else { return nil }
				head = changed
			}
			let run: Int = shortRuns ? (w == 128 ? 4 : 2) : 32
			let defines: String = (lists ? "#define TAIL_RETRY_LISTS 1\n" : "") + briefly(true) + "#define COUNTED \(plan.count)\n" + "#define PAIRS_LEAST 1\n#define PAIRS_MOST 4\n"
			let label: String = staged ? "_staged" : tickets ? "" : local ? "_local" : lists ? "_lists" : ""
			let suffix: String = label + (tickets ? "_tickets" : "") + (hand?.name ?? "") + (fixed ? "_fixed" : "") + names[plan.count] + (own ? "_kept" : "")
			let given: [String] = own ? ["yp"] : []
			let output: [Int] = own ? [1] : [s, 2048]
			let type: DType = own ? .uint32 : .bfloat16
			return MLXFast.metalKernel(
				name: "qwen4_accel_tail_pairs_20" + suffix,
				inputNames: [
					"rounded", "grp", "unsafeSlot", "w_r", "sb_r", "scores", "xr", "slots", "jobs2", "slots2", "count2", "tiles32", "tiles16", "tile_count", "pairs", "keys",
				] + given,
				outputNames: [own ? "written" : "yp"], source: body, header: defines + head, ensureRowContiguous: true, mutableInputs: given
			).prepare(
				template: [("VEC", plan.tables.columnsPerLane), ("TILES_FIRST", plan.first ? 1 : 0), ("RUN", run)],
				grid: (128 * 4 * (s + 768), 1, 1), threadGroup: (128, 1, 1), outputShapes: [output], outputDTypes: [type])
		}

		/// From submission `8186082a` (patternrecognition9-del). Fixed distances after b96c38af (iwantaname21). The local tile has a 16×64 left operand per
		/// SIMD group. vectorWidth checks its eight aligned bfloat4s per lane and the two output vectors.
		/// Each of the eight steps advances by 64 activations, one group record and four coefficient vectors.
		private static let fixedEdits: Edits = [
			("auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();", #"""
auto ls = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
  const auto a0 = ls.get_multidimensional_index(uint16_t(0));
  const device bfloat* xp = rounded + (p0 + uint(a0[1])) * 512u + uint(a0[0]);
  auto il = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ls)>, decltype(y0), float>();
"""#, 1),
			(#"""
  _Pragma("clang loop unroll(disable)")
  for (int g = 0; g < 8; ++g) {
    auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
"""#, #"""
  const device uint4* grp0[C/VEC];
  const threadgroup Bits* coeff0[C/VEC];
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / VEC; ++c) {
    grp0[c] = ((const device uint4*)grp) + (p0 + mi[c]) * 8u;
    coeff0[c] = (const threadgroup Bits*)(held + (ni[c] & ~uint(VEC - 1)));
  }
  _Pragma("clang loop unroll(disable)")
  for (int g = 0; g < 8; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t h = 0; h < 8; ++h) {
      const auto a = ls.get_multidimensional_index(uint16_t(h * 4));
      const int n = (int(a[1]) - int(a0[1])) * 512 + int(a[0]) - int(a0[0]);
      const bfloat4 v = *(const device bfloat4*)(xp + g * 64 + n);
      _Pragma("clang loop unroll(full)")
      for (uint16_t j = 0; j < 4; ++j) ls[4 * h + j] = v[j];
    }
    auto ys = Y.template slice<64, NT>(g * 64, 0);
"""#, 1),
			("((const device uint4*)grp)[(p0 + mi[c]) * 8u + uint(g)]", "grp0[c][g]", 1),
			("*(const threadgroup Bits*)(held + uint(g) * 16u + (ni[c] & ~uint(VEC - 1)))", "coeff0[c][g * 4]", 1),
		]

		/// Lane r holds slot r and its score in the low and high halves of one word. A retry takes
		/// both from that lane. In counted mode the row pass copies all 512 inputs to their sorted
		/// row without rounding, so the retry can read it before the slot and score arrive.
		private static let ticketEdits: Edits = [
			("  store += sid * 32u;", #"""
  store += sid * 32u;
  const uint listed = lane < own ? uint(slot[lane]) : 0u;
  const uint ticket = listed | (uint(as_type<ushort>(scores[listed])) << 16u);
"""#, 1),
			("    const uint r = mi[c], n = ni[c];", #"""
    const uint r = mi[c], n = ni[c];
    const uint chosen = simd_shuffle(ticket, ushort(r & 15u));
"""#, 1),
			("    const float score = float(scores[slot[r]]);", "    const float score = float(as_type<bfloat>(ushort(chosen >> 16u)));", 1),
			("    device bfloat* dest = yp + uint(slot[r]) * 2048u + n0 + n;", "    device bfloat* dest = yp + (chosen & 65535u) * 2048u + n0 + n;", 1),
			(#"""
      const uint at = min(k + i, total - 1u), id = every ? at : uint(open[at]), sl = slot[id / uint(NT)], n = n0 + id % uint(NT);
      to[i] = sl * 2048u + n; score[i] = float(scores[sl]);
      const device bfloat4* src = (const device bfloat4*)(xr + sl * 512u + lane * 16u);
"""#, #"""
      const uint at = min(k + i, total - 1u), id = every ? at : uint(open[at]), item = simd_broadcast(ticket, ushort(id / uint(NT))), sl = item & 65535u, n = n0 + id % uint(NT);
      to[i] = sl * 2048u + n; score[i] = float(as_type<bfloat>(ushort(item >> 16u)));
      const device bfloat4* src = (const device bfloat4*)(rounded + (p0 + id / uint(NT)) * 512u + lane * 16u);
"""#, 1),
		]

		/// One 16 × 16 product per SIMD group. Its lanes unpack all 8 × 16 pairs and gather at most 256 retries.
		/// The counted allowance covers any order of addition. Each retry still uses the packets' lane sum.
		private static func localHeader(_ header: String) -> String? {
			guard let tile = header.range(of: "inline void tail_tile(") else { return nil }
			let body = String(header[tile.lowerBound...])
			guard let shape = body.range(of: "#ifdef QWEN4_TAIL_INTERLEAVE"),
				let tensors = body.range(of: "  tensor<device bfloat,"),
				let reset = body.range(of: "  if (sid == 0u && lane == 0u) atomic_store_explicit"),
				let mark = body.range(of: "  if (!placed) atomic_fetch_or_explicit(tally, 1u << 31, memory_order_relaxed);"),
				let collect = body.range(of: "  #ifdef TAIL_RETRY_LISTS\n  // One addition a lane"),
				let retry = body.range(of: "    float acc[4]; uint to[4]; float score[4];"),
				shape.upperBound < tensors.lowerBound, tensors.upperBound < reset.lowerBound,
				reset.upperBound < mark.lowerBound, mark.upperBound < collect.lowerBound, collect.upperBound < retry.lowerBound
			else { return nil }
			let edits: Edits = [
				(String(body[shape.lowerBound ..< tensors.lowerBound]), #"""
  constexpr int MT = 16, NT = 16; constexpr uint C = 8u;
  n0 += sid * 16u;
  open += sid * 256u;
  store += sid * 32u;
  const uint row0 = e * 2048u + n0;
  const threadgroup uint* held = (const threadgroup uint*)store;
  store[lane] = tail_pairs4(pairs, keys, sb_r, row0 + (lane & 3u) * 4u, lane >> 2u, 0u);
  simdgroup_barrier(mem_flags::mem_threadgroup);

"""#, 1),
				("execution_simdgroups<4>", "execution_simdgroups<1>", 1),
				("held + uint(g) * 64u", "held + uint(g) * 16u", 1),
				("held[(lane >> 2) * 64u", "held[(lane >> 2) * 16u", 1),
				(String(body[reset.lowerBound ..< mark.upperBound]), "  placed = simd_all(placed);\n  uint waiting = 0u;", 1),
				(String(body[collect.lowerBound ..< retry.upperBound]), #"""
  const bool every = !placed;
  const uint count = popcount(waiting), total = every ? own * uint(NT) : simd_sum(count);
  if (total == 0u) return;
  uint start = simd_prefix_exclusive_sum(count);
  for (; waiting; waiting &= waiting - 1u) {
    const uint j = ctz(waiting), c = j / uint(VEC);
    open[start++] = ushort(mi[c] * uint(NT) + ni[c] + j % uint(VEC));
  }
  // Another lane may have stored the tentative result.
  simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(disable)")
  for (uint k = 0u; k < total; ++k) {
    float acc[1]; uint to[1]; float score[1];
"""#, 1),
				("for (uint i = 0; i < 4u; ++i)", "for (uint i = 0; i < 1u; ++i)", 1),
				("qwen4_lane_sum<4>", "qwen4_lane_sum<1>", 1),
				("lane < 4u && k + lane < total", "lane == 0u", 1),
			]
			guard let result = edited(body, edits) else { return nil }
			return (String(header[..<tile.lowerBound]) + result).replacingOccurrences(of: "\ninline ", with: "\n[[clang::always_inline]] inline ")
		}

		/// The tile of `localHeader` with its rows and codes read by hand at fixed distances from two addresses that a lane works out once (akki-rock05,
		/// `b1f17b9b`; after the reads of `Qwen4ExpSettledQ8.nearProduct`, iwantaname21, `b96c38af`). A group's 64 columns are two products of 32 and one addition of their sums: one more
		/// order of adding the same 64 exact products, and `countedSource` counts for every order, so the allowance stays. It asks that this product rounds to
		/// nearest too, which `checkNearest(fed:)` measures. The distances between a lane's vectors are the unit's own, read at load; the text has them as constants.
		struct Hand {
			let rows: [Int], codes: [Int]  // of vectors 1 to 3 from vector 0: row * 512 + column, and row * 256 + column / 2
			var wrong = false  // load only: a planted fault, the second half's codes from the first
			var name: String { wrong ? "_hand_wrong" : "_hand" }

			private func at(_ d: [Int]) -> String { "(c == 0 ? 0 : c == 1 ? \(d[0]) : c == 2 ? \(d[1]) : \(d[2]))" }

			/// The product's types and its operands, for the tile and for the probe.
			static let operands = #"""
  constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto il = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();

"""#
			/// Reads and one product. Four codes of 4 bits lie in 16: each is the low bits of 1024 + (code) as a half, less 1024.
			var reads: String { #"""
  struct TailHalf { ushort4 a[4]; ushort b[4]; };
  #define TAIL_TAKE(to, x_, c_) { _Pragma("clang loop unroll(full)") for (int c = 0; c < 4; ++c) { \
    to.a[c] = *(const device ushort4*)((x_) + \#(at(rows))); to.b[c] = *(const device ushort*)((c_) + \#(at(codes))); } }
  #define TAIL_TIMES(of) { \
    _Pragma("clang loop unroll(full)") for (int c = 0; c < 4; ++c) { \
      const bfloat4 v_ = as_type<bfloat4>(of.a[c]); const uint w_ = uint(of.b[c]); \
      const half2 e_ = as_type<half2>((w_ & 15u) | ((w_ & 0xF0u) << 12u) | 0x64006400u) - half2(1024.0h); \
      const half2 o_ = as_type<half2>(((w_ >> 8u) & 15u) | ((w_ & 0xF000u) << 4u) | 0x64006400u) - half2(1024.0h); \
      ca[uint16_t(4 * c)] = v_.x; ca[uint16_t(4 * c + 1)] = v_.y; ca[uint16_t(4 * c + 2)] = v_.z; ca[uint16_t(4 * c + 3)] = v_.w; \
      cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = e_.y; cb[uint16_t(4 * c + 2)] = o_.x; cb[uint16_t(4 * c + 3)] = o_.y; } \
    op.run(ca, cb, il); }
  const auto a0_ = ca.get_multidimensional_index(uint16_t(0)), b0_ = cb.get_multidimensional_index(uint16_t(0));

"""# }

			/// nil when the text above has moved.
			func header(_ head: String) -> String? {
				guard let from = head.range(of: "  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L("),
					let upto = head.range(of: "  // Require contiguous aligned columns within each vector.\n"), from.lowerBound < upto.lowerBound else { return nil }
				let second: String = wrong ? "c_" : "c_ + 16"
				let edits: Edits = [
					(String(head[from.lowerBound ..< upto.lowerBound]), Self.operands + reads + #"""
  const device bfloat* xl = rounded + (p0 + uint(a0_[1])) * 512u + uint(a0_[0]);
  const device uchar* cl = (const device uchar*)(w_r + (row0 + uint(b0_[1])) * 64u) + uint(b0_[0]) / 2u;

"""#, 1),
					(#"""
    auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
      op.run(ls, ys, il);

"""#, #"""
    const device bfloat* x_ = xl + g * 64; const device uchar* c_ = cl + g * 32;
    TailHalf h0, h1; TAIL_TAKE(h0, x_, c_) TAIL_TAKE(h1, x_ + 32, \#(second))
    TAIL_TIMES(h0)
    float half_[C];
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C; ++c) half_[c] = il[c];
    TAIL_TIMES(h1)

"""#, 1),
					("      pv[j] = il[VEC * c + j];\n", "      pv[j] = half_[VEC * c + j] + il[VEC * c + j];\n", 1),
				]
				return edited(head, edits)
			}

			/// What the matrix unit's layout gives, or nil: vectors that are not four neighbouring columns, or distances that differ between lanes.
			/// Then both products of a tile against whole numbers.
			static func found() throws -> Hand? {
				let probe = MLXFast.metalKernel(
					name: "qwen4_accel_tail_hand_layout", inputNames: ["marker"], outputNames: ["places"], source: operands + #"""
const uint lane = thread_index_in_simdgroup;
const bool sized = ca.get_capacity() == 16 && cb.get_capacity() == 16 && il.get_capacity() == 8 && lane == thread_position_in_grid.x;
for (uint16_t c = 0; c < 4; ++c) {
  const auto a = ca.get_multidimensional_index(uint16_t(4 * c)), b = cb.get_multidimensional_index(uint16_t(4 * c));
  bool good = sized && (uint(a[0]) & 3u) == 0u && (uint(b[0]) & 3u) == 0u && uint(a[0]) < 32u && uint(b[0]) < 32u && uint(a[1]) < 16u && uint(b[1]) < 16u;
  for (uint16_t j = 0; j < 4; ++j) {
    const auto p = ca.get_multidimensional_index(uint16_t(4 * c + j)), q = cb.get_multidimensional_index(uint16_t(4 * c + j));
    good = good && ca.is_valid_element(uint16_t(4 * c + j)) && cb.is_valid_element(uint16_t(4 * c + j));
    good = good && p[0] == a[0] + j && p[1] == a[1] && q[0] == b[0] + j && q[1] == b[1];
  }
  places[lane * 8u + c] = good ? uint(a[1]) * 32u + uint(a[0]) + marker[0] : 0xffffffffu;
  places[lane * 8u + 4u + c] = good ? uint(b[1]) * 32u + uint(b[0]) + marker[0] : 0xffffffffu;
}
"""#, header: Qwen4ExpAccelFront.header, ensureRowContiguous: true)
				let made = probe([MLXArray([UInt32(0)])], grid: (32, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[256]], outputDTypes: [.uint32])
				guard made.count == 1 else { return nil }
				try checkedEval(made)
				let places: [Int] = made[0].asArray(UInt32.self).map { Int($0) }
				guard places.count == 256, places.allSatisfy({ $0 < 512 }) else { return nil }
				/// Distances of vectors 1 to 3 in values, the same in every lane, and every place of the operand once.
				func distances(_ first: Int, _ stride: Int, _ per: Int) -> [Int]? {
					var all: [Int] = [], shared: [Int]?
					for lane in 0 ..< 32 {
						let own: [Int] = (0 ..< 4).map { places[lane * 8 + first + $0] }
						let at: [Int] = own.map { ($0 / 32) * stride + ($0 % 32) / per }
						let d: [Int] = (1 ..< 4).map { at[$0] - at[0] }
						if let shared, shared != d { return nil }
						shared = d
						all += own
					}
					return Set(all).count == 128 ? shared : nil
				}
				guard let rows = distances(0, 512, 1), let codes = distances(4, 256, 2) else { return nil }
				let hand = Hand(rows: rows, codes: codes)
				return try hand.exact() ? hand : nil
			}

			/// Two products of a tile, added, against the whole number of each output: every sum here stays below 2^24. It shows that each value read is the right one.
			private func exact() throws -> Bool {
				let probe = MLXFast.metalKernel(
					name: "qwen4_accel_tail_hand_exact", inputNames: ["x", "w"], outputNames: ["places"], source: Self.operands + reads + #"""
const device bfloat* x_ = x + uint(a0_[1]) * 512u + uint(a0_[0]);
const device uchar* c_ = (const device uchar*)(w + uint(b0_[1]) * 64u) + uint(b0_[0]) / 2u;
TailHalf h0, h1; TAIL_TAKE(h0, x_, c_) TAIL_TAKE(h1, x_ + 32, c_ + 16)
TAIL_TIMES(h0)
float first[8];
for (uint16_t i = 0; i < 8; ++i) first[i] = il[i];
TAIL_TIMES(h1)
for (uint16_t i = 0; i < 8; ++i) {
  const auto to = il.get_multidimensional_index(i);
  const uint n = uint(to[0]), m = uint(to[1]);
  uint index = 0xffffffffu;
  if (il.is_valid_element(i) && n < 16u && m < 16u) {
    int dot = 0;
    for (uint j = 0; j < 64u; ++j) dot += int(float(x[m * 512u + j])) * int((w[n * 64u + (j >> 3u)] >> (4u * (j & 7u))) & 15u);
    if (first[i] + il[i] == float(dot)) index = m * 16u + n;
  }
  places[thread_index_in_simdgroup * 8u + i] = index;
}
"""#, header: Qwen4ExpAccelFront.header, ensureRowContiguous: true)
				var x = [Float](repeating: 0, count: 16 * 512), w = [UInt32](repeating: 0, count: 16 * 64)
				for i in 0 ..< 16 {
					for j in 0 ..< 64 {
						let sign: Float = (i + j) % 3 == 0 ? -1 : 1
						x[i * 512 + j] = sign * (j == i * 4 ? 1_040_384 : Float(1 + (7 * j + 19 * i) % 31))
						let code: Int = i == 0 ? 15 : ((i * 13 + j * 7) & 15)
						w[i * 64 + j / 8] |= UInt32(code) << (4 * (j % 8))
					}
				}
				let inputs: [MLXArray] = [MLXArray(x, [16, 512]).asType(.bfloat16), MLXArray(w, [16, 64])]
				let made = probe(inputs, grid: (32, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[256]], outputDTypes: [.uint32])
				guard made.count == 1 else { return false }
				try checkedEval(made)
				let map: [UInt32] = made[0].asArray(UInt32.self)
				return map.count == 256 && Set(map).count == 256 && map.allSatisfy { $0 < 256 }
			}
		}

		/// These packets declare 13.5 KB more threadgroup memory than they use, and no result reads it: a core then starts fewer of their threadgroups at
		/// a time, as in the up of the wide rounds (`Qwen4ExpAccelUp.heldText`). On an M5 Max 12.5 to 14.5 KB took 2 us off a launch, 12 and 15 KB less than 1.
		/// `DARKBLOOM_QWEN4_TAIL_HELD_24=0`: only what they use.
		private static let heldText: String = !Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_HELD_24") ? "" : """
constexpr uint Held = 3456u;
threadgroup volatile uint held_[Held];
if (thread_index_in_simdgroup == 0u && simdgroup_index_in_threadgroup == 0u) {
  const uint at_ = threadgroup_position_in_grid.x % Held;
  held_[at_] = threadgroup_position_in_grid.y;
  (void)held_[at_];
}

"""
		/// The packets of a round of 24 rows, in the shape that is pinned there: R2 S4 NR8, 96 jobs in bands of 16. `ahead`: `aheadEdits`.
		static func packets(ahead: Bool = false) -> Launch? {
			let turn: String = ahead ? "\n#define GT_ROTATE 1\n" : "\n#define GT_ROTATE 0\n", edits: Edits = ahead ? packetEdits + aheadEdits : packetEdits
			guard let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false),
				let head = edited(base + "\n#define GT_FORM 1\n" + Qwen4ExpWideGroupTail.groupHeader + turn + Qwen4ExpWideGroupTail.splitPacketHeader, edits),
				let body = edited(Qwen4ExpWideGroupTail.splitRoutedSource, narrowEdits) else { return nil }
			let own: String = ahead ? head.replacingOccurrences(of: "\ninline ", with: "\n[[clang::always_inline]] inline ") : head
			let held: String = heldText.isEmpty ? "" : "_held"
			return MLXFast.metalKernel(
				name: "qwen4_wide_group_tail_routed_pkt_pairs_20" + (ahead ? "_ahead" : "") + held,
				inputNames: ["xr", "w_r", "sb_r", "scores", "jobs", "slots", "job_count", "pairs", "keys"], outputNames: ["yp"], source: heldText + body,
				header: "#define PAIRS_LEAST 1\n#define PAIRS_MOST 4\n" + own, ensureRowContiguous: true
			).prepare(
				template: [("T", DType.bfloat16), ("N", 2048), ("R", 2), ("S", 4), ("NR", 8), ("TALL", 0), ("JG", 96), ("BAND", 16)],
				grid: (32, 4, 32 * 96), threadGroup: (32, 4, 1), outputShapes: [[192, 2048]], outputDTypes: [.bfloat16])
		}

		/// Keep the selected packet order and each layer's checked table.
		static func localPlan(_ base: Plan, staged: Bool, tickets: Bool, hand: Hand? = nil, fixed: Bool = false) throws -> Plan? {
			guard let held = base.short, let launch = launch(base, local: true, staged: staged, tickets: tickets, hand: hand, fixed: fixed),
				try vectorWidth(local: true, fixed: fixed) == 4, Qwen4ExpAccelQ8.checkNearest(16, 16, 64, nibbles: true),
				!fixed || Qwen4ExpAccelQ8.checkNearest(16, 16, 64, nibbles: true, rowsFed: true),
				hand == nil || Qwen4ExpAccelQ8.checkNearest(16, 16, 32, nibbles: true, fed: true) else { return nil }
			var next = base
			let kept: Launch? = base.kept == nil ? nil : Self.launch(base, local: true, staged: staged, tickets: tickets, own: true, hand: hand, fixed: fixed)
			guard (hand == nil && !fixed) || base.kept == nil || kept != nil else { return nil }
			next.short = Served(launch: launch, tables: held.tables, kept: kept)
			return next
		}

		/// Every pair as the launches unpack it against `sb_r`: 0 where they agree.
		static func wrong(_ sb: MLXArray, _ pairs: MLXArray, _ keys: MLXArray) -> MLXArray? {
			MLXFast.metalKernel(
				name: "qwen4_tail_pairs_20_agree", inputNames: ["sb_r", "pairs", "keys"], outputNames: ["wrong"],
				source: """
const uint lane = thread_index_in_simdgroup, y = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
const uint row = e * 2048u + y * 16u + (lane & 3u) * 4u, g = lane >> 2u;
const device uint* s = sb_r + row * 8u + g;
const uint any_bad = uint(simd_any(any(tail_pairs4(pairs, keys, sb_r, row, g, keys[lane]) != uint4(s[0], s[8], s[16], s[24]))));
if (lane == 0u) wrong[e * 128u + y] = any_bad;
""",
				header: "using namespace metal;\n" + helper, ensureRowContiguous: true
			)([sb, pairs, keys], grid: (32, 128, 256), threadGroup: (32, 1, 1), outputShapes: [[256, 128]], outputDTypes: [.uint32]).first?.max()
		}

		private static let helper = #"""

// Scale and bias in 20 bits (`Qwen4ExpPanelPairs`, down): stripes of 32 outputs, in each the 8 groups of 64 columns one after the other: a 16-bit word an
// output, then four bits an output. Four neighbouring outputs of one group -> scale | bias << 16. `row`: expert * 2048 + output, a multiple of 4.
// `mine`: keys[lane], where the lanes hold the 32 pairs of exponents.
__attribute__((always_inline)) inline uint4 tail_pairs4(const device uint* pairs, const device uint* keys, const device uint* sb_r, uint row, uint g, uint mine) {
  const uint e = row >> 11u, o = row & 31u, base = (row >> 5u) * 160u;
  if (((keys[32u + (e >> 5u)] >> (e & 31u)) & 1u) != 0u) {         // a pair of this expert does not fit
    const device uint* s = sb_r + row * 8u + g;
    return uint4(s[0], s[8], s[16], s[24]);
  }
  const uint4 f = uint4(as_type<ushort4>(*(const device uint2*)(pairs + base + g * 16u + (o >> 1u))));
  const uint4 t = (uint4(pairs[base + 128u + g * 4u + (o >> 3u)]) >> (uint4(0u, 4u, 8u, 12u) + 4u * (o & 4u))) & 15u;
  const uint4 key = (f >> 14u) | ((t & 7u) << 2u), sign = (t >> 3u) << 15u;
  const uint4 k = uint4(keys[key.x], keys[key.y], keys[key.z], keys[key.w]);
  return (k | (f & 127u) | ((f & 0x3f80u) << 9u)) ^ (sign | (sign << 16u));
}

"""#
		private static let packetLoop = #"""
  constexpr bool SHORT = R == 2 && C >= PAIRS_LEAST && C <= PAIRS_MOST;
  // Eight steps' pairs a turn, two turns' room: group after group, in each the 16 steps. The barrier in between keeps a write behind the reads of the turn before the last.
  threadgroup uint4* const share = room + (lane >> 2u) * 8u + (lane & 3u);
  const threadgroup uint2* const held = (const threadgroup uint2*)(room + (lane >> 2u) * 8u);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < NR; ++i) {
    #if !defined(GT_PLACES)
    const uint n0 = nb + uint(i) * uint(R), first = ebase + n0;
    #endif
    uint2 both = uint2(0u);
    if (SHORT) {
      if ((i & 7) == 0) {
        share[(i & 8) >> 1] = tail_pairs4(pairs, keys, sb_r, ebase + nb + uint(i) * 2u + (lane & 3u) * 4u, lane >> 2u, 0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      both = held[i & 15];
    }

"""#

		/// All 64 outputs of a wide packet, with eight scale and bias pairs per output.
		/// Each SIMD group fills 128 uint4 values once. Four neighbours publish 16 outputs
		/// per turn for their column group. Step i reads outputs 2i and 2i + 1.
		private static let stagedLoop = #"""
  constexpr bool SHORT = R == 2 && C >= PAIRS_LEAST && C <= PAIRS_MOST;
  static_assert(SHORT && NR == 32, "wide packets hold 32 steps of two outputs");
  threadgroup uint4* const share = room + (lane >> 2u) * 16u + (lane & 3u);
  const threadgroup uint2* const held = (const threadgroup uint2*)(room + ((lane >> 2u) * 16u));
  #pragma clang loop unroll(disable)
  for (uint part = 0; part < 4u; ++part) {
    share[part * 4u] = tail_pairs4(pairs, keys, sb_r, ebase + nb + part * 16u + (lane & 3u) * 4u, lane >> 2u, 0u);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < NR; ++i) {
    const uint2 both = held[i];
    #if !defined(GT_PLACES)
    const uint n0 = nb + uint(i) * uint(R), first = ebase + n0;
    #endif

"""#

		private static let packetEdits: Edits = [
			(#"""
template <typename T, int C, int R, int NR, bool FRACTION>
__attribute__((always_inline)) inline void gt_routed_packet(
"""#,
helper + #"""
template <typename T, int C, int R, int NR, bool FRACTION>
__attribute__((always_inline)) inline void gt_routed_packet(
"""#, 1),
			(#"""
#elif GT_FORM == 1
    const device uint* sb_r,
#else
    const device uint* pk_r, const device uint* mt_r,
#endif
    const device T* scores, const thread uint* sl, uint cnt,

"""#,
#"""
#elif GT_FORM == 1
    const device uint* sb_r, const device uint* pairs, const device uint* keys, threadgroup uint4* room,
#else
    const device uint* pk_r, const device uint* mt_r,
#endif
    const device T* scores, const thread uint* sl, uint cnt,

"""#, 1),
			(#"""
  #pragma clang loop unroll(disable)
  for (int i = 0; i < NR; ++i) {
    #if !defined(GT_PLACES)
    const uint n0 = nb + uint(i) * uint(R), first = ebase + n0;
    #endif

"""#,
			packetLoop, 1),
			(#"""
      const ushort2 pr = as_type<ushort2>(meta[r][i * R * 8]);

"""#,
#"""
      const ushort2 pr = as_type<ushort2>(SHORT ? both[(r ^ rowMask) & 1u] : meta[r][i * R * 8]);

"""#, 1),
			(#"""
      const ushort2 pr = as_type<ushort2>(sb_r[(first + (r ^ rowMask)) * 8u + (lane >> 2)]);

"""#,
#"""
      const ushort2 pr = as_type<ushort2>(SHORT ? both[(r ^ rowMask) & 1u] : sb_r[(first + (r ^ rowMask)) * 8u + (lane >> 2)]);

"""#, 1),
		]
		/// The 24-row packets behind `packetEdits`: a step's codes asked for one step ahead, those of the first before the loop, the last step for its own
		/// once more; codes unpacked where they lie, with the lanes rotated. Both from submission `cb73d714-09bb-44fd-a247-c022137e1db1`
		/// (patternrecognition9-del). The eight steps' pairs before the loop. Same arithmetic.
		private static let aheadEdits: Edits = [
			(#"""
  #pragma clang loop unroll(disable)
  for (int i = 0; i < NR; ++i) {
    #if !defined(GT_PLACES)

"""#,
#"""
  static_assert(SHORT && NR <= 8, "one turn of pairs");
  *share = tail_pairs4(pairs, keys, sb_r, ebase + nb + (lane & 3u) * 4u, lane >> 2u, 0u);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  uint2 next[R];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < uint(R); ++r) next[r] = uint2(codes[r][0]);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < NR; ++i) {
    uint2 now[R];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < uint(R); ++r) now[r] = next[r];
    const int then = min(i + 1, NR - 1) * R * 32;
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < uint(R); ++r) next[r] = uint2(codes[r][then]);
    #if !defined(GT_PLACES)

"""#, 1),
			(#"""
      if ((i & 7) == 0) {
        share[(i & 8) >> 1] = tail_pairs4(pairs, keys, sb_r, ebase + nb + uint(i) * 2u + (lane & 3u) * 4u, lane >> 2u, 0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }

"""#, "", 1),
			(#"""
      const uint2 pw = uint2(codes[r][i * R * 32]);

"""#,
#"""
      const uint2 pw = now[r];

"""#, 1),
			(#"""
        // A nibble in the low bits of a half represents code * 2^-24.
        // Restore its exponent once per scale, keeping dot order intact.
        const half2 da = FRACTION ? as_type<half2>(w & 0x000F000Fu)
            : as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 db = FRACTION ? as_type<half2>((w >> 4u) & 0x000F000Fu)
            : as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 dc = FRACTION ? as_type<half2>((w >> 8u) & 0x000F000Fu)
            : as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 dd = FRACTION ? as_type<half2>((w >> 12u) & 0x000F000Fu)
            : as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);

"""#,
#"""
        // In a half, 1024 + c has unit spacing; at 64 the spacing is 1/16, so an upper code masked in place adds exactly itself.
        const uint hi = w >> 8u;
        const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x54005400u) - half2(64.0h);
        const half2 dc = as_type<half2>((hi & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 dd = as_type<half2>((hi & 0x00F000F0u) | 0x54005400u) - half2(64.0h);

"""#, 1),
		]
		private static let callEdits: Edits = [
			(#"""
(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp)
"""#,
#"""
(xr, w_r, sb_r, pairs, keys, store + sid * 64u, scores, sl, cnt, ebase, nb, lane, yp)
"""#, 16),
			(#"""
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;

"""#,
#"""
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
threadgroup uint4 store[256];

"""#, 1),
		]
		private static let tileEdits: Edits = [
			(#"""
    uint lane, uint sid, threadgroup ushort* open, threadgroup atomic_uint* tally) {

"""#,
#"""
    uint lane, uint sid, threadgroup ushort* open, threadgroup atomic_uint* tally,
    const device uint* pairs, const device uint* keys, threadgroup uint4* store) {

"""#, 1),
			(#"""
  const uint row0 = e * 2048u + n0;

"""#,
#"""
  const uint row0 = e * 2048u + n0, own4 = sid * 32u + lane;
  const threadgroup uint* held = (const threadgroup uint*)store;
  const uint exps = 0u;
  store[own4] = tail_pairs4(pairs, keys, sb_r, row0 + (own4 & 15u) * 4u, own4 >> 4u, exps);
  threadgroup_barrier(mem_flags::mem_threadgroup);

"""#, 1),
			(#"""
      op.run(ls, ys, il);

"""#,
#"""
      op.run(ls, ys, il);

"""#, 1),
			(#"""
    for (uint16_t j = 0; j < VEC; ++j) pr[j] = sb_r[r + j * 8u];

"""#,
#"""
    for (uint16_t j = 0; j < 1; ++j) pr = *(const threadgroup Bits*)(held + uint(g) * 64u + (ni[c] & ~uint(VEC - 1)));

"""#, 1),
			(#"""
      const ushort2 pr = as_type<ushort2>(sb_r[(e * 2048u + n) * 8u + (lane >> 2)]);

"""#,
#"""
      const ushort2 pr = as_type<ushort2>(held[(lane >> 2) * 64u + (n - n0)]);

"""#, 1),
		]
		private static let bodyEdits: Edits = [
			(#"""
threadgroup ushort open[1024]; threadgroup atomic_uint tally;

"""#,
#"""
threadgroup ushort open[1024]; threadgroup atomic_uint tally;

"""#, 1),
			(#"""
part * 64u, lane, sid, open, &tally);
"""#,
#"""
part * 64u, lane, sid, open, &tally, pairs, keys, store);
"""#, 1),
		]
		private static let narrowEdits: Edits = [
			(#"""
#define GT_R_ARGS xr, w_r, sb_r, scores,
"""#,
#"""
#define GT_R_ARGS xr, w_r, sb_r, pairs, keys, room + simdgroup_index_in_threadgroup * 64u + 4u * ((job / uint(JG)) & 1u), scores,
"""#, 1),
			(#"""
constexpr uint TILES = uint(N) / uint(S * R * NR);

"""#,
#"""
constexpr uint TILES = uint(N) / uint(S * R * NR);
threadgroup uint4 room[256];

"""#, 1),
		]
	}
}
