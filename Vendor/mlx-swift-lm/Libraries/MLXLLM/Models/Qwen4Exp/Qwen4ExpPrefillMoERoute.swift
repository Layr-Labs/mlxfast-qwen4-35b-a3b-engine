// Copyright © 2026 Eigen Labs.
//
// Qwen4 A3B MoE prefill glue in two launches (ON by default; kill:
// `DARKBLOOM_QWEN4_PFMOE=0`, parts `DARKBLOOM_QWEN4_PFMOE_ROUTER=0`,
// `DARKBLOOM_QWEN4_PFMOE_SORT=0`):
//
// - Router finalizer: the precise softmax, the top-8 and the normalized BF16
//   scores of every router logit row in one launch. The arithmetic is the
//   decode `Qwen4ExpFusedRouter` kernel's (MLX's `block_softmax_precise` for
//   a 256-wide row, then the row-owned top-8 with argPartition's order and
//   BF16 denominator), lifted past 16 rows: MLX picks its softmax and its
//   argPartition sort by the axis size alone (softmax.cpp, sort.cpp), so a
//   512-row window runs the same per-row arithmetic as a 16-row one.
//   Replaces softmax, argPartition, takeAlong, sum and divide.
// - Route sort: a stable counting sort of the flat route ids (each token's 8
//   ids are distinct, so an expert's rows are its tokens in order) writes the
//   sorted ids, the inverse permutation, each sorted row's token row and the
//   expert-major tile descriptors of the NAX expert GEMMs in one threadgroup.
//   MLX's argSort is a stable merge sort (sort.h: `op(b, a)` takes B only when
//   strictly less), so these are the integers `argSort` + the sort tail + the
//   tile scan produce. Replaces the multi-block argSort (4096 rows: block sort,
//   partition, merge), the sort tail and the per-GEMM tile scans.
//
// Each part checks itself bit for bit against the stock ops on its first
// window in a process (a host sync, in the warmup prefill); a mismatch keeps
// the stock ops for the process (`[qwen4-pfmoe] self-check MISMATCH`).

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMoE {
	static func flag(_ name: String, _ env: [String: String] = Qwen4ExpEnvironment.snapshot)
		-> Bool
	{
		let raw = env[name]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}
	static let master = flag("DARKBLOOM_QWEN4_PFMOE")
	static let routerByEnvironment = master && flag("DARKBLOOM_QWEN4_PFMOE_ROUTER")
	static let sortByEnvironment = master && flag("DARKBLOOM_QWEN4_PFMOE_SORT")
	/// Tests only (nil: the environment's choice).
	@TaskLocal static var enabledOverride: Bool?
	static var routerEnabled: Bool { enabledOverride ?? routerByEnvironment }
	static var sortEnabled: Bool { enabledOverride ?? sortByEnvironment }

	// MARK: First-use self-check

	private static let lock = NSLock()
	nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]

	/// nil: not checked yet; true: matched; false: mismatched (stock kept).
	static func verdict(_ kind: String) -> Bool? { lock.withLock { verdicts[kind] } }

	static func record(_ kind: String, _ ok: Bool, _ detail: String) {
		lock.withLock { verdicts[kind] = ok }
		let line = ok ? "self-check ok \(kind) \(detail)" : "self-check MISMATCH \(kind) \(detail); disabled"
		FileHandle.standardError.write(Data("[qwen4-pfmoe] \(line)\n".utf8))
	}

	/// Bitwise equality of evaluated arrays (bf16 compared as uint16).
	static func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
		guard a.shape == b.shape, a.dtype == b.dtype else { return false }
		let (x, y) =
			a.dtype == .bfloat16 ? (a.view(dtype: .uint16), b.view(dtype: .uint16)) : (a, b)
		let diff = notEqual(x, y).asType(.int32).sum()
		guard diff.size == 1 else { return false }
		do {
			try checkedEval(diff)
			return diff.item(Int.self) == 0
		} catch {
			return false
		}
	}

	// MARK: Router finalizer

	typealias Route = (expertIDs: MLXArray, routeScores: MLXArray)

	/// The stock prefill route of BF16 router logits `[..., 256]`: precise
	/// softmax, top-8 ids (argPartition order) and normalized BF16 scores.
	static func route(logits: MLXArray) -> Route {
		let stock = { () -> Route in
			qwen35A3BStockRoute(
				MLX.softmax(logits, axis: -1, precise: true), topK: 8, normalize: true)
		}
		guard routerEnabled, logits.dtype == .bfloat16, logits.ndim >= 1,
			logits.dim(-1) == 256, logits.size / 256 > 0
		else { return stock() }
		let kind = "router"
		switch verdict(kind) {
		case .some(false): return stock()
		case .some(true): return fusedRoute(logits)
		case .none:
			let got = fusedRoute(logits)
			let want = stock()
			CBv2DeferredHostFill.resolveBeforeEvaluation()
			eval(got.expertIDs, got.routeScores, want.expertIDs, want.routeScores)
			let ok =
				sameBits(got.expertIDs, want.expertIDs)
				&& sameBits(got.routeScores, want.routeScores)
			record(kind, ok, "rows=\(logits.size / 256)")
			return want
		}
	}

	static let routerSGByEnvironment =
		routerByEnvironment && flag("DARKBLOOM_QWEN4_PFMOE_ROUTER_SG")
	nonisolated(unsafe) private static var routerSGSelected = false
	nonisolated(unsafe) private static var columnsSelected = false
	nonisolated(unsafe) private static var earlyReady = false

	/// Compare complete batches, including graph creation, with alternating order.
	/// A few fast samples or a small, noisy difference keep the current plan.
	private static func winsFullPrompt(_ label: String, serial: Bool = false, _ make: (Bool, Int) throws -> [MLXArray]) throws -> Bool {
		let pairs = serial ? 32 : 16
		for round in 0 ..< (serial ? 1 : 2) {
			func sample(_ alt: Bool, _ index: Int) throws -> Double? {
				let start = DispatchTime.now().uptimeNanoseconds
				let graph = try make(alt, index)
				guard !graph.isEmpty else { return nil }
				try checkedEval(graph)
				let elapsed = DispatchTime.now().uptimeNanoseconds - start
				return elapsed == 0 ? nil : Double(elapsed)
			}
			var ratios = [Double]()
			for i in 0 ..< (pairs + 4) {
				let flip = (i + round) % 2 == 1
				guard let a = try sample(flip, i + round), let b = try sample(!flip, i + round) else { return false }
				if i >= 4 { ratios.append(flip ? a / b : b / a) }
			}
			let median = ratios.sorted()[pairs / 2], wins = ratios.filter { $0 < 1 }.count
			FileHandle.standardError.write(Data("[qwen4-pfmoe] \(label) pass \(round + 1), median \(median), wins \(wins)/\(pairs)\n".utf8))
			guard median < (serial ? 0.995 : 0.975), wins >= (serial ? 20 : 12) else { return false }
		}
		return true
	}

	/// Keep the original SG softmax, BF16 key rounding, tie direction and
	/// sequential BF16 normalization. Only the local top-eight merge changes.
	private static func checkColumns() -> Bool {
		guard flag("DARKBLOOM_QWEN4_PFMOE_COLUMNS") else { return false }
		return (try? withError { fault -> Bool in
			var inputs = [MLXArray]()
			for (i, scale) in [Float(1), 0.01, 4, 64].enumerated() {
				let x = MLXRandom.normal([1, 512, 256], key: MLXRandom.key(UInt64(0x52A6_1000 + i)))
				inputs.append((x * scale).asType(.bfloat16))
			}
			var ties = [Float](repeating: 0, count: 512 * 256)
			for r in 0 ..< 512 {
				for j in 0 ..< 8 {
					// Same lane, both halves, all eight ranks. Also test
					// identical and rounded ties, and an underflowed tail.
					let c = (r % 32) * 4 + j % 4 + (j / 4) * 128
					ties[256 * r + c] = [Float(0), 0.001, 16, j == 0 ? 512 : -512][r % 4]
				}
			}
			let tied = MLXArray(ties, [1, 512, 256]).asType(.bfloat16)
			for x in inputs + [tied] {
				let old = fusedRouteSG(x), got = fusedRouteSG(x, columns: true)
				try checkedEval(old.expertIDs, old.routeScores, got.expertIDs, got.routeScores)
				try fault.check()
				guard sameBits(old.expertIDs, got.expertIDs), sameBits(old.routeScores, got.routeScores) else { return false }
			}
			let won = try winsFullPrompt("two-column router") { alt, index in
				var out = [MLXArray]()
				for i in 0 ..< 16 {
					let input = inputs[(index + i) % inputs.count]
					let result = fusedRouteSG(input, columns: alt)
					out.append(result.expertIDs)
					out.append(result.routeScores)
				}
				try fault.check()
				return out
			}
			try fault.check()
			return won
		}) ?? false
	}

	/// Load-time bit-exact verification and timing race of the 0-TG-mem,
	/// 0-barrier 1-simdgroup-per-row `routerSGKernel` against `routerKernel`
	/// and `stock`. Kill: `DARKBLOOM_QWEN4_PFMOE_ROUTER_SG=0`.
	static func preCheckRouter() {
		guard routerSGByEnvironment, Device.defaultDevice().deviceType == .gpu else { return }
		if lock.withLock({ verdicts["router-sg"] != nil }) { return }
		let okAndFast: Bool = (try? withError { fault -> Bool in
			var probes: [MLXArray] = []
			for (idx, (rows, scale)) in [(512, Float(1.0)), (512, Float(3.0)), (512, Float(0.2)), (17, Float(1.5))].enumerated() {
				let x = (MLXRandom.normal([1, rows, 256], key: MLXRandom.key(UInt64(0x5254_5300 + idx)))
					* scale).asType(.bfloat16)
				let got = fusedRouteSG(x)
				let refK = fusedRouteBase(x)
				let refS = qwen35A3BStockRoute(
					MLX.softmax(x, axis: -1, precise: true), topK: 8, normalize: true)
				CBv2DeferredHostFill.resolveBeforeEvaluation()
				try fault.check()
				try checkedEval(got.expertIDs, got.routeScores, refK.expertIDs, refK.routeScores, refS.expertIDs, refS.routeScores)
				guard sameBits(got.expertIDs, refK.expertIDs),
					sameBits(got.routeScores, refK.routeScores),
					sameBits(got.expertIDs, refS.expertIDs),
					sameBits(got.routeScores, refS.routeScores)
				else { return false }
				if rows == 512 { probes.append(x) }
			}
			// Exact and BF16-rounded ties.
			for first: Float in [0, 0.001] {
				var ties = [Float](repeating: 0, count: 16 * 256)
				ties[0] = first
				let x = MLXArray(ties).reshaped([1, 16, 256]).asType(.bfloat16)
				let got = fusedRouteSG(x)
				let refS = qwen35A3BStockRoute(
					MLX.softmax(x, axis: -1, precise: true), topK: 8, normalize: true)
				try fault.check()
				try checkedEval(got.expertIDs, got.routeScores, refS.expertIDs, refS.routeScores)
				guard sameBits(got.expertIDs, refS.expertIDs),
					sameBits(got.routeScores, refS.routeScores)
				else { return false }
			}
			guard probes.count == 3 else { return false }
			return try Qwen4ExpKernelChoice.preferAlternative(
				"pfmoe router sg vs 64t rows=512", outputs: 2
			) { alt, i in
				let r = alt ? fusedRouteSG(probes[i]) : fusedRouteBase(probes[i])
				return [r.expertIDs, r.routeScores]
			}
		}) ?? false
		// Mask setup precedes router setup. Neither alternative is published
		// until they also win together with dependent rows of work.
		let columns = okAndFast && checkColumns()
		let early = okAndFast && lock.withLock { earlyReady }
		let use = (columns || early) && checkSerialRoute(columns: columns, early: early)
		lock.withLock {
			columnsSelected = use && columns
			maskSortWinners?.2 = use && early
			verdicts["router-sg"] = okAndFast
			routerSGSelected = okAndFast
		}
		FileHandle.standardError.write(
			Data("[qwen4-pfmoe] router-sg \(okAndFast), two-column \(use && columns), early IDs \(use && early)\n".utf8))
	}

	/// Time the actual route -> sort dependency too. All five sort outputs
	/// and normalized scores must drain before the next layer can start.
	private static func checkSerialRoute(columns: Bool, early: Bool) -> Bool {
		guard lock.withLock({ maskSortWinners?.1.contains(MaskSortGeometry(tileRows: 32, tokenLimit: 512)) == true && oneScanServes })
		else { return false }
		return (try? withError { fault -> Bool in
			let inputs = (0 ..< 8).map { i in
				(MLXRandom.normal([1, 512, 256], key: MLXRandom.key(UInt64(0x5372_7300 + i))) * Float(1 + i % 4)).asType(.bfloat16)
			}
			try checkedEval(inputs)
			func run(_ x: MLXArray, _ alt: Bool) -> [MLXArray] {
				let r = fusedRouteSG(x, columns: alt && columns)
				let s = countedSort(r.expertIDs.reshaped([-1]), tileRows: 32, useMasks: true, oneScan: true, early: alt && early)
				return [r.routeScores, s.ids, s.inverse, s.rowMap, s.tiles, s.tileCount]
			}
			for input in inputs {
				let a = run(input, false), b = run(input, true)
				try checkedEval(a + b)
				try fault.check()
				let n = a[5].item(Int.self)
				guard n > 0, n <= a[4].size / 4, n == b[5].item(Int.self),
					sameBits(a[4][0 ..< (4 * n)], b[4][0 ..< (4 * n)]) else { return false }
				for i in 0 ..< 4 where !sameBits(a[i], b[i]) { return false }
			}
			let won = try winsFullPrompt("dependent router and sort", serial: true) { alt, index in
				var out = [MLXArray]()
				for i in 0 ..< 16 {
					let input = inputs[(index + i) % inputs.count]
					let x = out.isEmpty ? input : depends(input: input, dependencies: out)
					out = run(x, alt)
				}
				try fault.check()
				return out
			}
			try fault.check()
			return won
		}) ?? false
	}

	static func fusedRoute(_ logits: MLXArray) -> Route {
		if routerSGByEnvironment {
			let (selected, columns) = lock.withLock { (routerSGSelected, columnsSelected) }
			if selected { return fusedRouteSG(logits, columns: columns) }
		}
		return fusedRouteBase(logits)
	}

	private static func fusedRouteBase(_ logits: MLXArray) -> Route {
		let rows = logits.size / 256
		let outputs = routerKernel(
			[logits],
			grid: (rows * 64, 1, 1),
			threadGroup: (64, 1, 1),
			outputShapes: [[rows, 8], [rows, 8]],
			outputDTypes: [.uint32, .bfloat16])
		let shape = Array(logits.shape.dropLast()) + [8]
		return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
	}

	static func fusedRouteSG(_ logits: MLXArray, columns: Bool = false) -> Route {
		let rows = logits.size / 256
		let gridY = ((rows + 3) / 4) * 4
		if columns && logits.shape == [1, 512, 256] {
			let outputs = columnsLaunch([logits])
			guard outputs.count == 2 else { return fusedRouteSG(logits) }
			return (outputs[0], outputs[1])
		}
		let outputs = routerSGKernel(
			[logits],
			template: [("R", rows)],
			grid: (32, gridY, 1),
			threadGroup: (32, 4, 1),
			outputShapes: [[rows, 8], [rows, 8]],
			outputDTypes: [.uint32, .bfloat16])
		let shape = Array(logits.shape.dropLast()) + [8]
		return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
	}

	/// Line for line the decode `Qwen4ExpFusedRouter` kernel
	/// (Qwen4ExpDecodeRouting.swift), one 64-thread threadgroup per row.
	private static let routerKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_softmax_top8_bf16_exact",
		inputNames: ["logits"],
		outputNames: ["expert_ids", "route_scores"],
		source: """
constexpr int N = 256;
constexpr int N_READS = 4;
constexpr int TOPK = 8;
uint row = threadgroup_position_in_grid.x;
uint lid = thread_position_in_threadgroup.x;
uint simd_gid = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

threadgroup float local_max[32];
threadgroup float local_normalizer[32];
threadgroup float probs[N];

float ld[N_READS];
const device bfloat* in = logits + size_t(row) * N + lid * N_READS;
for (int i = 0; i < N_READS; i++) {
  ld[i] = float(in[i]);
}
if (simd_gid == 0) {
  local_max[lane] = -metal::numeric_limits<float>::infinity();
  local_normalizer[lane] = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float maxval = -metal::numeric_limits<float>::max();
for (int i = 0; i < N_READS; i++) {
  maxval = (maxval < ld[i]) ? ld[i] : maxval;
}
maxval = simd_max(maxval);
if (lane == 0) {
  local_max[simd_gid] = maxval;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_gid == 0) {
  maxval = simd_max(local_max[lane]);
  if (lane == 0) {
    local_max[0] = maxval;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
maxval = local_max[0];
float normalizer = 0;
for (int i = 0; i < N_READS; i++) {
  float exp_x = metal::fast::exp(ld[i] - maxval);
  ld[i] = exp_x;
  normalizer += exp_x;
}
normalizer = simd_sum(normalizer);
if (lane == 0) {
  local_normalizer[simd_gid] = normalizer;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_gid == 0) {
  normalizer = simd_sum(local_normalizer[lane]);
  if (lane == 0) {
    local_normalizer[0] = normalizer;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
normalizer = 1 / local_normalizer[0];
for (int i = 0; i < N_READS; i++) {
  probs[lid * N_READS + i] = float(bfloat(ld[i] * normalizer));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (simd_gid == 0) {
  float cand[8];
  _Pragma("unroll")
  for (int j = 0; j < 8; ++j) {
    cand[j] = probs[j * 32 + int(lane)];
  }
  float merged_probabilities[TOPK];
  int merged_indices[TOPK];
  _Pragma("unroll")
  for (int rank = 0; rank < TOPK; ++rank) {
    float best = -INFINITY;
    int best_index = -1;
    _Pragma("unroll")
    for (int j = 0; j < 8; ++j) {
      int index = j * 32 + int(lane);
      if (cand[j] > best || (cand[j] == best && index > best_index)) {
        best = cand[j];
        best_index = index;
      }
    }
    float winner_probability = simd_max(best);
    float winner_index_value = simd_max(
        best == winner_probability ? float(best_index) : -1.0f);
    int winner_index = int(winner_index_value);
    merged_probabilities[rank] = winner_probability;
    merged_indices[rank] = winner_index;
    if (best_index == winner_index) {
      _Pragma("unroll")
      for (int j = 0; j < 8; ++j) {
        if (j * 32 + int(lane) == winner_index) { cand[j] = -INFINITY; }
      }
    }
  }
  if (lane == 0) {
    bfloat rounded_denominator = bfloat(0.0f);
    _Pragma("unroll")
    for (int output = 0; output < TOPK; ++output) {
      rounded_denominator = bfloat(
          float(rounded_denominator) + merged_probabilities[TOPK - 1 - output]);
    }
    _Pragma("unroll")
    for (int output = 0; output < TOPK; ++output) {
      int source = TOPK - 1 - output;
      int destination = int(row) * TOPK + output;
      expert_ids[destination] = uint(merged_indices[source]);
      route_scores[destination] = bfloat(
          merged_probabilities[source] / float(rounded_denominator));
    }
  }
}
""",
		ensureRowContiguous: true)

	/// 4 simdgroups/TG, 1 simdgroup/row, 0 TG memory, 0 barriers, coalesced uint2 loads.
	private static let routerSGKernel = makeRouterSG(columns: false)
	private static let columnsLaunch = makeRouterSG(columns: true).prepare(
		template: [("R", 512)], grid: (32, 512, 1), threadGroup: (32, 4, 1),
		outputShapes: [[1, 512, 8], [1, 512, 8]], outputDTypes: [.uint32, .bfloat16])
	private static func makeRouterSG(columns: Bool) -> MLXFast.MLXFastKernel {
		MLXFast.metalKernel(
			name: columns ? "qwen4_pfmoe_router_columns" : "qwen4_pfmoe_softmax_top8_bf16_sg",
			inputNames: ["logits"],
			outputNames: ["expert_ids", "route_scores"],
			source: """
const uint row = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
if (row >= uint(R)) {
  return;
}
const uint lane = thread_index_in_simdgroup;
const device bfloat* in = logits + size_t(row) * 256u + lane * 4u;
const uint2 v_lo = *((const device uint2*)in);
const uint2 v_hi = *((const device uint2*)(in + 128u));
const ushort2 lo0 = as_type<ushort2>(v_lo.x);
const ushort2 lo1 = as_type<ushort2>(v_lo.y);
const ushort2 hi0 = as_type<ushort2>(v_hi.x);
const ushort2 hi1 = as_type<ushort2>(v_hi.y);
float lo[4] = {
  float(as_type<bfloat>(lo0.x)), float(as_type<bfloat>(lo0.y)),
  float(as_type<bfloat>(lo1.x)), float(as_type<bfloat>(lo1.y))
};
float hi[4] = {
  float(as_type<bfloat>(hi0.x)), float(as_type<bfloat>(hi0.y)),
  float(as_type<bfloat>(hi1.x)), float(as_type<bfloat>(hi1.y))
};
float m0 = -metal::numeric_limits<float>::max();
float m1 = -metal::numeric_limits<float>::max();
_Pragma("unroll")
for (int i = 0; i < 4; ++i) {
  m0 = m0 < lo[i] ? lo[i] : m0;
  m1 = m1 < hi[i] ? hi[i] : m1;
}
m0 = simd_max(m0);
m1 = simd_max(m1);
const float m = simd_max(
    lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
float n0 = 0.0f, n1 = 0.0f;
_Pragma("unroll")
for (int i = 0; i < 4; ++i) {
  lo[i] = metal::fast::exp(lo[i] - m);
  n0 += lo[i];
  hi[i] = metal::fast::exp(hi[i] - m);
  n1 += hi[i];
}
n0 = simd_sum(n0);
n1 = simd_sum(n1);
const float inv = 1.0f / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
#ifdef QWEN4_TWO_COLUMNS
// A key is unique after attaching the expert ID. Even when all probabilities
// round to zero, at least eight keys exceed zero, the empty-column sentinel.
uint4 a, b;
_Pragma("unroll")
for (uint i = 0; i < 4; ++i) {
  a[i] = as_type<uint>(float(bfloat(lo[i] * inv))) | (4u * lane + i);
  b[i] = as_type<uint>(float(bfloat(hi[i] * inv))) | (4u * lane + i + 128u);
}
// Sort even and odd positions separately (two disjoint four-key columns).
// Each round advances just the column that won. No full eight-key merge.
const uint4 h = max(a, b), l = min(a, b);
const uint2 mid0 = min(h.xy, h.zw), mid1 = max(l.xy, l.zw);
uint2 top = max(h.xy, h.zw), second = max(mid0, mid1);
uint2 third = min(mid0, mid1), last = min(l.xy, l.zw);
float p[8];
uint mine = 0u;
_Pragma("clang loop unroll(full)")
for (int slot = 7; slot >= 0; --slot) {
  const uint winner = simd_max(max(top.x, top.y));
  const bool2 hit = top == winner;
  if (lane == uint(slot)) mine = winner;
  p[slot] = as_type<float>(winner & 0xffff0000u);
  top = select(top, second, hit);
  second = select(second, third, hit);
  third = select(third, last, hit);
  last = select(last, uint2(0u), hit);
}
#else
uint keys[8];
_Pragma("unroll")
for (uint i = 0; i < 4; ++i) {
  const uint id = lane * 4u + i;
  keys[i] = (as_type<uint>(float(bfloat(lo[i] * inv))) | id) + 1u;
  keys[i + 4] = (as_type<uint>(float(bfloat(hi[i] * inv))) | (id + 128u)) + 1u;
}
float p[8];
uint mine = 0u;
#pragma unroll
for (int slot = 7; slot >= 0; --slot) {
  uint best = 0u;
  _Pragma("unroll")
  for (int j = 0; j < 8; ++j) {
    best = keys[j] > best ? keys[j] : best;
  }
  const uint winner = simd_max(best);
  const uint w = winner - 1u;
  p[slot] = as_type<float>(w & 0xffff0000u);
  if (lane == uint(slot)) {
    mine = w;
  }
  _Pragma("unroll")
  for (int j = 0; j < 8; ++j) {
    if (keys[j] == winner) {
      keys[j] = 0u;
    }
  }
}
#endif
bfloat total = bfloat(0.0f);
_Pragma("unroll")
for (int k = 0; k < 8; ++k) {
  total = bfloat(float(total) + p[k]);
}
if (lane < 8u) {
  const size_t dst = size_t(row) * 8u + lane;
  expert_ids[dst] = mine & 0xffffu;
  route_scores[dst] = bfloat(as_type<float>(mine & 0xffff0000u) / float(total));
}
""",
			header: columns ? "#define QWEN4_TWO_COLUMNS 1\n" : "", ensureRowContiguous: true)
	}

	// MARK: Route sort

	/// The sorted route of `flat` (uint32 `[n]`, n = 8 x tokens, each token's 8
	/// ids distinct and < 256): sorted ids, inverse permutation, each sorted
	/// row's token row, and the `(row_start, expert, rows, 0)` tile descriptors
	/// of at most `tileRows` rows (expert-major) with their count.
	struct Sorted {
		let ids: MLXArray
		let inverse: MLXArray
		let rowMap: MLXArray
		let tiles: MLXArray
		let tileCount: MLXArray
		let tileRows: Int
		let maxTiles: Int
	}

	/// Room for every tile: the bound `Qwen4ExpNAXGateUp.launch` sizes its scan by.
	static func maxTiles(rows: Int, tileRows: Int, experts: Int) -> Int {
		(rows + tileRows - 1) / tileRows + min(experts, rows)
	}

	/// The counting sort, or nil (off, mismatched, or outside its shapes:
	/// 8 ids a token, fewer than 65,536 rows, ushort run bases).
	/// `reference` builds the stock `(ids, inverse, rowMap)` for the first-use
	/// check (argSort and the sort tail).
	static func sort(
		flat: MLXArray, tileRows: Int,
		reference: () -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray)
	) -> Sorted? {
		let n = flat.size
		guard sortEnabled, flat.ndim == 1, flat.dtype == .uint32, n >= 8, n % 8 == 0,
			n < 65_536, tileRows == 32 || tileRows == 64 || tileRows == 128
		else { return nil }
		let kind = "sort bm\(tileRows)"
		let incumbent = verdict(kind)
		if incumbent == false { return nil }
		if incumbent == true, let faster = sortWithMasks(flat, tileRows: tileRows) {
			return faster
		}
		let got = countedSort(flat, tileRows: tileRows, useMasks: false)
		if incumbent == true { return got }

		let want = reference()
		let scan = scanKernel(
			[want.ids, MLXArray([Int32(n), Int32(256), Int32(got.maxTiles)])],
			template: [("BM", tileRows), ("MAXE", 256)],
			grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
			outputShapes: [[got.maxTiles * 4], [1]], outputDTypes: [.uint32, .uint32])
		CBv2DeferredHostFill.resolveBeforeEvaluation()
		eval(got.ids, got.inverse, got.rowMap, got.tiles, got.tileCount)
		eval(want.ids, want.inverse, want.rowMap, scan[0], scan[1])
		var ok =
			sameBits(got.ids, want.ids.asType(.uint32)) && sameBits(got.inverse, want.inverse.asType(.uint32))
			&& sameBits(got.rowMap, want.rowMap.asType(.uint32))
		let count = got.tileCount.item(Int.self)
		ok = ok && count == scan[1].item(Int.self) && count > 0 && count <= got.maxTiles
		if ok {
			ok = sameBits(got.tiles[0 ..< (count * 4)], scan[0][0 ..< (count * 4)])
		}
		record(kind, ok, "rows=\(n) tiles=\(count)")
		return ok ? got : nil
	}

	private static func countedSort(_ flat: MLXArray, tileRows: Int, useMasks: Bool, oneScan: Bool? = nil, early: Bool = false) -> Sorted {
		let n = flat.size
		let bound = maxTiles(rows: n, tileRows: tileRows, experts: 256)
		let single: Bool = useMasks && (oneScan ?? lock.withLock { oneScanServes })
		let preload = single && early && n == 512 * 8 && tileRows == 32
		if preload {
			let out = earlySortLaunch([flat])
			guard out.count == 5 else { return countedSort(flat, tileRows: tileRows, useMasks: true, oneScan: true) }
			return Sorted(
				ids: out[0], inverse: out[1], rowMap: out[2], tiles: out[3], tileCount: out[4],
				tileRows: tileRows, maxTiles: bound)
		}
		let masks: MLXFast.MLXFastKernel = single ? oneScanSortKernel : maskSortKernel
		let kernel: MLXFast.MLXFastKernel = useMasks ? masks : sortKernel
		let threads = useMasks ? 512 : 1024
		let sizes: [Int32] = [Int32(n), Int32(bound)], params = MLXArray(sizes)
		let shapes: [[Int]] = [[n], [n], [n], [bound * 4], [1]]
		let types: [DType] = [.uint32, .uint32, .uint32, .uint32, .uint32]
		let out: [MLXArray] = kernel(
			[flat, params], template: [("BM", tileRows)], grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
			outputShapes: shapes, outputDTypes: types)
		return Sorted(
			ids: out[0], inverse: out[1], rowMap: out[2], tiles: out[3], tileCount: out[4],
			tileRows: tileRows, maxTiles: bound)
	}

	private static let maskSortEnabled = flag("DARKBLOOM_QWEN4_PFMOE_MASK_SORT")
	private static let maskSortTokenLimit = 16 * UInt32.bitWidth
	/// Tiles of 32 rows, 257 to 512 tokens: no race behind the bit check. In 3 of 37 loads a ratio lay over the cutoff of 0.96, and the
	/// slower sort served; inside one load the masks save 0.161 ms +- 0.036 of the prompt pass. `DARKBLOOM_QWEN4_PFMOE_MASK_SORT_PIN=0`: the race.
	private static let maskSortPinned = flag("DARKBLOOM_QWEN4_PFMOE_MASK_SORT_PIN")
	/// The sort with masks sums rows (at most 4,096) and tiles in the two halves of one word, and stores an expert's first row once. From
	/// `eb441089` (Truemachinery) as `e24118ec` (Meganpark980320) has it: 0.022 ms (se 0.0005) less a prompt pass by its author.
	/// `DARKBLOOM_QWEN4_PFMOE_SORT_ONE_SCAN=0`: two sums, one behind the other.
	private static let oneScanEnabled = flag("DARKBLOOM_QWEN4_PFMOE_SORT_ONE_SCAN")
	nonisolated(unsafe) private static var oneScanServes = false

	/// Load check: every output of the one sum against the counting sort, for every tile height and input. One changed expert has to be noticed.
	private static func preCheckOneScan(_ inputs: [MLXArray]) {
		lock.withLock { oneScanServes = false }
		guard oneScanEnabled else { return }
		let ok: Bool = (try? withError { fault -> Bool in
			func same(_ a: Sorted, _ b: Sorted) throws -> Bool {
				try checkedEval([a.ids, a.inverse, a.rowMap, a.tiles, a.tileCount, b.ids, b.inverse, b.rowMap, b.tiles, b.tileCount])
				try fault.check()
				let count: Int = a.tileCount.item(Int.self)
				guard count > 0, count <= a.maxTiles, count == b.tileCount.item(Int.self) else { return false }
				guard sameBits(a.ids, b.ids), sameBits(a.inverse, b.inverse), sameBits(a.rowMap, b.rowMap) else { return false }
				return sameBits(a.tiles[0 ..< (count * 4)], b.tiles[0 ..< (count * 4)])
			}
			for flat in inputs {
				var ids: [UInt32] = flat.asArray(UInt32.self)
				let row: [UInt32] = Array(ids.suffix(8))
				guard let other = (0 ..< 256).map({ UInt32(255 - $0) }).first(where: { !row.contains($0) }) else { return false }
				ids[ids.count - 3] = other
				let moved = MLXArray(ids)
				for tileRows in [32, 64, 128] {
					let want: Sorted = countedSort(flat, tileRows: tileRows, useMasks: false)
					let got: Sorted = countedSort(flat, tileRows: tileRows, useMasks: true, oneScan: true)
					let bad: Sorted = countedSort(moved, tileRows: tileRows, useMasks: true, oneScan: true)
					guard try same(want, got) else { return false }
					let missed: Bool = try same(want, bad)
					guard !missed else { return false }
				}
			}
			return true
		}) ?? false
		lock.withLock { oneScanServes = ok }
		logMaskSort("in one scan: " + (ok ? "same bits on \(inputs.count) inputs, serves" : "not used"))
	}

	private struct MaskSortGeometry: Hashable {
		let tileRows: Int
		let tokenLimit: Int
	}
	nonisolated(unsafe) private static var maskSortWinners: (Device, Set<MaskSortGeometry>, Bool)?

	private static func sortWithMasks(_ flat: MLXArray, tileRows: Int) -> Sorted? {
		let tokens = flat.size / 8
		guard maskSortEnabled, (128 ... maskSortTokenLimit).contains(tokens),
			let (device, geometries, early) = lock.withLock({ maskSortWinners }),
			Device.defaultDevice() == device
		else { return nil }
		let limit = tokens <= 256 ? 256 : maskSortTokenLimit
		guard geometries.contains(MaskSortGeometry(tileRows: tileRows, tokenLimit: limit)) else {
			return nil
		}
		return countedSort(flat, tileRows: tileRows, useMasks: true, early: early)
	}

	// The existing stock comparison still governs admission. Race the alternate
	// sort independently of the projection and compare all five live outputs.
	static func preCheckMaskSort() {
		let device = Device.defaultDevice()
		guard maskSortEnabled, sortByEnvironment, device.deviceType == .gpu else { return }
		CBv2DeferredHostFill.resolveBeforeEvaluation()
		var seed: UInt64 = 0x6F08_3138_008C_E9B7
		func randomExpert() -> UInt32 {
			seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
			return UInt32((seed >> 32) & 255)
		}
		let sizes: [Int] = [128, 191, 256, 257, 383, maskSortTokenLimit]
		let probes: [[MLXArray]] = sizes.map { (tokens: Int) -> [MLXArray] in
			(0 ..< 3).map { (family: Int) -> MLXArray in
				let ids: [UInt32] = (0 ..< tokens).flatMap { (token: Int) -> [UInt32] in
					if family == 2 {
						// Eight experts with their last token at the last bit
						// of every full chunk. This exercises the longest runs.
						return (0 ..< 8).map { (k: Int) -> UInt32 in UInt32((token + k) % 8) }
					}
				var row = [UInt32]()
				while row.count < 8 {
						let e = randomExpert()
						let id: UInt32 = (family == 1 && row.count < 4) ? e % 16 : e
					if !row.contains(id) { row.append(id) }
				}
					return row
			}
			return MLXArray(ids)
		}
		}
		// Before the comparison and the choice below, which then see the form that serves.
		preCheckOneScan(probes.flatMap { $0 })
		func outputs(_ sorted: Sorted) -> [MLXArray] {
			[sorted.ids, sorted.inverse, sorted.rowMap, sorted.tiles, sorted.tileCount]
	}

		var winners = Set<MaskSortGeometry>()
		for tileRows in [32, 64, 128] {
			for rows in [probes.prefix(3), probes.suffix(3)] {
				guard let boundary = rows.last?.first else { continue }
				let limit = boundary.size / 8
				let won = (try? withError { fault -> Bool in
					let inputs = rows.flatMap { $0 }
					try checkedEval(inputs)
					for flat in inputs {
						let old = countedSort(flat, tileRows: tileRows, useMasks: false)
						let new = countedSort(flat, tileRows: tileRows, useMasks: true)
						try fault.check()
						try checkedEval(outputs(old) + outputs(new))
						let count = old.tileCount.item(Int.self)
						guard count > 0, count <= old.maxTiles, count == new.tileCount.item(Int.self),
							sameBits(old.ids, new.ids), sameBits(old.inverse, new.inverse),
							sameBits(old.rowMap, new.rowMap),
							sameBits(old.tiles[0 ..< (count * 4)], new.tiles[0 ..< (count * 4)])
						else {
							logMaskSort("BM=\(tileRows) T=\(flat.size / 8) mismatch")
							return false
						}
					}
					if maskSortPinned, tileRows == 32, limit == maskSortTokenLimit {
						try fault.check()
						logMaskSort("BM=32 T=\(limit) same bits, fixed")
						return true
					}
					let timed = [Array(rows.first ?? []), Array(rows.last ?? [])]
					var winsAll = true
					for inputs in timed {
						let result = try Qwen4ExpPrefillMoEAhead.coldRace(cutoff: 0.96) { useMasks in
							// One behind the other: a sort takes 5 to 8 us, so a few of them are lost in the round trip of the host.
							var out = [MLXArray]()
							for i in 0 ..< 12 {
								let flat = inputs[i % inputs.count]
								let next = out.last.map { flat + ($0 - $0) } ?? flat
								out = outputs(countedSort(next, tileRows: tileRows, useMasks: useMasks))
							}
							try fault.check()
							return out
						}
						logMaskSort(
							"BM=\(tileRows) T=\((inputs.first?.size ?? 0) / 8)"
								+ String(format: " ratio=%.4f", result.ratio))
						winsAll = winsAll && result.won
					}
					try fault.check()
					return winsAll
				}) ?? false
				if won {
					winners.insert(MaskSortGeometry(tileRows: tileRows, tokenLimit: limit))
					logMaskSort("selected BM=\(tileRows) through T=\(limit)")
				}
			}
		}
		// Calibrate only the full 16 x 32 token grid, never a padded last chunk.
		let ready = winners.contains(MaskSortGeometry(tileRows: 32, tokenLimit: 512))
		let early = ready && lock.withLock({ oneScanServes }) && flag("DARKBLOOM_QWEN4_PFMOE_EARLY_IDS")
			&& ((try? withError { fault -> Bool in
				guard let inputs = probes.last, inputs.count == 3, inputs.allSatisfy({ $0.size == 512 * 8 }) else { return false }
				for flat in inputs {
					let old = countedSort(flat, tileRows: 32, useMasks: true, oneScan: true)
					let new = countedSort(flat, tileRows: 32, useMasks: true, oneScan: true, early: true)
					try checkedEval(outputs(old) + outputs(new))
					try fault.check()
					let count = old.tileCount.item(Int.self)
					guard count > 0, count <= old.maxTiles, count == new.tileCount.item(Int.self),
						sameBits(old.ids, new.ids), sameBits(old.inverse, new.inverse), sameBits(old.rowMap, new.rowMap),
						sameBits(old.tiles[0 ..< (4 * count)], new.tiles[0 ..< (4 * count)]) else { return false }
				}
				let won = try winsFullPrompt("preloaded expert IDs") { alt, index in
					var out = [MLXArray]()
					for i in 0 ..< 16 {
						let input = inputs[(i + index) % inputs.count]
						let result = countedSort(input, tileRows: 32, useMasks: true, oneScan: true, early: alt)
						out.append(contentsOf: outputs(result))
					}
					try fault.check()
					return out
				}
				try fault.check()
				return won
			}) ?? false)
		lock.withLock {
			maskSortWinners = (device, winners, false)
			earlyReady = early
		}
	}

	private static func logMaskSort(_ message: String) {
		FileHandle.standardError.write(
			Data("[qwen4-pfmoe] token-mask sort \(message)\n".utf8))
	}

	// A token's top eight IDs are distinct. One bit per token therefore records
	// every assignment to an expert in a chunk. Counting earlier bits gives
	// the stable rank, with no serial per-token SIMD barriers.
	private static let maskSortKernel = makeMaskSort("qwen4_pfmoe_token_mask_sort", header: "")
	private static let oneScanSortKernel = makeMaskSort("qwen4_pfmoe_token_mask_sort_one_scan", header: "#define QWEN4_ONE_SCAN 1\n")
	// At 512 tokens there are exactly 4096 slots. The sizes, including
	// the tile bound, are part of the launch, no parameters buffer needed.
	private static let earlySortLaunch: MLXFast.MLXFastKernel.Launch = {
		let n = 512 * 8, bound = maxTiles(rows: n, tileRows: 32, experts: 256)
		return makeMaskSort("qwen4_pfmoe_sort_early_ids", header: "#define QWEN4_ONE_SCAN 1\n#define QWEN4_EARLY_IDS 1\n", full: true)
			.prepare(template: [("BM", 32), ("CAPACITY", bound)], grid: (512, 1, 1), threadGroup: (512, 1, 1),
				outputShapes: [[n], [n], [n], [bound * 4], [1]], outputDTypes: Array(repeating: .uint32, count: 5))
	}()
	private static func makeMaskSort(_ name: String, header: String, full: Bool = false) -> MLXFast.MLXFastKernel { MLXFast.metalKernel(
		name: name,
		inputNames: full ? ["flat"] : ["flat", "params"],
		outputNames: ["ids", "inv", "rm", "tiles", "tile_count"],
		source: """
			constexpr uint E = 256u;
			constexpr uint TOPK = 8u;
			constexpr uint CHUNKS = 16u;
			threadgroup atomic_uint masks[CHUNKS * E];
			threadgroup ushort bases[CHUNKS * E];
			#ifdef QWEN4_ONE_SCAN
			threadgroup ushort origins[E];
			threadgroup uint totals[E / 32u];
			#else
			threadgroup uint sg_rows[E / 32u];
			threadgroup uint sg_tiles[E / 32u];
			#endif
			const uint lid = thread_index_in_threadgroup;
			const uint sg = simdgroup_index_in_threadgroup;
			const uint lane = thread_index_in_simdgroup;
			#ifdef QWEN4_EARLY_IDS
			constexpr uint max_tiles = uint(CAPACITY);
			// One 32-token chunk per SIMD group. The eight addresses
			// loaded per lane are also the scatter addresses below.
			const uint start = sg * 32u;
			uint owners[8];
			_Pragma("clang loop unroll(full)")
			for (uint j = 0; j < 8u; ++j) owners[j] = flat[start * TOPK + lane + 32u * j];
			// Only this group touches its slice until the histogram barrier.
			for (uint i = lane; i < E; i += 32u) {
			  atomic_store_explicit(&masks[sg * E + i], 0u, memory_order_relaxed);
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
			#else
			constexpr uint THREADS = 32u * CHUNKS;
			const uint max_tiles = uint(params[1]);
			const uint n = uint(params[0]);
			const uint tokens = n / TOPK;
			const uint per = (tokens + CHUNKS - 1u) / CHUNKS;
			const uint start = min(tokens, sg * per);
			const uint end = min(tokens, start + per);
			for (uint i = lid; i < CHUNKS * E; i += THREADS) {
			  atomic_store_explicit(&masks[i], 0u, memory_order_relaxed);
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			#endif
			#ifdef QWEN4_EARLY_IDS
			_Pragma("clang loop unroll(full)")
			for (uint j = 0; j < 8u; ++j) {
			  const uint i = start * TOPK + lane + 32u * j;
			  const uint e = owners[j];
			#else
			for (uint i = start * TOPK + lane; i < end * TOPK; i += 32u) {
			  const uint e = flat[i];
			#endif
			  if (e < E) {
			    const uint bit = 1u << (i / TOPK - start);
			    atomic_fetch_or_explicit(&masks[sg * E + e], bit, memory_order_relaxed);
			  }
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			uint count = 0;
			uint ntiles = 0;
			#ifdef QWEN4_ONE_SCAN
			uint prefix = 0;
			#else
			uint first_row = 0;
			uint first_tile = 0;
			#endif
			if (lid < E) {
			  for (uint c = 0; c < CHUNKS; ++c) {
			    const uint offset = c * E + lid;
			    const uint mask = atomic_load_explicit(&masks[offset], memory_order_relaxed);
			    bases[offset] = ushort(count);
			    count += popcount(mask);
			  }
			  ntiles = (count + uint(BM) - 1u) / uint(BM);
			  #ifdef QWEN4_ONE_SCAN
			  const uint both = count | (ntiles << 16);
			  prefix = simd_prefix_exclusive_sum(both);
			  if (lane == 31u) totals[sg] = prefix + both;
			  #else
			  first_row = simd_prefix_exclusive_sum(count);
			  first_tile = simd_prefix_exclusive_sum(ntiles);
			  if (lane == 31u) {
			    sg_rows[sg] = first_row + count;
			    sg_tiles[sg] = first_tile + ntiles;
			  }
			  #endif
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			if (lid < E) {
			  #ifdef QWEN4_ONE_SCAN
			  prefix += simd_sum(lane < sg ? totals[lane] : 0u);
			  const uint first_row = prefix & 0xffffu, first_tile = prefix >> 16;
			  origins[lid] = ushort(first_row);
			  #else
			  for (uint s = 0; s < sg; ++s) {
			    first_row += sg_rows[s];
			    first_tile += sg_tiles[s];
			  }
			  for (uint c = 0; c < CHUNKS; ++c) {
			    bases[c * E + lid] += ushort(first_row);
			  }
			  #endif
			  for (uint j = 0; j < ntiles && first_tile + j < max_tiles; ++j) {
			    const uint r = first_row + j * uint(BM);
			    ((device uint4*)tiles)[first_tile + j] =
			        uint4(r, lid, min(uint(BM), first_row + count - r), 0u);
			  }
			  if (lid == E - 1u) {
			    tile_count[0] = min(first_tile + ntiles, max_tiles);
			  }
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			#ifdef QWEN4_EARLY_IDS
			_Pragma("clang loop unroll(full)")
			for (uint j = 0; j < 8u; ++j) {
			  const uint i = start * TOPK + lane + 32u * j;
			  const uint e = owners[j];
			#else
			for (uint i = start * TOPK + lane; i < end * TOPK; i += 32u) {
			  const uint e = flat[i];
			#endif
			  if (e < E) {
			    const uint token = i / TOPK;
			    const uint before = (1u << (token - start)) - 1u;
			    const uint index = sg * E + e;
			    const uint mask = atomic_load_explicit(&masks[index], memory_order_relaxed);
			    #ifdef QWEN4_ONE_SCAN
			    const uint pos = uint(origins[e]) + uint(bases[index]) + popcount(mask & before);
			    #else
			    const uint pos = uint(bases[index]) + popcount(mask & before);
			    #endif
			    ids[pos] = e;
			    inv[i] = pos;
			    rm[pos] = token;
			  }
			}
			""",
		header: header,
		ensureRowContiguous: true) }

	/// One threadgroup of 1024 threads (32 SIMD groups). Chunk c (SIMD group c)
	/// owns tokens [c * per, (c + 1) * per): (A) per-chunk expert counts, one
	/// token a step on 8 lanes (distinct ids, no write conflicts); (B) thread e
	/// sums its expert's counts, the expert prefix gives its first row and
	/// first tile, its chunk counts become running bases and it writes its
	/// tiles; (C) each chunk places its tokens in token order, so every
	/// expert's rows are its tokens in order: the stable sort.
	private static let sortKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_counting_sort",
		inputNames: ["flat", "params"],
		outputNames: ["ids", "inv", "rm", "tiles", "tile_count"],
		source: """
constexpr int E = 256;
constexpr int TOPK = 8;
constexpr int CHUNKS = 32;
threadgroup ushort base[CHUNKS * E];
threadgroup uint sg_rows[CHUNKS];
threadgroup uint sg_tiles[CHUNKS];
const uint lid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = params[0];
const uint max_tiles = uint(params[1]);
const int tokens = n / TOPK;
const int per = (tokens + CHUNKS - 1) / CHUNKS;
const int t0 = min(tokens, int(sg) * per);
const int t1 = min(tokens, t0 + per);

for (int i = int(lid); i < CHUNKS * E; i += 1024) {
  base[i] = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int t = t0; t < t1; t++) {
  if (lane < uint(TOPK)) {
    const uint e = flat[t * TOPK + int(lane)];
    if (e < uint(E)) {
      base[sg * E + e] += ushort(1);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint total = 0;
if (lid < uint(E)) {
  for (int c = 0; c < CHUNKS; c++) {
    total += uint(base[c * E + int(lid)]);
  }
}
const uint ntiles = (total + uint(BM) - 1) / uint(BM);
const uint row_prefix = simd_prefix_exclusive_sum(total);
const uint tile_prefix = simd_prefix_exclusive_sum(ntiles);
if (lane == 31) {
  sg_rows[sg] = row_prefix + total;
  sg_tiles[sg] = tile_prefix + ntiles;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lid < uint(E)) {
  uint start = row_prefix;
  uint first_tile = tile_prefix;
  for (uint s = 0; s < sg; s++) {
    start += sg_rows[s];
    first_tile += sg_tiles[s];
  }
  uint running = start;
  for (int c = 0; c < CHUNKS; c++) {
    const uint v = uint(base[c * E + int(lid)]);
    base[c * E + int(lid)] = ushort(running);
    running += v;
  }
  for (uint j = 0; j < ntiles && first_tile + j < max_tiles; j++) {
    const uint r = start + j * uint(BM);
    ((device uint4*)tiles)[first_tile + j] =
        uint4(r, lid, min(uint(BM), start + total - r), 0u);
  }
  if (lid == uint(E - 1)) {
    tile_count[0] = min(first_tile + ntiles, max_tiles);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int t = t0; t < t1; t++) {
  if (lane < uint(TOPK)) {
    const int i = t * TOPK + int(lane);
    const uint e = flat[i];
    if (e < uint(E)) {
      const uint pos = uint(base[sg * E + e]);
      base[sg * E + e] = ushort(pos + 1);
      ids[pos] = e;
      inv[i] = pos;
      rm[pos] = uint(t);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}
""",
		ensureRowContiguous: true)

	/// The stock tile scan (the pinned one-threadgroup scan the NAX GEMMs run),
	/// built only for the first-use check of the tile descriptors.
	private static let scanKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_tile_scan_reference",
		inputNames: ["idx", "params"], outputNames: ["tiles", "tile_count"],
		source: MiMoV26NAXMetalSources.scanSource,
		header: MiMoV26NAXMetalSources.scanHeader + "\n", ensureRowContiguous: true)
}
