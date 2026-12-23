// Copyright © 2026 Eigen Labs.
//
// The router's scores (2048 -> 256, bf16 weights) in a wide window on the GPU's matrix units, with the bits of `qwen4_router_fold`.
//
// The matrix units add in another order. As in `Qwen4ExpSettledQ8`, the product also forms a bound D on the difference, a score is taken where
// v - D and v + D round to the same bf16, and the others are formed again in the present order, here by the SIMD group that has them: 0.8 % of
// the scores on recorded inputs. The product reads the rows as they are and forms their norms itself, so it needs no launch in front of it, and
// the rows pass of the shared expert stays beside the other passes over the same rows.
//
// The bound, in units of 2^-24. The products are exact in FP32, for both factors have 8 bits. The present order adds 64 of them in each lane and
// the lanes in five levels: the term at place t of its lane (from 1) is in 65 - max(t, 2) roundings of the lane and in five of the tree, and
// each loses at most the size of what it rounds. The units add 32 products in any order, 31 roundings at most; then come seven additions in a
// SIMD group and seven across the eight. Group i of 256 columns has the places 8 i + 1 ... 8 i + 8, so none of its terms counts more than
// 69 - 8 i + 31 + 16 times, and the sum of their sizes is at most the product of the two norms. The row factor is the norm times 11 - max(i, 1),
// the column factor the norm times the rest of the weight; both are rounded up.
//
// From `974daa50` (ercumentyildirim), as written there but for the barrier in front of the open scores: another lane writes them again.
// `DARKBLOOM_QWEN4_ROUTER_DEAL=0`: without the other form of the two loops (`dealtSource`).
// `DARKBLOOM_QWEN4_SETTLED_ROUTER=0`: the present launch. Load log: `[qwen4-settled-router]`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledRouter {
	private typealias Launch = MLXFast.MLXFastKernel.Launch
	private static let k = 2048, n = 256
	private struct Site {
		let linear: Linear  // held, so that its identity stays its own
		let caps: MLXArray
	}
	private struct Plan {
		let product: Launch

		/// The scores [W, 256].
		func callAsFunction(_ x: MLXArray, _ w: MLXArray, _ caps: MLXArray) -> MLXArray? { product([w, caps, x]).first }
	}
	private static let lock = NSLock()
	nonisolated(unsafe) private static var sites = [ObjectIdentifier: Site]()
	nonisolated(unsafe) private static var plans = [Int: Plan]()
	/// By width: `handSource`, compared. In the place of `plans` once the rehearsal has chosen it.
	nonisolated(unsafe) private static var byHand = [Int: Plan]()
	nonisolated(unsafe) private static var handServes = false

	/// The scores of a wide window. nil: `Qwen4ExpRouterGEMV.applyWide` serves.
	static func serve(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
		guard x.ndim == 3, x.dtype == .bfloat16, x.shape == [1, x.dim(1), k],
			let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
				guard let site = sites[ObjectIdentifier(linear)], let served = plans[x.dim(1)] else { return nil }
				let plan: Plan = handServes ? byHand[x.dim(1)] ?? served : served
				return (site, plan)
			}) else { return nil }
		return plan(x, linear.weight, site.caps)
	}

	/// `dealtSource` serves at each width where it gives the bits of `source` on every layer. `DARKBLOOM_QWEN4_ROUTER_DEAL=0`: no.
	private static let deal = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUTER_DEAL"]?.trimmingCharacters(in: .whitespacesAndNewlines) != "0"

	/// `handSource` beside it, by the same comparison and behind a planted fault, offered to the rehearsal. `DARKBLOOM_QWEN4_SETTLED_ROUTER_NEAR=0`: not offered.
	private static let near = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ROUTER_NEAR")

	private static func makePlan(_ w: Int, dealt: String? = nil, tag: String = "") -> Plan {
		Plan(
			product: MLXFast.metalKernel(
				name: dealt == nil ? "qwen4_settled_router" : "qwen4_settled_router_deal" + tag, inputNames: ["w", "caps", "x"], outputNames: ["y"], source: dealt ?? source,
				header: Qwen4ExpSettledQ8.matrixHeader, ensureRowContiguous: true
			).prepare(
				template: [("K", k), ("N", n), ("W", w), ("PARTS", 8)], grid: (32 * 8 * ((w + 15) / 16), n / 32, 1),
				threadGroup: (32 * 8, 1, 1), outputShapes: [[w, n]], outputDTypes: [.bfloat16]))
	}

	/// The dealt form at `w` rows, or with `near` that of `handSource`, once it gives the bits of `plain` on every layer and every kind of input. nil: `plain` stays.
	private static func dealtPlan(_ w: Int, near: Bool = false, wrong: Bool = false, beside plain: Plan, _ own: [Site]) -> (plan: Plan?, note: String) {
		guard var text = near ? handSource : dealtSource else { return (nil, "the text has moved, not used") }
		// The second product of a turn on the first one's operands.
		if wrong { text = text.replacingOccurrences(of: "  TIMES(h1)\n", with: "  TIMES(h0)\n") }
		let next = makePlan(w, dealt: text, tag: (near ? "_near" : "") + (wrong ? "_wrong" : ""))
		var note = "a launch failed, not used"
		let same: Bool = (try? withError { fault -> Bool in
			let kinds = Qwen4ExpSettledQ8.probes(w: w, Qwen4ExpSettledQ8.query)
			try checkedEval(kinds.map(\.x))
			for (i, site) in own.enumerated() {
				var equal = [MLXArray]()
				for kind in kinds {
					guard let want = plain(kind.x, site.linear.weight, site.caps), let got = next(kind.x, site.linear.weight, site.caps) else { return false }
					equal.append(Qwen4ExpSettledQ8.alike(want, got))
				}
				try checkedEval(equal)
				try fault.check()
				if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { note = "layer \(i) differs on \(kinds[j].name), not used"; return false }
			}
			return true
		}) ?? false
		return same ? (next, "bit-exact on \(own.count) layers, used") : (nil, note)
	}

	/// Every layer against the launch that serves now, on every kind of `Qwen4ExpSettledQ8.probes`, then the time of the two.
	/// `gates`: all layers. After `Qwen4ExpRouterGEMV.prepareFoldedRouter`, before anything that traces the block.
	static func prepare(_ gates: [Linear]) {
		lock.withLock { sites.removeAll(); plans.removeAll(); byHand.removeAll(); handServes = false }
		let widths = Qwen4ExpSettledQ8.widths.filter { CBv2CopiedWide.widths.contains($0) }, shape = Qwen4ExpSettledQ8.query
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ROUTER"), !gates.isEmpty,
			!widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
			gates.allSatisfy({
				ObjectIdentifier(type(of: $0)) == ObjectIdentifier(Linear.self) && $0.bias == nil && $0.weight.dtype == .bfloat16 && $0.weight.shape == [n, k]
			}) else { return }
		func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-router] \(text)\n".utf8)) }
		guard Qwen4ExpAccelQ8.nearestHalves else { return say("the matrix units do not round to nearest") }
		let made = try? withError { fault -> [Site]? in
			let launch = MLXFast.metalKernel(
				name: "qwen4_settled_router_factors", inputNames: ["w"], outputNames: ["caps"], source: factorSource, header: "using namespace metal;\n",
				ensureRowContiguous: true
			).prepare(template: [("K", k)], grid: (8, n, 1), threadGroup: (8, 1, 1), outputShapes: [[n * 8]], outputDTypes: [.bfloat16])
			var made = [Site]()
			for gate in gates {
				let size: MLXArray = abs(gate.weight.asType(.float32))
				let inside: MLXArray = ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
				guard let caps = launch([gate.weight]).first else { return nil }
				try checkedEval([caps, inside])
				guard inside.item(Bool.self) else { return nil }
				made.append(Site(linear: gate, caps: caps))
			}
			try fault.check()
			return made
		}
		guard let own = made ?? nil else { return say("a layer is outside the range of the bound") }
		var kept = [Int: Plan](), hands = [Int: Plan]()
		for w in widths {
			var plan = makePlan(w), isDealt = false
			if deal {
				let dealt = dealtPlan(w, beside: plan, own)
				if let next = dealt.plan { (plan, isDealt) = (next, true) }
				say("W=\(w), open scores dealt: \(dealt.note)")
			}
			var note = "a launch failed"
			let won = (try? withError { fault -> Bool in
				let kinds = Qwen4ExpSettledQ8.probes(w: w, shape)
				try checkedEval(kinds.map(\.x))
				for (i, site) in own.enumerated() {
					var equal = [MLXArray]()
					for kind in kinds {
						guard let want = Qwen4ExpRouterGEMV.applyWide(site.linear, kind.x), let got = plan(kind.x, site.linear.weight, site.caps) else { return false }
						equal.append(Qwen4ExpSettledQ8.alike(want, got))
					}
					try checkedEval(equal)
					try fault.check()
					if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { note = "layer \(i) differs on \(kinds[j].name)"; return false }
				}
				note = "bit-exact on \(own.count) layers"
				// A row leans to one expert's weights, as real ones do, and few of its scores are open. Of plain noise it
				// is a quarter, for its scores are small sums of large terms.
				let zero = MLXArray(Float(0)).asType(.bfloat16), noise: MLXArray = kinds[0].x[0].asType(.float32)
				let order = MLXArray((0 ..< w).map { Int32($0 * 37 % n) })
				let xs = own.map { site -> MLXArray in
					let rows: MLXArray = site.linear.weight[order].asType(.float32), size: MLXArray = sqrt(rows.square().mean(axis: -1, keepDims: true))
					let mixed: MLXArray = rows / size * Float(0.25) + noise
					return contiguous(mixed.asType(.bfloat16).reshaped([1, w, k]))
				}
				try checkedEval(xs)
				let faster = try Qwen4ExpKernelChoice.preferAlternative("settled router \(w)", outputs: 8, trials: 16, cutoff: 0.97) { settled, t in
					var out = [MLXArray]()
					for j in 0 ..< 8 {
						let i = (8 * t + j) % own.count, site = own[i], from: MLXArray = out.last.map { xs[i] + $0.reshaped([-1])[0] * zero } ?? xs[i]
						if settled {
							guard let y = plan(from, site.linear.weight, site.caps) else { return [] }
							out.append(y)
						} else {
							guard let y = Qwen4ExpRouterGEMV.applyWide(site.linear, from) else { return [] }
							out.append(y)
						}
					}
					return out
				}
				try fault.check()
				return faster
			}) ?? false
			if won { kept[w] = plan }
			say("W=\(w): " + note + (won ? ", serves" : ", present launch stays"))
			if won, isDealt, near, Qwen4ExpRehearsal.enabled {
				var said = "other places, not offered"
				if Qwen4ExpSettledQ8.nearLayout(shape.factors) {
					let seen: Bool = dealtPlan(w, near: true, wrong: true, beside: plan, own).note.contains("differs")
					let hand = dealtPlan(w, near: true, beside: plan, own)
					if seen, let next = hand.plan { hands[w] = next }
					said = !seen ? "a planted fault was not noticed, not offered" : hand.plan == nil ? hand.note : "bit-exact on \(own.count) layers, offered"
				}
				say("W=\(w), operands taken by hand: \(said)")
			}
		}
		guard !kept.isEmpty else { return }
		lock.withLock {
			sites = Dictionary(uniqueKeysWithValues: own.map { (ObjectIdentifier($0.linear), $0) })
			plans = kept
			byHand = hands
		}
		if !hands.isEmpty {
			Qwen4ExpRehearsal.offer("router's operands", on: .rounds(hands.keys.sorted()), ["the tensors' reads", "taken by hand"]) { i in
				lock.withLock { handServes = i == 1 }
			}
		}
	}

	// MARK: Metal

	/// A score's column factors: its norm over each 256 columns times what the row factor lacks of the weight above, rounded up.
	private static let factorSource = """
const uint n = thread_position_in_grid.y, i = thread_position_in_grid.x;
float s = 0.0f;
for (uint c = 0; c < 256u; ++c) {
  const float v = float(w[n * uint(K) + i * 256u + c]);
  s = fma(v, v, s);
}
const float have = 11.0f - float(max(i, 1u)), need = 69.0f - 8.0f * float(i) + 31.0f + 16.0f;
// Squares of values below 2^-63 vanish: 256 of them have a norm below 2^-59.
const float size = (sqrt(s) + 0x1p-58f) * (need / have) * (1.0f + 0x1p-10f);
caps[(n >> 5u) * 256u + i * 32u + (n & 31u)] = as_type<bfloat>(ushort((as_type<uint>(size) + 0xffffu) >> 16));
"""

	/// A threadgroup forms a tile of 16 rows x 32 scores, each SIMD group the sum over its 256 columns. One group for a whole tile leaves most of
	/// the GPU waiting: there are 64 tiles at 128 rows.
	private static let source = """
#define ALL _Pragma("clang loop unroll(full)")
#define EACH ALL for (uint c = 0; c < 4u; ++c)
const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, mt = threadgroup_position_in_grid.x, nt = threadgroup_position_in_grid.y;
constexpr uint Runs = uint(K / 32 / PARTS);
// The last tile ends with the last row: at 104 rows it shares eight with the tile before, and both write the same scores.
const uint top = min(mt * 16u, uint(W) - 16u);
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
using YT = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
float4 tot[4];
ushort ni[4], mi[4];
bool alike = true;
EACH {
  const auto at = d.get_multidimensional_index(uint16_t(4 * c));
  ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); tot[c] = 0.0f; alike = alike && (ni[c] & 3u) == 0u;
  ALL for (uint16_t j = 1; j < 4; ++j) { const auto to = d.get_multidimensional_index(uint16_t(4 * c + j)); alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c]; }
}
_Pragma("clang loop unroll(disable)")
for (uint r = 0; r < Runs; ++r) {
  const uint i = p * Runs + r;
  AT as(const_cast<device bfloat*>(x) + top * uint(K) + i * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K});
  YT ys(const_cast<device bfloat*>(w) + nt * 32u * uint(K) + i * 32u, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, K});
  op.run(as, ys, d);
  EACH tot[c] += FOUR(d);
}
// The norm of each row over the group's 256 columns, times its share of the weight.
float norm = 0.0f;
const device bfloat4* part = (const device bfloat4*)(x + (top + (lane & 15u)) * uint(K) + p * 256u + (lane >> 4) * 128u);
ALL for (uint j = 0; j < 32u; ++j) { const float4 q = float4(part[j]); norm += dot(q, q); }
norm += simd_shuffle_xor(norm, ushort(16));
norm = (sqrt(norm) + 0x1p-58f) * (11.0f - float(max(p, 1u))) * (1.0f + 0x1p-10f);
threadgroup float4 value[PARTS * 4 * 32], size[PARTS * 4 * 32];
EACH {
  float4 s = alike ? 0.0f : INFINITY;
  s = fma(simd_shuffle(norm, mi[c]), float4(*(const device bfloat4*)(caps + (nt * 8u + p) * 32u + ni[c])), s);
  value[(p * 4u + c) * 32u + lane] = tot[c];
  size[(p * 4u + c) * 32u + lane] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (p >= 4u) return;
uint left = 0u;
EACH if (c == p) {
  float4 v = 0.0f, D = 0.0f;
  ALL for (uint q = 0; q < uint(PARTS); ++q) { v += value[(q * 4u + c) * 32u + lane]; D += size[(q * 4u + c) * 32u + lane]; }
  D = (D + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
  const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
  const uint row = top + mi[c], n0 = nt * 32u + ni[c];
  if (row < uint(W)) {
    *(device bfloat4*)(y + row * uint(N) + n0) = bfloat4(v);
    const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
    left |= (bit.x | bit.y | bit.z | bit.w) << (4u * c);
  }
}
// The open ones in the engine's order, one after the other. Another lane has written each of them already.
simdgroup_barrier(mem_flags::mem_device);
while (true) {
  const uint first = simd_min(left != 0u ? lane : 32u);
  if (first == 32u) break;
  uint which = 0u;
  if (lane == first) { const uint b = ctz(left), c = b >> 2u; which = ((top + mi[c]) << 16u) | (nt * 32u + ni[c] + (b & 3u)); left &= left - 1u; }
  which = simd_or(which);
  const device bfloat* a = x + (which >> 16u) * uint(K) + lane * 4u;
  const device bfloat* b = w + (which & 0xffffu) * uint(K) + lane * 4u;
  float s = 0.0f;
  ALL for (uint i = 0; i < uint(K / 128); ++i) {
    const float4 l = float4(*(const device bfloat4*)(a + i * 128u)), r = float4(*(const device bfloat4*)(b + i * 128u));
    s += l.x * r.x; s += l.y * r.y; s += l.z * r.z; s += l.w * r.w;
  }
  ALL for (ushort j = 16; j > 0; j >>= 1) s += simd_shuffle_xor(s, j);
  if (lane == 0u) y[(which >> 16u) * uint(N) + (which & 0xffffu)] = bfloat(s);
}
"""

	/// `source` with a tile's open scores going round to its eight SIMD groups, where the four that found them had to form them alone, and with two
	/// products started in a turn of the tile's loop before the first is read. The same sums in the same order. A row that two tiles share is written
	/// by the first of them. From submission d1c74287-5120-4238-9659-1276a1e9d8ea (Meganpark980320), text `deal`. nil when `source` has moved.
	private static let dealtSource: String? = Qwen4ExpWideWindows.edited(source, [
		("""
_Pragma("clang loop unroll(disable)")
for (uint r = 0; r < Runs; ++r) {
  const uint i = p * Runs + r;
  AT as(const_cast<device bfloat*>(x) + top * uint(K) + i * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K});
  YT ys(const_cast<device bfloat*>(w) + nt * 32u * uint(K) + i * 32u, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, K});
  op.run(as, ys, d);
  EACH tot[c] += FOUR(d);
}

""",
"""
static_assert(PARTS == 8, "eight SIMD groups");
#define RUN(q) { \\
  const uint i = p * Runs + r + q; \\
  AT as(const_cast<device bfloat*>(x) + top * uint(K) + i * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K}); \\
  YT ys(const_cast<device bfloat*>(w) + nt * 32u * uint(K) + i * 32u, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, K}); \\
  op.run(as, ys, d##q); }
static_assert(Runs % 2u == 0u, "two products a turn");
auto d0 = op.template get_destination_cooperative_tensor<AT, YT, float>();
auto d1 = op.template get_destination_cooperative_tensor<AT, YT, float>();
_Pragma("clang loop unroll(disable)")
for (uint r = 0; r < Runs; r += 2u) {
  RUN(0)
  RUN(1)
  EACH tot[c] += FOUR(d0);
  EACH tot[c] += FOUR(d1);
}

"""),
		("threadgroup_barrier(mem_flags::mem_threadgroup);\nif (p >= 4u) return;\n", "threadgroup_barrier(mem_flags::mem_threadgroup);\n"),
		("  if (row < uint(W)) {\n", "  if (row >= mt * 16u) {  // the tile before has the others\n"),
		("""
simdgroup_barrier(mem_flags::mem_device);
while (true) {
  const uint first = simd_min(left != 0u ? lane : 32u);
  if (first == 32u) break;
  uint which = 0u;
  if (lane == first) { const uint b = ctz(left), c = b >> 2u; which = ((top + mi[c]) << 16u) | (nt * 32u + ni[c] + (b & 3u)); left &= left - 1u; }
  which = simd_or(which);

""",
"""
// Four lists in the place of `size`: the words of list q, and its count, are of vector q, which SIMD group q alone has read.
static_assert(PARTS >= 4, "four lists");
threadgroup uint* list = (threadgroup uint*)size;
#define COUNT(q) list[512u + (q) * 128u]
simdgroup_barrier(mem_flags::mem_threadgroup);
if (p < 4u) {
  const uint mine = popcount(left), before = simd_prefix_exclusive_sum(mine), all = simd_sum(mine);
  if (lane == 0u) COUNT(p) = all;
  for (uint at = p * 128u + before; left != 0u; left &= left - 1u) {
    const uint b = ctz(left), c = b >> 2u;
    list[at++] = ((top + mi[c]) << 16u) | (nt * 32u + ni[c] + (b & 3u));
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);  // the scores written above come first
const uint e0 = COUNT(0u), e1 = e0 + COUNT(1u), e2 = e1 + COUNT(2u), total = e2 + COUNT(3u);
for (uint j = p; j < total; j += uint(PARTS)) {
  const uint which = list[j < e0 ? j : j < e1 ? j - e0 + 128u : j < e2 ? j - e1 + 256u : j - e2 + 384u];

"""),
	])

	/// `dealtSource` with both operands of a product taken by hand at fixed distances from two addresses, a turn's two products read before the first runs.
	/// The same products and sums. After the attention's query in `b96c38af` (iwantaname21). The distances need the places that `nearLayout` checks.
	private static let handSource: String? = dealtSource.flatMap { Qwen4ExpWideWindows.edited($0, [
		(#"""
#define RUN(q) { \
  const uint i = p * Runs + r + q; \
  AT as(const_cast<device bfloat*>(x) + top * uint(K) + i * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K}); \
  YT ys(const_cast<device bfloat*>(w) + nt * 32u * uint(K) + i * 32u, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, K}); \
  op.run(as, ys, d##q); }
static_assert(Runs % 2u == 0u, "two products a turn");
auto d0 = op.template get_destination_cooperative_tensor<AT, YT, float>();
auto d1 = op.template get_destination_cooperative_tensor<AT, YT, float>();
_Pragma("clang loop unroll(disable)")
for (uint r = 0; r < Runs; r += 2u) {
  RUN(0)
  RUN(1)
  EACH tot[c] += FOUR(d0);
  EACH tot[c] += FOUR(d1);
}

"""#,
#"""
static_assert(Runs % 2u == 0u, "two products a turn");
auto ca = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto d0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
const auto a0_ = ca.get_multidimensional_index(uint16_t(0)), b0_ = cb.get_multidimensional_index(uint16_t(0));
const device bfloat* xl = x + (top + uint(a0_[1])) * uint(K) + p * Runs * 32u + uint(a0_[0]);
const device bfloat* wl = w + (nt * 32u + uint(b0_[1])) * uint(K) + p * Runs * 32u + uint(b0_[0]);
struct Half { ushort4 a[4], b[8]; };
#define TAKE(of, q) { \
  ALL for (int c = 0; c < 4; ++c) of.a[c] = *(const device ushort4*)(xl + int(r + q) * 32 + (c & 1) * 8 * K + (c >> 1) * 16); \
  ALL for (int c = 0; c < 8; ++c) of.b[c] = *(const device ushort4*)(wl + int(r + q) * 32 + (c & 3) * 8 * K + (c >> 2) * 16); }
#define PUT(to, v, c) { const bfloat4 v_ = as_type<bfloat4>(v); to[uint16_t(4 * (c))] = v_.x; to[uint16_t(4 * (c) + 1)] = v_.y; to[uint16_t(4 * (c) + 2)] = v_.z; to[uint16_t(4 * (c) + 3)] = v_.w; }
#define TIMES(of) { ALL for (uint c = 0; c < 4u; ++c) PUT(ca, of.a[c], c) ALL for (uint c = 0; c < 8u; ++c) PUT(cb, of.b[c], c) op.run(ca, cb, d0); }
_Pragma("clang loop unroll(disable)")
for (uint r = 0; r < Runs; r += 2u) {
  Half h0, h1;
  TAKE(h0, 0u)
  TAKE(h1, 1u)
  TIMES(h0)
  EACH tot[c] += FOUR(d0);
  TIMES(h1)
  EACH tot[c] += FOUR(d0);
}

"""#),
	]) }
}
