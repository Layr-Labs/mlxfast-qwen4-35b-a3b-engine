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

	/// The scores of a wide window. nil: `Qwen4ExpRouterGEMV.applyWide` serves.
	static func serve(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
		guard x.ndim == 3, x.dtype == .bfloat16, x.shape == [1, x.dim(1), k],
			let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
				guard let site = sites[ObjectIdentifier(linear)], let plan = plans[x.dim(1)] else { return nil }
				return (site, plan)
			}) else { return nil }
		return plan(x, linear.weight, site.caps)
	}

	private static func makePlan(_ w: Int) -> Plan {
		Plan(
			product: MLXFast.metalKernel(
				name: "qwen4_settled_router", inputNames: ["w", "caps", "x"], outputNames: ["y"], source: source,
				header: Qwen4ExpSettledQ8.matrixHeader, ensureRowContiguous: true
			).prepare(
				template: [("K", k), ("N", n), ("W", w), ("PARTS", 8)], grid: (32 * 8 * ((w + 15) / 16), n / 32, 1),
				threadGroup: (32 * 8, 1, 1), outputShapes: [[w, n]], outputDTypes: [.bfloat16]))
	}
	/// 4-SG compact router (12 KB TGP vs 32 KB -> 2x occupancy on M5 Max 40c). Kill: `DARKBLOOM_QWEN4_SETTLED_ROUTER_FAST=0`.
	private static let fastEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ROUTER_FAST")
	private static func makeFastPlan(_ w: Int) -> Plan {
		Plan(
			product: MLXFast.metalKernel(
				name: "qwen4_settled_router_p4", inputNames: ["w", "caps", "x"], outputNames: ["y"], source: sourceP4,
				header: Qwen4ExpSettledQ8.matrixHeader, ensureRowContiguous: true
			).prepare(
				template: [("K", k), ("N", n), ("W", w), ("PARTS", 4)], grid: (32 * 4 * ((w + 15) / 16), n / 32, 1),
				threadGroup: (32 * 4, 1, 1), outputShapes: [[w, n]], outputDTypes: [.bfloat16]))
	}

	/// Every layer against the launch that serves now, on every kind of `Qwen4ExpSettledQ8.probes`, then the time of the two.
	/// `gates`: all layers. After `Qwen4ExpRouterGEMV.prepareFoldedRouter`, before anything that traces the block.
	static func prepare(_ gates: [Linear]) {
		lock.withLock { sites.removeAll(); plans.removeAll() }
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
		var kept = [Int: Plan]()
		for w in widths {
			let plan = makePlan(w)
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
			if won {
				var chosen = plan
				if fastEnabled {
					let altPlan = makeFastPlan(w)
					let altWon = (try? withError { fault -> Bool in
						let kinds = Qwen4ExpSettledQ8.probes(w: w, shape)
						try checkedEval(kinds.map(\.x))
						for site in own {
							var equal = [MLXArray]()
							for kind in kinds {
								guard let want = Qwen4ExpRouterGEMV.applyWide(site.linear, kind.x),
									let got = altPlan(kind.x, site.linear.weight, site.caps) else { return false }
								equal.append(Qwen4ExpSettledQ8.alike(want, got))
							}
							try checkedEval(equal)
							try fault.check()
							if equal.contains(where: { !$0.item(Bool.self) }) { return false }
						}
						let zero = MLXArray(Float(0)).asType(.bfloat16), noise: MLXArray = kinds[0].x[0].asType(.float32)
						let order = MLXArray((0 ..< w).map { Int32($0 * 37 % n) })
						let xs = own.map { site -> MLXArray in
							let rows: MLXArray = site.linear.weight[order].asType(.float32), size: MLXArray = sqrt(rows.square().mean(axis: -1, keepDims: true))
							let mixed: MLXArray = rows / size * Float(0.25) + noise
							return contiguous(mixed.asType(.bfloat16).reshaped([1, w, k]))
						}
						try checkedEval(xs)
						let beat = try Qwen4ExpKernelChoice.preferAlternative("settled router p4 \(w)", outputs: 8, trials: 16, cutoff: 0.99) { alt, t in
							var out = [MLXArray]()
							for j in 0 ..< 8 {
								let i = (8 * t + j) % own.count, site = own[i], from: MLXArray = out.last.map { xs[i] + $0.reshaped([-1])[0] * zero } ?? xs[i]
								guard let y = (alt ? altPlan : plan)(from, site.linear.weight, site.caps) else { return [] }
								out.append(y)
							}
							return out
						}
						try fault.check()
						return beat
					}) ?? false
					if altWon { chosen = altPlan; note += ", p4(12KB)" }
				}
				kept[w] = chosen
			}
			say("W=\(w): " + note + (won ? ", serves" : ", present launch stays"))
		}
		guard !kept.isEmpty else { return }
		lock.withLock {
			sites = Dictionary(uniqueKeysWithValues: own.map { (ObjectIdentifier($0.linear), $0) })
			plans = kept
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

	/// 4-SG compact router (PARTS=4): 12,288 B TGP (2x occupancy on M5 Max 40c vs 32,768 B for PARTS=8).
	/// Uses the exact same 8-chunk `caps` factors via two 256-column norm passes per SG and conservative UP16 bfloat4 size.
	private static let sourceP4 = """
		#define ALL _Pragma("clang loop unroll(full)")
		#define EACH ALL for (uint c = 0; c < 4u; ++c)
		#define UP16_R(v) bfloat4(as_type<bfloat>(ushort((as_type<uint>((v).x) + 0xffffu) >> 16)), \
		  as_type<bfloat>(ushort((as_type<uint>((v).y) + 0xffffu) >> 16)), \
		  as_type<bfloat>(ushort((as_type<uint>((v).z) + 0xffffu) >> 16)), \
		  as_type<bfloat>(ushort((as_type<uint>((v).w) + 0xffffu) >> 16)))
		const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, mt = threadgroup_position_in_grid.x, nt = threadgroup_position_in_grid.y;
		constexpr uint Runs = uint(K / 32 / PARTS);
		const uint top = min(mt * 16u, uint(W) - 16u);
		constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
		matmul2d<desc, execution_simdgroup> op;
		using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
		using YT = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>;
		auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
		#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
		float4 tot0[4], tot1[4];
		ushort ni[4], mi[4];
		bool alike = true;
		EACH {
		  const auto at = d.get_multidimensional_index(uint16_t(4 * c));
		  ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); tot0[c] = 0.0f; tot1[c] = 0.0f;
		  ALL for (uint16_t j = 1; j < 4; ++j) { const auto to = d.get_multidimensional_index(uint16_t(4 * c + j)); alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c]; }
		}
		_Pragma("clang loop unroll(disable)")
		for (uint r = 0; r < 8u; ++r) {
		  const uint i = p * 16u + r;
		  AT as(const_cast<device bfloat*>(x) + top * uint(K) + i * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K});
		  YT ys(const_cast<device bfloat*>(w) + nt * 32u * uint(K) + i * 32u, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, K});
		  op.run(as, ys, d);
		  EACH tot0[c] += FOUR(d);
		}
		_Pragma("clang loop unroll(disable)")
		for (uint r = 0; r < 8u; ++r) {
		  const uint i = p * 16u + 8u + r;
		  AT as(const_cast<device bfloat*>(x) + top * uint(K) + i * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K});
		  YT ys(const_cast<device bfloat*>(w) + nt * 32u * uint(K) + i * 32u, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, K});
		  op.run(as, ys, d);
		  EACH tot1[c] += FOUR(d);
		}
		float norm0 = 0.0f, norm1 = 0.0f;
		const uint chunk0 = 2u * p, chunk1 = 2u * p + 1u;
		const device bfloat4* part0 = (const device bfloat4*)(x + (top + (lane & 15u)) * uint(K) + chunk0 * 256u + (lane >> 4) * 128u);
		const device bfloat4* part1 = (const device bfloat4*)(x + (top + (lane & 15u)) * uint(K) + chunk1 * 256u + (lane >> 4) * 128u);
		ALL for (uint j = 0; j < 32u; ++j) {
		  const float4 q0 = float4(part0[j]); norm0 += dot(q0, q0);
		  const float4 q1 = float4(part1[j]); norm1 += dot(q1, q1);
		}
		norm0 += simd_shuffle_xor(norm0, ushort(16));
		norm1 += simd_shuffle_xor(norm1, ushort(16));
		norm0 = (sqrt(norm0) + 0x1p-58f) * (11.0f - float(max(chunk0, 1u))) * (1.0f + 0x1p-10f);
		norm1 = (sqrt(norm1) + 0x1p-58f) * (11.0f - float(max(chunk1, 1u))) * (1.0f + 0x1p-10f);
		threadgroup float4 value[PARTS * 4 * 32];
		threadgroup bfloat4 size[PARTS * 4 * 32];
		EACH {
		  float4 s = alike ? 0.0f : INFINITY;
		  s = fma(simd_shuffle(norm0, mi[c]), float4(*(const device bfloat4*)(caps + (nt * 8u + chunk0) * 32u + ni[c])), s);
		  s = fma(simd_shuffle(norm1, mi[c]), float4(*(const device bfloat4*)(caps + (nt * 8u + chunk1) * 32u + ni[c])), s);
		  value[(p * 4u + c) * 32u + lane] = tot0[c] + tot1[c];
		  size[(p * 4u + c) * 32u + lane] = UP16_R(s);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		uint left = 0u;
		EACH if (c == p) {
		  float4 v = 0.0f, D = 0.0f;
		  ALL for (uint q = 0; q < uint(PARTS); ++q) { v += value[(q * 4u + c) * 32u + lane]; D += float4(size[(q * 4u + c) * 32u + lane]); }
		  D = (D + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
		  const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
		  const uint row = top + mi[c], n0 = nt * 32u + ni[c];
		  if (row < uint(W)) {
		    *(device bfloat4*)(y + row * uint(N) + n0) = bfloat4(v);
		    const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
		    left |= (bit.x | bit.y | bit.z | bit.w) << (4u * c);
		  }
		}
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
}
