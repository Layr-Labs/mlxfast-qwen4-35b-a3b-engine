import Foundation
import MLX

/// Gate and up of the routed experts in a round of 24 rows. A SIMD group forms eight outputs of each for one of a row's experts, in place of four, so that a row's
/// numbers are read and summed half as often; where two rows take the same expert, their two SIMD groups form four outputs each for both rows, so that a code is
/// decoded once for two rows. The rows are multiplied as they are (the codes are halves of 2^-24 a step, the scales come times 2^24), which is exact for rows whose
/// numbers are 0 or in 2^-93 ... 2^60: the pass over the shared expert's rows says so (`wild`), any other row is formed as before. Sums in the engine's order.
/// From submission 9fea0fb0 (iwantaname21).
enum Qwen4ExpLeanFront {
	typealias Served = Qwen4ExpAccelTail.Short.Served
	/// `DARKBLOOM_QWEN4_FRONT_LEAN_24=0`: the launch with four outputs a SIMD group.
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_LEAN_24")
	/// Two rows of one expert in one SIMD group: saves less than it costs with 24 rows.
	static let two = false

	/// 2 KB more threadgroup memory than the launch uses, as in the one with four outputs (`Qwen4ExpExpertFront.wideRoutedOnlyLaunch`). In recorded rounds
	/// 1.3 to 1.6 us a launch; 3 KB gain less. `DARKBLOOM_QWEN4_FRONT_HELD_24=0`: only what it uses.
	private static let heldText: String = !Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_HELD_24") ? "" : """
constexpr uint Held = 512u;
threadgroup volatile uint held_[Held];
if (simd_is_first()) {
  const uint at_ = threadgroup_position_in_grid.x % Held;
  held_[at_] = threadgroup_position_in_grid.y;
  (void)held_[at_];
}

"""

	static func launch(two: Bool) -> MLXFast.MLXFastKernel.Launch? {
		guard let head = Qwen4ExpExpertFront.routedHeader else { return nil }
		return MLXFast.metalKernel(
			name: "qwen4_moe_front_lean" + (two ? "_two" : "") + (heldText.isEmpty ? "" : "_held"),
			inputNames: ["x", "w_r", "s_r", "b_r", "ids", "pairs", "marks", "wild"], outputNames: ["yr"], source: heldText + source,
			header: head + "\n#define LEAN_TWO \(two ? 1 : 0)\n#define LEAN_AHEAD 0\n" + helper, ensureRowContiguous: true
		).prepare(
			template: [("T", DType.bfloat16), ("W", 24)], grid: (32, 24, 512), threadGroup: (32, 1, 1),
			outputShapes: [[192, 512]], outputDTypes: [.bfloat16])
	}

	/// The launch beside `old`, with each layer's 64 kinds of pairs: the 32 of `old`'s table, scale's exponent 24 higher, and the same with both signs turned.
	static func served(_ old: Served, two: Bool) throws -> Served? {
		guard let lean = launch(two: two) else { return nil }
		var next = old
		next.lean = lean
		for (id, table) in old.tables {
			guard table.keys.size == 40, table.keys.dtype == .uint32 else { return nil }
			let keys: [UInt32] = table.keys.asArray(UInt32.self)
			var marks = [UInt32](repeating: 0, count: 64) + Array(keys[32...])
			for i in 0 ..< 32 {
				let size: UInt32 = (keys[i] >> 7) & 255
				// An unused place, or a scale that stays a plain number.
				guard keys[i] == 0x8000_0000 || (size > 0 && size < 200) else { return nil }
				marks[i] = keys[i] + (size > 0 ? 24 << 7 : 0)
				marks[32 + i] = marks[i] ^ 0x8000_8000
			}
			let made = MLXArray(marks)
			try checkedEval(made)
			next.tables[id]?.marks = made
		}
		return next
	}

	private static let helper = #"""
// Gate and up of the routed experts in a round of 24 rows. Codes are read as halves of 2^-24 a step, so scales come times 2^24 and rows stay as they are. Every sum is formed
// in the engine's order; with all numbers of a row 0 or in 2^-93 ... 2^60 (`wild` 0) each is the engine's times 2^-24, exactly.

// Eight columns of one output: two sums of four products
__attribute__((always_inline)) inline float2 lean_eight(uint w, const thread bfloat* x) {
  const uint h = w >> 8u;
  const half2 a = as_type<half2>(w & 0x000F000Fu), b = as_type<half2>(w & 0x00F000F0u), c = as_type<half2>(h & 0x000F000Fu), d = as_type<half2>(h & 0x00F000F0u);
  return float2(float(x[0]) * float(a.x) + float(x[1]) * float(b.x) + float(x[2]) * float(c.x) + float(x[3]) * float(d.x),
    float(x[4]) * float(a.y) + float(x[5]) * float(b.y) + float(x[6]) * float(c.y) + float(x[7]) * float(d.y));
}
// The engine's sum of sixteen columns. Its first addition, to zero, is left out: the output's own sum starts at +0, and there -0 and +0 add alike.
__attribute__((always_inline)) inline float lean_dot(uint2 w, const thread bfloat* x, uint pair, float sum) {
  const float2 p = lean_eight(w.x, x), q = lean_eight(w.y, x + 8);
  const float all = ((p.x + p.y) + q.x) + q.y;
  const bfloat2 k = as_type<bfloat2>(pair);
  return float(k.x) * all + sum * float(k.y);
}
// Sixteen numbers of a row, every second one over 16 (its codes stand four bits higher); returns their sum as the engine forms it.
__attribute__((always_inline)) inline float lean_row(const device uint* at, thread bfloat* x) {
  const uint4 e0 = *(const device uint4*)at, e1 = *(const device uint4*)(at + 4);
  const float4 v0 = float4(as_type<bfloat4>(e0.xy)), v1 = float4(as_type<bfloat4>(e0.zw)), v2 = float4(as_type<bfloat4>(e1.xy)), v3 = float4(as_type<bfloat4>(e1.zw));
  x[0] = bfloat(v0.x); x[1] = bfloat(v0.y * 0.0625f); x[2] = bfloat(v0.z); x[3] = bfloat(v0.w * 0.0625f);
  x[4] = bfloat(v1.x); x[5] = bfloat(v1.y * 0.0625f); x[6] = bfloat(v1.z); x[7] = bfloat(v1.w * 0.0625f);
  x[8] = bfloat(v2.x); x[9] = bfloat(v2.y * 0.0625f); x[10] = bfloat(v2.z); x[11] = bfloat(v2.w * 0.0625f);
  x[12] = bfloat(v3.x); x[13] = bfloat(v3.y * 0.0625f); x[14] = bfloat(v3.z); x[15] = bfloat(v3.w * 0.0625f);
  return (((v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w)) + (v2.x + v2.y + v2.z + v2.w)) + (v3.x + v3.y + v3.z + v3.w);
}
// Four of an expert's gate rows and the same four of its up rows, two words a lane
__attribute__((always_inline)) inline void lean_codes(const device uint* at, thread uint2* g, thread uint2* u) {
  g[0] = *(const device uint2*)(at); u[0] = *(const device uint2*)(at + 131072u);
  g[1] = *(const device uint2*)(at + 256u); u[1] = *(const device uint2*)(at + 131328u);
  g[2] = *(const device uint2*)(at + 512u); u[2] = *(const device uint2*)(at + 131584u);
  g[3] = *(const device uint2*)(at + 768u); u[3] = *(const device uint2*)(at + 131840u);
}
// Scales and biases of outputs n + 4 i ... + 3 of gate and of up, `from` <= i < `to`: each lane unpacks one of the 32 groups of 64 columns (`Qwen4ExpReplayFront.Small`)
// into held[4 group + 2 i + up], scale | bias << 16, the scale times 2^24. `marks`: exponents and signs of 64 kinds of pairs, then a bit an expert, set where a pair
// does not fit and is read from `se`, `be`.
__attribute__((always_inline)) inline void lean_pairs(const device uint* pairs, const device uint* marks, const device bfloat* se, const device bfloat* be, uint e, uint n, uint lane,
    uint from, uint to, threadgroup uint4* held) {
  const bool wide = ((marks[64u + (e >> 5u)] >> (e & 31u)) & 1u) != 0u;
  const device uint* unit = pairs + ((e * 32u + (n >> 4u)) * 4u + ((lane & 7u) >> 1u)) * 160u;
  const uint q0 = ((n >> 2u) & 3u) | ((lane >> 3u) << 2u) | ((lane & 1u) << 4u);
  #pragma clang loop unroll(disable)
  for (uint i = from; i < to; ++i) {
    uint4 mine[2];
    if (!wide) {
      const uint q = q0 + i; const uint4 low = *(const device uint4*)(unit + q * 4u); const uint high = unit[128u + q];
      _Pragma("clang loop unroll(full)")
      for (uint g = 0; g < 2u; ++g) {
        const uint4 f = uint4(as_type<ushort4>(g == 0u ? low.xy : low.zw)), t = (uint4(high) >> (uint4(0u, 4u, 8u, 12u) + 16u * g)) & 15u, k = (f >> 14u) + (t << 2u);
        mine[g] = uint4(marks[k.x], marks[k.y], marks[k.z], marks[k.w]) + (f & 127u) + ((f & 0x3f80u) << 9u);
      }
    } else {
      _Pragma("clang loop unroll(full)")
      for (uint g = 0; g < 2u; ++g) _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4u; ++r) {
        const uint at = (n + r + i * 4u + g * 512u) * 32u + lane, s = uint(as_type<ushort>(se[at]));
        mine[g][r] = (s + ((s & 0x7F80u) != 0u ? 0x0C00u : 0u)) | (uint(as_type<ushort>(be[at])) << 16u);
      }
    }
    held[4u * lane + 2u * i] = mine[0]; held[4u * lane + 2u * i + 1u] = mine[1];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

"""#

	private static let source = #"""
// One SIMD group: eight outputs of gate and of up for one of a row's eight experts; or, where another row takes the same expert, four of them for both rows (the other
// row's SIMD group forms the other four), so that a code is decoded once for two rows.
threadgroup uint4 held[128];
const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.y, z = threadgroup_position_in_grid.z;
const uint slot = row * 8u + (z & 7u), n = (z >> 3u) * 8u, expert = ids[slot];
const device uint* codes = w_r + size_t(expert) * 262144u + n * 256u + lane * 2u;
const device T* se = s_r + size_t(expert) * 32768u; const device T* be = b_r + size_t(expert) * 32768u;
uint first = slot, second = slot, part = 0u; bool two = false;
#if LEAN_TWO
{
  uint count = 0u, next = 0xFFFFu, last = 0u;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < uint(W) / 4u; ++i) {
    const uint j = i * 32u + lane; const bool same = ids[j] == expert;
    count += uint(same && j < slot); next = min(next, same && j > slot ? j : 0xFFFFu); last = max(last, same && j < slot ? j : 0u);
  }
  part = simd_sum(count) & 1u;
  if (part != 0u) { first = simd_max(last); two = true; } else { second = simd_min(next); two = second != 0xFFFFu; }
  if (two) two = all((*(const device uint2*)(wild + (first >> 3u) * 8u) | *(const device uint2*)(wild + (second >> 3u) * 8u)) == 0u);
}
#endif
lean_pairs(pairs, marks, se, be, expert, n, lane, two ? part : 0u, two ? part + 1u : 2u, held);
float s;
if (two) {
  #if LEAN_TWO
  const device uint* xa = (const device uint*)(x + (first >> 3u) * 2048u) + lane * 8u; const device uint* xb = (const device uint*)(x + (second >> 3u) * 2048u) + lane * 8u;
  const device uint* own = codes + part * 1024u;
  float ga[4] = {}, gb[4] = {}, ua[4] = {}, ub[4] = {};
  #pragma clang loop unroll(disable)
  for (uint b = 0u; b < 4u; ++b) {
    uint2 g[4], u[4]; lean_codes(own + b * 64u, g, u);
    const uint at = 4u * (b * 8u + (lane >> 2u)) + 2u * part;
    const uint4 pg = held[at], pu = held[at + 1u];
    bfloat va[16], vb[16];
    const float sa = lean_row(xa + b * 256u, va), sb = lean_row(xb + b * 256u, vb);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 4u; ++r) {
      ga[r] += lean_dot(g[r], va, pg[r], sa); gb[r] += lean_dot(g[r], vb, pg[r], sb);
      ua[r] += lean_dot(u[r], va, pu[r], sa); ub[r] += lean_dot(u[r], vb, pu[r], sb);
    }
  }
  const float v[16] = {ga[0], ga[1], ga[2], ga[3], gb[0], gb[1], gb[2], gb[3], ua[0], ua[1], ua[2], ua[3], ub[0], ub[1], ub[2], ub[3]};
  s = qwen4_lane_sum<16>(v, lane);
  #endif
} else {
  const device uint* xw = (const device uint*)(x + row * 2048u) + lane * 8u;
  float gate[8] = {}, up[8] = {};
  #if LEAN_AHEAD
  uint2 gn[8], un[8]; lean_codes(codes, gn, un); lean_codes(codes + 1024u, gn + 4, un + 4);
  #endif
  #pragma clang loop unroll(disable)
  for (uint b = 0u; b < 4u; ++b) {
    uint2 g[8], u[8];
    #if LEAN_AHEAD
    // the codes of the step behind this one
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < 8u; ++r) { g[r] = gn[r]; u[r] = un[r]; }
    const device uint* next = codes + min(b + 1u, 3u) * 64u; lean_codes(next, gn, un); lean_codes(next + 1024u, gn + 4, un + 4);
    #else
    lean_codes(codes + b * 64u, g, u); lean_codes(codes + b * 64u + 1024u, g + 4, u + 4);
    #endif
    const uint at = 4u * (b * 8u + (lane >> 2u));
    const uint4 pg[2] = {held[at], held[at + 2u]}, pu[2] = {held[at + 1u], held[at + 3u]};
    bfloat v[16]; const float sum = lean_row(xw + b * 256u, v);
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 8u; ++r) { gate[r] += lean_dot(g[r], v, pg[r >> 2u][r & 3u], sum); up[r] += lean_dot(u[r], v, pu[r >> 2u][r & 3u], sum); }
  }
  const float v[16] = {gate[0], gate[1], gate[2], gate[3], gate[4], gate[5], gate[6], gate[7], up[0], up[1], up[2], up[3], up[4], up[5], up[6], up[7]};
  s = qwen4_lane_sum<16>(v, lane);
  if (any(*(const device uint2*)(wild + row * 8u) != 0u)) {
    // The engine's own operands, four outputs at a time. Lane l ends with output l: gate's eight, then up's.
    #pragma clang loop unroll(disable)
    for (uint i = 0u; i < 2u; ++i) {
      float g4[4] = {}, u4[4] = {};
      const device uint* we = w_r + size_t(expert) * 262144u;
      pair_rows<T, 4, 64, 2, 2048, 4>(x + row * 2048u, we, se, be, we + 131072, se + 16384, be + 16384, int(n + i * 4u), lane, g4, u4);
      const float again[8] = {g4[0], g4[1], g4[2], g4[3], u4[0], u4[1], u4[2], u4[3]};
      const float mine = qwen4_lane_sum<8>(again, lane), other = simd_shuffle_xor(mine, ushort(4));
      if (((lane & 7u) >> 2u) == i) s = (lane < 8u) == ((lane & 7u) < 4u) ? mine : other;
    }
  }
}
const T a = T(s), b = T(simd_shuffle_down(s, ushort(8)));
if (lane < 8u) {
  const T sv = Qwen4SharedSigmoid()(a);
  const T v = a * sv;
  yr[(two ? (lane < 4u ? first : second) * 512u + n + 4u * part + (lane & 3u) : slot * 512u + n + lane)] = v * b;
}
"""#
}
