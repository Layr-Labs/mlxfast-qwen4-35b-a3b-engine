// Copyright © 2026 Eigen Labs.
//
// The settled product of `Qwen4ExpSettledQ8` with both operands of the matrix units in registers instead of in memory. Tables, layout, scaled
// steps, tree and closing are those of `productSource`; the units get the same products in calls of 16 columns that add into one result.
//
// The bound. A result's roundings are charged by the values of x below the largest spacing that sums of its products can have, in any order
// (`cost` in `rowsSource`), so what counts is which products end in one result, not how many calls bring them:
//   32 columns a scaled step: two calls, the products of the served form, its bound as it is;
//   64 columns: four calls, so the mass is that of all 64 (`FULL` there). A group then has two fused steps, r = s d + tot and
//   tot' = (b + 128 s) sum x + r: `size` takes 2 |tot'|, and the row factor's 2 |sum x| |b + 128 s| pays for r and for b + 128 s itself.
// It assumes that a call that accumulates adds in FP32, rounds to nearest and puts its values where `kx` and `ry` say. `adds` measures that at
// load, and every tile asks the units for the places and leaves all its outputs open if one differs.
//
// `Qwen4ExpSettledQ8.prepare` tries the forms of `Fed.wanted` in turn. One serves if every layer has the served bits with it, if it is at least
// 3 % faster than what serves, all passes included, and if the same comparison catches it with its bound taken away.
// `DARKBLOOM_QWEN4_SETTLED_FED`: `0`: none; else the forms to try, such as `32,64w`: 32 or 64 columns a step, `w`: tiles of 32 rows (128 rows only).
// By default none: no gain is known on an M5 Max. With 64 columns a wrong mass in the 64-column charge would be too rare to show in the comparisons at load.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension Qwen4ExpSettledQ8 {
	struct Fed {
		let full: Bool, wide: Bool
		/// Load only: next to no bound, which the comparison with the served form has to notice.
		var blind = false
		var label: String { "_fed" + (full ? "64" : "32") + (wide ? "w" : "") + (blind ? "_blind" : "") }
		var defines: String { "#define FULL \(full ? 1 : 0)\n#define RT \(wide ? 2 : 1)\n#define SHRINK \(blind ? "1e-4f" : "1.0f")\n" }

		private static let forms = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_FED"] ?? "0").lowercased()
			.split { $0 == "," || $0 == " " }.map(String.init).filter { ["32", "64", "32w", "64w"].contains($0) }
		/// The forms for a projection and a width: the input, and the outputs of the GDN and the attention.
		static func wanted(_ shape: Shape, _ w: Int) -> [Fed] {
			guard w != small, shape.name == input.name || shape.name == output.name else { return [] }
			return forms.map { Fed(full: $0.hasPrefix("64"), wide: $0.hasSuffix("w")) }.filter { (!$0.wide || w == 128) && ($0.full ? adds64 : adds32) }
		}
	}

	private static let adds32 = adding(32), adds64 = adding(64)

	/// Rows of four kinds, every output against its exact sum: few bits, where every sum fits and has to be exact; two values other than 0, where one
	/// rounding is left in any order and has to be to nearest; sizes over 2^3 and over 2^20, which have to keep to the charge of the rows pass. The kernel
	/// fills and reads the registers by `kx` and `ry`, so another placement fails here too.
	private static func adding(_ columns: Int) -> Bool {
		let tiles = 64, rows = 16 * tiles, outputs = 32 * tiles
		let fine = (try? withError { fault -> Bool in
			let test = MLXFast.metalKernel(
				name: "qwen4_settled_fed_adds", inputNames: ["x", "w"], outputNames: ["values"], source: """
const uint lane = thread_index_in_simdgroup, t = threadgroup_position_in_grid.x;
constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
auto a = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
auto b = op.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
const uint kx = 4u * ((lane & 1u) | ((lane >> 2u) & 2u)), ry = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
#define EVERY(i, n) _Pragma("clang loop unroll(full)") for (uint i = 0; i < n; ++i)
EVERY(i, 16u) d[i] = 0.0f;
for (uint q = 0; q < uint(D / 16); ++q) {
  EVERY(i, 8u) a[i] = x[(t * 16u + ry + 8u * (i >> 2u)) * uint(D) + q * 16u + kx + (i & 3u)];
  EVERY(i, 16u) b[i] = int8_t(w[(t * 32u + ry + 8u * (i >> 2u)) * uint(D) + q * 16u + kx + (i & 3u)]);
  op.run(a, b, d);
}
EVERY(i, 16u) values[(t * 16u + ry + 8u * ((i >> 2u) & 1u)) * 32u + kx + 16u * (i >> 3u) + (i & 3u)] = d[i];
""", header: matrixHeader, ensureRowContiguous: true)
			var seed: UInt32 = 83
			func next(_ n: Int) -> Int { seed = seed &* 1_664_525 &+ 1_013_904_223; return Int(seed >> 8) % n }
			var x = [Float](repeating: 0, count: rows * columns), code = [Int8](repeating: 0, count: outputs * columns)
			for i in code.indices { code[i] = Int8(next(256) - 128) }
			for m in 0 ..< rows {
				func value(_ bits: Int, _ low: Int) -> Float { Float((next(2) == 0 ? 1 : -1) * (bits + next(bits))) * exp2(Float(-low)) }
				let one = next(columns), other = (one + 1 + next(columns - 1)) % columns
				for c in 0 ..< columns {
					switch m % 4 {
					case 0: x[m * columns + c] = value(4, next(3))
					case 1: x[m * columns + c] = c == one ? value(128, 0) : (c == other ? value(128, 14 + next(18)) : 0)
					default: x[m * columns + c] = value(128, next(m % 4 == 2 ? 4 : 21))
					}
				}
			}
			let out = test(
				[MLXArray(x, [rows, columns]).asType(.bfloat16), MLXArray(code, [outputs, columns])], template: [("D", columns)],
				grid: (32 * tiles, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[rows * 32]], outputDTypes: [.float32])
			guard out.count == 1 else { return false }
			try checkedEval(out)
			try fault.check()
			let made = out[0].asArray(Float.self)
			var telling = 0, rounded = 0
			for m in 0 ..< rows {
				var mass: Float = 0, lost = 0
				for c in 0 ..< columns { mass += abs(x[m * columns + c]) }
				let half = Int((mass * 128.125).bitPattern >> 23)      // as in `rowsSource`
				for c in 0 ..< columns where x[m * columns + c] != 0 {
					let bits = x[m * columns + c].bitPattern & 0x7fff_ffff, low = Int(bits >> 23) + Int((bits >> 16) & 127 | 128).trailingZeroBitCount
					lost += (low + 16 < half ? 1 : 0) + (low + 17 < half ? 1 : 0)
				}
				let charge = Double(lost) * exp2(Double(half - 127 - 24))
				if m % 4 == 0, lost != 0 { return false }
				for n in 0 ..< 32 {
					var sum = 0.0
					for c in 0 ..< columns { sum += Double(x[m * columns + c]) * Double(code[(m / 16 * 32 + n) * columns + c]) }
					let v = made[m * 32 + n]
					guard abs(Double(v) - sum) <= charge else { return false }
					if m % 4 == 1 {
						guard v == Float(sum) else { return false }
						if abs(Double(v)) > abs(sum) { telling += 1 }      // cutting off would show here
					}
					if Double(v) != sum { rounded += 1 }
				}
			}
			return telling > rows && rounded > rows * 8
		}) ?? false
		FileHandle.standardError.write(Data("[qwen4-settled-q8] sums of \(columns) from registers: \(fine ? "exact where they fit, to nearest, within the bound" : "not as the bound needs them")\n".utf8))
		return fine
	}

	/// The closing of `productSource` for each block of 16 rows of a tile.
	private static func fedClosing(_ local: Bool) -> String {
		let text = productSource(local), mark = "// row factors x column factors"
		guard let from = text.range(of: mark) else { return "#error closing" }
		var closing = String(text[from.lowerBound...])
		for (old, new) in [
			("mt * 16u", "tile * 16u"), ("+ mt * uint(16 * Factors)", "+ tile * uint(16 * Factors)"), ("size[c]", "size[4u * r + c]"), ("bool alike = all(", "bool alike = placed && all("),
			("(0x1p-24f * (1.0f + 0x1p-10f))", "(0x1p-24f * (1.0f + 0x1p-10f) * SHRINK)"),
			(local ? "= first[c];" : "= hold[c * 32u];", "= FIRST_(4u * r + c);"),
		] {
			guard closing.contains(old) else { return "#error closing" }
			closing = closing.replacingOccurrences(of: old, with: new)
		}
		return closing
	}

	/// RT: blocks of 16 rows a tile. FULL: 64 columns a scaled step.
	static func fedSource(_ local: Bool) -> String {
		let nodes = local ? "float4 ev_[C], first_[C];\n#define EVEN(c) ev_[c]\n#define FIRST_(c) first_[c]" : """
threadgroup float4 hold_[2 * C * 32 * TILES];
threadgroup float4* hold = hold_ + own * (2u * C * 32u) + lane;
#define EVEN(c) hold[(p / 2u * C + uint(c)) * 32u]
#define FIRST_(c) hold[uint(c) * 32u]
"""
		return """
const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
const uint mt = threadgroup_position_in_grid.x * uint(TILES) + own, nt = uint(NT0) + threadgroup_position_in_grid.y;
constexpr uint C = 4u * uint(RT), G = uint(K / 64);      // a lane holds C vectors of four outputs, four of each block of 16 rows
constexpr int Factors = K / 16 / JOIN;
constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
auto a = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
auto b = op.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
#if RT == 2
auto d2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
#endif
#define FULLY _Pragma("clang loop unroll(full)")
#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
#define FOURTH(from) float4(from[4 * (c & 3)], from[4 * (c & 3) + 1], from[4 * (c & 3) + 2], from[4 * (c & 3) + 3])
#if RT == 2
#define DOT(c) (c < 4 ? FOURTH(d) : FOURTH(d2))
#else
#define DOT(c) FOURTH(d)
#endif
#define EACH FULLY for (uint c = 0; c < 4u; ++c)
#define ALLC FULLY for (short c = 0; c < short(C); ++c)
#define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
// Where the units want a lane's values: columns kx ... kx + 3 of a call's 16; rows (left) and outputs (right) ry, ry + 8, ... Checked at the end.
const ushort kq = ushort((lane & 1u) | ((lane >> 2u) & 2u)), kx = kq * 4, ry = ushort(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
ushort ni[4], mi[4];
float size[C];
\(nodes)
EACH {
  const auto at = d.get_multidimensional_index(uint16_t(4 * c));
  ni[c] = ushort(at[0]);
  mi[c] = ushort(at[1]);
}
ALLC size[c] = 0.0f;
#define LEFT(block) { const device bfloat* from = xp + (block) * 1024u + (q >> 1u) * 512u + (q & 1u) * 16u + kx + uint(ry) * 32u; \\
  v0 = *(const device bfloat4*)from; v1 = *(const device bfloat4*)(from + 256u); }
#define FEED(q0) { const uint q = (q0); bfloat4 v0, v1; CODES \\
  LEFT(xb) FULLY for (short j = 0; j < 4; ++j) { a[j] = v0[j]; a[4 + j] = v1[j]; } \\
  op.run(a, b, d); SECOND }
#define CODES { const device int8_t* from = cs + wb * 2048u + (q >> 1u) * 1024u + (q & 1u) * 16u + kx + uint(ry) * 32u; \\
  FULLY for (short i = 0; i < 4; ++i) { const char4 k = *(const device char4*)(from + i * 256); FULLY for (short j = 0; j < 4; ++j) b[4 * i + j] = k[j]; } }
#if RT == 2
#define SECOND LEFT(xb + G) FULLY for (short j = 0; j < 4; ++j) { a[j] = v0[j]; a[4 + j] = v1[j]; } op.run(a, b, d2);
#define ZERO FULLY for (short i = 0; i < 16; ++i) { d[i] = 0.0f; d2[i] = 0.0f; }
#else
#define SECOND
#define ZERO FULLY for (short i = 0; i < 16; ++i) d[i] = 0.0f;
#endif
_Pragma("clang loop unroll(disable)")
for (uint p = 0; p < 4u; ++p) {
  float4 tot[C];
  ALLC tot[c] = 0.0f;
  _Pragma("clang loop unroll(disable)")
  for (uint i = 0; i < G / 4u; ++i) {
    const uint g = 4u * i + p, xb = mt * uint(RT) * G + g, wb = nt * G + g;
    float4 s[2], bp[2];
    float gm[2 * RT];
    FULLY for (short h = 0; h < 2; ++h) {
      const device bfloat* cf = co + wb * 64u + ni[2 * h];
      s[h] = float4(*(const device bfloat4*)cf);
      bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
    }
    FULLY for (short h = 0; h < 2 * RT; ++h) gm[h] = gx[(xb + uint(h >> 1) * G) * 16u + mi[h & 1]];
    #define GM(c) gm[((c) >> 2) * 2 + ((c) & 1)]
    #define SC(c) (((c) >> 1) & 1)
    ZERO
    FEED(0u) FEED(1u)
    #if !FULL
    ALLC {
      tot[c] = fma(DOT(c), s[SC(c)], tot[c]);
      size[c] += LARGEST(tot[c]);
    }
    ZERO
    #endif
    FEED(2u) FEED(3u)
    ALLC {
      tot[c] = fma(GM(c), bp[SC(c)], fma(DOT(c), s[SC(c)], tot[c]));
      size[c] = fma(LARGEST(tot[c]), 2.0f, size[c]);
    }
  }
  ALLC size[c] += LARGEST(tot[c]);
  // Levels 4 and 5 of the tree: nodes 0 + 1, nodes 2 + 3, then both.
  if ((p & 1u) == 0u) {
    ALLC EVEN(c) = tot[c];
  } else {
    ALLC {
      const float4 l = EVEN(c) + tot[c];
      size[c] += 2.0f * LARGEST(l);
      if (p == 1u) FIRST_(c) = l; else FIRST_(c) += l;
    }
  }
}
// The operands' places, asked of the units.
bool placed = true;
FULLY for (uint16_t i = 0; i < 8; ++i) { const auto at = a.get_multidimensional_index(i); placed = placed && uint(at[0]) == uint(kx + (i & 3)) && uint(at[1]) == uint(ry + 8 * (i >> 2)); }
FULLY for (uint16_t i = 0; i < 16; ++i) { const auto at = b.get_multidimensional_index(i); placed = placed && uint(at[0]) == uint(kx + (i & 3)) && uint(at[1]) == uint(ry + 8 * (i >> 2)); }
FULLY for (uint r = 0; r < uint(RT); ++r) {
const uint tile = mt * uint(RT) + r;
\(fedClosing(local))
}
"""
	}
}
