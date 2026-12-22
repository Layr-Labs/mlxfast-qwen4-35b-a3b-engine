// Copyright © 2026 Eigen Labs.
//
// akki-rock05 (b7f4e9c0), products fed from registers. The settled-product principle comes from the record line.
// Keep q157's factors, reduction tree and repair passes. Two 16-column calls accumulate exactly the group
// of products charged by a 32-column step. Four calls need the mass of all 64 columns in rowsSource.
// Check FP32 accumulation and rounding at load. Unexpected tile placement leaves every output open.
// DARKBLOOM_QWEN4_SETTLED_FED defaults to 32,32w. Use 0 for none. Only explicit 64 or 64w tries a full group.
// Wide tiles cover two blocks of 16 rows at W=128.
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

  private static let forms: [String] = {
   let raw: String = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_FED"] ?? "32,32w"
   let names: [Substring] = raw.lowercased().split { $0 == "," || $0 == " " }
   return names.map(String.init).filter { ["32", "64", "32w", "64w"].contains($0) }
  }()
  static func wanted(_ w: Int) -> [Fed] {
   forms.map { Fed(full: $0.hasPrefix("64"), wide: $0.hasSuffix("w")) }.filter { !$0.wide || w == 128 }
  }
  var adds: Bool { full ? adds64 : adds32 }
 }

 private static let adds32: Bool = adding(32)
 private static let adds64: Bool = adding(64)

 /// Rows of four kinds, every output against its exact sum: few bits, where every sum fits and has to be exact; two values other than 0, where one
 /// rounding is left in any order and has to be to nearest; sizes over 2^3 and over 2^20, which have to keep to the charge of the rows pass. The kernel
 /// fills and reads the registers by `kx` and `ry`, so another placement fails here too.
 private static func adding(_ columns: Int) -> Bool {
  let tiles: Int = 64, rows: Int = 16 * tiles, outputs: Int = 32 * tiles
  let fine: Bool = (try? withError { fault -> Bool in
   let test: MLXFast.MLXFastKernel = MLXFast.metalKernel(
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
    let one: Int = next(columns), other: Int = (one + 1 + next(columns - 1)) % columns
    for c in 0 ..< columns {
     switch m % 4 {
     case 0: x[m * columns + c] = value(4, next(3))
     case 1: x[m * columns + c] = c == one ? value(128, 0) : (c == other ? value(128, 14 + next(18)) : 0)
     default: x[m * columns + c] = value(128, next(m % 4 == 2 ? 4 : 21))
     }
    }
   }
   let left: MLXArray = MLXArray(x, [rows, columns]).asType(.bfloat16)
   let right: MLXArray = MLXArray(code, [outputs, columns])
   let out: [MLXArray] = test(
    [left, right], template: [("D", columns)],
    grid: (32 * tiles, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[rows * 32]], outputDTypes: [.float32])
   guard out.count == 1 else { return false }
   try checkedEval(out)
   try fault.check()
   let made: [Float] = out[0].asArray(Float.self)
   var telling = 0, rounded = 0
   for m in 0 ..< rows {
    var mass: Float = 0, lost = 0
    for c in 0 ..< columns { mass += abs(x[m * columns + c]) }
    let half: Int = Int((mass * 128.125).bitPattern >> 23)      // as in `rowsSource`
    for c in 0 ..< columns where x[m * columns + c] != 0 {
     let bits: UInt32 = x[m * columns + c].bitPattern & 0x7fff_ffff
     let mantissa: Int = Int((bits >> 16) & 127) | 128
     let low: Int = Int(bits >> 23) + mantissa.trailingZeroBitCount
     lost += (low + 16 < half ? 1 : 0) + (low + 17 < half ? 1 : 0)
    }
    let charge: Double = Double(lost) * exp2(Double(half - 127 - 24))
    if m % 4 == 0, lost != 0 { return false }
    for n in 0 ..< 32 {
     var sum = 0.0
     let start: Int = (m / 16 * 32 + n) * columns
     for c in 0 ..< columns { sum += Double(x[m * columns + c]) * Double(code[start + c]) }
     let v: Float = made[m * 32 + n]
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

 // Use the incumbent's factor product, placement checks, residual and mask for each 16-row block.
 private static let fedClosing: String = {
  guard let from: String.Index = productSource.range(of: "// row factors x column factors")?.lowerBound else { return "#error closing" }
  var closing: String = String(productSource[from...])
  let changes: [(String, String)] = [
   ("mt * 16u", "tile * 16u"), ("+ mt * uint(16 * Factors)", "+ tile * uint(16 * Factors)"),
   ("size[c]", "size[4u * r + c]"), ("bool alike = all(", "bool alike = placed && all("),
   ("(0x1p-24f * (1.0f + 0x1p-10f))", "(0x1p-24f * (1.0f + 0x1p-10f) * SHRINK)"),
   ("BOTH(c)", "FIRST_(4u * r + c)"),
  ]
  for (old, new) in changes {
   guard closing.contains(old) else { return "#error closing" }
   closing = closing.replacingOccurrences(of: old, with: new)
  }
  return closing
 }()

 static let fedSource: String = """
const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
const uint mt = threadgroup_position_in_grid.x * uint(TILES) + own % uint(TILES);
const uint nt = uint(NT0) + threadgroup_position_in_grid.y * uint(SIDE) + own / uint(TILES);
if (SIDE > 1 && mt >= uint(BLOCKS)) return;
constexpr uint C = 4u * uint(RT), G = uint(K / 64);      // a lane holds C vectors of four outputs, four of each block of 16 rows
constexpr int Factors = SETS * K / 64 / JOIN;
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
#if REGISTERS
float4 ev_[C], first_[C];
#define EVEN(c) ev_[c]
#define FIRST_(c) first_[c]
#else
threadgroup float4 hold_[2 * C * 32 * TILES * SIDE];
threadgroup float4* hold = hold_ + own * (2u * C * 32u) + lane;
#define EVEN(c) hold[(p / 2u * C + uint(c)) * 32u]
#define FIRST_(c) hold[uint(c) * 32u]
#endif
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
      if (STEPS) size[c] += LARGEST(tot[c]);
    }
    ZERO
    #endif
    FEED(2u) FEED(3u)
    ALLC {
      tot[c] = fma(GM(c), bp[SC(c)], fma(DOT(c), s[SC(c)], tot[c]));
      size[c] = fma(LARGEST(tot[c]), STEPS ? 2.0f : 3.0f, size[c]);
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
\(fedClosing)
}
"""
}
