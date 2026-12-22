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
// The original operands are the packets' own: x, x / 16, x / 256, x / 4096, made once by `prep`, times c, 16 c, 256 c, 4096 c, the nibbles as they lie in the weight
// words. Each product is x c before anything is added. As FP16 the codes are 0 or 1 ... 61440, and where nothing is marked the others are 0 or at least
// 2^-71 as bf16: no subnormal number goes into the matrix units there.
//
// Only on clean pairs we can instead use half bit patterns c and 16 c, with x prepared at 2^24 and 2^20 respectively. The left input stays normal
// for tame nonzero x. The right input is subnormal for every nonzero code, so require a separate check of the actual serving launches (halvesFault).
//
// Left to the machine, and measured at load: that a sum which fits is exact, and where the sixteen columns and rows lie in the registers, by the served
// launch itself with accumulators that count wrong sums (`machineFault`); that both texts join the scaled sum to the bias alike, on `tellingInputs`; then
// whole fronts, every output, bit for bit on every layer. A NaN has to stand where the packets have one; its payload is not compared. The weights are the
// prompt's gate/up panels: no second copy of them is kept, and there is no replay without them.
//
// The two-copy loop above (884e26d1) stays intact. DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY=0 disables both forms.
//
// Bounded replay by akki-rock05 (866a0458). Every dot comes from the matrix. Prep charges the dots that may round,
// then the tile reforms only those gate or up values whose BF16 bits the bound cannot settle. This assumes exact
// fitting dots and at most one spacing per matrix addition. The load checks sample both assumptions.
// For M = 15 max(P, N) and eps = 2^-23, each of n products finer than eps M can pay for one rounding per spacing.
// Summing the spacings gives 2 n eps M on the matrix and n eps M in the shader. Counting all 15 additions instead
// caps their combined charge at 22.5 eps M. Include both possible affine roundings, subsequent lane and pair adds,
// then the final tree using its actual partials. Unsafe inputs force a full redo. All-fit inputs bypass the test.
// Bounded prep replaces marks with err f32 [W, 2]. The final tile argument top u32 [256, 1024] packs two BF16 maxima.
//
// S = 8 W slots, slot = 8 token + rank.
//   route:  ids u32 [W, 8] -> frags u32 [F, 3]: expert, first place, rows 1 ... 16; list u32 [S]: slot by place; frag_count u32 [1]
//   prep:   x bf16 [1, W, 2048] -> xs, sums: as the packets' prep writes them; marks u32 [W, 4]: a bit for each step and lane
//   tiles:  xs, sums, marks, panel, coef, frags, list, frag_count -> y bf16 [S, 512]
import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpReplayFront {
 typealias Launch = MLXFast.MLXFastKernel.Launch

 static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_REPLAY")
 static let cleanHalves = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_CLEAN_HALVES")
 static let indexRoll = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_INDEX_ROLL")
 static let widths = [104, 128]
 /// Layers that keep the front beside it (Meganpark980320's `5679e77a`, item 84). Layer 0's activations span so many powers of two that 6 % of its
 /// sums of sixteen fail `prep`'s test, and the shader forms those itself: measured there, its `tiles` took 1.12 ms at 128 rows, the other layers' 0.36.
 /// `DARKBLOOM_QWEN4_REPLAY_SKIPS`: their numbers, "0" by default; "none": none.
 static let skips = Set((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_SKIPS"] ?? "0").split(separator: ",")
  .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })

 /// `1`: both widths; `104`, `128`: that width. Off by default: on our M5 Max the loop above took 0.2 ms less a decode.
 static func settled(rows: Int) -> Bool {
  guard widths.contains(rows) else { return false }
  if let value: String = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_SETTLED"]?
   .trimmingCharacters(in: .whitespacesAndNewlines) {
   return value == "1" || value == String(rows)
  }
  // iwantaname21 (2ff96666): request bounded replay through this tree's normal checks and two-copy retry.
  return Qwen4ExpKernelChoice.fixed("routed front replay settled \(rows)") ?? false
 }

 // iwantaname21 (98495755), over their 28eeea71. Reuse checked banks across widths.
 static let smallWidths: Set<Int> = Set((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_PAIRS_20"] ?? "104,128")
  .split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })

 // MARK: Banks

 /// One layer's weights: the prompt's gate/up panels and the front's scale and bias table.
 struct Bank {
  let panel: MLXArray  // [256][32 stripes of 16 gate and 16 up rows][32 groups of 64 columns][288]
  let coef: MLXArray  // `Qwen4ExpAccelFront.Table.coef`
  let top: MLXArray?
  var small: Small?
 }

 /// A layer's gate and up scales and biases, 20 bits a pair, in the order of use.
 struct Small {
  let pairs: MLXArray  // u32 [experts][32 blocks of 16 outputs][4 SIMD groups][32 lanes x 4 low words, 32 high words]
  let keys: MLXArray  // u32 [40]: 32 pairs of exponents, then a bit for each expert that is read from `coef`
  let full: [Int]  // those experts
  static let bytesPerExpert: Int = 32 * 4 * 160 * 4

  /// nil when a pair comes back as another one, or a launch fails.
  static func make(_ s: MLXArray, _ b: MLXArray) throws -> Small? {
   guard s.ndim == 3, s.dtype == .bfloat16, b.dtype == .bfloat16, b.shape == s.shape, s.dim(1) == 1024, s.dim(2) == 32, s.dim(0) <= 256 else { return nil }
   let experts: Int = s.dim(0)
   let exponent: MLXArray = MLXArray(UInt16(255))
   let es: MLXArray = (s.view(dtype: .uint16) >> MLXArray(UInt16(7))) & exponent
   let eb: MLXArray = (b.view(dtype: .uint16) >> MLXArray(UInt16(7))) & exponent
   let both: MLXArray = (es.asType(.int32) * 256 + eb.asType(.int32)).flattened()
   let counts: MLXArray = MLXArray.zeros([65_536], dtype: .int32).at[both].add(MLXArray(Int32(1)))
   try checkedEval(counts)
   let number: [Int32] = counts.asArray(Int32.self)
   let present: [Int] = number.indices.filter { number[$0] > 0 }
   let common: ArraySlice<Int> = present.sorted { number[$0] == number[$1] ? $0 < $1 : number[$0] > number[$1] }.prefix(32)
   var keys = [UInt32](repeating: 0x8000_0000, count: 32) + [UInt32](repeating: 0, count: 8)
   for (i, pair) in common.enumerated() {
    keys[i] |= UInt32(pair >> 8) << 7
    keys[i] |= UInt32(pair & 255) << 23
   }
   func launch(_ kernel: MLXFast.MLXFastKernel, _ inputs: [MLXArray], _ shapes: [[Int]]) -> [MLXArray] {
    kernel(
     inputs, grid: (32, 128, experts), threadGroup: (32, 1, 1), outputShapes: shapes,
     outputDTypes: [DType](repeating: .uint32, count: shapes.count), initValue: 0xFFFF)
   }
   let packed: [MLXArray] = launch(packKernel, [s, b, MLXArray(keys)], [[experts * 128 * 160], [experts, 128]])
   guard packed.count == 2 else { return nil }
   let outside: MLXArray = packed[1].max(axis: 1)
   try checkedEval([packed[0], outside])
   let full: [Int] = outside.asArray(UInt32.self).enumerated().filter { $0.element != 0 }.map { $0.offset }
   for e in full { keys[32 + e / 32] |= UInt32(1) << UInt32(e % 32) }
   let final: MLXArray = MLXArray(keys)
   guard let wrong: MLXArray = launch(unpackKernel, [s, b, packed[0], final], [[experts, 128]]).first?.max() else { return nil }
   try checkedEval([wrong, final])
   return wrong.item(UInt32.self) == 0 ? Small(pairs: packed[0], keys: final, full: full) : nil
  }
 }

 struct Banks {
  let packed: Bool
  let tables: Qwen4ExpAccelFront.Tables  // holds the sources, so that an identity stays its own
  private let entries: [Qwen4ExpWideWindow.MatrixBank.Key: Bank]

  func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Bank? {
   guard tables.lookup(w, s, b) != nil, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b) else { return nil }
   return entries[id]
  }

  /// nil without a panel for every layer in the plain layout, or when one code, scale or bias differs from the layer's own.
  static func make(
   _ banks: [[MLXArray]], panels: [Qwen4ExpPrefillMoEAhead.Panel?], tables: Qwen4ExpAccelFront.Tables,
   settled: Bool, reuse: Banks?, packed: Bool
  ) throws -> Banks? {
   guard !banks.isEmpty, banks.count == panels.count else { return nil }
   if packed, reuse?.packed != true {
    let cap: Int = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
    let needed: Int = (banks.count + 8) * 256 * Small.bytesPerExpert
    guard Memory.activeMemory + needed + min(25 << 30, cap / 3) < cap else { return nil }
   }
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
     // Same model, other width. The maxima depend only on the source weights.
     if let cached: MLXArray = reuse?.entries[id]?.top {
      top = cached
     } else {
      guard let made: MLXArray = topOf(bank[10], bank[11], rows: 256 * 1024) else { return nil }
      try checkedEval(made)
      top = made
     }
    }
    var small: Small?
    if packed {
     if let known: Small = reuse?.lookup(bank[9], bank[10], bank[11])?.small {
      small = known
     } else {
      guard reuse?.packed != true else { return nil }
      small = try Small.make(bank[10], bank[11])
     }
     guard small != nil else { return nil }
    }
    entries[id] = Bank(panel: panel.data, coef: table.coef, top: top, small: small)
   }
   return Banks(packed: packed, tables: tables, entries: entries)
  }
 }

 // MARK: One width

 struct Plan {
  let rows: Int
  let settled: Bool
  var everything = false  // Force every output through the packet path at load.
  let route, prep, tiles: Launch
  let cleanHalves: Bool
  let tileText, suffix: String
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
   if banks.packed {
    guard let small: Small = bank.small else { return nil }
    return tiles(scaled + [bank.panel, bank.coef, small.pairs, small.keys, frags, list, count]).first
   }
   guard settled else { return tiles([scaled[0], scaled[1], scaled[2], bank.panel, bank.coef, frags, list, count]).first }
   guard let top: MLXArray = bank.top else { return nil }
   let err: MLXArray = everything ? MLXArray([Float](repeating: .infinity, count: 2 * rows), [rows, 2]) : scaled[2]
   return tiles([scaled[0], scaled[1], err, bank.panel, bank.coef, frags, list, count, top]).first
  }
 }

 /// `filled`, for the comparison at load: every output holds a value of its own before the launch writes, 0 for route and prep and -2^30 for y. What a
 /// launch leaves out cannot pass as what an earlier one left in the same memory.
 /// `halves` and the index roll belong to the two-copy loop. The bounded form (`settled`) has texts of its own.
 static func makePlan(
  rows w: Int, banks: Banks, settled: Bool, halves: Bool, filled: Bool = false, zeroOnce: Bool = false
 ) -> Plan? {
  let small: Bool = halves && !settled
  guard enabled, widths.contains(w), !zeroOnce || !settled,
   !banks.packed || (!halves && !settled && !zeroOnce),
   let base: String = tileText(rows: w, halves: small, roll: banks.packed ? false : indexRoll),
   let once: String = zeroOnce || banks.packed ? zeroOnceText(base) : base,
   let text: String = banks.packed ? changed(once, smallChanges) : once
  else { return nil }
  let operands: String = (indexRoll ? "_roll" : "") + (small ? "_small_\(w)" : "")
  let suffix: String = banks.packed ? "_20" : operands + (zeroOnce ? "_zero_once" : "")
  let prep: MLXFast.MLXFastKernel
  let tiles: MLXFast.MLXFastKernel
  if banks.packed {
   let store: String = "bfloat4(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f))"
   guard let source: String = changed(prepSource, [(store, "replay_numbers(v)")]),
    let packedTiles: MLXFast.MLXFastKernel = makePackedTiles("qwen4_replay_front_tiles_20", text)
   else { return nil }
   prep = MLXFast.metalKernel(
    name: "qwen4_replay_front_prep_20", inputNames: ["x"], outputNames: ["xs", "sums", "marks"],
    source: source, header: plainHeader + numbers, ensureRowContiguous: true)
   tiles = packedTiles
  } else if settled {
   prep = settledPrepKernel
   tiles = settledTilesKernel
  } else {
   if small {
    guard let source = smallPrep(rows: w) else { return nil }
    prep = makePrep("qwen4_replay_front_prep_small_\(w)", source)
   } else {
    prep = prepKernel
   }
   tiles = suffix.isEmpty ? tilesKernel : makeTiles("qwen4_replay_front_tiles" + suffix, text)
  }
  let s = 8 * w, frags = mostFragments(w)
  let columns: Int = settled ? 2 : 4
  let dtype: DType = settled ? .float32 : .uint32
  let scaled: [Int] = [small ? 2 * w : w, 2048]
  return Plan(
   rows: w, settled: settled,
   route: routeKernel.prepare(
    template: [("W", w)], grid: (256, 1, 1), threadGroup: (256, 1, 1),
    outputShapes: [[frags, 3], [s], [1]], outputDTypes: [.uint32, .uint32, .uint32], initValue: filled ? 0 : nil),
   prep: prep.prepare(
    grid: (128, w, 1), threadGroup: (128, 1, 1),
    outputShapes: [scaled, [w, 128], [w, columns]], outputDTypes: [.bfloat16, .float32, dtype], initValue: filled ? 0 : nil),
   tiles: tilesLaunch(tiles, rows: w, filled: filled),
   cleanHalves: small, tileText: text, suffix: suffix,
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

 // Meganpark980320 (item 94) in iwantaname21's 98495755. Only the packed
 // candidate uses these factors. Check every BF16 x code x position below.
 /// The numbers of four neighbouring columns: the packets' own, then two of them times 256. What a tiny number loses there it loses here.
 static let numbers: String = """
inline bfloat4 replay_numbers(float4 v) {
  const bfloat4 z = bfloat4(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f));
  return bfloat4(float4(z) * float4(1.0f, 1.0f, 256.0f, 256.0f));
}

"""

 /// The eight codes of a word as c, 16 c, c, 16 c in FP16, without a conversion: under the exponent of 1024 a code n < 1024 is 1024 + n.
 static let codes: String = """
inline half2 replay_code(uint n) { return as_type<half2>(n | 0x64006400u) - 1024.0h; }
struct Codes { half2 a, b, c, d; };                   // columns 0 and 4, 1 and 5, 2 and 6, 3 and 7
inline Codes replay_codes(uint lo) {
  const uint hi = lo >> 8u;
  return {replay_code(lo & 0x000F000Fu), replay_code(lo & 0x00F000F0u), replay_code(hi & 0x000F000Fu), replay_code(hi & 0x00F000F0u)};
}

"""

 /// A lane's block of pairs: four outputs of gate, then of up, scales before biases. q = 16 half + 4 step + block.
 static let unpack: String = """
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
 private static let blockOf: String = """
const uint q = thread_index_in_simdgroup, unit = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
const uint n = (unit >> 2u) * 16u + (q & 3u) * 4u, group = ((q >> 2u) & 3u) * 8u + 2u * (unit & 3u) + (q >> 4u);
ushort4 s[2], b[2];
EACH(g, 2) EACH(j, 4) {
  const uint at = (e * 1024u + g * 512u + n + j) * 32u + group;
  s[g][j] = as_type<ushort>(s_r[at]); b[g][j] = as_type<ushort>(b_r[at]);
}

"""
 private static let packKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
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
 private static let unpackKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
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
    *(device bfloat4*)(xs + at + 4u * h) = bfloat4(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f));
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
 private static func makePrep(_ name: String, _ source: String) -> MLXFast.MLXFastKernel {
  MLXFast.metalKernel(
   name: name, inputNames: ["x"], outputNames: ["xs", "sums", "marks"],
   source: source, header: plainHeader, ensureRowContiguous: true)
 }
 private static let prepKernel = makePrep("qwen4_replay_front_prep", prepSource)

 private static func smallPrep(rows w: Int) -> String? {
  let store = "*(device bfloat4*)(xs + at + 4u * h)"
  let extra = "*(device bfloat4*)(xs + \(w * 2048)u + at + 4u * h) = bfloat4(v * float4(0x1p24f, 0x1p20f, 0x1p24f, 0x1p20f));"
  return changed(prepSource, [(store, extra + "\n  " + store)])
 }

 static let tileHeader = """
  // LIVE: rows a lane holds. 1 for up to 8 rows, 2 for up to 16. A 16 x 16 fragment gives a lane four columns from kx on and rows ry, ry + 8.
  template <int LIVE>
  inline void replay_tile(
      const device bfloat* xs, const device float* sums, const device uint* marks, const device uint* panel, const device ushort* coef,
      const device uint* list, device bfloat* y, threadgroup float4* hold, threadgroup float* spare, uint3 f, uint cb, uint sid, uint lane) {
    const uint e = f.x, own = f.z;
    const uint kx = 4u * ((lane & 1u) + ((lane >> 2) & 2u)), ry = ((lane >> 1) & 3u) + ((lane >> 2) & 4u);
    const uint ic = (e * 32u + (cb >> 1u)) * 2048u + (cb & 1u) * 16u + kx;
    const device uint* codes = panel + ((e * 32u + cb) * 32u + 2u * sid) * 288u + 32u + 4u * lane;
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
        const uint after = min(4u * pair + k + 1u, 15u);  // the next step's codes, into the next pair too
        next = *(const device uint4*)(codes + ((after & 3u) * 8u + (after >> 3u)) * 288u + ((after >> 2u) & 1u) * 128u);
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

 /// Keep the original Metal text when disabled. MARKED is constant in each copy of steps.
 private static func tileText(rows w: Int, halves: Bool, roll: Bool) -> String? {
  var edits: [(String, String)] = []
  if roll {
   // k advances eight K64 blocks. Pair starts relative to codes are 0, 128, 288, 416, then 0 for the unused fetch.
   edits += [
    ("uint4 next =", "uint codeIndex = 0u;\n  uint4 next ="),
    ("auto steps = ", "const uint np = (pair + 1u) & 3u, base = (np >> 1u) * 288u + (np & 1u) * 128u;\n    auto steps = "),
    ("const uint after = min(4u * pair + k + 1u, 15u);", "codeIndex = k == 3u ? base : codeIndex + 2304u;"),
    ("codes + ((after & 3u) * 8u + (after >> 3u)) * 288u + ((after >> 2u) & 1u) * 128u", "codes + codeIndex"),
   ]
  }
  if halves {
   // Keep each nibble in the very same cw register. Relative to the original, n0/n1 shrink by 2^24,
   // n2/n3 by 2^32. Where the four registers run along K, the second xs plane cancels both exactly.
   // On M4 they run along N at fixed K (0,1,8,9 for lane zero). Give all K the same 2^24 gain
   // and restore the remaining factor on N before the affine. No lane exchange or staging.
   let layout = "const bool acrossN = cw.get_multidimensional_index(ushort(0))[0] == cw.get_multidimensional_index(ushort(2))[0];"
   edits += [
    ("auto q = op.", layout + "\n  auto q = op."),
    ("xs + tok[min(", "xs + (MARKED ? 0u : \(w * 2048)u) + tok[min("),
    ("const bfloat4 a = r <", "bfloat4 a = r <"),
    ("EACH(j, 4) ca", "if (!MARKED && acrossN) a.zw *= bfloat(0x1p-8f);\n          EACH(j, 4) ca"),
    ("const uint bit = 2u", "if (!MARKED && acrossN) { EACH(i, 2 * LIVE) d[i].zw *= 0x1p8f; }\n        const uint bit = 2u"),
   ]
   let masks = ["0x000F000Fu", "0x00F000F0u", "0x0F000F00u", "0xF000F000u"]
   for i in masks.indices {
    let whole = "half2(as_type<ushort2>(lo & \(masks[i])))"
    let word = i < 2 ? "lo" : "(lo >> 8u)"
    edits.append((whole, "MARKED ? \(whole) : as_type<half2>(\(word) & \(masks[i % 2]))"))
   }
  }
  return changed(tileHeader, edits)
 }

 // Meganpark980320 (63745842, item 94) via iwantaname21 (c1812df9).
 // Only the absent row of ca is invariant. Edit after clean halves has
 // selected its xs plane, leaving both marked and clean cw conversions intact.
 static let zeroOnceEnabled: Bool = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_ZERO_ONCE"] == "1"  // off until timed

 static func zeroOnceText(_ header: String) -> String? {
  let pairs: String = "_Pragma(\"clang loop unroll(disable)\")\n  for (uint pair = 0; pair < 4u; ++pair)"
  let zero: String = "if (LIVE == 1) EACH(j, 4) ca[4 + j] = bfloat(0);\n  "
  let edits: [(from: String, to: String)] = [
   (pairs, zero + pairs),
   ("EACH(r, 2) {", "EACH(r, LIVE) {"),
   ("a = r < uint(LIVE) ? ", "a = "),
   ("tok[min(r, uint(LIVE) - 1u)]", "tok[r]"),
   (" + kx) : bfloat4(0);", " + kx);"),
  ]
  return changed(header, edits)
 }

 static let tilesSource = """
  // 32 blocks of 16 output columns across, a fragment of up to 16 rows of one expert down.
  threadgroup float4 hold[8 * 32 * 4], spare[4 * 40];
  const uint3 tg = threadgroup_position_in_grid;
  const uint3 f = uint3(frags[3u * tg.y], frags[3u * tg.y + 1u], frags[3u * tg.y + 2u]);  // three words for every row of the grid
  if (tg.y >= frag_count[0]) return;
  if (f.z <= 8u) replay_tile<1>(xs, sums, marks, panel, coef, list, y, hold, (threadgroup float*)spare + 160u * simdgroup_index_in_threadgroup, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
  else replay_tile<2>(xs, sums, marks, panel, coef, list, y, hold, (threadgroup float*)spare + 160u * simdgroup_index_in_threadgroup, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
  """
 private static func makeTiles(_ name: String, _ text: String) -> MLXFast.MLXFastKernel {
  MLXFast.metalKernel(
   name: name, inputNames: ["xs", "sums", "marks", "panel", "coef", "frags", "list", "frag_count"], outputNames: ["y"],
   source: tilesSource, header: matrixHeader + activation + text, ensureRowContiguous: true)
 }
 private static let tilesKernel = makeTiles("qwen4_replay_front_tiles", tileHeader)

 private static func makePackedTiles(_ name: String, _ text: String) -> MLXFast.MLXFastKernel? {
  guard let source: String = changed(tilesSource, smallSource) else { return nil }
  let header: String = matrixHeader + activation + codes + unpack + text
  return MLXFast.metalKernel(
   name: name, inputNames: ["xs", "sums", "marks", "panel", "coef", "pairs", "keys", "frags", "list", "frag_count"],
   outputNames: ["y"], source: source, header: header, ensureRowContiguous: true)
 }

 private static let smallSource: [(from: String, to: String)] = [
  ("hold[8 * 32 * 4], spare[4 * 40];", "hold[4 * 32 * 4], spare[4 * 40]; threadgroup uint4 share[4 * 64];"),
  ("replay_tile<1>(xs, sums, marks, panel, coef, list, y, hold,", "replay_tile<1>(xs, sums, marks, panel, coef, pairs, keys, list, y, hold, share + 64u * simdgroup_index_in_threadgroup,"),
  ("replay_tile<2>(xs, sums, marks, panel, coef, list, y, hold,", "replay_tile<2>(xs, sums, marks, panel, coef, pairs, keys, list, y, hold, share + 64u * simdgroup_index_in_threadgroup,"),
 ]
 /// The tile with `Small`: the pairs from `share`, and `hold` with one place a SIMD group for the sum of its two halves.
 static let smallChanges: [(from: String, to: String)] = [
  ("""
          const uint lo = w[p];                       // nibbles in place, as whole FP16 numbers: c, 16 c, 256 c, 4096 c
          const half2 n0 = half2(as_type<ushort2>(lo & 0x000F000Fu)), n1 = half2(as_type<ushort2>(lo & 0x00F000F0u));
          const half2 n2 = half2(as_type<ushort2>(lo & 0x0F000F00u)), n3 = half2(as_type<ushort2>(lo & 0xF000F000u));
          cw[8 * p + 0] = n0.x; cw[8 * p + 1] = n1.x; cw[8 * p + 2] = n2.x; cw[8 * p + 3] = n3.x;
          cw[8 * p + 4] = n0.y; cw[8 * p + 5] = n1.y; cw[8 * p + 6] = n2.y; cw[8 * p + 7] = n3.y;
""", """
          const Codes n = replay_codes(w[p]);
          cw[8 * p + 0] = n.a.x; cw[8 * p + 1] = n.b.x; cw[8 * p + 2] = n.c.x; cw[8 * p + 3] = n.d.x;
          cw[8 * p + 4] = n.a.y; cw[8 * p + 5] = n.b.y; cw[8 * p + 6] = n.c.y; cw[8 * p + 7] = n.d.y;
"""),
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

 // Each SIMD group owns two consecutive quartets of the packet butterfly. Keep
 // the first pair of each quartet local, then publish one octet per group.
 // The bounded variant needs all eight quartet magnitudes and stays separate.
 static let fold4Enabled: Bool = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_FOLD4"] == "1"  // off until timed

 static func fold4Text(_ header: String) -> (header: String, source: String)? {
  let edits: [(from: String, to: String)] = [
   ("evs = simd_or(evs);", "evs = simd_or(evs);\n  float4 firstPair[2 * LIVE] = {};"),
   ("threadgroup float4& to = hold[(h * 2u * LIVE + v) * 32u + lane];",
   "threadgroup float4& to = hold[(sid * 2u * LIVE + v) * 32u + lane];"),
   ("to = pr == 0u ? two : to + two;", """
   if (pr == 0u) {
          firstPair[v] = two;
        } else {
          const float4 four = firstPair[v] + two;
          if (pair == 1u) to = four;
          else to = to + four;
        }
   """),
   ("float4 n[8];", "float4 n[4];"),
   ("EACH(h, 8) n[h] = hold", "EACH(h, 4) n[h] = hold"),
   ("out[g] = ((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7]));",
   "out[g] = (n[0] + n[1]) + (n[2] + n[3]);"),
  ]
  guard let folded: String = changed(header, edits),
   let source: String = changed(tilesSource, [("hold[8 * 32 * 4]", "hold[4 * 32 * 4]")])
  else { return nil }
  return (folded, source)
 }

 static func fold4Plan(_ base: Plan) -> Plan? {
  guard !base.settled, !base.banks.packed, let text: (header: String, source: String) = fold4Text(base.tileText) else { return nil }
  let suffix: String = base.suffix + "_fold4"
  let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
   name: "qwen4_replay_front_tiles" + suffix,
   inputNames: ["xs", "sums", "marks", "panel", "coef", "frags", "list", "frag_count"],
   outputNames: ["y"], source: text.source, header: matrixHeader + activation + text.header, ensureRowContiguous: true)
  return Plan(
   rows: base.rows, settled: false, route: base.route, prep: base.prep,
   tiles: tilesLaunch(kernel, rows: base.rows, filled: false), cleanHalves: base.cleanHalves,
   tileText: text.header, suffix: suffix, tail: base.tail, banks: base.banks, bound: base.bound, without: base.without)
 }

 // MARK: Bounded prep and tiles (akki-rock05, 866a0458)

 static let settledPrepSource: String = """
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
  if (lane == 0u) wild[step] = outside;
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
  if ((uint(hit) | simd_shuffle_xor(uint(hit), 1)) != 0u) { ea += a; eb += b; }     // the pair's addition: each lane its half
  ea = simd_sum(ea) * (15.0f * 0x1p-23f); eb = simd_sum(eb) * 0x1p-23f;
  if (lane == 0u) *(device packed_float2*)(err + 2u * token) = (wild[0] | wild[1] | wild[2] | wild[3]) != 0u ? float2(INFINITY) : float2(ea, eb);
  """
 private static let settledPrepKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
  name: "qwen4_replay_front_prep_settled", inputNames: ["x"], outputNames: ["xs", "sums", "err"],
  source: settledPrepSource, header: plainHeader, ensureRowContiguous: true)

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

 static let settledTileHeader: String = """
  // LIVE: rows a lane holds. 1 for up to 8 rows, 2 for up to 16. A 16 x 16 fragment gives a lane four columns from kx on and rows ry, ry + 8.
  template <int LIVE>
  inline void replay_tile(
      const device bfloat* xs, const device float* sums,
      const device float* err, const device uint* top,
      const device uint* panel, const device ushort* coef,
      const device uint* list, device bfloat* y, threadgroup float4* hold, uint3 f, uint cb, uint sid, uint lane) {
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
    if (sid >= uint(LIVE)) return;
    const bool live = ry + 8u * sid < own;                // lanes without a row stay: `replay_again` needs all of them
    float4 out[2];
    EACH(g, 2) {
      float4 n[8];
      EACH(h, 8) n[h] = hold[(h * 2u * LIVE + g * LIVE + sid) * 32u + lane];
      out[g] = ((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7]));
    }
    bfloat4 a = bfloat4(out[0]), u = bfloat4(out[1]);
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
    const bfloat4 v = a * front_sigmoid(a);
    if (live) *(device bfloat4*)(y + slot[sid] * 512u + cb * 16u + kx) = v * u;
  }

  """

 static let againHeader: String = """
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

 static let settledTilesSource: String = """
  // 32 blocks of 16 output columns across, a fragment of up to 16 rows of one expert down.
  threadgroup float4 hold[8 * 32 * 4];
  const uint3 tg = threadgroup_position_in_grid;
  if (tg.y >= frag_count[0]) return;
  const uint3 f = uint3(frags[3u * tg.y], frags[3u * tg.y + 1u], frags[3u * tg.y + 2u]);
  if (f.z <= 8u) replay_tile<1>(xs, sums, err, top, panel, coef, list, y, hold, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
  else replay_tile<2>(xs, sums, err, top, panel, coef, list, y, hold, f, tg.x, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
  """
 private static func makeSettledTiles(_ name: String, _ text: String) -> MLXFast.MLXFastKernel {
  MLXFast.metalKernel(
   name: name, inputNames: ["xs", "sums", "err", "panel", "coef", "frags", "list", "frag_count", "top"], outputNames: ["y"],
   source: settledTilesSource, header: matrixHeader + activation + againHeader + text, ensureRowContiguous: true)
 }
 private static let settledTilesKernel: MLXFast.MLXFastKernel = makeSettledTiles("qwen4_replay_front_tiles_settled", settledTileHeader)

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
  let replay: Bank

  init(settled: Bool, packed: Bool) {
   let count: Int = Built.experts
   let (w, s, b, panel, coef): ([UInt32], [UInt16], [UInt16], [UInt32], [UInt16]) = Built.weights(packed: packed)
   bank = [
    MLXArray(w, [count, 1024, 256]), MLXArray(s, [count, 1024, 32]).view(dtype: .bfloat16),
    MLXArray(b, [count, 1024, 32]).view(dtype: .bfloat16),
   ]
   let top: MLXArray? = settled ? Qwen4ExpReplayFront.topOf(bank[1], bank[2], rows: count * 1024) : nil
   let small: Small? = packed ? (try? Small.make(bank[1], bank[2])) : nil
   replay = Bank(panel: MLXArray(panel, [count, 1024, 288]), coef: MLXArray(coef), top: top, small: small)
  }

  static func weights(packed: Bool) -> (w: [UInt32], s: [UInt16], b: [UInt16], panel: [UInt32], coef: [UInt16]) {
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
      let any: Int = draw.next(32)
      let odd: Int = packed && e >= Built.experts / 2 ? 31 : any
      let sign: UInt16 = UInt16(draw.next(2)) << 15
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

 /// One active x in a dot, one active nibble per packed word. Rotate the nibble over the four column
 /// groups and split them between the low and high halves. This gives two hits per row both when the
 /// nibble selects K (two matching ry) and when it selects N (two matching column groups per half).
 /// Test gate and up separately. A bias from a third K64 holds the other projection at one, even if
 /// the device maps it to a padded register. Use a positive gate to keep both extremes observable.
 static func halvesInput(rows w: Int) -> (x: [UInt16], panel: [UInt32], coef: [UInt16], frags: [UInt32], list: [UInt32], count: UInt32) {
  var x = [UInt16](repeating: 0, count: w * 2048)
  let sizes: [Float] = [power(-59), 1, 255 * power(52)]  // low > -60, high < 187
  for t in 0 ..< w {
   let value = sizes[t / 32 % 3], sign = t / 16 % 2
   x[t * 2048 + 64 * sign + t % 16] = bits(sign == 0 ? value : -value)
   x[t * 2048 + 128] = bits(1)
  }
  var panel = [UInt32](repeating: 0, count: 1024 * 288), coef = [UInt16](repeating: 0, count: 1024 * 64)
  for cb in 0 ..< 32 {
   for lane in 0 ..< 32 {
    let col = (lane & 1) + ((lane >> 2) & 2), ry = ((lane >> 1) & 3) + ((lane >> 2) & 4)
    let nibble = (ry + col) % 4, half = (ry / 4) ^ (col % 2)
    let code = UInt32(cb % 16) << (16 * half + 4 * nibble)
    for g in 0 ..< 2 {
     let at = (cb * 32 + g) * 288 + 32 + 4 * lane
     panel[at] = code
     panel[at + 1] = code
    }
   }
   for n in 0 ..< 16 {
    let gate = (cb / 2) * 2048 + (cb % 2) * 16 + n, up = gate + 16 * 2048
    let dot = cb < 16 ? gate : up, other = cb < 16 ? up : gate
    coef[dot] = bits(1)
    coef[dot + 64] = bits(cb < 16 ? -1 : 1)
    coef[other + 2 * 64 + 32] = bits(1)
   }
  }
  // Each token in short fragments, then in both halves of full fragments at the same row modulo 8.
  var list = [UInt32](), frags = [UInt32](repeating: 0, count: 3 * mostFragments(w)), count = 0
  for t in stride(from: 0, to: w, by: 8) {
   for rank in [0, 1, 2, 3, 4, 6] {
    let length = rank < 4 ? 8 : 16
    frags[count * 3 + 1] = UInt32(list.count)
    frags[count * 3 + 2] = UInt32(length)
    count += 1
    for i in 0 ..< length { list.append(UInt32(8 * (t + i % 8) + rank + i / 8)) }
   }
  }
  return (x, panel, coef, frags, list, UInt32(count))
 }

 /// Check activity without predicting output columns. On M4 q[8..11] comes from the padded row
 /// in LIVE=1, so only gate is observable there. Both projections must respond in LIVE=2.
 static func isolatedFault(rows w: Int, original: [UInt16], trial: [UInt16]) -> String? {
  guard original.count == w * 8 * 512, original == trial else { return "served Z differs on isolated codes" }
  for slot in 0 ..< w * 8 {
   for cb in 0 ..< 32 {
    let at = slot * 512 + cb * 16
    var hits = 0
    for i in at ..< at + 16 {
     let z = original[i] & 0x7fff
     if z >= 0x7f80 { return "nonfinite original Z on isolated codes" }
     if z != 0 { hits += 1 }
    }
    if slot % 8 < 4 && cb >= 16 && hits == 0 { continue }
    if hits != (cb % 16 == 0 ? 0 : 2) { return "invalid original Z on isolated codes" }
   }
  }
  return nil
 }

 /// Use the unmodified serving launches, including their real marks, affine, tree and activation. Compare raw Z bits.
 static func halvesFault(_ plan: Plan) throws -> String? {
  let w = plan.rows, data = halvesInput(rows: w)
  guard let original = makePlan(rows: w, banks: plan.banks, settled: false, halves: false) else { return "missing original launch" }
  let x = MLXArray(data.x, [1, w, 2048]).view(dtype: .bfloat16)
  let inputs = [MLXArray(data.panel, [1, 1024, 288]), MLXArray(data.coef), MLXArray(data.frags, [mostFragments(w), 3]),
     MLXArray(data.list), MLXArray([data.count])]
  let a = original.prep([x]), b = plan.prep([x])
  guard a.count == 3, b.count == 3, let want = original.tiles(a + inputs).first, let got = plan.tiles(b + inputs).first
  else { return "missing probe output" }
  let ref = want.view(dtype: .uint16), trial = got.view(dtype: .uint16)
  try checkedEval([ref, trial, a[2], b[2]])
  guard [a[2], b[2]].allSatisfy({ $0.asArray(UInt32.self).allSatisfy { $0 == 0 } }) else { return "marked probe row" }
  return isolatedFault(rows: w, original: ref.asArray(UInt16.self), trial: trial.asArray(UInt16.self))
 }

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
 static func marksForSums(rows: Int) -> [UInt32] {
  var marks = [UInt32](repeating: 0, count: 4 * rows)
  for t in 0 ..< rows {
   for pair in 0 ..< 16 {
    let word: Int = 4 * t + (t + pair) % 4
    let bit: Int = 2 * pair + (t / 70) % 2
    marks[word] |= UInt32(1) << UInt32(bit)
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
   let u: Float = power([-52, -20, 18][q % 3])
   let large: Int = draw.next(16)
   let kind: Int = q / 3 % 4
   func odd() -> Float {
    let magnitude: Float = Float(129 + 2 * draw.next(63))
    return draw.next(2) == 0 ? magnitude : -magnitude
   }
   for i in 0 ..< 16 {
    let v: Float
    switch kind {
    case 0:
     if i == large { v = odd() * power(23) }
     else { v = draw.next(4) == 0 ? odd() * power(draw.next(3)) : 0 }
    case 1: v = odd() * power(draw.next(25))
    case 2:
     let sign: Float = i % 2 == 0 ? 1 : -1
     let big: Float = sign * 255 * power(24)
     v = i / 2 == large / 2 ? big : odd() * power(draw.next(6))
    default:
     let small: Float = Float(128 + q / 12 % 2) * power(q / 24 % 4)
     v = i == large ? 255 * power(23) : small
    }
    x[q * 16 + i] = bits(v * u)
   }
   unit[q] = u
  }
  return (x, unit)
 }

 /// How many of four sums are further from the whole numbers' than `prep` charges the units: 2 n spacings, or 15.
 static let farHeader: String = """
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
  value[i] = v;
  """

 /// Every bf16 number times each of the 16 codes at each of the 8 places of a word, as the replay makes both factors (OWN = 1) or as the packets do.
 static let productSource: String = """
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
  guard let base = Qwen4ExpExpertFront.wideGroupedHeader(), let text = changed(plan.tileText, countChanges) else { return "a text is not there" }
  func input(_ x: [UInt16]) -> MLXArray { MLXArray(x, [1, w, 2048]).view(dtype: .bfloat16) }
  let sums = sumsInput(rows: w), edge = edgeInput(rows: w), count = sums.frags.count / 3, room = 3 * mostFragments(w) - sums.frags.count
  guard room >= 0 else { return "too many fragments" }
  let xs = plan.prep([input(sums.x)]), marks = plan.prep([input(edge.x)])
  guard xs.count == 3, marks.count == 3 else { return "a launch failed" }
  // The unit's own sums; the unit u stands where the sums of x are. Once without a mark, for the loop that has no marked path, and once for the other.
  let packed: Bool = plan.banks.packed
  let name: String = "qwen4_replay_front_count" + plan.suffix
  let countKernel: MLXFast.MLXFastKernel
  var coefs: [MLXArray] = [built.replay.panel, built.replay.coef]
  if packed {
   guard let small: Small = built.replay.small, !small.full.isEmpty, small.full.count < Built.experts,
    let header: String = changed(countHeader, [("i & 3u", "i & 1u")]),
    let kernel: MLXFast.MLXFastKernel = makePackedTiles(name, header + text)
   else { return "missing packed kernel or mixed expert probe" }
   countKernel = kernel
   coefs += [small.pairs, small.keys]
  } else {
   countKernel = makeTiles(name, countHeader + text)
  }
  let counter: Launch = tilesLaunch(countKernel, rows: w, filled: true)
  let unit = MLXArray(sums.unit, [w, 128]), list = MLXArray(sums.list), number = MLXArray([UInt32(count)])
  let frags = MLXArray(sums.frags + [UInt32](repeating: 0, count: room), [room / 3 + count, 3])
  let wrong = [[UInt32](repeating: 0, count: 4 * w), marksForSums(rows: w)].flatMap {
   counter([xs[0], unit, MLXArray($0, [w, 4])] + coefs + [frags, list, number])
  }
  let kernel = MLXFast.metalKernel(
   name: "qwen4_replay_front_activation", inputNames: ["none"], outputNames: ["value"],
   source: activationSource, header: base + "\n" + activation, ensureRowContiguous: true)
  let values = [1, 0].compactMap { four in
   kernel(
    [MLXArray([UInt32(0)])], template: [("FOUR", four)], grid: (65_536, 1, 1), threadGroup: (256, 1, 1),
    outputShapes: [[65_536]], outputDTypes: [.bfloat16]).first
  }
  // x / 16^m apart from `prep`: what both the unit and the whole numbers beside it read.
  var scaled = sums.x
  let period: Int = packed ? 2 : 4
  for i in scaled.indices {
   let x: Float = Float(bitPattern: UInt32(scaled[i]) << 16)
   scaled[i] = bits(x * power(-4 * (i % period)))
  }
  let asked = MLXArray(edge.marked.flatMap { [UInt32](repeating: $0 ? .max : 0, count: 4) }, [11, 4])
  guard wrong.count == 2, values.count == 2, let want = packets(input(edge.x), edge.ids), let got = whole(input(edge.x), edge.ids) else {
   return "a launch failed"
  }
  var apart: [MLXArray] = [
   (stacked(wrong) .!= MLXArray(Float(0)).asType(.bfloat16)).asType(.int32).sum(),
   notEqual(plain([values[0]])[0], plain([values[1]])[0]).asType(.int32).sum(),
   notEqual(marks[2][0 ..< 11], asked).asType(.int32).sum(), notEqual(plain(want)[2], plain(got)[2]).asType(.int32).sum(),
   notEqual(plain([xs[0][0 ..< w]])[0], plain([input(scaled).reshaped([w, 2048])])[0]).asType(.int32).sum(),
  ]
  if packed {
   let multiply: MLXFast.MLXFastKernel = MLXFast.metalKernel(
    name: "qwen4_replay_front_products", inputNames: ["none"], outputNames: ["value"],
    source: productSource, header: plainHeader + numbers + codes, ensureRowContiguous: true)
   let products: [MLXArray] = [1, 0].compactMap { own in
    multiply(
     [MLXArray([UInt32(0)])], template: [("OWN", own)], grid: (65_536, 128, 1), threadGroup: (256, 1, 1),
     outputShapes: [[128, 65_536]], outputDTypes: [.uint32]).first
   }
   guard products.count == 2 else { return "missing product probes" }
   apart.append(notEqual(products[0], products[1]).asType(.int32).sum())
  }
  if plan.cleanHalves {
   var small = sums.x
   for i in small.indices { small[i] = bits(Float(bitPattern: UInt32(small[i]) << 16) * power(i % 2 == 0 ? 24 : 20)) }
   apart.append(notEqual(plain([xs[0][w ..< 2 * w]])[0], plain([input(small).reshaped([w, 2048])])[0]).asType(.int32).sum())
  }
  try checkedEval(apart)
  let found = apart.map { $0.item(Int.self) }
  return found.allSatisfy { $0 == 0 } ? nil : "the matrix units, the activation or prep differ: \(found)"
 }

 /// For the settled form: whether the units stay within what it charges, on the sums of `farInput`, by its own text with accumulators that count.
 static func farFault(rows w: Int, plan: Plan, built: Built) throws -> String? {
  let changes: [(from: String, to: String)] = countChanges.map {
   ($0.from, $0.to.replacingOccurrences(of: "count_wrong", with: "count_far"))
  }
  guard plan.settled, let text: String = changed(settledTileHeader, changes),
   let top: MLXArray = built.replay.top else { return "missing bounded counter or maxima" }
  let far: (x: [UInt16], unit: [Float]) = farInput(rows: w)
  let sums: (x: [UInt16], unit: [Float], frags: [UInt32], list: [UInt32]) = sumsInput(rows: w)
  let count: Int = sums.frags.count / 3
  let room: Int = 3 * mostFragments(w) - sums.frags.count
  let x: MLXArray = MLXArray(far.x, [1, w, 2048]).view(dtype: .bfloat16)
  let xs: [MLXArray] = plan.prep([x])
  guard room >= 0, xs.count == 3 else { return "bounded prep failed" }
  let kernel: MLXFast.MLXFastKernel = makeSettledTiles("qwen4_replay_front_count_far", farHeader + text)
  let counter: Launch = tilesLaunch(kernel, rows: w, filled: true)
  let padded: [UInt32] = sums.frags + [UInt32](repeating: 0, count: room)
  let frags: MLXArray = MLXArray(padded, [mostFragments(w), 3])
  let inputs: [MLXArray] = [
   xs[0], MLXArray(far.unit, [w, 128]), MLXArray.zeros([w, 2], dtype: .float32), built.replay.panel,
   built.replay.coef, frags, MLXArray(sums.list), MLXArray([UInt32(count)]), top,
  ]
  let wrong: [MLXArray] = counter(inputs)
  guard wrong.count == 1 else { return "bounded counter failed" }
  let apart: MLXArray = (wrong[0] .!= MLXArray(Float(0)).asType(.bfloat16)).asType(.int32).sum()
  let unmarked: MLXArray = (xs[2][0..., 0] .== MLXArray(Float(0))).asType(.int32).sum()
  try checkedEval(apart, unmarked)
  let found: [Int] = [apart.item(Int.self), unmarked.item(Int.self)]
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
