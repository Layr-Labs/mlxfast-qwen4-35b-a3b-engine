// C<=8 routed MoE packets for WideGroupFront & WideGroupTail (W>=96: W=96/104/128).
// Hybrid dispatch (uniform cnt per TG):
//   - cnt<=4: zero-barrier register fast path (matches 048cd211 gf_packet / gt_routed_packet).
//   - cnt>=5 (C=6,8): cooperative bank-conflict-free TGP staging (8KB tg_x + 1KB sums),
//     halving 4-bit weight reads, nibble decodes, coeff loads, and butterflies with 0 spill.
// Zero extra weight RAM; reuses 048 paired uint4 table & GT_ROTATE (C=2,4,8); shares route8.
// Dual-regime batched 4-layer cold sweep (copy/mixed <0.980 AND uniform random <0.990, >>48MiB SLC).
// Kills: DARKBLOOM_QWEN4_WIDE_ROUTED_PKT8=0|force, DARKBLOOM_QWEN4_GF_PKT8=0|force, DARKBLOOM_QWEN4_GT_PKT8=0|force.
import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideRoutedPkt8 {
 typealias Launch = MLXFast.MLXFastKernel.Launch
 private enum Sw { case off, auto, force }
 private static func sw(_ k: String) -> Sw {
  let r = (Qwen4ExpEnvironment.snapshot[k] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
  if ["0", "false", "off", "no"].contains(r) { return .off }
  return ["2", "force"].contains(r) ? .force : .auto
 }
 private static let mSw = sw("DARKBLOOM_QWEN4_WIDE_ROUTED_PKT8")
 private static let fSw = sw("DARKBLOOM_QWEN4_GF_PKT8")
 private static let tSw = sw("DARKBLOOM_QWEN4_GT_PKT8")
 private static func on(_ s: Sw) -> Bool { mSw != .off && s != .off }
 private static func forced(_ s: Sw) -> Bool { mSw == .force || s == .force }
 private static func log(_ k: String, _ w: Int, _ m: String) {
  FileHandle.standardError.write(Data("[qwen4-wide-routed-pkt8-\(k)] W=\(w): \(m)\n".utf8))
 }

 // Batched 4-layer dual-regime cold sweep (batch0=copy/mixed ~1.2GB/600MB, batch1=random ~1.2GB/600MB).
 // Never runs inc & cand back-to-back on the same 4 layers; requires BOTH regimes to win.
 private struct DualRes {
  let copyRatio, randRatio: Double
  var wins: Bool { copyRatio < 0.980 && randRatio < 0.990 }
 }
 private static func coldDualRace(
  batchSize: Int,
  runInc: (Range<Int>) -> [MLXArray],
  runCand: (Range<Int>) -> [MLXArray]
 ) throws -> DualRes? {
  guard batchSize >= 2 else { return nil }
  let r0 = 0 ..< batchSize, r1 = batchSize ..< (2 * batchSize)
  // Warmup once outside timing.
  let w0 = runInc(r0), w1 = runCand(r1)
  guard !w0.isEmpty, !w1.isEmpty else { return nil }
  try checkedEval(w0); try checkedEval(w1)
  let trials = 6
  var inc0 = [Double](), cand0 = [Double](), inc1 = [Double](), cand1 = [Double]()
  inc0.reserveCapacity(trials); cand0.reserveCapacity(trials)
  inc1.reserveCapacity(trials); cand1.reserveCapacity(trials)
  for t in 0 ..< trials {
   // Interleave opposite 4-layer banks so each timed batch is strictly cold (>600MB..1.2GB evicted).
   let pairs: [(Bool, Range<Int>)] = (t & 1) == 0
    ? [(false, r0), (true, r1), (true, r0), (false, r1)]
    : [(true, r0), (false, r1), (false, r0), (true, r1)]
   for (isCand, rng) in pairs {
    let t0 = DispatchTime.now().uptimeNanoseconds
    let out = isCand ? runCand(rng) : runInc(rng)
    guard !out.isEmpty else { return nil }
    try checkedEval(out)
    let dt = Double(DispatchTime.now().uptimeNanoseconds &- t0)
    if rng.lowerBound == 0 {
     if isCand { cand0.append(dt) } else { inc0.append(dt) }
    } else {
     if isCand { cand1.append(dt) } else { inc1.append(dt) }
    }
   }
  }
  func med(_ v: [Double]) -> Double {
   let s = v.sorted(), m = s.count / 2
   return (s.count & 1) == 0 ? (s[m - 1] + s[m]) * 0.5 : s[m]
  }
  let mI0 = med(inc0), mC0 = med(cand0), mI1 = med(inc1), mC1 = med(cand1)
  guard mI0 > 0, mI1 > 0 else { return nil }
  return DualRes(copyRatio: mC0 / mI0, randRatio: mC1 / mI1)
 }

 private static func spread(_ total: Int, _ count: Int) -> [Int] {
  guard total > 0, count > 0 else { return [] }
  let n = min(total, count)
  return n == 1 ? [0] : (0 ..< n).map { ($0 * (total - 1)) / (n - 1) }
 }

 // C<=8 packet router (shared by Front & Tail when both select pkt8).
 static func route8Launch(rows: Int, name: String) -> Launch? {
  guard rows % 4 == 0, (96 ... 128).contains(rows) else { return nil }
  let maxJ = min(8 * rows, rows + 224)
  let k = MLXFast.metalKernel(
   name: name + "_pkt8", inputNames: ["idx"], outputNames: ["jobs", "slots", "job_count"],
   source: route8Src, header: "using namespace metal;\n", ensureRowContiguous: true)
  return k.prepare(
   template: [("W", rows), ("MAX_JOBS", maxJ)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
   outputShapes: [[maxJ], [4 * maxJ], [1]], outputDTypes: [.uint32, .uint32, .uint32])
 }
 private static let route8Src = """
constexpr uint SLOTS = uint(W) * 8u, PASSES = (SLOTS + 255u) / 256u, ROOM_U4 = 2u * uint(MAX_JOBS);
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = sg * 32u + lane;
threadgroup atomic_uint counts[256];
threadgroup uint base[256], totals[8];
threadgroup ushort4 packet[ROOM_U4];
for (uint k = tid; k < ROOM_U4; k += 256u) packet[k] = ushort4(0);
atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
uint expert[PASSES], pos[PASSES];
_Pragma("clang loop unroll(full)")
for (uint q = 0u; q < PASSES; ++q) {
 const uint at = tid + 256u * q;
 if (at < SLOTS) {
  const uint e = idx[at] & 255u; expert[q] = e;
  pos[q] = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
 }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint count = atomic_load_explicit(&counts[tid], memory_order_relaxed);
const uint jobsHere = (count + 7u) >> 3u, offset = simd_prefix_exclusive_sum(jobsHere);
if (lane == 31u) totals[sg] = offset + jobsHere;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint before = simd_prefix_exclusive_sum(lane < 8u ? totals[lane] : 0u);
const uint first = simd_broadcast(before, ushort(sg)) + offset;
if (tid == 8u) job_count[0] = before;
base[tid] = first * 8u;
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(full)")
for (uint q = 0u; q < PASSES; ++q) {
 const uint at = tid + 256u * q;
 if (at < SLOTS) ((threadgroup ushort*)packet)[base[expert[q]] + pos[q]] = ushort(at);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint q = 0u; q < jobsHere; ++q) {
 const uint n = min(8u, count - 8u * q), dst = first + q;
 jobs[dst] = (tid << 8u) | n;
 const ushort4 g0 = packet[2u * dst], g1 = packet[2u * dst + 1u];
 ((device uint4*)slots)[dst] = uint4(as_type<uint2>(g0), as_type<uint2>(g1));
}
"""

 // WideGroupFront C<=8 upgrade (W>=96 only)
 private static func frontLaunch(rows: Int, sg: Int, jg: Int, band: Int, paired: Bool) -> Launch? {
  guard (96 ... 128).contains(rows), rows % 4 == 0, 256 % sg == 0, jg % band == 0,
   let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
  let k = MLXFast.metalKernel(
   name: "qwen4_wide_gf_pkt8_s\(sg)_" + (paired ? "p" : "d"),
   inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
   outputNames: ["yr"], source: gfSrc,
   header: base + "\n" + Qwen4ExpLaneSums.header + "\n" + gfHdr, ensureRowContiguous: true)
  return k.prepare(
   template: [("T", DType.bfloat16), ("SG", sg), ("JG", jg), ("BAND", band), ("PAIRED", paired ? 1 : 0)],
   grid: (32, sg, (256 / sg) * jg), threadGroup: (32, sg, 1),
   outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16])
 }

 static func upgradeFront(
  _ inc: Qwen4ExpWideGroupFront.Launches, blocks: [Qwen35SparseMoeBlock],
  rows: Int, banks: [[MLXArray]], stock: ([MLXArray]) -> [MLXArray]
 ) -> Qwen4ExpWideGroupFront.Launches? {
  guard on(fSw), rows >= 96, let r8 = route8Launch(rows: rows, name: "qwen4_wide_group_front_route")
  else { return nil }
  let hasP = inc.paired != nil
  let shapes = rows == 128 ? [(16, 288, 32), (8, 320, 64)] : [(16, 256, 32), (8, 256, 64)]
  let idxs = spread(blocks.count, 8)
  let cBanks = idxs.compactMap { Qwen4ExpWideGroupFront.bankInputs(blocks[$0]) }
  guard cBanks.count == idxs.count, cBanks.count == 8 else { return nil }
  let rts: [Qwen4ExpWideGroupFront.Route] = [.copy, .mixed, .copy, .mixed, .random, .random, .random, .random]
  let cCases = (0 ..< 8).map {
   Qwen4ExpWideGroupFront.frontInputs(cBanks[$0], rows: rows, route: rts[$0], seed: 0x5038_1000 + rows * 16 + $0)
  }
  var pIds = [MLXArray](), pSc = [[MLXArray]]()
  let prepOK = (try? withError { f -> Bool in
   for c in cCases {
    let r = inc.router([c[13]]), s = inc.prep([c[0]])
    guard r.count == 2, s.count >= 2 else { return false }
    pIds.append(r[0]); pSc.append(s)
   }
   try checkedEval(pIds + pSc.flatMap { [$0[0], $0[1]] }); try f.check(); return true
  }) ?? false
  guard prepOK else { return nil }
  let tailP8 = Qwen4ExpWideGroupTail.served(rows: rows)?.isPkt8 == true
  func runBatch(_ p: Qwen4ExpWideGroupFront.Launches, _ rng: Range<Int>) -> [MLXArray] {
   var out = [MLXArray](); out.reserveCapacity(rng.count * 2)
   for i in rng {
    let pk = p.route([pIds[i]]); guard pk.count == 3 else { return [] }
    let c = cCases[i], sc = pSc[i]
    let y: [MLXArray]
    if let pr = p.paired, let tb = pr.bank.lookup(c[11], c[12]) {
     y = pr.projection([sc[0], sc[1], c[10], tb, c[12], pk[0], pk[1], pk[2]])
    } else {
     y = p.proj([sc[0], sc[1], c[10], c[11], c[12], pk[0], pk[1], pk[2]])
    }
    guard y.count == 1 else { return [] }
    out.append(y[0])
    // Account for Tail's unshared route4 cost if only Front selects pkt8.
    if p.isPkt8 && !tailP8 {
     let ex = inc.route([pIds[i]]); guard ex.count == 3 else { return [] }
     out.append(ex[0])
    }
   }
   return out
  }
  var best = inc, won = false, bestLbl = "inc"
  for (sg, jg, band) in shapes {
   let lbl = "s\(sg)j\(jg)b\(band)"
   let candWin: Qwen4ExpWideGroupFront.Launches? = (try? withError { f in
    guard let dL = frontLaunch(rows: rows, sg: sg, jg: jg, band: band, paired: false) else { return nil }
    var cand = inc; cand.route = r8; cand.proj = dL; cand.isPkt8 = true
    if hasP, let bank = inc.paired?.bank {
     guard let pL = frontLaunch(rows: rows, sg: sg, jg: jg, band: band, paired: true) else { return nil }
     cand.paired = (pL, bank)
    }
    try f.check()
    guard try Qwen4ExpWideGroupFront.matches(cand, stock, banks, rows: rows) else {
     log("front", rows, "\(lbl) MISMATCH"); return nil
    }
    if hasP {
     var denseOnly = cand; denseOnly.paired = nil
     guard try Qwen4ExpWideGroupFront.matches(denseOnly, stock, banks, rows: rows) else {
      log("front", rows, "\(lbl) DENSE_FALLBACK_MISMATCH"); return nil
     }
    }
    try f.check()
    if forced(fSw) { return cand }
    let cur = best
    guard let r = try coldDualRace(batchSize: 4, runInc: { runBatch(cur, $0) }, runCand: { runBatch(cand, $0) }) else { return nil }
    try f.check()
    log("front", rows, "\(lbl) exact copy=\(String(format: "%.4f", r.copyRatio)) rand=\(String(format: "%.4f", r.randRatio)) \(r.wins ? "WIN" : "keep")")
    return r.wins ? cand : nil
   }) ?? nil
   if let c = candWin { best = c; won = true; bestLbl = lbl; if forced(fSw) { break } }
  }
  if won { log("front", rows, "selected \(bestLbl) paired=\(hasP)"); return best }
  return nil
 }

 private static let gfHdr = """
// Zero-barrier register path for cnt<=4 (matches 048cd211 gf_packet).
template <typename T, int C, int PAD, int PAIRED>
__attribute__((always_inline)) inline void gf_pkt8_reg(
 const device T* xs, const device float* sums, const device uint32_t* w_r,
 const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
 uint base, uint out_row, uint lane, device T* yr) {
 constexpr uint N = 512u, K = 2048u;
 float acc[PAD] = {};
 #pragma clang loop unroll(disable)
 for (uint k = 0u; k < K; k += 512u) {
  float q[4 * C] = {}, sum[C];
  uint4 params = uint4(0u);
  if constexpr (PAIRED != 0) {
   const uint vec_id = ((base >> 10u) * 256u + (out_row >> 1u)) * 32u + (k >> 9u) * 8u + (lane >> 2u);
   params = *(const device uint4*)(s_r + 8u * vec_id);
  }
  uint2 pw[4];
  _Pragma("clang loop unroll(full)")
  for (uint a = 0u; a < 4u; ++a) {
   const uint row = base + (a & 1u) + (a >> 1u) * N;
   pw[a] = uint2(*(const device packed_uint2*)(w_r + row * 256u + (k >> 3u) + lane * 2u));
  }
  _Pragma("clang loop unroll(full)")
  for (uint j = 0u; j < uint(C); ++j) sum[j] = sums[(sl[j] >> 3u) * 128u + (k >> 4u) + lane];
  _Pragma("clang loop unroll(full)")
  for (uint wi = 0u; wi < 2u; ++wi) {
   float4 xv0[C], xv1[C];
   _Pragma("clang loop unroll(full)")
   for (uint j = 0u; j < uint(C); ++j) {
    const uint bx = (sl[j] >> 3u) * K + k + lane * 16u + wi * 8u;
    xv0[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx))));
    xv1[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx + 4u))));
   }
   _Pragma("clang loop unroll(full)")
   for (uint a = 0u; a < 4u; ++a) {
    const uint w = pw[a][wi];
    const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
    const half2 dc = half2(as_type<ushort2>(w & 0x0f000f00u));
    const half2 dd = half2(as_type<ushort2>(w & 0xf000f000u));
    const float4 wd0(float(da.x), float(db.x), float(dc.x), float(dd.x));
    const float4 wd1(float(da.y), float(db.y), float(dc.y), float(dd.y));
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < uint(C); ++j) {
     q[4u * j + a] += (xv0[j].x * wd0.x + xv0[j].y * wd0.y + xv0[j].z * wd0.z + xv0[j].w * wd0.w);
     q[4u * j + a] += (xv1[j].x * wd1.x + xv1[j].y * wd1.y + xv1[j].z * wd1.z + xv1[j].w * wd1.w);
    }
   }
  }
  _Pragma("clang loop unroll(full)")
  for (uint a = 0u; a < 4u; ++a) {
   float sc, bi;
   if constexpr (PAIRED != 0) {
    const float2 cf = float2(as_type<vec<T, 2>>(params[a])); sc = cf.x; bi = cf.y;
   } else {
    const uint g = (base + (a & 1u) + (a >> 1u) * N) * 32u + (lane >> 2u) + (k >> 6u);
    sc = float(s_r[g]); bi = float(b_r[g]);
   }
   _Pragma("clang loop unroll(full)")
   for (uint j = 0u; j < uint(C); ++j) acc[4u * j + a] += sc * q[4u * j + a] + sum[j] * bi;
  }
 }
 const float s = qwen4_lane_sum<PAD>(acc, lane);
 const T a = T(s), b = T(simd_shuffle_down(s, ushort(2)));
 const uint j = lane >> 2u, o = lane & 3u;
 if (j < cnt && o < 2u) yr[uint(sl[j]) * N + out_row + o] = (a * Qwen4SharedSigmoid()(a)) * b;
}

// Cooperative TGP path for cnt=5..8 (C=6,8; 0 register spill; 2x fewer weight reads/decodes).
template <typename T, int C, int SG, int PAIRED>
__attribute__((always_inline)) inline void gf_pkt8_tgp(
 const device T* xs, const device float* sums, const device uint32_t* w_r,
 const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
 uint base, uint out_row, uint lane, uint tid,
 threadgroup uint* tg_xs, threadgroup float* tg_sums, device T* yr) {
 constexpr uint N = 512u, K = 2048u, TH = uint(SG) * 32u;
 float acc[32] = {};
 #pragma clang loop unroll(disable)
 for (uint k = 0u; k < K; k += 512u) {
  for (uint idx = tid; idx < uint(C) * 64u; idx += TH) {
   const uint j = idx >> 6u, sub = idx & 63u, ln = sub >> 1u, w = (sub & 1u) << 2u;
   const uint4 v = *(const device uint4*)(xs + (sl[j] >> 3u) * K + k + sub * 8u);
   const uint off = ((j << 3u) + w) * 32u + ln;
   tg_xs[off] = v.x; tg_xs[off + 32u] = v.y; tg_xs[off + 64u] = v.z; tg_xs[off + 96u] = v.w;
  }
  for (uint idx = tid; idx < uint(C) * 32u; idx += TH) {
   const uint j = idx >> 5u, ln = idx & 31u;
   tg_sums[j * 32u + ln] = sums[(sl[j] >> 3u) * 128u + (k >> 4u) + ln];
  }
  uint4 params = uint4(0u);
  if constexpr (PAIRED != 0) {
   const uint vec_id = ((base >> 10u) * 256u + (out_row >> 1u)) * 32u + (k >> 9u) * 8u + (lane >> 2u);
   params = *(const device uint4*)(s_r + 8u * vec_id);
  }
  uint2 pw[4];
  _Pragma("clang loop unroll(full)")
  for (uint a = 0u; a < 4u; ++a) {
   const uint row = base + (a & 1u) + (a >> 1u) * N;
   pw[a] = uint2(*(const device packed_uint2*)(w_r + row * 256u + (k >> 3u) + lane * 2u));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)")
  for (uint a = 0u; a < 4u; ++a) {
   float4 wd[4];
   _Pragma("clang loop unroll(full)")
   for (uint wi = 0u; wi < 2u; ++wi) {
    const uint w = pw[a][wi];
    const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
    const half2 dc = half2(as_type<ushort2>(w & 0x0f000f00u));
    const half2 dd = half2(as_type<ushort2>(w & 0xf000f000u));
    wd[2u * wi] = float4(float(da.x), float(db.x), float(dc.x), float(dd.x));
    wd[2u * wi + 1u] = float4(float(da.y), float(db.y), float(dc.y), float(dd.y));
   }
   float sc, bi;
   if constexpr (PAIRED != 0) {
    const float2 cf = float2(as_type<vec<T, 2>>(params[a])); sc = cf.x; bi = cf.y;
   } else {
    const uint g = (base + (a & 1u) + (a >> 1u) * N) * 32u + (lane >> 2u) + (k >> 6u);
    sc = float(s_r[g]); bi = float(b_r[g]);
   }
   _Pragma("clang loop unroll(full)")
   for (uint j = 0u; j < uint(C); ++j) {
    const uint xo = (j << 8u) + lane;
    float q = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint h = 0u; h < 4u; ++h) {
     const float4 xv = float4(as_type<vec<T, 4>>(uint2(tg_xs[xo + h * 64u], tg_xs[xo + h * 64u + 32u])));
     q += (xv.x * wd[h].x + xv.y * wd[h].y + xv.z * wd[h].z + xv.w * wd[h].w);
    }
    acc[4u * j + a] += sc * q + tg_sums[j * 32u + lane] * bi;
   }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 const float s = qwen4_lane_sum<32>(acc, lane);
 const T a = T(s), b = T(simd_shuffle_down(s, ushort(2)));
 const uint j = lane >> 2u, o = lane & 3u;
 if (j < cnt && o < 2u) yr[uint(sl[j]) * N + out_row + o] = (a * Qwen4SharedSigmoid()(a)) * b;
}
"""
 private static let gfSrc = """
constexpr uint TILES = 256u / uint(SG), B = uint(BAND);
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane;
const uint z = threadgroup_position_in_grid.z, tile = (z / B) % TILES, firstJob = (z / (B * TILES)) * B + (z % B);
const uint out_row = (tile * uint(SG) + sg) * 2u, totalJobs = job_count[0];
threadgroup uint tg_xs[2048];
threadgroup float tg_sums[256];
for (uint job = firstJob; job < totalJobs; job += uint(JG)) {
 const uint info = jobs[job], cnt = info & 255u, base = (info >> 8u) * 1024u + out_row;
 const uint4 ps = ((const device uint4*)slots)[job];
 uint sl[8];
 _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) sl[j] = (ps[j >> 1u] >> (16u * (j & 1u))) & 65535u;
 _Pragma("clang loop unroll(full)") for (uint j = 1u; j < 8u; ++j) if (j >= cnt) sl[j] = sl[0];
#define GF_R xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr
#define GF_T xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, tid, tg_xs, tg_sums, yr
 if (cnt >= 7u) gf_pkt8_tgp<T, 8, SG, PAIRED>(GF_T);
 else if (cnt >= 5u) gf_pkt8_tgp<T, 6, SG, PAIRED>(GF_T);
 else if (cnt == 4u) gf_pkt8_reg<T, 4, 16, PAIRED>(GF_R);
 else if (cnt == 3u) gf_pkt8_reg<T, 3, 16, PAIRED>(GF_R);
 else if (cnt == 2u) gf_pkt8_reg<T, 2, 8, PAIRED>(GF_R);
 else gf_pkt8_reg<T, 1, 4, PAIRED>(GF_R);
#undef GF_R
#undef GF_T
}
"""

 // WideGroupTail C<=8 upgrade (W>=96 only)
 private static func tailLaunch(rows: Int, form: Int, s: Int, nr: Int, jg: Int, band: Int, rot: Bool) -> Launch? {
  guard (96 ... 128).contains(rows), rows % 4 == 0, (0 ... 1).contains(form),
   2048 % (4 * s * nr) == 0, jg % band == 0,
   let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false) else { return nil }
  let routed = form == 0 ? ["s_r", "b_r"] : ["sb_r"]
  let k = MLXFast.metalKernel(
   name: "qwen4_wide_gt_pkt8_f\(form)_s\(s)n\(nr)" + (rot ? "r" : ""),
   inputNames: ["xr", "w_r"] + routed + ["scores", "jobs", "slots", "job_count"],
   outputNames: ["yp"], source: gtSrc,
   header: base + "\n#define GT_FORM \(form)\n#define GT_P8_ROT \(rot ? 1 : 0)\n" + gtHdr,
   ensureRowContiguous: true)
  return k.prepare(
   template: [("T", DType.bfloat16), ("N", 2048), ("R", 4), ("S", s), ("NR", nr), ("JG", jg), ("BAND", band)],
   grid: (32, s, (2048 / (4 * s * nr)) * jg), threadGroup: (32, s, 1),
   outputShapes: [[8 * rows, 2048]], outputDTypes: [.bfloat16])
 }

 static func upgradeTail(
  _ inc: Qwen4ExpWideGroupTail.Launches, blocks: [Qwen35SparseMoeBlock],
  rows: Int, form: Int, banks: [[MLXArray]], stock: Launch
 ) -> Qwen4ExpWideGroupTail.Launches? {
  guard on(tSw), rows >= 96, let r8 = route8Launch(rows: rows, name: "qwen4_wide_group_tail_route")
  else { return nil }
  let useF = form == 2 ? 0 : form, rot = true
  let jg = rows == 128 ? 320 : 256, band = 64
  let shapes = [(2, 16), (4, 8), (4, 16)]
  let picks3 = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
  let mOrig = (form == 2) ? picks3.compactMap { Qwen4ExpWideGroupTail.bankInputs($0, form: 0) } : []
  if form == 2 && mOrig.count != 3 { return nil }
  let idxs = spread(blocks.count, 8)
  let cBanks = idxs.compactMap { Qwen4ExpWideGroupTail.bankInputs(blocks[$0], form: form) }
  guard cBanks.count == idxs.count, cBanks.count == 8 else { return nil }
  let cOrig = (form == 2) ? idxs.compactMap { Qwen4ExpWideGroupTail.bankInputs(blocks[$0], form: 0) } : []
  if form == 2 && cOrig.count != 8 { return nil }
  let rts: [Qwen4ExpWideGroupTail.Route] = [.copy, .mixed, .copy, .mixed, .random, .random, .random, .random]
  let cCases = (0 ..< 8).map {
   Qwen4ExpWideGroupTail.tailInputs(cBanks[$0], rows: rows, route: rts[$0], seed: 0x5038_2000 + rows * 16 + $0)
  }
  let rCnt = form == 1 ? 1 : 2
  var prePkt4 = [[MLXArray]]()
  let evOK = (try? withError { f -> Bool in
   for c in cCases {
    let pk = inc.route([c[5]]); guard pk.count == 3 else { return false }
    prePkt4.append(pk)
   }
   try checkedEval(cCases.flatMap { [$0[4], $0[5], $0[7 + rCnt]] } + prePkt4.flatMap { $0 })
   try f.check(); return true
  }) ?? false
  guard evOK else { return nil }
  // Conservative: inc reuses pre-built Front route4 packets (0 route cost), while pkt8 pays its own route8.
  func runBatch(_ p: Qwen4ExpWideGroupTail.Launches, _ rng: Range<Int>) -> [MLXArray] {
   var out = [MLXArray](); out.reserveCapacity(rng.count)
   for i in rng {
    let c = cCases[i]
    let pk = p.isPkt8 ? p.route([c[5]]) : prePkt4[i]
    guard pk.count == 3 else { return [] }
    let meta: [MLXArray] = (p.form == 0 && form == 2) ? [cOrig[i][4], cOrig[i][5]] : Array(c[7 ..< 7 + rCnt])
    let y = p.proj([c[4], c[6]] + meta + [c[7 + rCnt], pk[0], pk[1], pk[2]])
    guard y.count == 1 else { return [] }
    out.append(y[0])
   }
   return out
  }
  var best = inc, won = false, bestLbl = "inc"
  for (s, nr) in shapes {
   let lbl = "s\(s)n\(nr)r"
   let candWin: Qwen4ExpWideGroupTail.Launches? = (try? withError { f in
    guard let pL = tailLaunch(rows: rows, form: useF, s: s, nr: nr, jg: jg, band: band, rot: rot) else { return nil }
    var cand = inc; cand.route = r8; cand.proj = pL; cand.form = useF; cand.isPkt8 = true
    try f.check()
    guard try Qwen4ExpWideGroupTail.matches(cand, stock, banks, rows: rows, original: mOrig) else {
     log("tail", rows, "\(lbl) MISMATCH"); return nil
    }
    try f.check()
    if forced(tSw) { return cand }
    let cur = best
    guard let r = try coldDualRace(batchSize: 4, runInc: { runBatch(cur, $0) }, runCand: { runBatch(cand, $0) }) else { return nil }
    try f.check()
    log("tail", rows, "\(lbl) exact copy=\(String(format: "%.4f", r.copyRatio)) rand=\(String(format: "%.4f", r.randRatio)) \(r.wins ? "WIN" : "keep")")
    return r.wins ? cand : nil
   }) ?? nil
   if let c = candWin { best = c; won = true; bestLbl = lbl; if forced(tSw) { break } }
  }
  if won { log("tail", rows, "selected \(bestLbl) form=\(useF)"); return best }
  return nil
 }

 private static let gtHdr = """
// Zero-barrier register path for cnt<=4 (matches 048cd211 gt_routed_packet).
template <typename T, int C, int PAD, int R, int NR>
__attribute__((always_inline)) inline void gt_pkt8_reg(
 const device T* xr, const device uint* w_r,
#if GT_FORM == 0
 const device T* s_r, const device T* b_r,
#else
 const device uint* sb_r,
#endif
 const device T* scores, const thread uint* sl, uint cnt, uint ebase, uint nb, uint lane, device T* yp) {
 constexpr bool rotS = (GT_P8_ROT != 0) && (C == 2 || C == 4);
 const uint sMask = rotS ? ((lane / uint(R)) & uint(C - 1)) : 0u;
 const uint rMask = (GT_P8_ROT != 0) ? (lane & uint(R - 1)) : 0u;
 float4 xf[C][4]; float xsum[C];
 _Pragma("clang loop unroll(full)")
 for (uint j = 0u; j < uint(C); ++j) {
  const device packed_ushort4* xa = (const device packed_ushort4*)(xr + sl[j ^ sMask] * 512u + lane * 16u);
  float s = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint h = 0u; h < 4u; ++h) {
   const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[h]));
   xf[j][h] = float4(vx);
   s += float(((vx[0] + vx[1]) + vx[2]) + vx[3]);
  }
  xsum[j] = s;
 }
 const uint slot = sl[min(lane / uint(R), cnt - 1u)], redLane = lane ^ (sMask * uint(R) + rMask);
 const float gate = float(scores[slot]);
 #pragma clang loop unroll(disable)
 for (uint i = 0u; i < uint(NR); ++i) {
  const uint n0 = nb + i * uint(R), first = ebase + n0;
  float acc[PAD] = {};
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < uint(R); ++r) {
   const uint rr = r ^ rMask;
   const uint2 pw = uint2(*(const device packed_uint2*)(w_r + (first + rr) * 64u + lane * 2u));
#if GT_FORM == 0
   const uint g = (first + rr) * 8u + (lane >> 2u);
   const float sc = float(s_r[g]), bi = float(b_r[g]);
#else
   const ushort2 pr = as_type<ushort2>(sb_r[(first + rr) * 8u + (lane >> 2u)]);
   const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
#endif
   float q[C] = {};
   _Pragma("clang loop unroll(full)")
   for (uint wi = 0u; wi < 2u; ++wi) {
    const uint w = pw[wi];
    const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 db = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 dc = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 dd = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const float4 wd0(float(da.x), float(db.x), float(dc.x), float(dd.x));
    const float4 wd1(float(da.y), float(db.y), float(dc.y), float(dd.y));
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < uint(C); ++j) {
     const float4 vx0 = xf[j][2u * wi], vx1 = xf[j][2u * wi + 1u];
     q[j] += (vx0[0] * wd0.x + vx0[1] * wd0.y + vx0[2] * wd0.z + vx0[3] * wd0.w);
     q[j] += (vx1[0] * wd1.x + vx1[1] * wd1.y + vx1[2] * wd1.z + vx1[3] * wd1.w);
    }
   }
   _Pragma("clang loop unroll(full)")
   for (uint j = 0u; j < uint(C); ++j) acc[j * uint(R) + r] = sc * q[j] + xsum[j] * bi;
  }
  const T val = T(qwen4_lane_sum<PAD>(acc, redLane));
  if (lane < cnt * uint(R)) yp[slot * 2048u + n0 + (lane % uint(R))] = T(float(val) * gate);
 }
}

// Cooperative TGP path for cnt=5..8 (C=6,8; 0 register spill; 2x fewer weight reads/decodes).
template <typename T, int C, int R, int S, int NR>
__attribute__((always_inline)) inline void gt_pkt8_tgp(
 const device T* xr, const device uint* w_r,
#if GT_FORM == 0
 const device T* s_r, const device T* b_r,
#else
 const device uint* sb_r,
#endif
 const device T* scores, const thread uint* sl, uint cnt, uint ebase, uint nb, uint sg, uint lane,
 threadgroup uint* tg_x, threadgroup float* tg_xsum, device T* yp) {
 for (uint j = sg; j < uint(C); j += uint(S)) {
  const device packed_ushort4* xa = (const device packed_ushort4*)(xr + sl[j] * 512u + lane * 16u);
  float sum = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint h = 0u; h < 4u; ++h) {
   const ushort4 raw = ushort4(xa[h]);
   const uint2 u = as_type<uint2>(raw);
   const uint off = ((j << 3u) + (h << 1u)) * 32u + lane;
   tg_x[off] = u.x; tg_x[off + 32u] = u.y;
   const vec<T, 4> vx = as_type<vec<T, 4>>(raw);
   sum += float(((vx[0] + vx[1]) + vx[2]) + vx[3]);
  }
  tg_xsum[j * 32u + lane] = sum;
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 constexpr bool rotS = (GT_P8_ROT != 0) && (C == 8);
 const uint sMask = rotS ? ((lane / uint(R)) & 7u) : 0u;
 const uint rMask = (GT_P8_ROT != 0) ? (lane & uint(R - 1)) : 0u;
 const uint slot = sl[min(lane / uint(R), cnt - 1u)], redLane = lane ^ (sMask * uint(R) + rMask);
 const float gate = float(scores[slot]);
 #pragma clang loop unroll(disable)
 for (uint i = 0u; i < uint(NR); ++i) {
  const uint n0 = nb + i * uint(R), first = ebase + n0;
  float acc[32] = {};
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < uint(R); ++r) {
   const uint rr = r ^ rMask;
   const uint2 pw = uint2(*(const device packed_uint2*)(w_r + (first + rr) * 64u + lane * 2u));
#if GT_FORM == 0
   const uint g = (first + rr) * 8u + (lane >> 2u);
   const float sc = float(s_r[g]), bi = float(b_r[g]);
#else
   const ushort2 pr = as_type<ushort2>(sb_r[(first + rr) * 8u + (lane >> 2u)]);
   const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
#endif
   float4 wd[4];
   _Pragma("clang loop unroll(full)")
   for (uint wi = 0u; wi < 2u; ++wi) {
    const uint w = pw[wi];
    const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 db = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 dc = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 dd = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    wd[2u * wi] = float4(float(da.x), float(db.x), float(dc.x), float(dd.x));
    wd[2u * wi + 1u] = float4(float(da.y), float(db.y), float(dc.y), float(dd.y));
   }
   _Pragma("clang loop unroll(full)")
   for (uint j = 0u; j < uint(C); ++j) {
    const uint js = j ^ sMask, xo = (js << 8u) + lane;
    float q = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint h = 0u; h < 4u; ++h) {
     const float4 vx = float4(as_type<vec<T, 4>>(uint2(tg_x[xo + h * 64u], tg_x[xo + h * 64u + 32u])));
     q += (vx[0] * wd[h].x + vx[1] * wd[h].y + vx[2] * wd[h].z + vx[3] * wd[h].w);
    }
    acc[j * uint(R) + r] = sc * q + tg_xsum[js * 32u + lane] * bi;
   }
  }
  const T val = T(qwen4_lane_sum<32>(acc, redLane));
  if (lane < cnt * uint(R)) yp[slot * 2048u + n0 + (lane % uint(R))] = T(float(val) * gate);
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""
 private static let gtSrc = """
constexpr uint TILES = uint(N) / uint(S * R * NR), B = uint(BAND);
const uint z = threadgroup_position_in_grid.z, tile = (z / B) % TILES, firstJob = (z / (B * TILES)) * B + (z % B);
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, nb = (tile * uint(S) + sg) * uint(R * NR);
const uint totalJobs = job_count[0];
threadgroup uint tg_x[2048];
threadgroup float tg_xsum[256];
for (uint job = firstJob; job < totalJobs; job += uint(JG)) {
 const uint info = jobs[job], cnt = info & 255u, ebase = (info >> 8u) * uint(N);
 const uint4 ps = ((const device uint4*)slots)[job];
 uint sl[8];
 _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) sl[j] = (ps[j >> 1u] >> (16u * (j & 1u))) & 65535u;
 _Pragma("clang loop unroll(full)") for (uint j = 1u; j < 8u; ++j) if (j >= cnt) sl[j] = sl[0];
#if GT_FORM == 0
#define GT_R xr, w_r, s_r, b_r, scores, sl, cnt, ebase, nb, lane, yp
#define GT_T xr, w_r, s_r, b_r, scores, sl, cnt, ebase, nb, sg, lane, tg_x, tg_xsum, yp
#else
#define GT_R xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp
#define GT_T xr, w_r, sb_r, scores, sl, cnt, ebase, nb, sg, lane, tg_x, tg_xsum, yp
#endif
 if (cnt >= 7u) gt_pkt8_tgp<T, 8, R, S, NR>(GT_T);
 else if (cnt >= 5u) gt_pkt8_tgp<T, 6, R, S, NR>(GT_T);
 else if (cnt == 4u) gt_pkt8_reg<T, 4, 16, R, NR>(GT_R);
 else if (cnt == 3u) gt_pkt8_reg<T, 3, 16, R, NR>(GT_R);
 else if (cnt == 2u) gt_pkt8_reg<T, 2, 8, R, NR>(GT_R);
 else gt_pkt8_reg<T, 1, 4, R, NR>(GT_R);
#undef GT_R
#undef GT_T
}
"""
}
