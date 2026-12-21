// Copyright © 2026 Eigen Labs. SPDX-License-Identifier: Apache-2.0
// P1 narrow verify W=2/3/4 on resident 195.7MB rotated SplitHead (0B extra RAM, -70MB/call).
// Kill: DARKBLOOM_QWEN4_SPLIT_HEAD_SMALL=0|force.
import Foundation
import MLX
import MLXLMCommon

extension Qwen4ExpSplitHead {
private static let smallSplitMode: String =
(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SPLIT_HEAD_SMALL"] ?? "")
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
private static let smallSplitEnabled = !["0", "false", "off", "no"].contains(smallSplitMode)
private static let smallSplitForced = smallSplitMode == "force"
private struct SmallCand {
let label: String
let rotate, terms, scan, seeds, list, refine, merge: MLXFast.MLXFastKernel.Launch
}
func withSmallTiles(
widths: [Int], limit: Int, sources: [MLXArray], probes8: [MLXArray],
full: @escaping (MLXArray) -> MLXArray,
baseline: (Int, MLXArray, MLXArray?) -> [MLXArray]
) -> Qwen4ExpSplitHead {
guard Self.smallSplitEnabled, Self.smallModeString != "pair8", Self.enabled,
!probes8.isEmpty, sources.count == 3
else { return self }
var copy = self
let nVocab = Self.smallVocab, k4 = Self.smallFP4Cols, k2 = 2048 - k4
let blocks32 = (limit + 31) / 32
var logs = [String]()
func makeCand(_ tc: Int, label: String, tn: Int, sg: Int) -> SmallCand? {
guard (2 ... 4).contains(tc), nVocab % tn == 0 else { return nil }
let pc = (limit + tn - 1) / tn
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", tc), ("WD", 8), ("SG", sg), ("WIDE", 0),
("LIMIT", limit), ("N_ROWS", nVocab), ("K4", k4), ("K2", k2),
]
return SmallCand(
label: label,
rotate: Self.smallRotateKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc)],
grid: (2048 * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[tc, 2048]], outputDTypes: [.float32]),
terms: Self.smallTermsKernel.prepare(
template: shape, grid: (256, 8, 1), threadGroup: (256, 1, 1),
outputShapes: [[tc, 8, 288], [8, 2048], [8, 24]], outputDTypes: [.float32, .float16, .float32]),
scan: Self.scanSmallKernel.prepare(
template: [
("T", DType.bfloat16), ("TC", tc), ("WD", 8), ("TN", tn), ("SG", sg),
("LIMIT", limit), ("N_ROWS", nVocab), ("K4", k4), ("K2", k2),
],
grid: (sg * 32, 1, pc), threadGroup: (sg * 32, 1, 1),
outputShapes: [[tc, nVocab], [pc, tc]], outputDTypes: [.uint16, .uint32]),
seeds: Self.smallSeedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc), ("LIMIT", limit), ("PART_COUNT", pc)],
grid: (1024, 1, tc), threadGroup: (1024, 1, 1), outputShapes: [[tc]], outputDTypes: [.uint32]),
list: Self.smallListKernel.prepare(
template: shape, grid: (blocks32 * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[nVocab + 1]], outputDTypes: [.uint32], initValue: 0),
refine: Self.refineSmallKernel.prepare(
template: [
("T", DType.bfloat16), ("TC", tc), ("LIMIT", limit), ("N_ROWS", nVocab),
("K4", k4), ("K2", k2), ("WORKERS", Self.smallWorkers),
],
grid: (Self.smallWorkers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[5 * tc + 1]], outputDTypes: [.uint32], initValue: 0),
merge: Self.mergeSmallKernel.prepare(
template: [("TC", tc)], grid: (tc, 1, 1), threadGroup: (tc, 1, 1),
outputShapes: [[tc], [tc]], outputDTypes: [.int32, .int32]))
}
func runCand(_ c: SmallCand, _ x: MLXArray, seedTokens: MLXArray) -> [MLXArray] {
self.runSmallCandidate(
rotate: c.rotate, terms: c.terms, scan: c.scan, seeds: c.seeds,
list: c.list, refine: c.refine, merge: c.merge, x, sources, seedTokens: seedTokens)
}
let pCount = probes8.count
var seen = Set<Int>()
let rawIdx = [0, 1, 2, 3, 16, 32, 48, 49, 50, 51,
pCount - 6, pCount - 5, pCount - 4, pCount - 3, pCount - 2, pCount - 1]
.filter { $0 >= 0 && $0 < pCount && seen.insert($0).inserted }
for tc in widths.filter({ (2 ... 4).contains($0) }).sorted() {
var windows = [(x: MLXArray, wantTok: MLXArray, wantNF: MLXArray)]()
let builtRefs: Bool = (try? withError { error -> Bool in
for s in rawIdx {
let x = contiguous(probes8[s][0..., 0 ..< tc, 0...])
guard let want = CBv2ParallelArgMax.pick(full(x).reshaped([tc, nVocab]), validVocab: limit)
else { return false }
try error.check()
try checkedEval(x, want.tokens, want.nonFinite)
windows.append((x, want.tokens.asType(.int32), want.nonFinite))
}
return !windows.isEmpty
}) ?? false
guard builtRefs else { logs.append("w\(tc)=refFail"); continue }
let none = MLXArray([Int32](repeating: -1, count: tc))
var verified = [SmallCand]()
for (label, tn, sg) in [("n32_s2", 32, 2), ("n32_s4", 32, 4), ("n64_s4", 64, 4)] {
guard let cand = makeCand(tc, label: label, tn: tn, sg: sg) else { continue }
let ok: Bool = (try? withError { error -> Bool in
for (idx, w) in windows.enumerated() {
let wrong = MLXArray((0 ..< tc).map {
Int32($0 == tc - 1 ? nVocab - 1 : ($0 == 0 ? -1 : (idx * 131 + $0 * 997) % limit))
})
let exactLast = concatenated([w.wantTok[0 ..< (tc - 1)], MLXArray([Int32(-1)])], axis: 0)
let earlyBreak = concatenated([w.wantTok[0 ..< 1], wrong[1 ..< tc]], axis: 0)
var checks = [MLXArray]()
for hint in [none, exactLast, earlyBreak, wrong] {
let got = runCand(cand, w.x, seedTokens: hint)
guard got.count == 3 else { return false }
checks += [all(got[1] .== w.wantNF), all((got[0] .== w.wantTok) .|| (w.wantNF .!= 0))]
}
try error.check()
try checkedEval(checks)
if !checks.allSatisfy({ $0.item(Bool.self) }) { return false }
}
return true
}) ?? false
if ok { verified.append(cand) }
}
guard !verified.isEmpty else { logs.append("w\(tc)=MISMATCH"); continue }
let winCount = min(3, windows.count)
let exactCases: [(x: MLXArray, seed: MLXArray)] = (0 ..< 3).map { r in
let w = windows[r % winCount]
return (w.x, concatenated([w.wantTok[0 ..< (tc - 1)], MLXArray([Int32(-1)])], axis: 0))
}
let earlyCases: [(x: MLXArray, seed: MLXArray)] = (0 ..< 3).map { r in
let w = windows[r % winCount]
let wrong = MLXArray((0 ..< tc).map { Int32($0 == tc - 1 ? -1 : (r * 503 + $0 * 997) % limit) })
return (w.x, concatenated([w.wantTok[0 ..< 1], wrong[1 ..< tc]], axis: 0))
}
let unseededCases: [MLXArray] = (0 ..< 3).map { r in windows[r % winCount].x }
let seedsReady: Bool = (try? withError { error -> Bool in
try error.check()
try checkedEval(exactCases.map(\.seed) + earlyCases.map(\.seed) + [none])
return true
}) ?? false
guard seedsReady else { logs.append("w\(tc)=seedEvalFail"); continue }
var best = verified[0]
for cand in verified.dropFirst() {
let faster: Bool = (try? withError { error -> Bool in
let won = try Qwen4ExpKernelChoice.preferAlternative(
"split small \(tc) \(cand.label) vs \(best.label)", outputs: 2,
timeGraphConstruction: false, trials: 8, cutoff: 0.985
) { alt, i in
let rw = earlyCases[i % 3]
let out = runCand(alt ? cand : best, rw.x, seedTokens: rw.seed)
return out.count == 3 ? [out[0], out[1]] : []
}
try error.check()
return won
}) ?? false
if faster { best = cand }
}
func raceRegime(
_ tag: String, _ cases: [(x: MLXArray, altSeed: MLXArray, baseSeed: MLXArray?)]
) -> Bool {
(try? withError { error -> Bool in
let won = try Qwen4ExpKernelChoice.preferAlternative(
"split small \(tc) \(best.label) \(tag) vs route", outputs: 2,
timeGraphConstruction: false, trials: 10, cutoff: 0.985
) { alt, i in
let c = cases[i % 3]
if alt {
let out = runCand(best, c.x, seedTokens: c.altSeed)
return out.count == 3 ? [out[0], out[1]] : []
}
return baseline(tc, c.x, c.baseSeed)
}
try error.check()
return won
}) ?? false
}
let winExact: Bool, winEarly: Bool, winNone: Bool
if Self.smallSplitForced {
winExact = true; winEarly = true; winNone = true
} else {
winExact = raceRegime("exact", exactCases.map { ($0.x, $0.seed, $0.seed) })
winEarly = winExact && raceRegime("early", earlyCases.map { ($0.x, $0.seed, $0.seed) })
winNone = winEarly && raceRegime("nil", unseededCases.map { ($0, none, nil) })
}
if winExact && winEarly && winNone {
copy.setSmallPlan(
tc, rotate: best.rotate, terms: best.terms, scan: best.scan,
seeds: best.seeds, list: best.list, refine: best.refine, merge: best.merge)
logs.append("w\(tc)=\(best.label)\(Self.smallSplitForced ? "(forced)" : "(ON)")")
} else {
let why = !winExact ? "ex" : (!winEarly ? "eb" : "nil")
logs.append("w\(tc)=kept(\(best.label),\(why))")
}
}
FileHandle.standardError.write(Data("[qwen4-split-head-small] [\(logs.joined(separator: " "))]\n".utf8))
return copy
}
private static let scanSmallKernel = MLXFast.metalKernel(
name: "qwen4_split_head_scan_small",
inputNames: ["scan_x", "meta", "w4", "w2", "sc", "bounds"],
outputNames: ["limits", "part_best"],
source: """
const uint tg = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint row0 = tg * uint(TN), thr = uint(SG) * 32u;
tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, WD));
typedef extents<int32_t, K4, dynamic_extent> Upper;
typedef extents<int32_t, K2, dynamic_extent> Lower;
tensor<device metal_fp4_e2m1_format, Upper, tensor_inline> W4(const_cast<device uchar*>(w4), Upper(N_ROWS));
tensor<device uint2b_format, Lower, tensor_inline> W2(const_cast<device uchar*>(w2), Lower(N_ROWS));
constexpr auto upper = matmul2d_descriptor(WD, TN, K4, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto lower = matmul2d_descriptor(WD, TN, K2, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<upper, execution_simdgroups<SG>> op4;
matmul2d<lower, execution_simdgroups<SG>> op2;
auto r4 = W4.slice(0, int(row0));
auto acc4 = op4.template get_destination_cooperative_tensor<decltype(X), decltype(r4), float>();
op4.run(X, r4, acc4);
auto x2 = X.slice(K4, 0);
auto r2 = W2.slice(0, int(row0));
auto acc2 = op2.template get_destination_cooperative_tensor<decltype(x2), decltype(r2), float>();
op2.run(x2, r2, acc2);
threadgroup ushort keys[TC][TN], guesses[TC][TN];
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
if (!acc4.is_valid_element(i)) continue;
const auto at = acc4.get_multidimensional_index(i);
const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
if (m >= uint(TC)) continue;
if (row < uint(LIMIT)) {
const device float* mt = meta + m * 24u;
const device float4* mt4 = (const device float4*)mt;
const device half4* bd = (const device half4*)(bounds + row * 8u);
const float norm = mt[8];
bool paired = uint(i) < uint(acc2.get_capacity()) && acc2.is_valid_element(i);
if (paired) { const auto at2 = acc2.get_multidimensional_index(i); paired = at2[0] == at[0] && at2[1] == at[1]; }
const float low = paired ? float(acc2[i]) : 0.0f;
const float v = acc4[i] * float(sc[row * 2u]) + (low - mt[16]) * float(sc[row * 2u + 1u]) + mt[9];
const float err = 0x1p-19f + dot(float4(bd[0]), mt4[0]) + dot(float4(bd[1]), mt4[1]);
const bool ok = paired && isfinite(norm) && isfinite(v) && isfinite(err);
keys[m][n] = ok ? ushort(plane_key(bfloat((v + err) * norm))) : ushort(0xffffu);
guesses[m][n] = ok ? ushort(plane_key(bfloat(v * norm))) : ushort(0u);
} else { keys[m][n] = 0u; guesses[m][n] = 0u; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint z = tid; z < uint(TC * TN); z += thr) {
const uint m = z / uint(TN), n = z % uint(TN);
if (row0 + n < uint(N_ROWS)) limits[m * uint(N_ROWS) + row0 + n] = keys[m][n];
}
if (tid < uint(TC)) {
const uint limN = metal::min(uint(TN), uint(LIMIT) > row0 ? uint(LIMIT) - row0 : 0u);
uint best = 0u;
for (uint n = 0u; n < limN; ++n) best = metal::max(best, (uint(guesses[tid][n]) << 16) | (65535u - ((row0 + n) >> 2u)));
part_best[tg * uint(TC) + tid] = best;
}
""",
header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
private static let refineSmallKernel = MLXFast.metalKernel(
name: "qwen4_split_head_refine_small",
inputNames: ["terms", "scan_x", "meta", "limits", "seeds", "list", "r2", "rs", "w", "scales", "biases"],
outputNames: ["state"],
source: """
const uint lane = thread_index_in_simdgroup, total = list[0];
constexpr int B4 = K4 / 256, B2 = K2 / 256;
uint scored = 0u;
_Pragma("clang loop unroll(disable)")
for (uint i = threadgroup_position_in_grid.x; i < total; i += uint(WORKERS)) {
const uint item = list[1u + i], row = item & 0x3ffffu, open = item >> 18u;
const device ushort* codes = (const device ushort*)(r2 + row * uint(K2 / 4));
const device half2* fine = (const device half2*)rs + row * uint(B2);
for (uint mask = open; mask != 0u; mask &= mask - 1u) {
const uint t = ctz(mask);
const uint nf = simd_broadcast_first(
lane == 0u ? atomic_load_explicit(&state[uint(TC) * 4u + t], memory_order_relaxed) : 0u);
if (nf != 0u) continue;
const uint bar = seeds[t];
const device float* mt = meta + t * 24u;
if (isfinite(mt[8])) {
float more = 0.0f, less = 0.0f;
_Pragma("clang loop unroll(full)") for (int b = 0; b < B2; ++b) {
const uint4 c = uint4(uint(codes[b * 32 + int(lane)]));
const float s = float(fine[b].x);
const float4 q0 = (float4((c >> uint4(0, 2, 4, 6)) & 3u) - 1.5f) * s;
const float4 q1 = (float4((c >> uint4(8, 10, 12, 14)) & 3u) - 1.5f) * s;
const device half4* x = (const device half4*)(scan_x + t * 2048u + uint(K4 + b * 256) + lane * 8u);
more += dot(q0, float4(x[0])) + dot(q1, float4(x[1]));
less += float(fine[b].y) * mt[B4 + b];
}
more = simd_sum(more);
const uint key = uint(limits[t * uint(N_ROWS) + row]);
const float was = float(as_type<bfloat>(ushort(key >= 0x8000u ? key ^ 0x8000u : ~key)));
const float now = was + metal::abs(was) * 0x1p-8f + (more - less * (1.0f - 0x1p-10f) + 0x1p-18f) * mt[8];
if (isfinite(now) && plane_key(T(now)) < bar) continue;
}
++scored;
const T value = T(plane_exact_row_raw<T>(w, scales, biases, terms, row, t, lane));
if (lane != 0u) continue;
if (!plane_finite(value)) { atomic_store_explicit(&state[uint(TC) * 4u + t], 1u, memory_order_relaxed); continue; }
const uint key = plane_key(value);
if (key < bar) continue;
atomic_fetch_max_explicit(&state[t * 4u + (row >> 16u)], (key << 16) | (65535u - (row & 65535u)), memory_order_relaxed);
}
}
if (lane == 0u && scored != 0u) {
const uint tiles = (scored + (threadgroup_position_in_grid.x & 3u)) >> 2u;
if (tiles != 0u) atomic_fetch_add_explicit(&state[uint(TC) * 5u], tiles, memory_order_relaxed);
}
""",
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true, atomicOutputs: true)
private static let mergeSmallKernel = MLXFast.metalKernel(
name: "qwen4_split_head_merge_small", inputNames: ["state"], outputNames: ["tokens", "flags"],
source: """
const uint t = thread_position_in_grid.x;
uint best = 0u, bp = 0u;
for (uint p = 0u; p < 4u; ++p) {
const uint c = state[t * 4u + p];
if (c != 0u && (best == 0u || (c >> 16) > (best >> 16))) { best = c; bp = p; }
}
tokens[t] = best == 0u ? 0 : int(bp * 65536u + (65535u - (best & 65535u)));
flags[t] = state[uint(TC) * 4u + t] != 0u ? 1 : 0;
""",
ensureRowContiguous: true)
}
