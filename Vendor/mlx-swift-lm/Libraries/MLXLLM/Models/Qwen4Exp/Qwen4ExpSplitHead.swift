// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXLMCommon
import MLXNN
/// Greedy tokens of two adjacent four-row verify windows from a head that is
/// screened in a rotated basis.
///
/// The rotation is the eigenbasis of the last sparse block's expert outputs,
/// taken from its `down_proj` weights, so most of a hidden state's norm falls
/// in the first columns. Those 1,024 columns are stored as fp4, the other
/// 1,024 in two bits: 197 MB a scan instead of 259 MB.
///
/// 1. `scan`: one matmul per format and an upper limit for every row.
/// 2. `list`: the rows whose limit reaches the exact score of a seed.
/// 3. `refine`: two more bits for a listed row, and its exact six-bit score if
///    its limit still reaches the seed.
///
/// The limits hold for any input and any stored rotation that passes the load
/// check of its singular values. A row's bound adds, per 256 columns, the norm
/// of what the codes leave out times the norm of the input there, and the
/// measured norm of what the stored rotation itself leaves out. The basis only
/// decides how many rows are listed. A non-finite input, or one whose squares
/// underflow, lists every row.
/// `DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT=0` turns it off. `=race` also times it at
/// load against the paired head, on probes whose noise has no preferred
/// direction, so that race undercounts what the rotation removes on text.
struct Qwen4ExpSplitHead {
private typealias Launch = MLXFast.MLXFastKernel.Launch
private let rotation: MLXArray
private var rotT: MLXArray?
private let mean: MLXArray
private let bank: [MLXArray]  // w4, w2, r2, sc, bounds, rs
private let rotate: Launch
private let terms: Launch
private let scan: Launch
private let seeds: Launch
private let list: Launch
private let refine: Launch
private let merge: Launch
private var small: [Int: Extra] = [:]
private var wide32: Extra? = nil
private var wideTiles: [Int: WideTile] = [:]
private struct Extra {
let rows: Int
let rotate, terms, scan, seeds, list, refine, merge: Launch
}
private struct WideTile {
let rows: Int
let terms, scan, seeds, list, refine, merge: Launch
}
private func runExtra(_ ex: Extra, _ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray] {
guard sources.count == 3, let y = ex.rotate([x, rotation]).first,
case let tm = ex.terms([x, y, mean]), tm.count == 3,
case let sc = ex.scan([tm[1], tm[2], bank[0], bank[1], bank[3], bank[4]]), sc.count == 2,
let bar = ex.seeds([tm[0], sc[1], seedTokens] + sources).first,
case let ls = ex.list([sc[0], bar]), !ls.isEmpty,
let state = ex.refine([tm[0], tm[1], tm[2], sc[0], bar] + ls + [bank[2], bank[5]] + sources).first
else { return [] }
let out = ex.merge([state])
return out.count == 2 ? out + [state] : []
}
func runSmall(_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray]? {
guard let ex = small[x.dim(1)] else { return nil }
let out = runExtra(ex, x, sources, seedTokens: seedTokens)
return out.count == 3 ? out : nil
}
func runWide32(_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray]? {
guard let ex = wide32, x.dim(1) == ex.rows else { return nil }
let out = runExtra(ex, x, sources, seedTokens: seedTokens)
return out.count == 3 ? out : nil
}
private func runWideTile(_ wt: WideTile, _ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray] {
guard sources.count == 3, let rotT else { return [] }
let y = matmul(x.reshaped([wt.rows, 2048]).asType(.float32), rotT)
guard case let tm = wt.terms([x, y, mean]), tm.count == 3,
case let sc = wt.scan([tm[1], tm[2], bank[0], bank[1], bank[3], bank[4]]), sc.count == 2,
let bar = wt.seeds([tm[0], sc[1], seedTokens] + sources).first,
let ls = wt.list([sc[0], bar]).first,
let state = wt.refine([tm[0], tm[1], tm[2], sc[0], bar, ls, bank[2], bank[5]] + sources).first
else { return [] }
let out = wt.merge([state])
return out.count == 2 ? out + [state] : []
}
func runWideTile(_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray]? {
let w = x.dim(1)
guard let wt = wideTiles[w] else { return nil }
let out = runWideTile(wt, x, sources, seedTokens: seedTokens)
return out.count == 3 ? out : nil
}
/// Extends the resident 195.7 MB rotated FP4+2b bank to wide widths (24/64/96/104/128)
/// using per-4-row-tile limits (4x smaller than per-row), coalesced uint4 tile listing,
/// and 2-bit r2 bound tightening before exact 6-bit rescue. Kill: DARKBLOOM_QWEN4_SPLIT_HEAD_WIDE=0.
func withWideTiles(
widths: [Int], limit: Int, sources: [MLXArray], probes8: [MLXArray],
full: @escaping (MLXArray) -> MLXArray,
baseline: (Int, MLXArray, MLXArray?) -> [MLXArray]
) -> Qwen4ExpSplitHead {
guard Self.wideSplitEnabled, Self.mode != "pair8", Self.enabled, rotT != nil,
!probes8.isEmpty, sources.count == 3
else { return self }
var copy = self
let cmpTiles = (limit + 3) / 4
var logs = [String]()
func makeTilePlan(_ tc: Int, tn: Int, sg: Int) -> WideTile? {
guard tc >= 16, tc <= 128, tc % 8 == 0, Self.n % tn == 0 else { return nil }
let planes = tc / 8, pc = (limit + tn - 1) / tn
let limTiles = max(Qwen4ExpPlaneHead.tiles, pc * (tn / 4))
let k4 = Self.fp4Columns, k2 = 2048 - k4
return WideTile(
rows: tc,
terms: Self.termsGenKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc), ("K4", k4)],
grid: (256, tc, 1), threadGroup: (256, 1, 1),
outputShapes: [[tc, 8, 288], [tc, 2048], [tc, 24]],
outputDTypes: [.float32, .float16, .float32]),
scan: (tn == 32 ? Self.scanWide32NoAtomKernel : Self.scanWideTileKernel).prepare(
template: [
("T", DType.bfloat16), ("WD", tc), ("TN", tn), ("SG", sg),
("LIMIT", limit), ("N_ROWS", Self.n), ("K4", k4), ("K2", k2),
("LT", limTiles), ("PC", pc),
],
grid: (sg * 32, 1, pc), threadGroup: (sg * 32, 1, 1),
outputShapes: [[planes, limTiles, 8], [planes, pc, 8]],
outputDTypes: [.uint16, .uint32]),
seeds: Qwen4ExpPlaneHead.wideSeedsLaunch(rows: tc, limit: limit, pc: pc),
list: Self.listTileKernel.prepare(
template: [("LIMIT", limit), ("LT", limTiles)],
grid: (32 * ((cmpTiles + 31) / 32), planes, 1), threadGroup: (32, 1, 1),
outputShapes: [[planes * limTiles + 1]], outputDTypes: [.uint32], initValue: 0),
refine: Self.refineTileKernel.prepare(
template: [
("T", DType.bfloat16), ("TC", tc), ("LIMIT", limit), ("LT", limTiles),
("K4", k4), ("K2", k2), ("WORKERS", Self.workers),
],
grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[5 * tc + 1]], outputDTypes: [.uint32], initValue: 0),
merge: Self.mergeTileKernel.prepare(
template: [("TC", tc)], grid: (tc, 1, 1), threadGroup: (tc, 1, 1),
outputShapes: [[tc], [tc]], outputDTypes: [.int32, .int32]))
}
for tc in widths.sorted() {
let planes = tc / 8
guard tc >= 16, tc <= 128, tc % 8 == 0, probes8.count >= planes else { continue }
// Representative probe slices covering clear winners, near ties, noise, zero, NaN/Inf/1e30.
var sliceStarts = [0]
if 2 * planes <= 48 { sliceStarts.append(planes) }
if 48 + planes <= probes8.count { sliceStarts.append(48) }
if 48 + 2 * planes <= probes8.count { sliceStarts.append(48 + planes) }
if probes8.count >= 2 * planes { sliceStarts.append(probes8.count - 2 * planes) }
sliceStarts.append(probes8.count - planes)
var seen = Set<Int>()
let starts = sliceStarts.filter { seen.insert($0).inserted }
var windows = [(x: MLXArray, wantTok: MLXArray, wantNF: MLXArray)]()
let builtRefs: Bool = (try? withError { error -> Bool in
for s in starts {
let x = concatenated(probes8[s ..< (s + planes)], axis: 1)
guard let want = CBv2ParallelArgMax.pick(full(x).reshaped([tc, Self.n]), validVocab: limit) else {
return false
}
try error.check()
try checkedEval(x, want.tokens, want.nonFinite)
windows.append((x, want.tokens.asType(.int32), want.nonFinite))
}
return !windows.isEmpty
}) ?? false
guard builtRefs else { logs.append("w\(tc)=refFail"); continue }
let none = MLXArray([Int32](repeating: -1, count: tc))
let specs: [(String, Int, Int)] =
tc == 24 ? [("n32_s2", 32, 2), ("n32_s4", 32, 4), ("n64_s4", 64, 4)] :
tc == 128 ? [("n32_s4", 32, 4), ("n32_s8", 32, 8), ("n64_s4", 64, 4), ("n64_s8", 64, 8)] :
[("n32_s4", 32, 4), ("n64_s4", 64, 4), ("n64_s8", 64, 8)]
var verified = [(label: String, plan: WideTile)]()
for (label, tn, sg) in specs {
guard let plan = makeTilePlan(tc, tn: tn, sg: sg) else { continue }
let ok: Bool = (try? withError { error -> Bool in
for (idx, w) in windows.enumerated() {
let wrong = MLXArray((0 ..< tc).map { Int32($0 == tc - 1 ? Self.n - 1 : ($0 == 0 ? -1 : (idx * 131 + $0 * 997) % limit)) })
let exactLast = concatenated([w.wantTok[0 ..< (tc - 1)], MLXArray([Int32(-1)])], axis: 0)
let halfBreak = concatenated([w.wantTok[0 ..< (tc / 2)], wrong[(tc / 2) ..< tc]], axis: 0)
var checks = [MLXArray]()
for hint in [none, exactLast, halfBreak] {
let got = self.runWideTile(plan, w.x, sources, seedTokens: hint)
guard got.count == 3 else { return false }
checks += [all(got[1] .== w.wantNF), all((got[0] .== w.wantTok) .|| (w.wantNF .!= 0))]
}
try error.check()
try checkedEval(checks)
if !checks.allSatisfy({ $0.item(Bool.self) }) { return false }
}
return true
}) ?? false
if ok { verified.append((label, plan)) }
}
guard !verified.isEmpty else { logs.append("w\(tc)=MISMATCH"); continue }
// Three distinct probe windows (>196MB cold past SLC per call) across 3 independent hint regimes:
// (1) exact-except-last, (2) early-break (wrong after first <=4 rows), (3) unseeded (nil).
let winCount = min(3, windows.count)
let earlyK = min(4, tc / 4)
let exactCases: [(x: MLXArray, seed: MLXArray)] = (0 ..< 3).map { r in
let w = windows[r % winCount]
let s = concatenated([w.wantTok[0 ..< (tc - 1)], MLXArray([Int32(-1)])], axis: 0)
return (w.x, s)
}
let earlyCases: [(x: MLXArray, seed: MLXArray)] = (0 ..< 3).map { r in
let w = windows[r % winCount]
let wrong = MLXArray((0 ..< tc).map { Int32($0 == tc - 1 ? -1 : (r * 503 + $0 * 997) % limit) })
let s = concatenated([w.wantTok[0 ..< earlyK], wrong[earlyK ..< tc]], axis: 0)
return (w.x, s)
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
"split wide \(tc) \(cand.label) vs \(best.label)", outputs: 2,
timeGraphConstruction: false, trials: 8, cutoff: 0.985
) { alt, i in
let rw = earlyCases[i % 3]
let out = self.runWideTile(alt ? cand.plan : best.plan, rw.x, sources, seedTokens: rw.seed)
return out.count == 3 ? [out[0], out[1]] : []
}
try error.check()
return won
}) ?? false
if faster { best = cand }
}
func raceRegime(_ tag: String, _ cases: [(x: MLXArray, altSeed: MLXArray, baseSeed: MLXArray?)]) -> Bool {
(try? withError { error -> Bool in
let won = try Qwen4ExpKernelChoice.preferAlternative(
"split wide \(tc) \(best.label) \(tag) vs served", outputs: 2,
timeGraphConstruction: false, trials: 10, cutoff: 0.985
) { alt, i in
let c = cases[i % 3]
if alt {
let out = self.runWideTile(best.plan, c.x, sources, seedTokens: c.altSeed)
return out.count == 3 ? [out[0], out[1]] : []
}
return baseline(tc, c.x, c.baseSeed)
}
try error.check()
return won
}) ?? false
}
let winExact: Bool
let winEarly: Bool
let winNone: Bool
if Self.wideSplitForced {
winExact = true; winEarly = true; winNone = true
} else {
winExact = raceRegime("exact", exactCases.map { ($0.x, $0.seed, $0.seed) })
winEarly = winExact && raceRegime("early", earlyCases.map { ($0.x, $0.seed, $0.seed) })
winNone = winEarly && raceRegime("nil", unseededCases.map { ($0, none, nil) })
}
if winExact && winEarly && winNone {
copy.wideTiles[tc] = best.plan
logs.append("w\(tc)=\(best.label)\(Self.wideSplitForced ? "(forced)" : "(ON)")")
} else {
let why = !winExact ? "ex" : (!winEarly ? "eb" : "nil")
logs.append("w\(tc)=kept(\(best.label),\(why))")
}
}
if copy.wideTiles.isEmpty { copy.rotT = nil }
FileHandle.standardError.write(
Data("[qwen4-split-head-wide] [\(logs.joined(separator: " "))]\n".utf8))
return copy
}
/// Reuses this `197 MB` bank (`0` extra weight bytes) for `W=1..4` and `Wide32`.
func withExtra(
widths: [Int], wide32 hasW32: Bool, limit: Int, sources: [MLXArray],
probes8: [MLXArray], full: @escaping (MLXArray) -> MLXArray
) -> Qwen4ExpSplitHead {
guard Self.mode != "pair8", Self.enabled, !probes8.isEmpty else { return self }
var copy = self
let blocks = (limit + 31) / 32
var logs = [String]()
func makePlan(_ tc: Int) -> Extra {
let wd = tc <= 8 ? 8 : 32, sg = tc <= 8 ? 2 : 4, wide = tc > 8 ? 1 : 0
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", tc), ("WD", wd), ("SG", sg), ("WIDE", wide),
("LIMIT", limit), ("N_ROWS", Self.n), ("K4", Self.fp4Columns), ("K2", 2048 - Self.fp4Columns),
]
let listOut = wide == 1 ? [[Self.n + 1], [Self.n]] : [[Self.n + 1]]
let listDT: [DType] = wide == 1 ? [.uint32, .uint32] : [.uint32]
return Extra(
rows: tc,
rotate: Self.rotateGenKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc)],
grid: (2048 * 32, wide == 1 ? 4 : 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[tc, 2048]], outputDTypes: [.float32]),
terms: Self.termsGenKernel.prepare(
template: shape, grid: (256, wd, 1), threadGroup: (256, 1, 1),
outputShapes: [[tc, 8, 288], [wd, 2048], [wd, 24]],
outputDTypes: [.float32, .float16, .float32]),
scan: Self.scanGenKernel.prepare(
template: shape, grid: (sg * 32, 1, blocks), threadGroup: (sg * 32, 1, 1),
outputShapes: [[tc, Self.n], [blocks, tc]], outputDTypes: [.uint16, .uint32]),
seeds: Self.seedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc), ("LIMIT", limit), ("PART_COUNT", blocks)],
grid: (1024, 1, tc), threadGroup: (1024, 1, 1), outputShapes: [[tc]], outputDTypes: [.uint32]),
list: (wide == 1 ? Self.listWideKernel : Self.listGenKernel).prepare(
template: shape, grid: (blocks * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: listOut, outputDTypes: listDT, initValue: 0),
refine: (wide == 1 ? Self.refineWideKernel : Self.refineGenKernel).prepare(
template: shape + [("WORKERS", Self.workers)],
grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[5 * tc + 1]], outputDTypes: [.uint32], initValue: 0),
merge: Self.mergeGenKernel.prepare(
template: [("TC", tc)], grid: (tc, 1, 1), threadGroup: (tc, 1, 1),
outputShapes: [[tc], [tc]], outputDTypes: [.int32, .int32]))
}
let targets = widths.filter { (1 ... 4).contains($0) }.sorted() + (hasW32 ? [32] : [])
for tc in targets {
let ex = makePlan(tc)
let groups = tc == 32 ? min(26, probes8.count / 4) : probes8.count
let ok = (try? withError { error in
let none = MLXArray([Int32](repeating: -1, count: tc))
for i in 0 ..< groups {
let x = tc == 32
? concatenated(probes8[(i * 4) ..< (i * 4 + 4)], axis: 1)
: contiguous(probes8[i][0..., 0 ..< tc, 0...])
guard let want = CBv2ParallelArgMax.pick(full(x).reshaped([tc, Self.n]), validVocab: limit) else {
return false
}
let other = MLXArray((0 ..< tc).map { Int32($0 == tc - 1 ? Self.n - 1 : (i * 131 + $0 * 997) % limit) })
var checks = [MLXArray]()
for hint in i % 8 == 0 ? [none, want.tokens.asType(.int32), other] : [none] {
let got = copy.runExtra(ex, x, sources, seedTokens: hint)
guard got.count == 3 else { return false }
checks += [all(got[1] .== want.nonFinite), all((got[0] .== want.tokens) .|| (want.nonFinite .!= 0))]
}
eval(checks); try error.check()
if !checks.allSatisfy({ $0.item(Bool.self) }) { return false }
}
return groups > 0
}) ?? false
logs.append("w\(tc)=\(ok ? "ON" : "MISMATCH")")
if ok { if tc == 32 { copy.wide32 = ex } else { copy.small[tc] = ex } }
}
FileHandle.standardError.write(
Data("[qwen4-split-head-ext] shared 197MB bank [\(logs.joined(separator: " "))]\n".utf8))
return copy
}
/// `[tokensA, flagsA, tokensB, flagsB, state]`, or empty on error.
/// `seedTokens`: `[8]` int32, ignored where below 0 or not below the limit.
func run(
_ a: MLXArray, _ b: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray
) -> [MLXArray] {
guard sources.count == 3, let y = rotate([a, b, rotation]).first,
case let x = terms([a, b, y, mean]), x.count == 3,
case let scanned = scan([x[1], x[2], bank[0], bank[1], bank[3], bank[4]]),
scanned.count == 2,
let bar = seeds([x[0], scanned[1], seedTokens] + sources).first,
let rows = list([scanned[0], bar]).first,
let state = refine(
[x[0], x[1], x[2], scanned[0], bar, rows, bank[2], bank[5]] + sources).first
else { return [] }
let out = merge([state])
return out.count == 4 ? out + [state] : []
}
// MARK: - Load
private static let mode: String =
(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT"] ?? "")
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
static let enabled = !["0", "false", "off", "no"].contains(mode)
private static let wideSplitMode: String =
(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SPLIT_HEAD_WIDE"] ?? "")
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
private static let wideSplitEnabled = !["0", "false", "off", "no"].contains(wideSplitMode)
private static let wideSplitForced = wideSplitMode == "force"
private static let n = Qwen4ExpPlaneHead.n
private static let fp4Columns = 1_024
private static let workers = 2_048
private static let chunk = 15_520
/// `[2048, 2048]` float16, strongest direction first. Read from weights only:
/// `D (sum_e E_e E_e^T) D`, `E_e` the experts' output projections and `D`
/// the RMS gain of the final hyper-connection norm.
static func basis(experts: MLXArray, scales: MLXArray, biases: MLXArray, norm: MLXArray) -> MLXArray? {
guard experts.shape == [256, 2048, 64], scales.shape == [256, 2048, 8],
biases.shape == scales.shape, norm.size == 8192
else { return nil }
return try? withError { error in
var gram = MLXArray.zeros([2048, 2048], dtype: .float32)
for first in stride(from: 0, to: 256, by: 32) {
let part = first ..< first + 32
let e = dequantized(
experts[part], scales: scales[part], biases: biases[part], groupSize: 64, bits: 4
).asType(.float32).transposed(1, 0, 2).reshaped([2048, -1])
gram = gram + matmul(e, e.transposed())
eval(gram)
}
let gain = 1 + norm.asType(.float32).reshaped([4, 2048])
let d = sqrt((gain * gain).mean(axis: 0))
gram = gram * d.expandedDimensions(axis: 0) * d.expandedDimensions(axis: 1)
gram = gram / gram.max()
let vectors = eigh(gram, stream: .cpu).1
let order = MLXArray((0 ..< 2048).map { Int32(2047 - $0) })
let rotation = contiguous(take(vectors, order, axis: 1).transposed().asType(.float16))
let finite = all(isFinite(rotation))
eval(rotation, finite)
try error.check()
return finite.item(Bool.self) ? rotation : nil
}
}
/// The packed head, or nil unless its tokens and flags equal the full head's
/// on every probe (and, with `=race`, it beats `current` at load).
static func prepare(
sources: [MLXArray], basis: MLXArray, limit: Int, probes: [MLXArray],
full: @escaping (MLXArray) -> MLXArray,
current: @escaping (MLXArray, MLXArray) -> [MLXArray]
) -> Qwen4ExpSplitHead? {
guard enabled, sources.count == 3, Qwen4ExpPlaneHead.seedV3WideSource != nil else {
return nil
}
let start = DispatchTime.now().uptimeNanoseconds
var verdict = "unavailable"
let built: Qwen4ExpSplitHead? = try? withError { error -> Qwen4ExpSplitHead? in
guard let head = Self(sources: sources, rotation: basis, limit: limit) else { return nil }
try error.check()
let none = MLXArray([Int32](repeating: -1, count: 8))
var pairs = [(MLXArray, MLXArray)]()
for (i, x) in probes.enumerated() {
let a = contiguous(x[0..., 0 ..< 4, 0...])
let b = contiguous(x[0..., 4 ..< 8, 0...])
guard let want = CBv2ParallelArgMax.pick(
full(x).reshaped([8, n]), validVocab: limit)
else { return nil }
let other = MLXArray((0 ..< 8).map { Int32($0 == 7 ? n - 1 : (i * 131 + $0 * 997) % limit) })
var checks = [MLXArray]()
for hint in i % 8 == 0 ? [none, want.tokens.asType(.int32), other] : [none] {
let got = head.run(a, b, sources, seedTokens: hint)
guard got.count == 5 else { return nil }
let tokens = concatenated([got[0], got[2]]), flags = concatenated([got[1], got[3]])
checks += [
all(flags .== want.nonFinite),
all((tokens .== want.tokens) .|| (want.nonFinite .!= 0)),
]
}
eval(checks)
try error.check()
guard checks.allSatisfy({ $0.item(Bool.self) }) else {
verdict = "probe MISMATCH"
return nil
}
if pairs.count < 3 { pairs.append((a, b)) }
}
let faster = try mode != "race" || Qwen4ExpKernelChoice.preferAlternative(
"plane head split vs pair8", outputs: 4
) { alternative, i in
let (a, b) = pairs[i % 3]
return Array(
(alternative ? head.run(a, b, sources, seedTokens: none) : current(a, b)).prefix(4))
}
try error.check()
verdict = "\(probes.count)/\(probes.count) probes ok, selected=\(faster ? "yes" : "no")"
return faster ? head : nil
}
let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
FileHandle.standardError.write(
Data("[qwen4-plane-head-split] \(verdict), \(String(format: "%.0f", ms)) ms\n".utf8))
return built
}
private init?(sources: [MLXArray], rotation: MLXArray, limit: Int) {
let k4 = Self.fp4Columns, k2 = 2048 - Self.fp4Columns
let rot = rotation.asType(.float32)
// A row's fixed allowance is scaled by the rotated input's block norms, so the
// stored rotation must not shrink any input by more than the allowance's 2^-5.
// `|R R^T - I|` in the row-sum norm bounds how far its singular values are from 1.
let defect = abs(matmul(rot, rot.transposed()) - MLXArray.eye(2048, dtype: .float32))
.sum(axis: 1).max()
eval(defect)
guard defect.item(Float.self) <= 0x1p-5 else { return nil }
func rows(_ first: Int) -> MLXArray {
let part = first ..< min(first + Self.chunk, Self.n)
// In float32: the kernel computes in the type of its scales, and bf16
// rows would differ from the exact score's by more than the bounds allow.
return dequantized(
sources[0][part], scales: sources[1][part].asType(.float32),
biases: sources[2][part].asType(.float32), groupSize: 64, bits: 6)
}
let starts = Array(stride(from: 0, to: Self.n, by: Self.chunk))
var total = MLXArray.zeros([2048], dtype: .float32)
for first in starts {
let part = rows(first)
total = total + part[0 ..< min(part.dim(0), max(limit - first, 0))].sum(axis: 0)
eval(total)
}
let mean = total / Float(limit)
let meanNorm = sqrt((mean * mean).sum())
var parts = [[MLXArray]]()
for first in starts {
let w = rows(first) - mean
let turned = matmul(w, rot.transposed())
let lost = w - matmul(turned, rot)
let part = first ..< first + w.dim(0)
let reach = 63 * abs(sources[1][part].asType(.float32)) + abs(sources[2][part].asType(.float32))
// What every bound of a row adds: the part of the row the stored rotation
// misses, the rounding of the rotated input and of the exact score, the mean's dot.
let extra =
(sqrt((lost * lost).sum(axis: 1)) + sqrt(64 * (reach * reach).sum(axis: 1)) * 0x1p-12
+ meanNorm * 0x1p-16) * (1 + 0x1p-5)
let packed = Self.packKernel(
[turned, extra], template: [("K4", k4), ("K2", k2)],
grid: (32, 8, w.dim(0)), threadGroup: (32, 8, 1),
outputShapes: [
[w.dim(0), k4 / 2], [w.dim(0), k2 / 4], [w.dim(0), k2 / 4], [w.dim(0), 2],
[w.dim(0), 8], [w.dim(0), k2 / 128],
],
outputDTypes: [.uint8, .uint8, .uint8, .float16, .float16, .float16])
guard packed.count == 6 else { return nil }
eval(packed)
parts.append(packed)
}
self.bank = (0 ..< 6).map { i in contiguous(concatenated(parts.map { $0[i] })) }
self.rotation = rotation
let rt: MLXArray? = Self.wideSplitEnabled ? contiguous(rot.transposed()) : nil
self.rotT = rt
self.mean = contiguous(mean)
eval(bank + [self.mean] + (rt.map { [$0] } ?? []))
let blocks = (limit + 31) / 32
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n), ("K4", k4), ("K2", k2),
]
rotate = Self.rotateKernel.prepare(
template: [("T", DType.bfloat16)], grid: (2048 * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[8, 2048]], outputDTypes: [.float32])
terms = Self.termsKernel.prepare(
template: shape, grid: (256, 8, 1), threadGroup: (256, 1, 1),
outputShapes: [[8, 8, 288], [8, 2048], [8, 24]], outputDTypes: [.float32, .float16, .float32])
scan = Self.scanKernel.prepare(
template: shape, grid: (64, 1, blocks), threadGroup: (64, 1, 1),
outputShapes: [[Self.n, 8], [blocks, 8]], outputDTypes: [.uint16, .uint32])
seeds = Self.seedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", blocks)],
grid: (1024, 1, 8), threadGroup: (1024, 1, 1), outputShapes: [[8]], outputDTypes: [.uint32])
list = Self.listKernel.prepare(
template: [("LIMIT", limit)], grid: (blocks * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[Self.n + 1]], outputDTypes: [.uint32], initValue: 0)
refine = Self.refineKernel.prepare(
template: shape + [("WORKERS", Self.workers)],
grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0)
merge = Qwen4ExpPlaneHead.mergePair8Kernel.prepare(
grid: (8, 1, 1), threadGroup: (8, 1, 1),
outputShapes: [[4], [4], [4], [4]], outputDTypes: [.int32, .int32, .int32, .int32])
}
// MARK: - W=1..4 & Wide32 Kernels (shared 197 MB bank)
private static let rotateGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_rot_gen", inputNames: ["x", "rot"], outputNames: ["y"],
source: """
const uint row = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
const uint base = threadgroup_position_in_grid.y * 8u;
const uint nt = uint(TC) > 8u ? 8u : uint(TC);
float sums[8] = {};
for (uint k = 0; k < 8u; ++k) {
const uint at = k * 256u + lane * 8u;
const device half4* q = (const device half4*)(rot + row * 2048u + at);
const float4 q0 = float4(q[0]), q1 = float4(q[1]);
for (uint t = 0; t < nt; ++t) {
const device T* v = x + (base + t) * 2048u + at;
sums[t] += dot(q0, float4(v[0], v[1], v[2], v[3])) + dot(q1, float4(v[4], v[5], v[6], v[7]));
}
}
for (uint t = 0; t < nt; ++t) {
const float v = simd_sum(sums[t]);
if (lane == 0u) y[(base + t) * 2048u + row] = v;
}
""",
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
private static let termsGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_terms_gen", inputNames: ["x", "y", "mean"],
outputNames: ["terms", "scan_x", "meta"],
source: """
const uint t = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
const uint at = (t * 8u + block) * 256u + lane * 8u;
device float* mt = meta + t * 24u;
if (t >= uint(TC)) {
((device half4*)(scan_x + at))[0] = half4(0.0h);
((device half4*)(scan_x + at))[1] = half4(0.0h);
if (block == 0u && lane < 24u) mt[lane] = 0.0f;
return;
}
threadgroup float parts[8], extra[8], tops[8], inverse[1];
const device T* v = x + at;
device float* p = terms + (t * 8u + block) * 288u;
const float4 va = float4(v[0], v[1], v[2], v[3]), vb = float4(v[4], v[5], v[6], v[7]);
((device float4*)p)[2u * lane] = va;
((device float4*)p)[2u * lane + 1u] = vb;
p[256u + lane] = plane_lane_sum(v);
const device float4* m = (const device float4*)(mean + block * 256u + lane * 8u);
const float part = simd_sum(dot(va, va) + dot(vb, vb));
const float mid = simd_sum(dot(va, m[0]) + dot(vb, m[1]));
const float4 big = metal::max(metal::abs(va), metal::abs(vb));
const float top = simd_max(metal::max(metal::max(big.x, big.y), metal::max(big.z, big.w)));
if (lane == 0u) { parts[block] = part; extra[block] = mid; tops[block] = top; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && block == 0u) {
float total = 0.0f, dotted = 0.0f, peak = 0.0f;
for (uint k = 0; k < 8u; ++k) { total += parts[k]; dotted += extra[k]; peak = metal::max(peak, tops[k]); }
const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
const bool ok = isfinite(norm) && norm < 1.0e15f && (total >= 0x1p-80f || peak == 0.0f);
const float safe = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
inverse[0] = ok && total > 0.0f ? 1.0f / safe : 0.0f;
mt[8] = safe; mt[9] = ok ? dotted * inverse[0] : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const device float4* r = (const device float4*)(y + at);
const float4 ra = r[0] * inverse[0], rb = r[1] * inverse[0];
const half4 ha = half4(ra), hb = half4(rb);
((device half4*)(scan_x + at))[0] = ha;
((device half4*)(scan_x + at))[1] = hb;
const float size = simd_sum(dot(ra, ra) + dot(rb, rb));
const float sum = simd_sum(dot(float4(ha), 1.0f) + dot(float4(hb), 1.0f));
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u) {
const bool ok = inverse[0] > 0.0f || parts[block] == 0.0f;
mt[block] = ok ? metal::sqrt(metal::max(size, 0.0f)) * (1.0f + 0x1p-10f) + 0x1p-10f : 1.0f;
extra[block] = block >= uint(K4 / 256) ? sum : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && block == 0u) {
float total = 0.0f; for (uint k = 0; k < 8u; ++k) total += extra[k];
mt[16] = 1.5f * total;
}
""",
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
private static let scanGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_scan_gen", inputNames: ["scan_x", "meta", "w4", "w2", "sc", "bounds"],
outputNames: ["limits", "part_best"],
source: """
const uint tg = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint row0 = tg * 32u, thr = uint(SG) * 32u;
tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, WD));
typedef extents<int32_t, K4, dynamic_extent> Upper;
typedef extents<int32_t, K2, dynamic_extent> Lower;
tensor<device metal_fp4_e2m1_format, Upper, tensor_inline> W4(const_cast<device uchar*>(w4), Upper(N_ROWS));
tensor<device uint2b_format, Lower, tensor_inline> W2(const_cast<device uchar*>(w2), Lower(N_ROWS));
constexpr auto upper = matmul2d_descriptor(WD, 32, K4, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto lower = matmul2d_descriptor(WD, 32, K2, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<upper, execution_simdgroups<SG>> op4;
matmul2d<lower, execution_simdgroups<SG>> op2;
auto r4 = W4.slice(0, int(row0));
auto acc4 = op4.template get_destination_cooperative_tensor<decltype(X), decltype(r4), float>();
op4.run(X, r4, acc4);
auto x2 = X.slice(K4, 0);
auto r2 = W2.slice(0, int(row0));
auto acc2 = op2.template get_destination_cooperative_tensor<decltype(x2), decltype(r2), float>();
op2.run(x2, r2, acc2);
threadgroup ushort keys[WD][32], guesses[WD][32];
for (uint z = tid; z < uint(WD * 32); z += thr) { keys[z >> 5u][z & 31u] = 0u; guesses[z >> 5u][z & 31u] = 0u; }
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
if (!acc4.is_valid_element(i)) continue;
const auto at = acc4.get_multidimensional_index(i);
const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
if (m >= uint(TC) || row >= uint(LIMIT)) continue;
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
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint z = tid; z < uint(TC * 32); z += thr) {
const uint m = z >> 5u, n = z & 31u;
limits[m * uint(N_ROWS) + row0 + n] = keys[m][n];
}
if (tid < uint(TC)) {
uint best = 0u;
for (uint n = 0; n < 32u; ++n) best = metal::max(best, (uint(guesses[tid][n]) << 16) | (65535u - ((row0 + n) >> 2u)));
part_best[tg * uint(TC) + tid] = best;
}
""",
header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
private static let listGenSource = """
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.x * 32u + lane;
uint open = 0u;
if (row < uint(LIMIT)) {
for (uint t = 0; t < uint(TC); ++t) if (uint(limits[t * uint(N_ROWS) + row]) >= seeds[t]) open |= 1u << t;
}
const uint hit = open != 0u ? 1u : 0u, count = simd_sum(hit);
if (count == 0u) return;
uint at = 0u;
if (lane == 0u) at = atomic_fetch_add_explicit(&list[0], count, memory_order_relaxed);
at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(hit);
if (hit != 0u) {
if (WIDE) { atomic_store_explicit(&list[1u + at], row, memory_order_relaxed); open_mask[row] = open; }
else atomic_store_explicit(&list[1u + at], row | (open << 18u), memory_order_relaxed);
}
"""
private static let listGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_list_gen", inputNames: ["limits", "seeds"], outputNames: ["list"],
source: listGenSource.replacingOccurrences(of: "open_mask[row] = open;", with: ""),
ensureRowContiguous: true, atomicOutputs: true)
private static let listWideKernel = MLXFast.metalKernel(
name: "qwen4_split_head_list_wide", inputNames: ["limits", "seeds"], outputNames: ["list", "open_mask"],
source: listGenSource, ensureRowContiguous: true, atomicOutputs: true)
private static let refineGenSource = """
const uint lane = thread_index_in_simdgroup, total = list[0];
constexpr int B4 = K4 / 256, B2 = K2 / 256;
uint scored = 0u;
for (uint i = threadgroup_position_in_grid.x; i < total; i += uint(WORKERS)) {
const uint item = list[1u + i], row = WIDE ? item : (item & 0x3ffffu);
const uint open = WIDE ? OPEN_EXPR : (item >> 18u);
const device ushort* codes = (const device ushort*)(r2 + row * uint(K2 / 4));
const device half2* fine = (const device half2*)rs + row * uint(B2);
float4 q[B2][2];
for (int b = 0; b < B2; ++b) {
const uint4 c = uint4(uint(codes[b * 32 + int(lane)]));
const float s = float(fine[b].x);
q[b][0] = (float4((c >> uint4(0, 2, 4, 6)) & 3u) - 1.5f) * s;
q[b][1] = (float4((c >> uint4(8, 10, 12, 14)) & 3u) - 1.5f) * s;
}
for (uint t = 0; t < uint(TC); ++t) {
if ((open & (1u << t)) == 0u) continue;
const device float* mt = meta + t * 24u;
if (isfinite(mt[8])) {
float more = 0.0f, less = 0.0f;
for (int b = 0; b < B2; ++b) {
const device half4* x = (const device half4*)(scan_x + t * 2048u + uint(K4 + b * 256) + lane * 8u);
more += dot(q[b][0], float4(x[0])) + dot(q[b][1], float4(x[1]));
less += float(fine[b].y) * mt[B4 + b];
}
more = simd_sum(more);
const uint key = uint(limits[t * uint(N_ROWS) + row]);
const float was = float(as_type<bfloat>(ushort(key >= 0x8000u ? key ^ 0x8000u : ~key)));
const float now = was + metal::abs(was) * 0x1p-8f + (more - less * (1.0f - 0x1p-10f) + 0x1p-18f) * mt[8];
if (isfinite(now) && plane_key(T(now)) < seeds[t]) continue;
}
++scored;
const T value = T(plane_exact_row_raw<T>(w, scales, biases, terms, row, t, lane));
if (lane != 0u) continue;
if (!plane_finite(value)) { atomic_store_explicit(&state[uint(TC) * 4u + t], 1u, memory_order_relaxed); continue; }
const uint key = plane_key(value);
if (key < seeds[t]) continue;
atomic_fetch_max_explicit(&state[t * 4u + (row >> 16u)], (key << 16) | (65535u - (row & 65535u)), memory_order_relaxed);
}
}
if (lane == 0u && scored != 0u) atomic_fetch_add_explicit(&state[uint(TC) * 5u], (scored + 3u) / 4u, memory_order_relaxed);
"""
private static let refineGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_refine_gen",
inputNames: ["terms", "scan_x", "meta", "limits", "seeds", "list", "r2", "rs", "w", "scales", "biases"],
outputNames: ["state"],
source: refineGenSource.replacingOccurrences(of: "OPEN_EXPR", with: "0u"),
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true, atomicOutputs: true)
private static let refineWideKernel = MLXFast.metalKernel(
name: "qwen4_split_head_refine_wide",
inputNames: ["terms", "scan_x", "meta", "limits", "seeds", "list", "open_mask", "r2", "rs", "w", "scales", "biases"],
outputNames: ["state"],
source: refineGenSource.replacingOccurrences(of: "OPEN_EXPR", with: "open_mask[row]"),
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true, atomicOutputs: true)
private static let scanWideMatmulPrelude = """
const uint tg = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint row0 = tg * uint(TN);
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
"""
private static let scanWideElemKeys = """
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
const uint kr = ok ? plane_key(bfloat((v + err) * norm)) : 0xffffu;
const uint sr = ok ? plane_key(bfloat(v * norm)) : 0u;
"""
private static let scanWide32NoAtomKernel = MLXFast.metalKernel(
name: "qwen4_split_head_scan_wide32_noatom",
inputNames: ["scan_x", "meta", "w4", "w2", "sc", "bounds"],
outputNames: ["limits", "part_best"],
source: scanWideMatmulPrelude + """
threadgroup ushort2 keys[WD][32];
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
if (!acc4.is_valid_element(i)) continue;
const auto at = acc4.get_multidimensional_index(i);
const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
if (m < uint(WD) && row < uint(LIMIT)) {
""" + scanWideElemKeys + """
keys[m][n] = ushort2(ushort(kr), ushort(sr));
} else if (m < uint(WD) && n < 32u) {
keys[m][n] = ushort2(0);
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint t = tid >> 3u; t < uint(WD); t += uint(SG) * 4u) {
const uint lt = tid & 7u, tile = (row0 >> 2u) + lt;
device ushort* lim = limits + ((t >> 3u) * uint(LT) + tile) * 8u + (t & 7u);
uint best_w = 0u;
if (tile * 4u < uint(LIMIT)) {
const uint bn = lt * 4u;
const ushort2 ka = metal::max(keys[t][bn], keys[t][bn + 1u]);
const ushort2 kb = metal::max(keys[t][bn + 2u], keys[t][bn + 3u]);
const ushort2 win = metal::max(ka, kb);
*lim = win.x;
best_w = (uint(win.y) << 16) | (65535u - tile);
} else { *lim = 0; }
best_w = metal::max(best_w, simd_shuffle_xor(best_w, 4));
best_w = metal::max(best_w, simd_shuffle_xor(best_w, 2));
best_w = metal::max(best_w, simd_shuffle_xor(best_w, 1));
if (lt == 0u) part_best[((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u)] = best_w;
}
""",
header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
private static let scanWideTileKernel = MLXFast.metalKernel(
name: "qwen4_split_head_scan_wide_tile",
inputNames: ["scan_x", "meta", "w4", "w2", "sc", "bounds"],
outputNames: ["limits", "part_best"],
source: scanWideMatmulPrelude + """
const uint thr = uint(SG) * 32u;
constexpr uint TILES_N = uint(TN) / 4u;
threadgroup atomic_uint tg_kt[WD][TILES_N];
threadgroup atomic_uint tg_best[WD];
for (uint z = tid; z < uint(WD) * TILES_N; z += thr) {
atomic_store_explicit(&tg_kt[z / TILES_N][z % TILES_N], 0u, memory_order_relaxed);
}
for (uint m = tid; m < uint(WD); m += thr) {
atomic_store_explicit(&tg_best[m], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
if (!acc4.is_valid_element(i)) continue;
const auto at = acc4.get_multidimensional_index(i);
const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
if (m >= uint(WD) || row >= uint(LIMIT)) continue;
""" + scanWideElemKeys + """
atomic_fetch_max_explicit(&tg_kt[m][n >> 2u], kr & 0xffffu, memory_order_relaxed);
atomic_fetch_max_explicit(&tg_best[m], (sr << 16) | (65535u - (row >> 2u)), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint z = tid; z < uint(WD) * TILES_N; z += thr) {
const uint m = z / TILES_N, lt = z % TILES_N, tile = (row0 >> 2u) + lt;
device ushort* lim = limits + ((m >> 3u) * uint(LT) + tile) * 8u + (m & 7u);
*lim = (tile * 4u < uint(LIMIT)) ? ushort(atomic_load_explicit(&tg_kt[m][lt], memory_order_relaxed)) : ushort(0);
}
for (uint m = tid; m < uint(WD); m += thr) {
part_best[((m >> 3u) * uint(PC) + tg) * 8u + (m & 7u)] = atomic_load_explicit(&tg_best[m], memory_order_relaxed);
}
""",
header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
private static let mergeTileKernel = MLXFast.metalKernel(
name: "qwen4_split_head_merge_tile", inputNames: ["state"], outputNames: ["tokens", "flags"],
source: """
const uint t = thread_position_in_grid.x;
if (t >= uint(TC)) return;
uint best = 0u, bp = 0u;
for (uint p = 0; p < 4u; ++p) {
const uint c = state[t * 4u + p];
if (c != 0u && (best == 0u || (c >> 16) > (best >> 16))) { best = c; bp = p; }
}
tokens[t] = best == 0u ? 0 : int(bp * 65536u + (65535u - (best & 65535u)));
flags[t] = state[uint(TC) * 4u + t] != 0u ? 1 : 0;
""",
ensureRowContiguous: true)
private static let listTileKernel = MLXFast.metalKernel(
name: "qwen4_split_head_list_tile",
inputNames: ["limits", "seeds"], outputNames: ["list"],
source: """
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.x * 32u + lane;
const uint plane = threadgroup_position_in_grid.y;
uint open = 0u;
if (tile * 4u < uint(LIMIT)) {
const device ushort* lim = limits + (plane * uint(LT) + tile) * 8u;
const device uint* bar = seeds + plane * 8u;
const ushort4 lo = *(const device ushort4*)(lim);
const ushort4 hi = *(const device ushort4*)(lim + 4u);
if (uint(lo[0]) >= bar[0]) open |= 1u;
if (uint(lo[1]) >= bar[1]) open |= 2u;
if (uint(lo[2]) >= bar[2]) open |= 4u;
if (uint(lo[3]) >= bar[3]) open |= 8u;
if (uint(hi[0]) >= bar[4]) open |= 16u;
if (uint(hi[1]) >= bar[5]) open |= 32u;
if (uint(hi[2]) >= bar[6]) open |= 64u;
if (uint(hi[3]) >= bar[7]) open |= 128u;
}
const uint hit = open != 0u ? 1u : 0u, count = simd_sum(hit);
if (count == 0u) return;
uint at = 0u;
if (lane == 0u) at = atomic_fetch_add_explicit(&list[0], count, memory_order_relaxed);
at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(hit);
if (hit != 0u) atomic_store_explicit(&list[1u + at], tile | (plane << 16u) | (open << 20u), memory_order_relaxed);
""",
ensureRowContiguous: true, atomicOutputs: true)
private static let refineTileKernel = MLXFast.metalKernel(
name: "qwen4_split_head_refine_tile",
inputNames: ["terms", "scan_x", "meta", "limits", "seeds", "list", "r2", "rs", "w", "scales", "biases"],
outputNames: ["state"],
source: """
const uint lane = thread_index_in_simdgroup, total = list[0];
constexpr int B4 = K4 / 256, B2 = K2 / 256;
uint scored = 0u;
_Pragma("clang loop unroll(disable)")
for (uint i = threadgroup_position_in_grid.x; i < total; i += uint(WORKERS)) {
const uint item = list[1u + i], tile = item & 0xffffu, plane = (item >> 16u) & 0xfu, open = item >> 20u;
const uint rowBase = tile * 4u, limOff = (plane * uint(LT) + tile) * 8u;
for (uint r = 0u; r < 4u; ++r) {
const uint row = rowBase + r;
if (row >= uint(LIMIT)) break;
const device ushort* codes = (const device ushort*)(r2 + row * uint(K2 / 4));
const device half2* fine = (const device half2*)rs + row * uint(B2);
float4 q[B2][2];
_Pragma("clang loop unroll(full)") for (int b = 0; b < B2; ++b) {
const uint4 c = uint4(uint(codes[b * 32 + int(lane)]));
const float s = float(fine[b].x);
q[b][0] = (float4((c >> uint4(0, 2, 4, 6)) & 3u) - 1.5f) * s;
q[b][1] = (float4((c >> uint4(8, 10, 12, 14)) & 3u) - 1.5f) * s;
}
for (uint mask = open; mask != 0u; mask &= mask - 1u) {
const uint lt = ctz(mask), t = plane * 8u + lt;
const uint nf = simd_broadcast_first(
lane == 0u ? atomic_load_explicit(&state[uint(TC) * 4u + t], memory_order_relaxed) : 0u);
if (nf != 0u) continue;
const uint bar = seeds[t];
const device float* mt = meta + t * 24u;
if (isfinite(mt[8])) {
float more = 0.0f, less = 0.0f;
_Pragma("clang loop unroll(full)") for (int b = 0; b < B2; ++b) {
const device half4* x = (const device half4*)(scan_x + t * 2048u + uint(K4 + b * 256) + lane * 8u);
more += dot(q[b][0], float4(x[0])) + dot(q[b][1], float4(x[1]));
less += float(fine[b].y) * mt[B4 + b];
}
more = simd_sum(more);
const uint key = uint(limits[limOff + lt]);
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
}
if (lane == 0u && scored != 0u) atomic_fetch_add_explicit(&state[uint(TC) * 5u], (scored + 3u) / 4u, memory_order_relaxed);
""",
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true, atomicOutputs: true)
private static let mergeGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_merge_gen", inputNames: ["state"], outputNames: ["tokens", "flags"],
source: """
const uint t = threadgroup_position_in_grid.x;
uint best = 0u, bp = 0u;
for (uint p = 0; p < 4u; ++p) {
const uint c = state[t * 4u + p];
if (c != 0u && (best == 0u || (c >> 16) > (best >> 16))) { best = c; bp = p; }
}
tokens[t] = best == 0u ? 0 : int(bp * 65536u + (65535u - (best & 65535u)));
flags[t] = state[uint(TC) * 4u + t] != 0u ? 1 : 0;
""",
ensureRowContiguous: true)
// MARK: - Kernels
private static let rotateKernel = MLXFast.metalKernel(
name: "qwen4_split_head_rotate", inputNames: ["a", "b", "rot"], outputNames: ["y"],
source: rotateSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
private static let termsKernel = MLXFast.metalKernel(
name: "qwen4_split_head_terms", inputNames: ["a", "b", "y", "mean"],
outputNames: ["terms", "scan_x", "meta"],
source: termsSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
private static let scanKernel = MLXFast.metalKernel(
name: "qwen4_split_head_scan", inputNames: ["scan_x", "meta", "w4", "w2", "sc", "bounds"],
outputNames: ["limits", "part_best"],
source: scanSource, header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
private static let seedKernel = MLXFast.metalKernel(
name: "qwen4_split_head_seed",
inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"], outputNames: ["seeds"],
source: Qwen4ExpPlaneHead.seedV3WideSource ?? "", header: Qwen4ExpPlaneHead.headerV3,
ensureRowContiguous: true)
private static let listKernel = MLXFast.metalKernel(
name: "qwen4_split_head_list", inputNames: ["limits", "seeds"], outputNames: ["list"],
source: listSource, ensureRowContiguous: true, atomicOutputs: true)
private static let refineKernel = MLXFast.metalKernel(
name: "qwen4_split_head_refine",
inputNames: [
"terms", "scan_x", "meta", "limits", "seeds", "list", "r2", "rs", "w", "scales", "biases",
],
outputNames: ["state"],
source: refineSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true,
atomicOutputs: true)
private static let packKernel = MLXFast.metalKernel(
name: "qwen4_split_head_pack", inputNames: ["wr", "extra"],
outputNames: ["w4", "w2", "r2", "sc", "bounds", "rs"],
source: packSource, header: Qwen4ExpPlaneHead.headerV3 + "\n" + packHelpers, ensureRowContiguous: true)
/// One row of the rotation times the eight inputs.
    private static let rotateSource = """
const uint row = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
float sums[8] = {};
for (uint k = 0; k < 8; ++k) {
const uint at = k * 256u + lane * 8u;
const device half4* q = (const device half4*)(rot + row * 2048u + at);
const float4 q0 = float4(q[0]), q1 = float4(q[1]);
for (uint t = 0; t < 8; ++t) {
const device T* v = (t < 4u ? a : b) + (t & 3u) * 2048u + at;
sums[t] += dot(q0, float4(v[0], v[1], v[2], v[3])) + dot(q1, float4(v[4], v[5], v[6], v[7]));
}
}
for (uint t = 0; t < 8; ++t) {
const float v = simd_sum(sums[t]);
if (lane == 0u) y[t * 2048u + row] = v;
}
"""
/// The exact score's terms, the rotated input over its norm, and per input
/// 8 block norms, the norm, the mean's dot and 1.5 times the two-bit columns' sum.
    private static let termsSource = """
const uint t = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
threadgroup float parts[8], extra[8], tops[8], inverse[1];
const uint at = (t * 8u + block) * 256u + lane * 8u;
const device T* v = (t < 4u ? a : b) + ((t & 3u) * 8u + block) * 256u + lane * 8u;
device float* p = terms + (t * 8u + block) * 288u;
device float* mt = meta + t * 24u;
const float4 va = float4(v[0], v[1], v[2], v[3]), vb = float4(v[4], v[5], v[6], v[7]);
((device float4*)p)[2u * lane] = va;
((device float4*)p)[2u * lane + 1u] = vb;
p[256u + lane] = plane_lane_sum(v);
const device float4* m = (const device float4*)(mean + block * 256u + lane * 8u);
const float part = simd_sum(dot(va, va) + dot(vb, vb));
const float mid = simd_sum(dot(va, m[0]) + dot(vb, m[1]));
const float4 big = metal::max(metal::abs(va), metal::abs(vb));
const float top = simd_max(metal::max(metal::max(big.x, big.y), metal::max(big.z, big.w)));
if (lane == 0u) { parts[block] = part; extra[block] = mid; tops[block] = top; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && block == 0u) {
float total = 0.0f, dotted = 0.0f, peak = 0.0f;
for (uint k = 0; k < 8; ++k) {
total += parts[k];
dotted += extra[k];
peak = metal::max(peak, tops[k]);
}
const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
// A non-zero input whose squares underflow has no usable norm: every row is scored.
const bool ok = isfinite(norm) && norm < 1.0e15f && (total >= 0x1p-80f || peak == 0.0f);
const float safe = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
inverse[0] = ok && total > 0.0f ? 1.0f / safe : 0.0f;
mt[8] = safe;
mt[9] = ok ? dotted * inverse[0] : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const device float4* r = (const device float4*)(y + at);
const float4 ra = r[0] * inverse[0], rb = r[1] * inverse[0];
const half4 ha = half4(ra), hb = half4(rb);
((device half4*)(scan_x + at))[0] = ha;
((device half4*)(scan_x + at))[1] = hb;
const float size = simd_sum(dot(ra, ra) + dot(rb, rb));
const float sum = simd_sum(dot(float4(ha), 1.0f) + dot(float4(hb), 1.0f));
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u) {
const bool ok = inverse[0] > 0.0f || parts[block] == 0.0f;
// The 2^-10 also covers the scan input's halves that round as subnormals.
mt[block] = ok ? metal::sqrt(metal::max(size, 0.0f)) * (1.0f + 0x1p-10f) + 0x1p-10f : 1.0f;
extra[block] = block >= uint(K4 / 256) ? sum : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && block == 0u) {
float total = 0.0f;
for (uint k = 0; k < 8; ++k) total += extra[k];
mt[16] = 1.5f * total;
}
"""
    private static let scanSource = """
const uint tg = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint row0 = tg * 32u;
tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, 8));
typedef extents<int32_t, K4, dynamic_extent> Upper;
typedef extents<int32_t, K2, dynamic_extent> Lower;
tensor<device metal_fp4_e2m1_format, Upper, tensor_inline> W4(
const_cast<device uchar*>(w4), Upper(N_ROWS));
tensor<device uint2b_format, Lower, tensor_inline> W2(
const_cast<device uchar*>(w2), Lower(N_ROWS));
constexpr auto upper = matmul2d_descriptor(
8, 32, K4, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto lower = matmul2d_descriptor(
8, 32, K2, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<upper, execution_simdgroups<2>> op4;
matmul2d<lower, execution_simdgroups<2>> op2;
auto r4 = W4.slice(0, int(row0));
auto acc4 = op4.template get_destination_cooperative_tensor<decltype(X), decltype(r4), float>();
op4.run(X, r4, acc4);
auto x2 = X.slice(K4, 0);
auto r2 = W2.slice(0, int(row0));
auto acc2 = op2.template get_destination_cooperative_tensor<decltype(x2), decltype(r2), float>();
op2.run(x2, r2, acc2);
threadgroup ushort keys[8][32], guesses[8][32];
for (uint z = tid; z < 256u; z += 64u) {
keys[z / 32u][z % 32u] = 0u;
guesses[z / 32u][z % 32u] = 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
if (!acc4.is_valid_element(i)) continue;
const auto at = acc4.get_multidimensional_index(i);
const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
if (m >= 8u || row >= uint(LIMIT)) continue;
const device float* mt = meta + m * 24u;
const device float4* mt4 = (const device float4*)mt;
const device half4* bd = (const device half4*)(bounds + row * 8u);
const float norm = mt[8];
// The two products meet by element index. Where the accumulators do not
// lay that element out alike, the row keeps its place in the list.
bool paired = uint(i) < uint(acc2.get_capacity()) && acc2.is_valid_element(i);
if (paired) {
const auto at2 = acc2.get_multidimensional_index(i);
paired = at2[0] == at[0] && at2[1] == at[1];
}
const float low = paired ? float(acc2[i]) : 0.0f;
const float v = acc4[i] * float(sc[row * 2u])
+ (low - mt[16]) * float(sc[row * 2u + 1u]) + mt[9];
const float err = 0x1p-19f + dot(float4(bd[0]), mt4[0]) + dot(float4(bd[1]), mt4[1]);
const bool ok = paired && isfinite(norm) && isfinite(v) && isfinite(err);
keys[m][n] = ok ? ushort(plane_key(bfloat((v + err) * norm))) : ushort(0xffffu);
guesses[m][n] = ok ? ushort(plane_key(bfloat(v * norm))) : ushort(0u);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint z = tid; z < 256u; z += 64u) {
limits[(row0 + z % 32u) * 8u + z / 32u] = keys[z / 32u][z % 32u];
}
if (tid < 8u) {
uint best = 0u;
for (uint n = 0; n < 32u; ++n) {
best = metal::max(best, (uint(guesses[tid][n]) << 16) | (65535u - ((row0 + n) >> 2u)));
}
part_best[tg * 8u + tid] = best;
}
"""
/// `list[0]` rows follow: the row in 18 bits, then one bit per input.
    private static let listSource = """
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.x * 32u + lane;
uint open = 0u;
if (row < uint(LIMIT)) {
for (uint t = 0; t < 8u; ++t) if (uint(limits[row * 8u + t]) >= seeds[t]) open |= 1u << t;
}
const uint hit = open != 0u ? 1u : 0u, count = simd_sum(hit);
if (count == 0u) return;
uint at = 0u;
if (lane == 0u) at = atomic_fetch_add_explicit(&list[0], count, memory_order_relaxed);
at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(hit);
if (hit != 0u) atomic_store_explicit(&list[1u + at], row | (open << 18u), memory_order_relaxed);
"""
    private static let refineSource = """
const uint lane = thread_index_in_simdgroup, total = list[0];
constexpr int B4 = K4 / 256, B2 = K2 / 256;
uint scored = 0u;
_Pragma("clang loop unroll(disable)")
for (uint i = threadgroup_position_in_grid.x; i < total; i += uint(WORKERS)) {
const uint item = list[1u + i], row = item & 0x3ffffu, open = item >> 18u;
const device ushort* codes = (const device ushort*)(r2 + row * uint(K2 / 4));
const device half2* fine = (const device half2*)rs + row * uint(B2);
// A list entry can be open at several positions. Visit set bits
// in increasing order, decoding the fine codes only where needed.
for (uint mask = open; mask != 0u; mask &= mask - 1u) {
const uint t = ctz(mask);
const uint bar = seeds[t];
const device float* mt = meta + t * 24u;
if (isfinite(mt[8])) {
float more = 0.0f, less = 0.0f;
_Pragma("clang loop unroll(full)") for (int b = 0; b < B2; ++b) {
const uint4 c = uint4(uint(codes[b * 32 + int(lane)]));
const float s = float(fine[b].x);
const float4 q0 = (float4((c >> uint4(0, 2, 4, 6)) & 3u) - 1.5f) * s;
const float4 q1 = (float4((c >> uint4(8, 10, 12, 14)) & 3u) - 1.5f) * s;
const device half4* x =
(const device half4*)(scan_x + t * 2048u + uint(K4 + b * 256) + lane * 8u);
more += dot(q0, float4(x[0])) + dot(q1, float4(x[1]));
less += float(fine[b].y) * mt[B4 + b];
}
more = simd_sum(more);
// The stored limit was rounded to bf16, so it gets one unit back.
const uint key = uint(limits[row * 8u + t]);
const float was = float(as_type<bfloat>(ushort(key >= 0x8000u ? key ^ 0x8000u : ~key)));
const float now = was + metal::abs(was) * 0x1p-8f
+ (more - less * (1.0f - 0x1p-10f) + 0x1p-18f) * mt[8];
if (isfinite(now) && plane_key(T(now)) < bar) continue;
}
++scored;
const T value = T(plane_exact_row_raw<T>(w, scales, biases, terms, row, t, lane));
if (lane != 0u) continue;
if (!plane_finite(value)) {
atomic_store_explicit(&state[32u + t], 1u, memory_order_relaxed);
continue;
}
const uint key = plane_key(value);
if (key < bar) continue;
atomic_fetch_max_explicit(&state[t * 4u + (row >> 16u)],
(key << 16) | (65535u - (row & 65535u)), memory_order_relaxed);
}
}
// Counted in fours, the unit of the paired head's rescued tiles that the busy gate reads.
if (lane == 0u && scored != 0u) {
atomic_fetch_add_explicit(&state[40], (scored + 3u) / 4u, memory_order_relaxed);
}
"""
    private static let packHelpers = """
inline uint split_code4(float v, thread float& q) {
constexpr float level[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
const float a = metal::abs(v);
const uint c = uint(a >= 0.25f) + uint(a >= 0.75f) + uint(a >= 1.25f) + uint(a >= 1.75f)
+ uint(a >= 2.5f) + uint(a >= 3.5f) + uint(a >= 5.0f);
q = v < 0.0f ? -level[c] : level[c];
return c | (v < 0.0f ? 8u : 0u);
}
inline uint split_code2(float v, thread float& q) {
const float c = metal::clamp(metal::floor(v + 2.0f), 0.0f, 3.0f);
q = c - 1.5f;
return uint(c);
}
// Two-bit scale of one 256-column block: the Gaussian optimum, then three least-squares steps.
inline float split_fit2(const thread float* w) {
float s = 0.0f;
for (int i = 0; i < 8; ++i) s += w[i] * w[i];
float a = 0.9957f * metal::sqrt(simd_sum(s) / 256.0f) + 1.0e-7f;
for (int p = 0; p < 3; ++p) {
float wc = 0.0f, cc = 0.0f;
for (int i = 0; i < 8; ++i) {
float q;
split_code2(w[i] / a, q);
wc += w[i] * q;
cc += q * q;
}
wc = simd_sum(wc);
cc = simd_sum(cc);
if (wc > 0.0f) a = wc / cc;
}
return float(half(a));
}
// The largest half not above a non-negative v; 0 for a negative one.
inline half split_half_down(float v) {
if (!(v > 0.0f)) return half(0.0h);
half h = half(v);
if (float(h) > v) h = as_type<half>(ushort(as_type<ushort>(h) - 1u));
return h;
}
"""
/// Codes, one scale per format, the limits' bounds, and the second two bits
/// with their scale and how much they lower each bound.
    private static let packSource = """
const uint lane = thread_index_in_simdgroup, band = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.z;
constexpr uint B4 = uint(K4 / 256);
const bool four = band < B4;
const uint part = four ? 0u : 1u;
threadgroup float tg_a[8], tg_b[8], fit[2], gain[2], top4[1];
const device float* src = wr + row * 2048u + band * 256u + lane * 8u;
float w[8], e[8], top = 0.0f, sq = 0.0f;
for (int i = 0; i < 8; ++i) {
w[i] = src[i];
top = metal::max(top, metal::abs(w[i]));
sq += w[i] * w[i];
}
top = simd_max(top);
sq = simd_sum(sq);
if (lane == 0u) tg_a[band] = four ? top : sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && band == 0u) {
float most = 0.0f, sum = 0.0f;
for (uint b = 0; b < 8u; ++b) {
if (b < B4) most = metal::max(most, tg_a[b]); else sum += tg_a[b];
}
top4[0] = most;
fit[0] = most / 6.0f + 1.0e-7f;
fit[1] = 0.9957f * metal::sqrt(sum / float(K2)) + 1.0e-7f;
gain[0] = -1.0f;
gain[1] = -1.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// fp4: nine starting scales with two least-squares steps each. Two bits: steps only.
float a = fit[part];
for (int p = 0; p < 18; ++p) {
if (four && (p & 1) == 0) a = top4[0] * (0.30f + 0.04f * float(p)) / 6.0f + 1.0e-7f;
float wc = 0.0f, cc = 0.0f;
for (int i = 0; i < 8; ++i) {
float q;
if (four) split_code4(w[i] / a, q); else split_code2(w[i] / a, q);
wc += w[i] * q;
cc += q * q;
}
wc = simd_sum(wc);
cc = simd_sum(cc);
if (lane == 0u) { tg_a[band] = wc; tg_b[band] = cc; }
threadgroup_barrier(mem_flags::mem_threadgroup);
wc = 0.0f;
cc = 0.0f;
for (uint b = four ? 0u : B4; b < (four ? B4 : 8u); ++b) { wc += tg_a[b]; cc += tg_b[b]; }
if (cc > 0.0f && wc > 0.0f) a = wc / cc;
if (lane == 0u && (band == 0u || band == B4) && wc * a > gain[part]) {
gain[part] = wc * a;
fit[part] = a;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
a = float(half(fit[part]));
uint code = 0u;
float raw = 0.0f, rest = 0.0f;
for (int i = 0; i < 8; ++i) {
float q;
const uint c = four ? split_code4(w[i] / a, q) : split_code2(w[i] / a, q);
code |= c << (four ? 4 * i : 2 * i);
e[i] = w[i] - q * a;
rest += e[i] * e[i];
const float size = four ? q : float(c) + 1.5f;
raw += size * size;
}
// 2^-10 of the codes' norm covers the half-precision input and the matmul.
const float slack = 0x1p-10f * a * metal::sqrt(simd_sum(raw));
const half first = plane_half_up(
(metal::sqrt(simd_sum(rest)) + slack + extra[row]) * (1.0f + 0x1p-9f));
if (lane == 0u) {
bounds[row * 8u + band] = first;
if (band == 0u || band == B4) sc[row * 2u + part] = half(a);
}
if (four) {
((device uint*)(w4 + row * uint(K4 / 2) + band * 128u))[lane] = code;
return;
}
const uint b = band - B4;
((device ushort*)(w2 + row * uint(K2 / 4) + b * 64u))[lane] = ushort(code);
const float a2 = split_fit2(e);
uint more = 0u;
raw = 0.0f;
rest = 0.0f;
for (int i = 0; i < 8; ++i) {
float q;
more |= split_code2(e[i] / a2, q) << (2 * i);
const float d = e[i] - q * a2;
rest += d * d;
raw += q * q;
}
((device ushort*)(r2 + row * uint(K2 / 4) + b * 64u))[lane] = ushort(more);
const float second = (metal::sqrt(simd_sum(rest)) + slack
+ 0x1p-10f * a2 * metal::sqrt(simd_sum(raw)) + extra[row]) * (1.0f + 0x1p-9f);
if (lane == 0u) {
const uint at = (row * uint(K2 / 256) + b) * 2u;
rs[at] = half(a2);
rs[at + 1u] = split_half_down(float(first) - second);
}
"""
mutating func setSmallPlan(
_ rows: Int,
rotate: MLXFast.MLXFastKernel.Launch, terms: MLXFast.MLXFastKernel.Launch,
scan: MLXFast.MLXFastKernel.Launch, seeds: MLXFast.MLXFastKernel.Launch,
list: MLXFast.MLXFastKernel.Launch, refine: MLXFast.MLXFastKernel.Launch,
merge: MLXFast.MLXFastKernel.Launch
) {
small[rows] = Extra(
rows: rows, rotate: rotate, terms: terms, scan: scan,
seeds: seeds, list: list, refine: refine, merge: merge)
}
func runSmallCandidate(
rotate: MLXFast.MLXFastKernel.Launch, terms: MLXFast.MLXFastKernel.Launch,
scan: MLXFast.MLXFastKernel.Launch, seeds: MLXFast.MLXFastKernel.Launch,
list: MLXFast.MLXFastKernel.Launch, refine: MLXFast.MLXFastKernel.Launch,
merge: MLXFast.MLXFastKernel.Launch,
_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray
) -> [MLXArray] {
runExtra(
Extra(
rows: x.dim(1), rotate: rotate, terms: terms, scan: scan,
seeds: seeds, list: list, refine: refine, merge: merge),
x, sources, seedTokens: seedTokens)
}
static var smallRotateKernel: MLXFast.MLXFastKernel { rotateGenKernel }
static var smallTermsKernel: MLXFast.MLXFastKernel { termsGenKernel }
static var smallListKernel: MLXFast.MLXFastKernel { listGenKernel }
static var smallSeedKernel: MLXFast.MLXFastKernel { seedKernel }
static var smallVocab: Int { n }
static var smallFP4Cols: Int { fp4Columns }
static var smallWorkers: Int { workers }
static var smallModeString: String { mode }
}
