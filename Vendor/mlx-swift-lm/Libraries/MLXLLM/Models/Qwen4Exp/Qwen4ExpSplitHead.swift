// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXLMCommon
import MLXNN
/// Greedy tokens from a head screened in an eigenbasis-rotated basis.
///
/// The rotation is the eigenbasis of the last sparse block's expert outputs,
/// taken from its `down_proj` weights, so most of a hidden state's norm falls
/// in the first columns. In v2 (default, kill: `DARKBLOOM_QWEN4_SPLIT_HEAD_V2=0`),
/// the first 512 columns are stored as fp4 and the remaining 1,536 in two bits
/// (`172.3 MB` total scan including `8.4 MB` equalized rotation vs `204.1 MB` in
/// v1 and `274.1 MB` in PlaneHead V3 f16), with intra-region column equalization
/// `s_k >= 1` folded directly into `rot_eq = half(diag(s) * R)` (`0` extra
/// runtime bytes/ops), `N=64 / SG=4..8` NAX scan with parallel `simd_max`,
/// fused 6-launch `prep_rotate` for `W <= 8` (and 1x NAX `rotate_norm_wide` for
/// `W >= 24`), and eigenbasis-aligned load races for `W = 1..4` and wide windows.
///
/// 1. `prep_rotate` (or `terms_prep` + `rotate_norm_wide`): exact terms + normalized `scan_x` + block-norm partials.
/// 2. `scan`: one matmul per format and an upper limit for every row.
/// 3. `seeds`: exact 6-bit score of the scan's top candidate tile and optional draft seed.
/// 4. `list`: rows whose limit reaches the exact seed score.
/// 5. `refine`: two more bits for a listed row, and exact 6-bit score if its limit still reaches the seed.
/// 6. `merge`: exact greedy token and non-finite flag per row.
///
/// The limits hold for any input and any equalized rotation whose unscaled
/// factor `M = diag(1/s) * rot_eq` passes the load check of its singular values
/// with `s_k >= 1`: since `||rot_eq x||_2 >= ||M x||_2 >= sqrt(1 - 2^-5) ||x||_2`,
/// `sum_b mt[b] * extra[row]` remains strictly conservative while `lost = w - turned * rot_eq`
/// absorbs all `float16` rounding of `rot_eq`. Non-finite or underflow inputs list every row.
struct Qwen4ExpSplitHead {
private typealias Launch = MLXFast.MLXFastKernel.Launch
private let isV2: Bool
private let k4: Int
private let rotation: MLXArray
private let mean: MLXArray
private let bank: [MLXArray]  // w4, w2, r2, sc, bounds, rs
private let pair8Prep: Launch?
private let rotate: Launch?
private let terms: Launch?
private let scan: Launch
private let seeds: Launch
private let list: Launch
private let refine: Launch
private let merge: Launch
private var small: [Int: Extra] = [:]
private var wide: [Int: Extra] = [:]
private struct Extra {
let rows: Int
let isFusedPrep: Bool
let prep: Launch
let step2: Launch?
let scan, seeds, list, refine, merge: Launch
}
private func runExtra(_ ex: Extra, _ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray] {
guard sources.count == 3 else { return [] }
let termsOut: MLXArray, scanX: MLXArray, metaOut: MLXArray
if ex.isFusedPrep {
let tm = ex.prep([x, rotation, mean])
guard tm.count == 3 else { return [] }
termsOut = tm[0]; scanX = tm[1]; metaOut = tm[2]
} else if isV2 {
guard let step2 = ex.step2,
case let tp = ex.prep([x, mean]), tp.count == 2,
case let rn = step2([x, rotation, tp[1]]), rn.count == 2
else { return [] }
termsOut = tp[0]; scanX = rn[0]; metaOut = rn[1]
} else {
guard let step2 = ex.step2,
let y = ex.prep([x, rotation]).first,
case let tm = step2([x, y, mean]), tm.count == 3
else { return [] }
termsOut = tm[0]; scanX = tm[1]; metaOut = tm[2]
}
guard case let sc = ex.scan([scanX, metaOut, bank[0], bank[1], bank[3], bank[4]]), sc.count == 2,
let bar = ex.seeds([termsOut, sc[1], seedTokens] + sources).first,
case let ls = ex.list([sc[0], bar]), !ls.isEmpty,
let state = ex.refine([termsOut, scanX, metaOut, sc[0], bar] + ls + [bank[2], bank[5]] + sources).first
else { return [] }
let out = ex.merge([state])
return out.count == 2 ? out + [state] : []
}
func runSmall(_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray]? {
guard let ex = small[x.dim(1)] else { return nil }
let out = runExtra(ex, x, sources, seedTokens: seedTokens)
return out.count == 3 ? out : nil
}
func hasWide(_ rows: Int) -> Bool { wide[rows] != nil }
func runWide(_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray]? {
guard let ex = wide[x.dim(1)] else { return nil }
let out = runExtra(ex, x, sources, seedTokens: seedTokens)
return out.count == 3 ? out : nil
}
func runWide32(_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray]? {
guard x.dim(1) == 32 else { return nil }
return runWide(x, sources, seedTokens: seedTokens)
}
/// Reuses this shared eigenbasis bank (`0` extra weight bytes) for `W=1..4` and wide windows.
func withExtra(
widths: [Int], wideWidths: [Int], limit: Int, sources: [MLXArray],
probes8: [MLXArray], basis: MLXArray? = nil,
full: @escaping (MLXArray) -> MLXArray,
raceSmall: ((Int, MLXArray, MLXArray?) -> [MLXArray])? = nil,
raceWide: ((Int, MLXArray, MLXArray?) -> [MLXArray])? = nil
) -> Qwen4ExpSplitHead {
guard Self.mode != "pair8", Self.enabled, !probes8.isEmpty else { return self }
var copy = self
let k2 = 2048 - k4
let listBlocks = (limit + 31) / 32
var logs = [String]()
func makePlan(_ tc: Int) -> Extra {
let isWide = tc > 8
let wd = tc <= 8 ? 8 : tc
if isV2 {
let tn = 64
let scanBlocks = (limit + tn - 1) / tn
let tileLim = tc > 32 ? 1 : 0
let tiles = (Self.n + 3) / 4
let sg = tc > 32 ? 8 : 4
let hNorm = isWide ? 1 : 0
let words = (tc + 31) / 32
let listItems = tileLim == 1 ? tiles : Self.n
let listGridBlocks = tileLim == 1 ? (limit + 127) / 128 : listBlocks
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", tc), ("WD", wd), ("SG", sg), ("TN", tn),
("WIDE", isWide ? 1 : 0), ("LIMIT", limit), ("N_ROWS", Self.n),
("K4", k4), ("K2", k2), ("H_NORM", hNorm), ("TILE_LIM", tileLim),
]
let listOut = isWide ? [[listItems + 1], [listItems, words]] : [[listItems + 1]]
let listDT: [DType] = isWide ? [.uint32, .uint32] : [.uint32]
let prepLaunch: Launch
let step2Launch: Launch?
if !isWide {
prepLaunch = Self.prepRotateV2Kernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc), ("WD", wd), ("K4", k4)],
grid: (64 * 256, 1, 1), threadGroup: (256, 1, 1),
outputShapes: [[tc, 8, 288], [wd, 2048], [wd, 132]],
outputDTypes: [.float32, .float16, .float32])
step2Launch = nil
} else {
let sgR = tc <= 32 ? 4 : 8
prepLaunch = Self.termsPrepWideKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc)],
grid: (256, tc, 1), threadGroup: (256, 1, 1),
outputShapes: [[tc, 8, 288], [tc, 4]], outputDTypes: [.float32, .float32])
step2Launch = Self.rotateNormWideKernel.prepare(
template: [("T", DType.bfloat16), ("WD", wd), ("SG_R", sgR), ("K4", k4)],
grid: (sgR * 32, 1, 64), threadGroup: (sgR * 32, 1, 1),
outputShapes: [[wd, 2048], [wd, 132]], outputDTypes: [.float16, .float32])
}
return Extra(
rows: tc, isFusedPrep: !isWide, prep: prepLaunch, step2: step2Launch,
scan: Self.scanV2Kernel.prepare(
template: shape, grid: (sg * 32, 1, scanBlocks), threadGroup: (sg * 32, 1, 1),
outputShapes: [[tc, listItems], [scanBlocks, tc]], outputDTypes: [.uint16, .uint32]),
seeds: Self.seedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc), ("LIMIT", limit), ("PART_COUNT", scanBlocks)],
grid: (1024, 1, tc), threadGroup: (1024, 1, 1), outputShapes: [[tc]], outputDTypes: [.uint32]),
list: (isWide ? Self.listV2WideKernel : Self.listV2Kernel).prepare(
template: shape, grid: (listGridBlocks * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: listOut, outputDTypes: listDT, initValue: 0),
refine: (isWide ? Self.refineV2WideKernel : Self.refineV2Kernel).prepare(
template: shape + [("WORKERS", Self.workers)],
grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[5 * tc + 1]], outputDTypes: [.uint32], initValue: 0),
merge: Self.mergeGenKernel.prepare(
template: [("TC", tc)], grid: (tc, 1, 1), threadGroup: (Swift.min(tc, 256), 1, 1),
outputShapes: [[tc], [tc]], outputDTypes: [.int32, .int32]))
}
let sg = tc <= 8 ? 2 : 4, wideFlag = isWide ? 1 : 0
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", tc), ("WD", wd), ("SG", sg), ("WIDE", wideFlag),
("LIMIT", limit), ("N_ROWS", Self.n), ("K4", k4), ("K2", k2),
]
let listOut = isWide ? [[Self.n + 1], [Self.n]] : [[Self.n + 1]]
let listDT: [DType] = isWide ? [.uint32, .uint32] : [.uint32]
return Extra(
rows: tc, isFusedPrep: false,
prep: Self.rotateGenKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc)],
grid: (2048 * 32, isWide ? 4 : 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[tc, 2048]], outputDTypes: [.float32]),
step2: Self.termsGenKernel.prepare(
template: shape, grid: (256, wd, 1), threadGroup: (256, 1, 1),
outputShapes: [[tc, 8, 288], [wd, 2048], [wd, 24]],
outputDTypes: [.float32, .float16, .float32]),
scan: Self.scanGenKernel.prepare(
template: shape, grid: (sg * 32, 1, listBlocks), threadGroup: (sg * 32, 1, 1),
outputShapes: [[tc, Self.n], [listBlocks, tc]], outputDTypes: [.uint16, .uint32]),
seeds: Self.seedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", tc), ("LIMIT", limit), ("PART_COUNT", listBlocks)],
grid: (1024, 1, tc), threadGroup: (1024, 1, 1), outputShapes: [[tc]], outputDTypes: [.uint32]),
list: (isWide ? Self.listWideKernel : Self.listGenKernel).prepare(
template: shape, grid: (listBlocks * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: listOut, outputDTypes: listDT, initValue: 0),
refine: (isWide ? Self.refineWideKernel : Self.refineGenKernel).prepare(
template: shape + [("WORKERS", Self.workers)],
grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[5 * tc + 1]], outputDTypes: [.uint32], initValue: 0),
merge: Self.mergeGenKernel.prepare(
template: [("TC", tc)], grid: (tc, 1, 1), threadGroup: (Swift.min(tc, 256), 1, 1),
outputShapes: [[tc], [tc]], outputDTypes: [.int32, .int32]))
}
let allowedWide = isV2 && Self.wideV2Enabled
? wideWidths.filter { [24, 32, 64, 96, 104, 128].contains($0) }.sorted()
: wideWidths.filter { $0 == 32 }
let targets = widths.filter { (1 ... 4).contains($0) }.sorted() + allowedWide
for tc in targets {
let ex = makePlan(tc)
let planes = Swift.max(1, tc / 8)
var slices = [Range<Int>]()
if tc <= 4 {
slices = (0 ..< probes8.count).map { $0 ..< ($0 + 1) }
} else {
slices = (0 ..< (probes8.count / planes)).map { ($0 * planes) ..< (($0 + 1) * planes) }
if probes8.count % planes != 0, probes8.count >= planes {
slices.append((probes8.count - planes) ..< probes8.count)
}
}
let eigen = (isV2 ? basis : nil).map {
Self.eigenProbes(rows: tc, count: 3, basis: $0, limit: limit, sources: sources)
} ?? []
let ok = (try? withError { error in
let none = MLXArray([Int32](repeating: -1, count: tc))
for (i, range) in slices.enumerated() {
let x = tc <= 4
? contiguous(probes8[range.lowerBound][0..., 0 ..< tc, 0...])
: concatenated(Array(probes8[range]), axis: 1)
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
for ep in eigen {
guard let want = CBv2ParallelArgMax.pick(full(ep.x).reshaped([tc, Self.n]), validVocab: limit) else {
return false
}
var checks = [MLXArray]()
for hint in [none, ep.seed] {
let got = copy.runExtra(ex, ep.x, sources, seedTokens: hint)
guard got.count == 3 else { return false }
checks += [all(got[1] .== want.nonFinite), all((got[0] .== want.tokens) .|| (want.nonFinite .!= 0))]
}
eval(checks); try error.check()
if !checks.allSatisfy({ $0.item(Bool.self) }) { return false }
}
return !slices.isEmpty
}) ?? false
if ok, tc <= 4, let raceSmall {
let none = MLXArray([Int32](repeating: -1, count: tc))
let raceCases: [(x: MLXArray, seed: MLXArray)] = eigen.count == 3
? eigen
: (0 ..< min(3, probes8.count)).map {
(contiguous(probes8[$0][0..., 0 ..< tc, 0...]), none)
}
eval(raceCases.flatMap { [$0.x, $0.seed] })
let faster = raceCases.count == 3 && ((try? withError { err -> Bool in
let won = try Qwen4ExpKernelChoice.preferAlternative(
"plane head split\(isV2 ? " v2" : "") small rows=\(tc) vs v3",
outputs: 2, trials: 16, cutoff: 0.985
) { alt, i in
let c = raceCases[i]
if alt { return Array(copy.runExtra(ex, c.x, sources, seedTokens: c.seed).prefix(2)) }
return raceSmall(tc, c.x, c.seed)
}
try err.check()
return won
}) ?? false)
logs.append("w\(tc)=\(faster ? "ON" : "kept-v3")")
if faster { copy.small[tc] = ex }
} else if ok, isV2, tc >= 24, let raceWide {
let none = MLXArray([Int32](repeating: -1, count: tc))
let raceCases: [(x: MLXArray, seed: MLXArray)] = eigen.count == 3
? eigen
: (0 ..< min(3, slices.count)).map {
(concatenated(Array(probes8[slices[$0]]), axis: 1), none)
}
eval(raceCases.flatMap { [$0.x, $0.seed] })
let faster = !raceCases.isEmpty && ((try? withError { err -> Bool in
let won = try Qwen4ExpKernelChoice.preferAlternative(
"plane head split v2 wide rows=\(tc) vs fp4",
outputs: 2, trials: 12, cutoff: 0.985
) { alt, i in
let c = raceCases[i % raceCases.count]
if alt { return Array(copy.runExtra(ex, c.x, sources, seedTokens: c.seed).prefix(2)) }
return raceWide(tc, c.x, c.seed)
}
try err.check()
return won
}) ?? false)
logs.append("w\(tc)=\(faster ? "ON" : "kept-fp4")")
if faster { copy.wide[tc] = ex }
} else {
logs.append("w\(tc)=\(ok ? "ON" : "MISMATCH")")
if ok { if tc >= 24 { copy.wide[tc] = ex } else { copy.small[tc] = ex } }
}
}
let mb = Int((Double(Self.n) * (Double(k4) / 2.0 + Double(k2) / 4.0 + 20.0) + 2048.0 * 2048.0 * 2.0) / 1e6 + 0.5)
FileHandle.standardError.write(
Data("[qwen4-split-head-ext] \(isV2 ? "v2" : "v1") K4=\(k4) \(mb)MB bank [\(logs.joined(separator: " "))]\n".utf8))
return copy
}
/// `[tokensA, flagsA, tokensB, flagsB, state]`, or empty on error.
/// `seedTokens`: `[8]` int32, ignored where below 0 or not below the limit.
func run(
_ a: MLXArray, _ b: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray
) -> [MLXArray] {
guard sources.count == 3 else { return [] }
let termsOut: MLXArray, scanX: MLXArray, metaOut: MLXArray
if isV2, let pair8Prep {
let tm = pair8Prep([a, b, rotation, mean])
guard tm.count == 3 else { return [] }
termsOut = tm[0]; scanX = tm[1]; metaOut = tm[2]
} else {
guard let rotate, let terms,
let y = rotate([a, b, rotation]).first,
case let x = terms([a, b, y, mean]), x.count == 3
else { return [] }
termsOut = x[0]; scanX = x[1]; metaOut = x[2]
}
guard case let scanned = scan([scanX, metaOut, bank[0], bank[1], bank[3], bank[4]]),
scanned.count == 2,
let bar = seeds([termsOut, scanned[1], seedTokens] + sources).first,
let rows = list([scanned[0], bar]).first,
let state = refine(
[termsOut, scanX, metaOut, scanned[0], bar, rows, bank[2], bank[5]] + sources).first
else { return [] }
let out = merge([state])
return out.count == 4 ? out + [state] : []
}
// MARK: - Load
private static let mode: String =
(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT"] ?? "")
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
static let enabled = !["0", "false", "off", "no"].contains(mode)
static let v2Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SPLIT_HEAD_V2")
private static let colEqEnabled = v2Enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SPLIT_HEAD_COLEQ")
private static let wideV2Enabled = v2Enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT_WIDE")
private static let n = Qwen4ExpPlaneHead.n
private static let fp4Columns: Int = {
if let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SPLIT_HEAD_K4"]?
.trimmingCharacters(in: .whitespacesAndNewlines),
let v = Int(raw), v >= 256, v <= 1792, v % 256 == 0
{ return v }
return v2Enabled ? 512 : 1_024
}()
private static let workers = 2_048
private static let chunk = 15_520
private static let spectrumLock = NSLock()
nonisolated(unsafe) private static var cachedSpectrum: (key: [Float], values: [Float])? = nil
private static func rotationKey(_ rotation: MLXArray) -> [Float] {
guard rotation.shape == [2048, 2048] else { return [] }
let head = contiguous(rotation[0, 0 ..< 16].asType(.float32))
eval(head)
return head.asArray(Float.self)
}
private static func cacheSpectrum(rotation: MLXArray, spectrum: MLXArray) {
let key = rotationKey(rotation)
let vals = spectrum.asArray(Float.self)
guard key.count == 16, vals.count == 2048 else { return }
spectrumLock.withLock { cachedSpectrum = (key, vals) }
}
private static func spectrumForBasis(_ basis: MLXArray) -> [Float] {
let key = rotationKey(basis)
if let hit = spectrumLock.withLock({ cachedSpectrum }), hit.key == key {
return hit.values
}
return (0 ..< 2048).map { 1.0 / powf(1.0 + Float($0) / 32.0, 1.5) }
}
/// Generates eigenbasis-aligned hidden-state probes matching real final-layer covariance
/// `R^T diag(lambda) R` mixed with real `lm_head` row vectors, plus realistic draft seed hints.
static func eigenProbes(
rows: Int, count: Int, basis: MLXArray, limit: Int, sources: [MLXArray]
) -> [(x: MLXArray, seed: MLXArray)] {
guard basis.shape == [2048, 2048], sources.count == 3, rows > 0, count > 0 else { return [] }
let spec = spectrumForBasis(basis)
let sumSpec = Swift.max(spec.reduce(Float(0), +), Float(1e-12))
let std = MLXArray(spec.map { sqrtf(Swift.max($0, 0) / sumSpec) }).reshaped([1, 2048])
let rot = basis.asType(.float32)
let cosines: [Float] = [0.5, 0.4, 0.3]
let scales: [Float] = [60, 100, 20]
var out = [(x: MLXArray, seed: MLXArray)]()
for i in 0 ..< count {
let a = (0 ..< rows).map { (i * 7_919 + $0 * 60_013 + 11) % limit }
let at = MLXArray(a.map { Int32($0) })
let target = dequantized(
sources[0][at], scales: sources[1][at], biases: sources[2][at], groupSize: 64, bits: 6
).asType(.float32)
let eps = MLXArray(Float(1e-12))
let uTarget = target / sqrt(maximum(sum(target * target, axis: -1, keepDims: true), eps))
let z = MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(0x5350_4C00 + rows * 64 + i)))
let bg = matmul(z * std, rot)
let uBg = bg / sqrt(maximum(sum(bg * bg, axis: -1, keepDims: true), eps))
let c = cosines[i % cosines.count], s = scales[i % scales.count]
let x = ((uTarget * c + uBg * (1 - c * c).squareRoot()) * s).asType(.bfloat16).reshaped([1, rows, 2048])
var seedVals = [Int32](repeating: -1, count: rows)
if rows >= 2 {
let seeded = rows <= 4 ? Swift.max(1, rows / 2) : rows / 2
for t in 0 ..< seeded { seedVals[t] = Int32(a[t]) }
}
out.append((x: x, seed: MLXArray(seedVals)))
}
return out
}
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
let (values, vectors) = eigh(gram, stream: .cpu)
let order = MLXArray((0 ..< 2048).map { Int32(2047 - $0) })
let rotation = contiguous(take(vectors, order, axis: 1).transposed().asType(.float16))
let spectrum = contiguous(maximum(take(values, order, axis: 0), MLXArray(Float(0))))
let finite = all(isFinite(rotation)) .&& all(isFinite(spectrum))
eval(rotation, spectrum, finite)
try error.check()
guard finite.item(Bool.self) else { return nil }
Self.cacheSpectrum(rotation: rotation, spectrum: spectrum)
return rotation
}
}
/// Intra-region column equalization `s_k = clamp((colRMS_k / min_j colRMS_j)^0.5, 1, 4) >= 1`.
/// Folded into `rot_eq = half(diag(s) * R)` with `0` extra runtime bytes or ops.
private static func columnScales(
_ sources: [MLXArray], rot: MLXArray, mean: MLXArray, k4: Int
) -> MLXArray {
let ones = MLXArray([Float](repeating: 1, count: 2048))
guard colEqEnabled, sources.count == 3 else { return ones }
let at = MLXArray(Array(stride(from: Int32(0), to: Int32(Self.n), by: 61)))
let w = dequantized(
sources[0][at], scales: sources[1][at].asType(.float32),
biases: sources[2][at].asType(.float32), groupSize: 64, bits: 6
) - mean
let turned = matmul(w, rot.transposed())
let rms = sqrt((turned * turned).mean(axis: 0))
eval(rms)
let r = rms.asArray(Float.self)
guard r.count == 2048, r.allSatisfy({ $0.isFinite && $0 > 0 }) else {
FileHandle.standardError.write(Data("[qwen4-plane-head-split] colEq fallback to identity (non-positive/non-finite colRMS)\n".utf8))
return ones
}
var s = [Float](repeating: 1, count: 2048)
for range in [0 ..< k4, k4 ..< 2048] {
guard !range.isEmpty, let lo = r[range].min(), lo.isFinite, lo > 0 else {
FileHandle.standardError.write(Data("[qwen4-plane-head-split] colEq fallback to identity (invalid region min)\n".utf8))
return ones
}
for k in range {
let v = sqrtf(r[k] / lo)
s[k] = Swift.min(Swift.max(v, 1.0), 4.0)
}
}
guard s.allSatisfy({ $0.isFinite && $0 >= 1.0 && $0 <= 4.0 }) else {
FileHandle.standardError.write(Data("[qwen4-plane-head-split] colEq fallback to identity (out-of-range scales)\n".utf8))
return ones
}
return MLXArray(s)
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
let racePairs: [(MLXArray, MLXArray)]
if mode == "race" {
if head.isV2 {
let ep = Self.eigenProbes(rows: 8, count: 3, basis: basis, limit: limit, sources: sources)
racePairs = ep.count == 3 ? ep.map {
(contiguous($0.x[0..., 0 ..< 4, 0...]), contiguous($0.x[0..., 4 ..< 8, 0...]))
} : pairs
} else {
racePairs = pairs
}
eval(racePairs.flatMap { [$0.0, $0.1] } + [none])
} else {
racePairs = pairs
}
let faster = try mode != "race" || Qwen4ExpKernelChoice.preferAlternative(
"plane head split\(head.isV2 ? " v2" : "") vs pair8", outputs: 4
) { alternative, i in
let (a, b) = racePairs[i % racePairs.count]
return Array(
(alternative ? head.run(a, b, sources, seedTokens: none) : current(a, b)).prefix(4))
}
try error.check()
verdict = "\(head.isV2 ? "v2" : "v1") K4=\(head.k4) \(probes.count)/\(probes.count) probes ok, selected=\(faster ? "yes" : "no")"
return faster ? head : nil
}
let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
FileHandle.standardError.write(
Data("[qwen4-plane-head-split] \(verdict), \(String(format: "%.0f", ms)) ms\n".utf8))
return built
}
private init?(sources: [MLXArray], rotation: MLXArray, limit: Int) {
let useV2 = Self.v2Enabled
let k4 = Self.fp4Columns, k2 = 2048 - k4
let rot0 = rotation.asType(.float32)
// A row's fixed allowance is scaled by the rotated input's block norms, so the
// stored rotation must not shrink any input by more than the allowance's 2^-5.
// `|R R^T - I|` in the row-sum norm bounds how far its singular values are from 1.
let defect0 = abs(matmul(rot0, rot0.transposed()) - MLXArray.eye(2048, dtype: .float32))
.sum(axis: 1).max()
eval(defect0)
guard defect0.item(Float.self) <= 0x1p-5 else { return nil }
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
// Fold per-column equalization s_k >= 1 directly into stored float16 rot_eq = half(diag(s) * R).
// Verify M = diag(1/s) * rot_eq has |M M^T - I|_inf <= 2^-5 so ||rot_eq x||_2 >= ||M x||_2 >= sqrt(1 - 2^-5) ||x||_2.
var rotStored = rotation
var rotEq = rot0
var rotUnscaled = rot0
var invS: MLXArray? = nil
if useV2 && Self.colEqEnabled {
let colS = Self.columnScales(sources, rot: rot0, mean: mean, k4: k4)
let candHalf = contiguous((rot0 * colS.expandedDimensions(axis: 1)).asType(.float16))
let candEq = candHalf.asType(.float32)
let candInv = 1.0 / colS
let candUnscaled = candEq * candInv.expandedDimensions(axis: 1)
let candDefect = abs(matmul(candUnscaled, candUnscaled.transposed()) - MLXArray.eye(2048, dtype: .float32))
.sum(axis: 1).max()
let candFinite = all(isFinite(candHalf))
eval(candHalf, candDefect, candFinite)
let finiteOK = candFinite.item(Bool.self)
let defectVal = candDefect.item(Float.self)
if finiteOK && defectVal <= 0x1p-5 {
rotStored = candHalf
rotEq = candEq
rotUnscaled = candUnscaled
invS = candInv
} else {
FileHandle.standardError.write(Data(
"[qwen4-plane-head-split] colEq fallback to identity (finite=\(finiteOK), defect=\(String(format: "%.3e", defectVal)) > 3.125e-2)\n".utf8))
}
}
var parts = [[MLXArray]]()
for first in starts {
let w = rows(first) - mean
let turned: MLXArray
if let invS {
turned = matmul(w, rotUnscaled.transposed()) * invS.expandedDimensions(axis: 0)
} else {
turned = matmul(w, rot0.transposed())
}
let lost = w - matmul(turned, rotEq)
let part = first ..< first + w.dim(0)
let reach = 63 * abs(sources[1][part].asType(.float32)) + abs(sources[2][part].asType(.float32))
// What every bound of a row adds: the part of the row the stored rotation
// misses, the rounding of the rotated input and of the exact score, the mean's dot.
let extra =
(sqrt((lost * lost).sum(axis: 1)) + sqrt(64 * (reach * reach).sum(axis: 1)) * 0x1p-12
+ meanNorm * 0x1p-12) * (1 + 0x1p-5)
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
self.isV2 = useV2
self.k4 = k4
self.bank = (0 ..< 6).map { i in contiguous(concatenated(parts.map { $0[i] })) }
self.rotation = rotStored
self.mean = contiguous(mean)
eval(bank + [self.mean, self.rotation])
let listBlocks = (limit + 31) / 32
if useV2 {
let scanBlocks = (limit + 63) / 64
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", 8), ("WD", 8), ("SG", 4), ("TN", 64),
("WIDE", 0), ("LIMIT", limit), ("N_ROWS", Self.n),
("K4", k4), ("K2", k2), ("H_NORM", 0), ("TILE_LIM", 0),
]
pair8Prep = Self.prepRotatePair8V2Kernel.prepare(
template: [("T", DType.bfloat16), ("K4", k4)],
grid: (64 * 256, 1, 1), threadGroup: (256, 1, 1),
outputShapes: [[8, 8, 288], [8, 2048], [8, 132]],
outputDTypes: [.float32, .float16, .float32])
rotate = nil
terms = nil
scan = Self.scanV2Kernel.prepare(
template: shape, grid: (128, 1, scanBlocks), threadGroup: (128, 1, 1),
outputShapes: [[8, Self.n], [scanBlocks, 8]], outputDTypes: [.uint16, .uint32])
seeds = Self.seedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", scanBlocks)],
grid: (1024, 1, 8), threadGroup: (1024, 1, 1), outputShapes: [[8]], outputDTypes: [.uint32])
list = Self.listV2Kernel.prepare(
template: shape, grid: (listBlocks * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[Self.n + 1]], outputDTypes: [.uint32], initValue: 0)
refine = Self.refineV2Kernel.prepare(
template: shape + [("WORKERS", Self.workers)],
grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0)
merge = Qwen4ExpPlaneHead.mergePair8Kernel.prepare(
grid: (8, 1, 1), threadGroup: (8, 1, 1),
outputShapes: [[4], [4], [4], [4]], outputDTypes: [.int32, .int32, .int32, .int32])
} else {
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n), ("K4", k4), ("K2", k2),
]
pair8Prep = nil
rotate = Self.rotateKernel.prepare(
template: [("T", DType.bfloat16)], grid: (2048 * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[8, 2048]], outputDTypes: [.float32])
terms = Self.termsKernel.prepare(
template: shape, grid: (256, 8, 1), threadGroup: (256, 1, 1),
outputShapes: [[8, 8, 288], [8, 2048], [8, 24]], outputDTypes: [.float32, .float16, .float32])
scan = Self.scanKernel.prepare(
template: shape, grid: (64, 1, listBlocks), threadGroup: (64, 1, 1),
outputShapes: [[Self.n, 8], [listBlocks, 8]], outputDTypes: [.uint16, .uint32])
seeds = Self.seedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", listBlocks)],
grid: (1024, 1, 8), threadGroup: (1024, 1, 1), outputShapes: [[8]], outputDTypes: [.uint32])
list = Self.listKernel.prepare(
template: [("LIMIT", limit)], grid: (listBlocks * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[Self.n + 1]], outputDTypes: [.uint32], initValue: 0)
refine = Self.refineKernel.prepare(
template: shape + [("WORKERS", Self.workers)],
grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0)
merge = Qwen4ExpPlaneHead.mergePair8Kernel.prepare(
grid: (8, 1, 1), threadGroup: (8, 1, 1),
outputShapes: [[4], [4], [4], [4]], outputDTypes: [.int32, .int32, .int32, .int32])
}
}
// MARK: - SplitHead v2 Kernels (fused 6-launch prep_rotate, N=64/SG=4..8 NAX scan, direct wide)
/// Exact bit-identical block-norm reduction from 64 TG partials (`meta_part[0..63]`) shared by scan and refine.
private static let metaV2Helper = """
template <int H_NORM>
inline void split_block_norms_sg(
    const device float* mp, uint lane, float norm,
    thread float& out_b0, thread float& out_b1
) {
    float s0 = mp[lane];
    float s1 = mp[lane + 32u];
    s0 += simd_shuffle_xor(s0, 1);
    s0 += simd_shuffle_xor(s0, 2);
    s0 += simd_shuffle_xor(s0, 4);
    s1 += simd_shuffle_xor(s1, 1);
    s1 += simd_shuffle_xor(s1, 2);
    s1 += simd_shuffle_xor(s1, 4);
    const float scale = H_NORM ? (1.0f + 0x1p-9f) : (1.0f + 0x1p-10f);
    const bool ok = isfinite(norm);
    out_b0 = ok ? metal::sqrt(metal::max(s0, 0.0f)) * scale + 0x1p-10f : 1.0f;
    out_b1 = ok ? metal::sqrt(metal::max(s1, 0.0f)) * scale + 0x1p-10f : 1.0f;
}
"""
/// Fused single-launch terms + rotate + normalize + block-norm partials for `W <= 8` (`7 -> 6` launches).
/// 64 TGs x 8 SGs (32 rows of `rot_eq` per TG = 8 TGs per 256-col block), zero atomics, zero `y` buffer.
private static func makePrepRotateV2Source(pair8: Bool) -> String {
let tcExpr = pair8 ? "8u" : "uint(TC)"
let wdExpr = pair8 ? "8u" : "uint(WD)"
let tcDecl = pair8 ? "8" : "TC"
let step1Ptr = pair8
? "(t < 4u ? a : b) + ((t & 3u) * 8u + sg) * 256u + lane * 8u"
: "x + (t * 8u + sg) * 256u + lane * 8u"
let step2Ptr = pair8
? "(t < 4u ? a : b) + (t & 3u) * 2048u + at"
: "x + t * 2048u + at"
let padMeta = pair8 ? "" : """
if (tg == 0u && tid < 132u) {
for (uint t = uint(TC); t < uint(WD); ++t) meta_part[t * 132u + tid] = 0.0f;
}
"""
let padScan = pair8 ? "" : """
if (lane < 4u) {
for (uint t = uint(TC); t < uint(WD); ++t) scan_x[t * 2048u + base_row + lane] = 0.0h;
}
"""
return """
const uint tg = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
threadgroup float tg_parts[\(tcDecl)][8], tg_tops[\(tcDecl)][8], tg_mid[\(tcDecl)][8], tg_inv[\(tcDecl)];
for (uint t = 0u; t < \(tcExpr); ++t) {
const device T* v = \(step1Ptr);
const float4 va = float4(v[0], v[1], v[2], v[3]), vb = float4(v[4], v[5], v[6], v[7]);
const float part = simd_sum(dot(va, va) + dot(vb, vb));
const float4 big = metal::max(metal::abs(va), metal::abs(vb));
const float top = simd_max(metal::max(metal::max(big.x, big.y), metal::max(big.z, big.w)));
if (lane == 0u) { tg_parts[t][sg] = part; tg_tops[t][sg] = top; }
if (tg == 0u) {
device float* p = terms + (t * 8u + sg) * 288u;
((device float4*)p)[2u * lane] = va;
((device float4*)p)[2u * lane + 1u] = vb;
p[256u + lane] = plane_lane_sum(v);
const device float4* m = (const device float4*)(mean + sg * 256u + lane * 8u);
const float mid = simd_sum(dot(va, m[0]) + dot(vb, m[1]));
if (lane == 0u) tg_mid[t][sg] = mid;
}
}
\(padMeta)
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane < \(tcExpr)) {
float total = 0.0f, peak = 0.0f, dotted = 0.0f;
for (uint k = 0u; k < 8u; ++k) {
total += tg_parts[lane][k];
peak = metal::max(peak, tg_tops[lane][k]);
if (tg == 0u) dotted += tg_mid[lane][k];
}
const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
const bool ok = isfinite(norm) && norm < 1.0e15f && (total >= 0x1p-80f || peak == 0.0f);
const float safe = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
const float inv = ok && total > 0.0f ? 1.0f / safe : 0.0f;
tg_inv[lane] = inv;
if (tg == 0u) {
device float* mp = meta_part + lane * 132u;
mp[128] = safe;
mp[129] = ok ? dotted * inv : 0.0f;
mp[130] = inv;
mp[131] = 0.0f;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint base_row = tg * 32u + sg * 4u;
float sg_sq[\(tcDecl)] = {};
float sg_k2[\(tcDecl)] = {};
for (uint r = 0u; r < 4u; ++r) {
const uint row = base_row + r;
float sums[\(tcDecl)] = {};
for (uint k = 0u; k < 8u; ++k) {
const uint at = k * 256u + lane * 8u;
const device half4* q = (const device half4*)(rot + row * 2048u + at);
const float4 q0 = float4(q[0]), q1 = float4(q[1]);
_Pragma("clang loop unroll(full)")
for (uint t = 0u; t < \(tcExpr); ++t) {
const device T* v = \(step2Ptr);
sums[t] += dot(q0, float4(v[0], v[1], v[2], v[3]))
+ dot(q1, float4(v[4], v[5], v[6], v[7]));
}
}
_Pragma("clang loop unroll(full)")
for (uint t = 0u; t < \(tcExpr); ++t) {
const float val = simd_sum(sums[t]);
if (lane == 0u) {
const float inv = tg_inv[t];
const float scaled = inv > 0.0f ? val * inv : 0.0f;
const half h = half(scaled);
scan_x[t * 2048u + row] = h;
sg_sq[t] += scaled * scaled;
if (row >= uint(K4)) sg_k2[t] += float(h);
}
}
}
\(padScan)
(void)(\(wdExpr));
(void)(tid);
if (lane == 0u) {
for (uint t = 0u; t < \(tcExpr); ++t) {
tg_parts[t][sg] = sg_sq[t];
tg_tops[t][sg] = sg_k2[t];
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane < \(tcExpr)) {
float sq = 0.0f, k2 = 0.0f;
for (uint k = 0u; k < 8u; ++k) { sq += tg_parts[lane][k]; k2 += tg_tops[lane][k]; }
meta_part[lane * 132u + tg] = sq;
meta_part[lane * 132u + 64u + tg] = k2;
}
"""
}
private static let prepRotateV2Kernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_prep_rot", inputNames: ["x", "rot", "mean"],
outputNames: ["terms", "scan_x", "meta_part"],
source: makePrepRotateV2Source(pair8: false),
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
private static let prepRotatePair8V2Kernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_prep_rot_pair8", inputNames: ["a", "b", "rot", "mean"],
outputNames: ["terms", "scan_x", "meta_part"],
source: makePrepRotateV2Source(pair8: true),
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
/// Lightweight exact terms + norm preparation for wide windows (`W >= 24`), paired with 1x NAX `rotate_norm_wide`.
private static let termsPrepWideKernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_terms_prep", inputNames: ["x", "mean"],
outputNames: ["terms", "norm_meta"],
source: """
const uint t = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
const uint at = (t * 8u + block) * 256u + lane * 8u;
threadgroup float parts[8], extra[8], tops[8];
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
for (uint k = 0u; k < 8u; ++k) { total += parts[k]; dotted += extra[k]; peak = metal::max(peak, tops[k]); }
const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
const bool ok = isfinite(norm) && norm < 1.0e15f && (total >= 0x1p-80f || peak == 0.0f);
const float safe = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
const float inv = ok && total > 0.0f ? 1.0f / safe : 0.0f;
device float* nm = norm_meta + t * 4u;
nm[0] = safe;
nm[1] = ok ? dotted * inv : 0.0f;
nm[2] = inv;
nm[3] = 0.0f;
}
(void)(TC);
""",
header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
/// Single-pass `1x` `rot_eq` NAX `matmul2d(WD, 32, 2048)` (`bfloat x half -> float`) for wide windows `W = 24..128`.
/// Eliminates `4x..16x` redundant reads of `rot_eq` and the `[W, 2048]` float32 intermediate `y`.
private static let rotateNormWideKernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_rot_norm_wide", inputNames: ["x", "rot", "norm_meta"],
outputNames: ["scan_x", "meta_part"],
source: """
const uint tg = threadgroup_position_in_grid.z, row0 = tg * 32u;
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
tensor<device T, dextents<int32_t, 2>, tensor_inline> X(
const_cast<device T*>(x), dextents<int32_t, 2>(2048, WD));
typedef extents<int32_t, 2048, dynamic_extent> RotExt;
tensor<device half, RotExt, tensor_inline> R(const_cast<device half*>(rot), RotExt(2048));
constexpr auto desc = matmul2d_descriptor(
WD, 32, 2048, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<SG_R>> op;
auto r_slice = R.slice(0, int(row0));
auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(r_slice), float>();
op.run(X, r_slice, acc);
threadgroup half tg_h[WD][32];
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
if (!acc.is_valid_element(i)) continue;
const auto at = acc.get_multidimensional_index(i);
const uint n = uint(at[0]), m = uint(at[1]);
if (m >= uint(WD) || n >= 32u) continue;
const float inv = norm_meta[m * 4u + 2u];
const float scaled = inv > 0.0f ? float(acc[i]) * inv : 0.0f;
tg_h[m][n] = half(scaled);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint m = sg; m < uint(WD); m += uint(SG_R)) {
const half h = tg_h[m][lane];
scan_x[m * 2048u + row0 + lane] = h;
const float fh = float(h);
const float sq = simd_sum(fh * fh);
const float k2 = row0 >= uint(K4) ? simd_sum(fh) : 0.0f;
if (lane == 0u) {
device float* mp = meta_part + m * 132u;
mp[tg] = sq;
mp[64u + tg] = k2;
if (tg == 0u) {
mp[128] = norm_meta[m * 4u];
mp[129] = norm_meta[m * 4u + 1u];
mp[130] = norm_meta[m * 4u + 2u];
mp[131] = 0.0f;
}
}
}
""",
header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
/// Ultra-compact `N=64 / SG=4..8` NAX scan (`K4=512, K2=1536`) with parallel `simd_max` (`TILE_LIM == 0`)
/// and 4-row-tiled coalesced limits (`TILE_LIM == 1`, cutting `limits` DRAM 4x on `W=64..128`), consuming `meta_part` directly.
private static let scanV2Kernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_scan", inputNames: ["scan_x", "meta_part", "w4", "w2", "sc", "bounds"],
outputNames: ["limits", "part_best"],
source: """
const uint tg = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint row0 = tg * uint(TN), thr = uint(SG) * 32u;
constexpr uint TILES = uint((N_ROWS + 3) / 4);
constexpr uint T_PER_TG = uint(TN / 4);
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
threadgroup float tg_meta[TC][12];
threadgroup ushort keys[TILE_LIM ? 1 : TC][TILE_LIM ? 1 : TN];
threadgroup ushort guesses[TILE_LIM ? 1 : TC][TILE_LIM ? 1 : TN];
threadgroup atomic_uint tg_kt[TILE_LIM ? TC : 1][TILE_LIM ? T_PER_TG : 1];
threadgroup atomic_uint tg_best[TILE_LIM ? TC : 1];
for (uint m = sg; m < uint(TC); m += uint(SG)) {
const device float* mp = meta_part + m * 132u;
const float norm = mp[128];
float b0, b1;
split_block_norms_sg<H_NORM>(mp, lane, norm, b0, b1);
const float k2_tot = simd_sum(mp[64u + lane] + mp[96u + lane]);
if ((lane & 7u) == 0u) {
const uint blk = lane >> 3u;
tg_meta[m][blk] = b0;
tg_meta[m][blk + 4u] = b1;
}
if (lane == 0u) {
tg_meta[m][8] = norm;
tg_meta[m][9] = mp[129];
tg_meta[m][10] = 1.5f * k2_tot;
tg_meta[m][11] = 0.0f;
}
}
if (TILE_LIM) {
for (uint z = tid; z < uint(TC) * T_PER_TG; z += thr) {
atomic_store_explicit(&tg_kt[z / T_PER_TG][z % T_PER_TG], 0u, memory_order_relaxed);
}
for (uint m = tid; m < uint(TC); m += thr) atomic_store_explicit(&tg_best[m], 0u, memory_order_relaxed);
} else {
for (uint z = tid; z < uint(TC) * uint(TN); z += thr) {
keys[z / uint(TN)][z % uint(TN)] = 0u;
guesses[z / uint(TN)][z % uint(TN)] = 0u;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
if (!acc4.is_valid_element(i)) continue;
const auto at = acc4.get_multidimensional_index(i);
const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
if (m >= uint(TC) || row >= uint(LIMIT)) continue;
const threadgroup float* mt = tg_meta[m];
const device half4* bd = (const device half4*)(bounds + row * 8u);
const float norm = mt[8];
bool paired = uint(i) < uint(acc2.get_capacity()) && acc2.is_valid_element(i);
if (paired) {
const auto at2 = acc2.get_multidimensional_index(i);
paired = at2[0] == at[0] && at2[1] == at[1];
}
const float low = paired ? float(acc2[i]) : 0.0f;
const float v = acc4[i] * float(sc[row * 2u])
+ (low - mt[10]) * float(sc[row * 2u + 1u]) + mt[9];
const float err = 0x1p-19f
+ dot(float4(bd[0]), float4(mt[0], mt[1], mt[2], mt[3]))
+ dot(float4(bd[1]), float4(mt[4], mt[5], mt[6], mt[7]));
const bool ok = paired && isfinite(norm) && isfinite(v) && isfinite(err);
const ushort key = ok ? ushort(plane_key(bfloat((v + err) * norm))) : ushort(0xffffu);
const ushort guess = ok ? ushort(plane_key(bfloat((v - err) * norm))) : ushort(0u);
if (TILE_LIM) {
atomic_fetch_max_explicit(&tg_kt[m][n >> 2u], uint(key), memory_order_relaxed);
const uint cand = (uint(guess) << 16) | (65535u - (row >> 2u));
atomic_fetch_max_explicit(&tg_best[m], cand, memory_order_relaxed);
} else {
keys[m][n] = key;
guesses[m][n] = guess;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (TILE_LIM) {
const uint tile0 = row0 >> 2u;
for (uint z = tid; z < uint(TC) * T_PER_TG; z += thr) {
const uint m = z / T_PER_TG, lt = z % T_PER_TG;
limits[m * TILES + tile0 + lt] = ushort(atomic_load_explicit(&tg_kt[m][lt], memory_order_relaxed));
}
for (uint m = tid; m < uint(TC); m += thr) {
part_best[tg * uint(TC) + m] = atomic_load_explicit(&tg_best[m], memory_order_relaxed);
}
} else {
for (uint z = tid; z < uint(TC) * uint(TN); z += thr) {
const uint m = z / uint(TN), n = z % uint(TN);
limits[m * uint(N_ROWS) + row0 + n] = keys[m][n];
}
for (uint m = sg; m < uint(TC); m += uint(SG)) {
const uint r0 = row0 + lane;
uint best = r0 < uint(LIMIT) ? ((uint(guesses[m][lane]) << 16) | (65535u - (r0 >> 2u))) : 0u;
if (TN == 64) {
const uint r1 = row0 + lane + 32u;
const uint w1 = r1 < uint(LIMIT) ? ((uint(guesses[m][lane + 32u]) << 16) | (65535u - (r1 >> 2u))) : 0u;
best = metal::max(best, w1);
}
best = simd_max(best);
if (lane == 0u) part_best[tg * uint(TC) + m] = best;
}
}
""",
header: Qwen4ExpPlaneHead.headerPair8NAX + "\n" + metaV2Helper, ensureRowContiguous: true)
private static let listV2Source = """
const uint lane = thread_index_in_simdgroup;
const uint idx = threadgroup_position_in_grid.x * 32u + lane;
constexpr uint WORDS = uint((TC + 31) / 32);
constexpr uint STRIDE = TILE_LIM ? uint((N_ROWS + 3) / 4) : uint(N_ROWS);
const bool valid = TILE_LIM ? (idx * 4u < uint(LIMIT)) : (idx < uint(LIMIT));
uint open[WORDS];
uint any = 0u;
for (uint w_idx = 0u; w_idx < WORDS; ++w_idx) {
uint m = 0u;
if (valid) {
const uint t0 = w_idx * 32u;
const uint t1 = metal::min(t0 + 32u, uint(TC));
for (uint t = t0; t < t1; ++t) {
if (uint(limits[t * STRIDE + idx]) >= seeds[t]) m |= 1u << (t - t0);
}
}
open[w_idx] = m;
any |= m;
}
const uint hit = any != 0u ? 1u : 0u, count = simd_sum(hit);
if (count == 0u) return;
uint at = 0u;
if (lane == 0u) at = atomic_fetch_add_explicit(&list[0], count, memory_order_relaxed);
at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(hit);
if (hit != 0u) {
if (WIDE) {
atomic_store_explicit(&list[1u + at], idx, memory_order_relaxed);
OPEN_STORE
} else {
atomic_store_explicit(&list[1u + at], idx | (open[0] << 18u), memory_order_relaxed);
}
}
"""
private static let listV2Kernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_list", inputNames: ["limits", "seeds"], outputNames: ["list"],
source: listV2Source.replacingOccurrences(of: "OPEN_STORE", with: ""),
ensureRowContiguous: true, atomicOutputs: true)
private static let listV2WideKernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_list_wide", inputNames: ["limits", "seeds"], outputNames: ["list", "open_mask"],
source: listV2Source.replacingOccurrences(
of: "OPEN_STORE",
with: "for (uint w_idx = 0u; w_idx < WORDS; ++w_idx) atomic_store_explicit(&open_mask[idx * WORDS + w_idx], open[w_idx], memory_order_relaxed);"),
ensureRowContiguous: true, atomicOutputs: true)
private static let refineV2Source = """
const uint lane = thread_index_in_simdgroup, total = list[0];
constexpr int B4 = K4 / 256, B2 = K2 / 256;
constexpr uint WORDS = uint((TC + 31) / 32);
constexpr uint STRIDE = TILE_LIM ? uint((N_ROWS + 3) / 4) : uint(N_ROWS);
constexpr uint SUB = TILE_LIM ? 4u : 1u;
uint scored = 0u;
_Pragma("clang loop unroll(disable)")
for (uint i = threadgroup_position_in_grid.x; i < total; i += uint(WORKERS)) {
const uint item = list[1u + i], idx = WIDE ? item : (item & 0x3ffffu);
for (uint sub = 0u; sub < SUB; ++sub) {
const uint row = TILE_LIM ? (idx * 4u + sub) : idx;
if (row >= uint(LIMIT)) break;
const device ushort* codes = (const device ushort*)(r2 + row * uint(K2 / 4));
const device half2* fine = (const device half2*)rs + row * uint(B2);
float4 q[B2][2];
bool decoded = false;
for (uint w_idx = 0u; w_idx < WORDS; ++w_idx) {
uint mask = WIDE ? OPEN_EXPR : (item >> 18u);
while (mask != 0u) {
const uint t = w_idx * 32u + ctz(mask);
mask &= mask - 1u;
const uint bar = seeds[t];
const device float* mp = meta_part + t * 132u;
const float norm = mp[128];
if (isfinite(norm)) {
if (!decoded) {
_Pragma("clang loop unroll(full)")
for (int b = 0; b < B2; ++b) {
const uint4 c = uint4(uint(codes[b * 32 + int(lane)]));
const float s = float(fine[b].x);
q[b][0] = (float4((c >> uint4(0, 2, 4, 6)) & 3u) - 1.5f) * s;
q[b][1] = (float4((c >> uint4(8, 10, 12, 14)) & 3u) - 1.5f) * s;
}
decoded = true;
}
float b0, b1;
split_block_norms_sg<H_NORM>(mp, lane, norm, b0, b1);
float more = 0.0f, less = 0.0f;
_Pragma("clang loop unroll(full)")
for (int b = 0; b < B2; ++b) {
const device half4* sx = (const device half4*)(scan_x + t * 2048u + uint(K4 + b * 256) + lane * 8u);
more += dot(q[b][0], float4(sx[0])) + dot(q[b][1], float4(sx[1]));
const uint blk = uint(B4 + b);
const float bn = blk < 4u
? simd_shuffle(b0, ushort(blk * 8u))
: simd_shuffle(b1, ushort((blk - 4u) * 8u));
less += float(fine[b].y) * bn;
}
more = simd_sum(more);
const uint key = uint(limits[t * STRIDE + idx]);
const float was = float(as_type<bfloat>(ushort(key >= 0x8000u ? key ^ 0x8000u : ~key)));
const float now = was + metal::abs(was) * 0x1p-8f
+ (more - less * (1.0f - 0x1p-10f) + 0x1p-18f) * norm;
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
}
if (lane == 0u && scored != 0u) atomic_fetch_add_explicit(&state[uint(TC) * 5u], (scored + 3u) / 4u, memory_order_relaxed);
"""
private static let refineV2Kernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_refine",
inputNames: ["terms", "scan_x", "meta_part", "limits", "seeds", "list", "r2", "rs", "w", "scales", "biases"],
outputNames: ["state"],
source: refineV2Source.replacingOccurrences(of: "OPEN_EXPR", with: "0u"),
header: Qwen4ExpPlaneHead.headerV3 + "\n" + metaV2Helper, ensureRowContiguous: true, atomicOutputs: true)
private static let refineV2WideKernel = MLXFast.metalKernel(
name: "qwen4_split_head_v2_refine_wide",
inputNames: ["terms", "scan_x", "meta_part", "limits", "seeds", "list", "open_mask", "r2", "rs", "w", "scales", "biases"],
outputNames: ["state"],
source: refineV2Source.replacingOccurrences(of: "OPEN_EXPR", with: "open_mask[idx * WORDS + w_idx]"),
header: Qwen4ExpPlaneHead.headerV3 + "\n" + metaV2Helper, ensureRowContiguous: true, atomicOutputs: true)
// MARK: - v1 W=1..4 & Wide32 Kernels (kill-switch fallback: DARKBLOOM_QWEN4_SPLIT_HEAD_V2=0)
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
if (WIDE) { atomic_store_explicit(&list[1u + at], row, memory_order_relaxed); atomic_store_explicit(&open_mask[row], open, memory_order_relaxed); }
else atomic_store_explicit(&list[1u + at], row | (open << 18u), memory_order_relaxed);
}
"""
private static let listGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_list_gen", inputNames: ["limits", "seeds"], outputNames: ["list"],
source: listGenSource.replacingOccurrences(of: "atomic_store_explicit(&open_mask[row], open, memory_order_relaxed);", with: ""),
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
private static let mergeGenKernel = MLXFast.metalKernel(
name: "qwen4_split_head_merge_gen", inputNames: ["state"], outputNames: ["tokens", "flags"],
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
// MARK: - Shared & v1 Pair8 Kernels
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
for (uint k = 0; k < 8u; ++k) {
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
for (uint k = 0; k < 8u; ++k) total += extra[k];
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
return metal::max(float(half(a)), 0x1p-20f);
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
a = metal::max(float(half(fit[part])), 0x1p-20f);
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
}
