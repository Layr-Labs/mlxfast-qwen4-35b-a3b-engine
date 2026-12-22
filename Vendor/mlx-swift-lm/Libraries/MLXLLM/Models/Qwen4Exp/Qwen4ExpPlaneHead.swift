// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The greedy tokens of a verify window from the 6-bit target head stored in
// two bit planes: the upper four bits of every weight, and the lower two.
//
// The scan reads the upper plane of all rows and stores, per four rows and
// window position, a proven limit `p + E |x|` on the logits the full head
// would give (before and after their rounding to bf16). `E` holds the norm of
// what the lower plane can add and the rounding errors of both sums. The four
// rows with the highest limit are then scored exactly, which sets the bar. Rows
// whose limit is below the bar cannot win. The rescue launch reads the lower
// plane of all others and scores them with the packed head's own terms, order
// and rounding. The token is the first maximum of those logits, which is the
// first maximum of the full head. No draft is needed, so a wrong one costs nothing.
//
// The planes hold the checkpoint's bits, rearranged and nothing else. No
// logit is ever replaced by an estimate: a row is either scored exactly or
// proven to lose. A NaN, an infinity or a huge activation makes every row a
// survivor, so the non-finite flag is the full head's as well.
//
// On by default; `DARKBLOOM_QWEN4_PLANE_HEAD=0` turns it off, and `force`
// skips the timing at load (never the comparison).
// `DARKBLOOM_QWEN4_PLANE_HEAD_BITS=3` splits the weights 3 + 3 instead of 4 + 2:
// fewer bytes in the scan, more tiles in the rescue. The tile that sets the bar
// is then the one with the highest partial logit. The head also stays full
// where a load-time comparison of winners fails, where the timing at load does
// not favour the planes, and for a while after rounds with many survivors.
import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN
final class Qwen4ExpPlaneHead: @unchecked Sendable {
static let n = 248_320
static let tiles = n / 4
/// uint32 of one tile in the upper region (1,024 codes, 128 factors, 4
/// limits, padding to 64 bytes) and in the lower region.
static let upperStride = 1_168
/// V3 4-bit tile with 16-bit exact factors (1024 codes, 64 factor uints, 16 bound uints = 4416 B).
static let upperStrideF16 = 1_104
static let lowerStride = 512
/// The same for three upper bits: 768 codes, 128 factors, 4 limits, padding.
static let upperStride3 = 912
static let lowerStride3 = 768
/// Survivor tiles (of 62,020) above which a round counts as wasted. The
/// 3-bit scan reads less, so it can afford more of them.
static let busyTiles = bits == 3 ? 12_000 : 9_000
/// Upper bits: 4 (default) or 3 (`DARKBLOOM_QWEN4_PLANE_HEAD_BITS=3` legacy 2-plane).
static let bits: Int =
Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_BITS"]?
.trimmingCharacters(in: .whitespacesAndNewlines) == "3" ? 3 : 4
/// V3 4-bit path: drops the 127 MB lower plane (exact rescue reads the
/// checkpoint directly), pre-scales half2 factors, uses 8-block Cauchy-Schwarz
/// bounds, qwen4_lane_sum reductions, draft seeding, and fuses part_best
/// into scan. Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_V3=0`.
static let v3Enabled: Bool = {
guard bits == 4 else { return false }
let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_V3"]?
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
return !["0", "false", "off", "no"].contains(raw ?? "")
}()
/// Exact FP16 `half4` inner-dot for 4-bit V3 scan (raced against FP32 at
/// load, conservative Higham bound `0x1.4p-8f` + `0x1p-15f`/block subnormal
/// slack). Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_FP16=0`.
static let fp16Enabled: Bool = {
guard v3Enabled else { return false }
let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_FP16"]?
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
return !["0", "false", "off", "no"].contains(raw ?? "")
}()
/// Paired 8-row Metal 4.1 NAX `fp4_e2m1` screening scan for adjacent copied
/// windows (`window A + window B` scored in one ~259 MB `lm_head` pass
/// instead of two 290 MB 4-row passes, saving ~321 MB DRAM per pair and
/// eliminating the short round's head work). Kill:
/// `DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8=0`.
static let pair8Enabled: Bool = {
guard v3Enabled else { return false }
let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8"]?
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
return !["0", "false", "off", "no"].contains(raw ?? "")
}()
/// Column equalization of the pair8 FP4 screen: one load-time factor
/// `s_k >= 1` per input channel (column RMS^0.75 of the head, from a fixed
/// 1-in-61 row sample of the weights, normalised to min 1). The FP4 codes
/// approximate `w / s` with one scale per row; the scan reads `s * x`
/// (the same matmul, the same bytes), and every row bound is the measured
/// residual of `w - alpha * s * c`, so tokens stay the full head's. About
/// 2 % tighter bounds than per-row FP4 alone (offline, real head).
/// Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8_COLEQ=0` (all `s = 1`: bit-identical
/// to the plain kernels).
static let pair8ColEq: Bool = {
let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8_COLEQ"]?
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
return !["0", "false", "off", "no"].contains(raw ?? "")
}()
/// 16-bit exact factor codec for 4-bit V3 (`274.1 MB`, 0-inexact checked).
/// `DARKBLOOM_QWEN4_PLANE_V3_F16=0` disables; `=force` forces FP16+F16 post bit-check.
private static let v3F16Mode: String =
(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_V3_F16"] ?? "")
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
static let v3F16Enabled = v3Enabled && !["0", "false", "off", "no"].contains(v3F16Mode)
static let v3F16Forced = v3F16Enabled && v3F16Mode == "force"
/// Tiles one SIMD group of the 3-bit rescue looks at, far apart in the
/// vocabulary because survivors come in clusters.
static let rescueSpan3 = 16
private static let mode: String =
(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD"] ?? "")
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
static let enabled = !["0", "false", "off", "no"].contains(mode)
private static let logRounds: Bool =
Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_LOG"] == "1"
private struct Route {
let terms: MLXFast.MLXFastKernel.Launch
let scan: MLXFast.MLXFastKernel.Launch
let top: MLXFast.MLXFastKernel.Launch?
let seeds: MLXFast.MLXFastKernel.Launch
let rescue: MLXFast.MLXFastKernel.Launch
let merge: MLXFast.MLXFastKernel.Launch
private static let noSeedsLock = NSLock()
nonisolated(unsafe) private static var noSeedsCache: [Int: MLXArray] = [:]
fileprivate static func normalizedSeeds(_ seedTokens: MLXArray?, rows: Int) -> MLXArray {
if let seedTokens, seedTokens.dtype == .int32 {
if seedTokens.ndim == 1, seedTokens.dim(0) == rows { return seedTokens }
if seedTokens.ndim == 2, seedTokens.dim(0) == 1, seedTokens.dim(1) == rows {
return seedTokens.reshaped([rows])
}
}
return noSeedsLock.withLock {
if let cached = noSeedsCache[rows] { return cached }
let arr = MLXArray(Array(repeating: Int32(-1), count: rows))
noSeedsCache[rows] = arr
return arr
}
}
/// `[tokens, flags, state]`, or empty when a launch is unavailable.
func run(
_ x: MLXArray, _ planes: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray? = nil
) -> [MLXArray] {
let prepared = terms([x])
if let top {
guard prepared.count == 2,
case let scanned = scan([prepared[0], prepared[1], planes]),
let limits = scanned.first, let guess = scanned.last,
let best = top([guess]).first,
let bar = seeds([prepared[0], best, planes]).first,
let state = rescue([prepared[0], limits, bar, planes]).first
else { return [] }
let out = merge([state])
return out.count == 2 ? [out[0], out[1], state] : []
}
let seedHint = Self.normalizedSeeds(seedTokens, rows: x.dim(1))
guard prepared.count == 4, sources.count == 3,
case let scanned = scan([prepared[1], prepared[2], prepared[3], planes]),
scanned.count == 2,
let bar = seeds([
prepared[0], scanned[1], seedHint, sources[0], sources[1], sources[2],
]).first,
let state = rescue([prepared[0], scanned[0], bar, sources[0], sources[1], sources[2]]).first
else { return [] }
let out = merge([state])
return out.count == 2 ? [out[0], out[1], state] : []
}
}
/// Tiled `simd_max` variants for `Pair8` NAX FP4 scan (`n64_s4_simd`,
/// `n128_s8_simd` 2x fewer X reads, `n256_s8_simd` 4x fewer X reads).
/// `Pair8.scan` / `Pair8.seeds` stay at `n64_s4` (`pc=(limit+63)/64`) so
/// `prepareWide` (`W=16/32`) stays untouched. Kill/override:
/// `DARKBLOOM_QWEN4_PLANE_HEAD_SCAN_N=0|off|64|128|256|race` (default `race`).
private static let scanTileMode: String =
(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_SCAN_N"] ?? "")
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
private struct Pair8 {
let wNAX: MLXArray
let rowScale: MLXArray
let bounds: MLXArray
let colScale: MLXArray
let terms: MLXFast.MLXFastKernel.Launch
let scan: MLXFast.MLXFastKernel.Launch
let seeds: MLXFast.MLXFastKernel.Launch
let runScan: MLXFast.MLXFastKernel.Launch
let runSeeds: MLXFast.MLXFastKernel.Launch
let rescue: MLXFast.MLXFastKernel.Launch
let merge: MLXFast.MLXFastKernel.Launch
/// `[tokensA, flagsA, tokensB, flagsB, state]`, or empty on error.
func run(
_ a: MLXArray, _ b: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray? = nil
) -> [MLXArray] {
let prepared = terms([a, b, colScale])
let seedHint = Route.normalizedSeeds(seedTokens, rows: 8)
guard prepared.count == 3, sources.count == 3,
case let scanned = runScan([prepared[1], prepared[2], wNAX, rowScale, bounds]),
scanned.count == 2,
let bar = runSeeds([
prepared[0], scanned[1], seedHint, sources[0], sources[1], sources[2],
]).first,
let state = rescue([prepared[0], scanned[0], bar, sources[0], sources[1], sources[2]]).first
else { return [] }
let out = merge([state])
return out.count == 4 ? [out[0], out[1], out[2], out[3], state] : []
}
}
private struct Bank {
let sources: [MLXArray]
let identities: [UInt]
let stream: StreamOrDevice
let planes: MLXArray
let limit: Int
let routes: [Int: Route]
let pair8: Pair8?
/// Serves the 8-row window ahead of `pair8`, which stays for the wide windows.
var split: Qwen4ExpSplitHead?
let f16Factors: Bool
var wide: [Int: Wide] = [:]
}
private let lock = NSLock()
private var checked: Bank?
/// The scan state of the last call, read once it is available.
private var last: (state: MLXArray, rows: Int)?
private var busy = 0
private var pause = 0
/// Isolated survivor-pause state for the 8-row paired NAX route so a busy
/// 8-row window never pauses 2/3/4-row routes or double-decrements `pause`.
private var lastPair8: MLXArray?
private var pair8Busy = 0
private var pair8Pause = 0
private static func identities(_ arrays: [MLXArray]) -> [UInt]? {
var ids: [UInt] = []
for array in arrays {
var id: UInt = 0
var canCache = false
guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0, canCache
else { return nil }
ids.append(id)
}
return ids
}
/// Greedy tokens and non-finite flags (`[W]` int32 each) of a verify
/// window `x [1, W, 2048]`: the values of `CBv2ParallelArgMax.pick` on the full head's logits below
/// `limit`. nil where the full head must run.
func pick(_ linear: Linear?, x: MLXArray, limit: Int)
-> (tokens: MLXArray, nonFinite: MLXArray)?
{
pick(linear, x: x, limit: limit, seedTokens: nil)
}
/// Draft-seeded overload: `seedTokens` (`[W]` or `[1, W]` int32; `<0` or `>=limit`
/// ignored) are scored exactly from the 6-bit checkpoint alongside the scan's top
/// candidate tile to raise `bar[t]` before rescue while staying 100% bit-exact.
func pick(_ linear: Linear?, x: MLXArray, limit: Int, seedTokens: MLXArray?)
-> (tokens: MLXArray, nonFinite: MLXArray)?
{
guard let head = linear as? QuantizedLinear, let biases = head.biases,
x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
let bank = lock.withLock({ checked }), bank.limit == limit,
let route = bank.routes[x.dim(1)], bank.stream == .default,
Self.identities([head.weight, head.scales, biases]) == bank.identities,
admitted()
else { return nil }
let out = bank.split?.runSmall(x, bank.sources, seedTokens: Route.normalizedSeeds(seedTokens, rows: x.dim(1)))
?? route.run(x, bank.planes, bank.sources, seedTokens: seedTokens)
guard out.count == 3 else { return nil }
lock.withLock { last = (out[2], x.dim(1)) }
return (out[0], out[1])
}
/// Checks whether the 8-row paired NAX route is active for `limit` and
/// admitted by its isolated survivor-count gate (consuming one pause tick
/// if paused), before the caller constructs Window B's final mixer graph.
func admitPair8(limit: Int) -> Bool {
lock.withLock {
guard let bank = checked, bank.limit == limit, bank.pair8 != nil || bank.split != nil,
bank.stream == .default
else { return false }
if let state = lastPair8 {
var ready = false
if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
lastPair8 = nil
let count = Int(state.asArray(UInt32.self)[40])
pair8Busy = count > Self.busyTiles * 2 ? pair8Busy + 1 : 0
if Self.logRounds {
FileHandle.standardError.write(
Data("[qwen4-plane-head] rows=8 survivor tiles=\(count)\n".utf8))
}
if pair8Busy >= 3 {
pair8Busy = 0
pair8Pause = 32
}
}
}
guard pair8Pause > 0 else { return true }
pair8Pause -= 1
return false
}
}
/// Greedy tokens and non-finite flags (`[4]` int32 each) for two adjacent
/// 4-row verify windows (`a`, `b`: `[1, 4, 2048]` BF16 each) scored in one
/// shared 8-row Metal 4.1 NAX screening + exact 6-bit rescue pass.
/// Caller checks `admitPair8(limit:)` first.
func pickPair8(
_ linear: Linear?, a: MLXArray, b: MLXArray, limit: Int, seedTokens: MLXArray? = nil
) -> (a: (tokens: MLXArray, nonFinite: MLXArray), b: (tokens: MLXArray, nonFinite: MLXArray))? {
guard let head = linear as? QuantizedLinear, let biases = head.biases,
a.ndim == 3, a.dim(0) == 1, a.dim(1) == 4, a.dim(2) == 2048, a.dtype == .bfloat16,
b.ndim == 3, b.dim(0) == 1, b.dim(1) == 4, b.dim(2) == 2048, b.dtype == .bfloat16,
let bank = lock.withLock({ checked }), bank.limit == limit,
bank.stream == .default,
Self.identities([head.weight, head.scales, biases]) == bank.identities
else { return nil }
let out =
bank.split?.run(
a, b, bank.sources, seedTokens: Route.normalizedSeeds(seedTokens, rows: 8))
?? bank.pair8?.run(a, b, bank.sources, seedTokens: seedTokens) ?? []
guard out.count == 5 else { return nil }
lock.withLock { lastPair8 = out[4] }
return ((out[0], out[1]), (out[2], out[3]))
}
var hasPair8: Bool { lock.withLock { checked?.pair8 != nil } }
func resetPair8State() {
lock.withLock { lastPair8 = nil; pair8Busy = 0; pair8Pause = 0 }
}
func supportsWide(width: Int, limit: Int) -> Bool {
lock.withLock {
guard let bank = checked, bank.limit == limit, bank.stream == .default else { return false }
if bank.wide[width] != nil { return true }
if width > 32, width % 32 == 0 { return bank.wide[32] != nil }
if width > 32, width % 8 == 0 {
return (bank.wide[32] != nil || bank.wide[64] != nil || bank.wide[96] != nil)
&& (bank.pair8 != nil || bank.split != nil)
}
return false
}
}
func pickWide(
_ linear: Linear?, mixed: MLXArray, limit: Int, seedTokens: MLXArray? = nil
) -> (tokens: MLXArray, nonFinite: MLXArray)? {
let width = mixed.ndim == 3 ? mixed.dim(1) : 0
guard let head = linear as? QuantizedLinear, let biases = head.biases,
mixed.shape == [1, width, 2048], mixed.dtype == .bfloat16,
let bank = lock.withLock({ checked }), bank.limit == limit,
bank.stream == .default,
Self.identities([head.weight, head.scales, biases]) == bank.identities,
let out = Self.serveWide(bank, mixed, seedTokens: seedTokens)
else { return nil }
// Word 40 still counts survivors in the first eight rows (nil after the split head).
lock.withLock { lastPair8 = out.state }
return (out.tokens, out.nonFinite)
}
/// One checked wide window. Widths above 32 use their direct launch when it was checked and won
/// its load race (`direct`), else 32-row slices; 32 rows try the split head first.
private static func serveWide(
_ bank: Bank, _ mixed: MLXArray, seedTokens: MLXArray?, direct: Bool = true
) -> (tokens: MLXArray, nonFinite: MLXArray, state: MLXArray?)? {
let width = mixed.dim(1)
if width > 32, width % 32 == 0, !(direct && bank.wide[width] != nil) {
var toks = [MLXArray](), flags = [MLXArray](), state: MLXArray?
for s in stride(from: 0, to: width, by: 32) {
guard let p = serveWide(bank, mixed[0..., s ..< (s + 32), 0...], seedTokens: seedTokens?[s ..< (s + 32)]) else { return nil }
toks.append(p.tokens); flags.append(p.nonFinite); state = p.state
}
return (concatenated(toks, axis: 0), concatenated(flags, axis: 0), state)
}
// A width that is a multiple of 8 but not of 32 (104 rows): the widest served chunk first
// ([96, 64, 32]), then 8-row pairs, unless its own direct launch was checked and won.
if width > 32, width % 32 != 0, width % 8 == 0, !(direct && bank.wide[width] != nil) {
var toks = [MLXArray](), flags = [MLXArray](), state: MLXArray?
var s = 0
while s < width {
let rem = width - s
if let chunk = [96, 64, 32].first(where: { $0 <= rem && bank.wide[$0] != nil }) {
guard let p = serveWide(bank, contiguous(mixed[0..., s ..< (s + chunk), 0...]), seedTokens: seedTokens?[s ..< (s + chunk)]) else { return nil }
toks.append(p.tokens); flags.append(p.nonFinite); state = p.state
s += chunk
} else {
guard rem >= 8 else { return nil }
let a = contiguous(mixed[0..., s ..< (s + 4), 0...]), b = contiguous(mixed[0..., (s + 4) ..< (s + 8), 0...])
let seeds = seedTokens?[s ..< (s + 8)]
let out = bank.split?.run(a, b, bank.sources, seedTokens: Route.normalizedSeeds(seeds, rows: 8))
?? bank.pair8?.run(a, b, bank.sources, seedTokens: seeds) ?? []
guard out.count == 5 else { return nil }
toks += [out[0], out[2]]; flags += [out[1], out[3]]; state = out[4]
s += 8
}
}
return (concatenated(toks, axis: 0), concatenated(flags, axis: 0), state)
}
guard let wide = bank.wide[width] else { return nil }
if let w32 = bank.split?.runWide32(mixed, bank.sources, seedTokens: Route.normalizedSeeds(seedTokens, rows: width)) {
return (w32[0], w32[1], nil)
}
if let turned = turnedScreen(width) {
let out = turned.run(mixed, bank.sources, seedTokens: seedTokens)
if out.count == 3 { return (out[0], out[1], nil) }
}
if let i4 = i4Screen(width) {
let out = i4.run(mixed, bank.sources, seedTokens: seedTokens)
// No state: its count of opened tiles is not comparable with that of the other screens.
if out.count == 2 { return (out[0], out[1], nil) }
}
if let i8 = i8Screen(width) {
let out = i8.run(mixed, bank.sources, seedTokens: seedTokens)
if out.count == 3 { return (out[0], out[1], i8.order == nil ? out[2] : nil) }  // the count of the shorter scan is not comparable either
}
guard let screen = wide.screen(mixed, launch: wide.runScan) else { return nil }
let out = wide.run(screen, bank.sources, seedTokens: seedTokens)
guard out.count == 3 else { return nil }
return (out[0], out[1], out[2])
}
/// Looks at the last round's survivor count without waiting for it. Three
/// busy rounds in a row give the next 32 rounds to the full head. This
/// only chooses between two exact routes.
private func admitted() -> Bool {
lock.withLock {
if let (state, rows) = last {
var ready = false
if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
last = nil
let count = Int(state.asArray(UInt32.self)[5 * rows])
busy = count > Self.busyTiles ? busy + 1 : 0
if Self.logRounds {
FileHandle.standardError.write(
Data("[qwen4-plane-head] rows=\(rows) survivor tiles=\(count)\n".utf8))
}
if busy >= 3 {
busy = 0
pause = 32
}
}
}
guard pause > 0 else { return true }
pause -= 1
return false
}
}
/// Builds the planes and publishes the widths whose winners and flags
/// equal the full head's on every probe and that were faster at load.
/// `splitBasis`: the rotation of `Qwen4ExpSplitHead`, nil where its weights are missing.
func prepare(
_ linear: Linear, limit: Int, splitBasis: () -> MLXArray? = { nil },
full: @escaping (MLXArray) -> MLXArray
) {
lock.withLock { checked = nil }
Self.i8Reset()
guard Self.enabled, Device.defaultDevice().deviceType == .gpu,
let head = linear as? QuantizedLinear,
ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
head.mode == .affine, head.bits == 6, head.groupSize == 64,
head.bias == nil, head.globalScale == nil, let biases = head.biases,
head.weight.dtype == .uint32, head.weight.shape == [Self.n, 384],
head.scales.dtype == .bfloat16, head.scales.shape == [Self.n, 32],
biases.dtype == .bfloat16, biases.shape == head.scales.shape,
limit > 4, limit <= Self.n
else { return }
let sources = [head.weight, head.scales, biases].map { array -> MLXArray in
var copy = mlx_array_new()
mlx_array_set(&copy, array.ctx)
return MLXArray(copy)
}
guard let ids = Self.identities(sources) else { return }
let bank: Bank? = try? withError { error -> Bank? in
let split = Self.bits == 3
let v3 = !split && Self.v3Enabled
let useFP16Bank = v3 && Self.fp16Enabled
let packTemplate: [(String, any KernelTemplateArg)] =
v3 ? [("FP16", useFP16Bank)] : []
var useF16Bank = false
var builtPlanes: MLXArray?
if v3 && Self.v3F16Enabled {
let p = Self.packV3F16(
sources, template: packTemplate,
grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
outputShapes: [[Self.tiles * Self.upperStrideF16], [Self.tiles]],
outputDTypes: [.uint32, .uint32])
if p.count == 2 {
let badSum = p[1].sum()
try error.check()
CBv2DeferredHostFill.resolveBeforeEvaluation()
try checkedEval(p[0], badSum)
let bad = badSum.item(Int.self)
if bad == 0 { builtPlanes = p[0]; useF16Bank = true }
FileHandle.standardError.write(Data(
"[qwen4-plane-head-f16] 16-bit factors: \(bad) inexact pairs, \(bad == 0 ? "served (274.1 MB)" : "fallback")\n".utf8))
}
}
if builtPlanes == nil {
let packKernel = split ? Self.pack3 : (v3 ? Self.packV3 : Self.pack)
let stride = split
? Self.upperStride3 + Self.lowerStride3
: (v3 ? Self.upperStride : Self.upperStride + Self.lowerStride)
guard let fb = packKernel(
sources, template: packTemplate,
grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
outputShapes: [[Self.tiles * stride]], outputDTypes: [.uint32]
).first else { return nil }
try error.check()
CBv2DeferredHostFill.resolveBeforeEvaluation()
try checkedEval(fb)
builtPlanes = fb
}
guard let planes = builtPlanes else { return nil }
var routes: [Int: Route] = [:]
var verifiedRoute4: Route? = nil
// Rows 1 ... 4. Rows 1 is isolated in its own do/catch so a TC=1 prepare
// failure can only skip row 1, never null the whole plane-head bank.
for rows in 1 ... 4 {
do {
var route = split
? Self.route3(rows: rows, limit: limit)
: (v3
? Self.routeV3(rows: rows, limit: limit, f16Factors: useF16Bank)
: Self.route(rows: rows, limit: limit))
try error.check()
let probes = Self.probes(rows: rows, limit: limit, sources: sources)
// K2: the new seed / rescue launches against today's V3 route,
// every output (tokens, flags, the whole scan state) bit for bit
// on every probe; any difference keeps today's route. Two and three
// rows only. Four rows keep the original seed and have a separate scorer choice.
var useK2 = false
if v3, rows > 1, rows < 4, Self.k2SeedWide || Self.k2RescueSplit {
let k2 = Self.routeV3(
rows: rows, limit: limit, k2: true, f16Factors: useF16Bank)
try error.check()
var same = true
for x in probes {
let a = route.run(x, planes, sources)
let b = k2.run(x, planes, sources)
guard a.count == 3, b.count == 3 else {
same = false
break
}
let eq = zip(a, b).map { all($0.0 .== $0.1) }
try error.check()
try checkedEval(eq)
if !eq.allSatisfy({ $0.item(Bool.self) }) {
same = false
break
}
}
FileHandle.standardError.write(Data(
("[qwen4-k2] plane head v3 rows=\(rows) "
+ "seed_wide=\(Self.k2SeedWide && Self.seedV3WideKernel != nil) "
+ "rescue_split=\(Self.k2RescueSplit && Self.rescueV3SplitKernel != nil) "
+ "\(same ? "bit-exact, served" : "MISMATCH, kept today's route")\n").utf8))
if same {
route = k2
useK2 = true
}
}
var refCache: [Int: (tokens: MLXArray, nonFinite: MLXArray)] = [:]
func verifyAgainstFull(_ candidate: Route) throws -> Bool {
for (probeIndex, x) in probes.enumerated() {
let out = candidate.run(x, planes, sources)
let reference: (tokens: MLXArray, nonFinite: MLXArray)
if let cached = refCache[probeIndex] {
reference = cached
} else {
guard let picked = CBv2ParallelArgMax.pick(
full(x).reshaped([rows, Self.n]), validVocab: limit)
else { return false }
try error.check()
try checkedEval(picked.tokens, picked.nonFinite)
refCache[probeIndex] = picked
reference = picked
}
guard out.count == 3 else { return false }
// A flagged position commits nothing, so its token is not read.
var checks = [
all(out[1] .== reference.nonFinite),
all((out[0] .== reference.tokens) .|| (reference.nonFinite .!= 0)),
]
// Also check draft-seeded execution (exact winner, wrong id, -1,
// out-of-range) on clear-winner, near-tie, noise, zero, and non-finite probes.
if v3, probeIndex < 6 || (probeIndex >= 48 && probeIndex < 54) || probeIndex >= 96 {
let seedHint: MLXArray
if probeIndex % 3 == 0 {
seedHint = reference.tokens
} else if probeIndex % 3 == 1 {
seedHint = MLXArray((0 ..< rows).map {
Int32($0 == rows - 1 ? -1 : ($0 == 0 ? limit : (probeIndex * 131 + $0 * 997) % limit))
})
} else {
seedHint = MLXArray((0 ..< rows).map {
Int32($0 % 2 == 0 ? (Self.n - 1) : ((probeIndex * 503 + $0 * 17) % limit))
})
}
let seededOut = candidate.run(x, planes, sources, seedTokens: seedHint)
guard seededOut.count == 3 else { return false }
checks.append(all(seededOut[1] .== reference.nonFinite))
checks.append(
all((seededOut[0] .== reference.tokens) .|| (reference.nonFinite .!= 0)))
}
try error.check()
try checkedEval(checks)
guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
}
return true
}
let tryFP16 = useFP16Bank && (useF16Bank || rows >= 3)
let forceFP16 = tryFP16 && useF16Bank && Self.v3F16Forced
let fp16Tag = useF16Bank ? "fp16+f16" : "fp16"
var served = false
if tryFP16 {
let fp16Route = Self.routeV3(
rows: rows, limit: limit, k2: useK2, fp16: true, f16Factors: useF16Bank)
try error.check()
if forceFP16 {
if try verifyAgainstFull(fp16Route) {
route = fp16Route; served = true
FileHandle.standardError.write(Data(
"[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) bit-exact, forced\n".utf8))
} else {
FileHandle.standardError.write(Data(
"[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) MISMATCH, kept fp32\n".utf8))
}
} else {
guard try verifyAgainstFull(route) else { continue }
served = true
if try verifyAgainstFull(fp16Route) {
let useFP16 = try Qwen4ExpKernelChoice.preferAlternative(
"plane head v3 \(fp16Tag) rows=\(rows)", outputs: 2,
trials: 16, cutoff: 0.99
) { alt, i in
Array((alt ? fp16Route : route).run(probes[i], planes, sources).prefix(2))
}
try error.check()
FileHandle.standardError.write(Data(
"[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) bit-exact, \(useFP16 ? "selected" : "kept fp32")\n".utf8))
if useFP16 { route = fp16Route }
} else {
FileHandle.standardError.write(Data(
"[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) MISMATCH, kept fp32\n".utf8))
}
}
}
if !served { guard try verifyAgainstFull(route) else { continue } }
if rows == 4 { verifiedRoute4 = route }
// The first three probes have a clear winner, as accepted text does.
let label = split
? "plane head 3 bits rows=\(rows)"
: (v3 ? (useF16Bank ? "plane head v3 f16 rows=\(rows)" : "plane head v3 rows=\(rows)") : "plane head rows=\(rows)")
let faster = try Self.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
label, outputs: 2
) { alternative, i in
let x = probes[i]
if alternative { return Array(route.run(x, planes, sources).prefix(2)) }
guard let picked = CBv2ParallelArgMax.pick(
full(x).reshaped([rows, Self.n]), validVocab: limit)
else { return [] }
return [picked.tokens, picked.nonFinite]
}
try error.check()
if faster { routes[rows] = route }
} catch {
if rows == 1 { continue }
throw error
}
}
guard !routes.isEmpty else { return nil }
var pair8: Pair8? = nil
if v3, Self.pair8Enabled, Qwen4ExpHCPrefillNax.available,
Qwen4ExpCopyPrefix.enabledByEnvironment, Qwen4ExpCopyPrefix.adjacentLayers > 0,
Qwen4ExpCopyPrefix.pairLast, let route4 = routes[4] ?? verifiedRoute4
{
pair8 = Self.preparePair8(
sources: sources, planes: planes, route4: route4, limit: limit, full: full)
}
var splitHead: Qwen4ExpSplitHead? = nil
if let pair8, Qwen4ExpSplitHead.enabled {
if let basis = splitBasis() {
splitHead = Qwen4ExpSplitHead.prepare(
sources: sources, basis: basis, limit: limit,
probes: Self.probes(rows: 8, limit: limit, sources: sources), full: full
) { a, b in pair8.run(a, b, sources) }
} else {
FileHandle.standardError.write(
Data("[qwen4-plane-head-split] unavailable: no basis\n".utf8))
}
}
var made = Bank(
sources: sources, identities: ids, stream: .default,
planes: planes, limit: limit, routes: routes, pair8: pair8,
split: splitHead, f16Factors: useF16Bank)
if let pair8, !CBv2CopiedWide.widths.isEmpty {
made.wide = Self.prepareWide(pair8, sources: sources, limit: limit)
}
if let s = made.split {
// With the merge fix the extras are raced against these same routes (W2-4 and W32).
let fix = Qwen4ExpSplitHead.mergeFix
let smallWidths = fix ? made.routes.keys.filter { (2 ... 4).contains($0) }.sorted() : []
let extraWidths = smallWidths + (CBv2CopiedWide.widths.contains(32) ? [32] : [])
let routes = made.routes, planes = made.planes, wide32 = made.wide[32]
let incumbent: ((Int, MLXArray) -> [MLXArray])? = fix ? { tc, x in
if tc == 32 {
guard let w = wide32, let screen = w.screen(x, launch: w.runScan) else { return [] }
return w.run(screen, sources, seedTokens: nil)
}
return routes[tc]?.run(x, planes, sources, seedTokens: nil) ?? []
} : nil
made.split = s.withExtra(
widths: extraWidths, wide32: made.wide[32] != nil, limit: limit,
sources: sources, probes8: Self.probes(rows: 8, limit: limit, sources: sources),
full: full, incumbent: incumbent)
}
if Self.wideExtEnabled, made.wide.keys.contains(where: { $0 > 32 }) {
made.wide = Self.raceWideDirect(made, probes8: Self.probes(rows: 8, limit: limit, sources: sources))
}
return made
}
lock.withLock {
checked = bank
last = nil
busy = 0
pause = 0
lastPair8 = nil
pair8Busy = 0
pair8Pause = 0
}
let tag = Self.bits == 3
? "3 upper bits, "
: (Self.v3Enabled ? (bank?.f16Factors == true ? "v3 4-bit f16, " : "v3 4-bit, ") : "")
FileHandle.standardError.write(
Data("[qwen4-plane-head] \(tag)selected widths \(bank?.routes.keys.sorted() ?? [])\n".utf8))
}
private static func route(rows: Int, limit: Int) -> Route {
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
]
return Route(
terms: termsKernel.prepare(
template: [("T", DType.bfloat16)],
grid: (256, rows, 1), threadGroup: (256, 1, 1),
outputShapes: [[rows, 8, 288], [rows]], outputDTypes: [.float32, .float32]),
scan: scanKernel.prepare(
template: shape, grid: (32, 2, (limit + 7) / 8), threadGroup: (32, 2, 1),
outputShapes: [[(limit + 7) / 8 * 2, rows]], outputDTypes: [.uint16]),
top: topKernel.prepare(
template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0),
seeds: seedKernel.prepare(
template: shape, grid: (32, 1, rows), threadGroup: (32, 1, 1),
outputShapes: [[rows]], outputDTypes: [.uint32]),
rescue: rescueKernel.prepare(
template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
merge: mergeKernel.prepare(
template: [("TC", rows)],
grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
}
/// `k2`: the K2 forms where their switch is on and their text was found.
private static func routeV3(
rows: Int, limit: Int, k2: Bool = false, fp16: Bool = false, f16Factors: Bool = false
) -> Route {
let partCount = (limit + 15) / 16
let seedWide = k2 && k2SeedWide ? seedV3WideKernel : nil
let rescueSplit = k2 && k2RescueSplit ? rescueV3SplitKernel : nil
// Only change a three-row route after it passes the K2 checks.
// The four-row route uses the existing full-head token and flag checks.
let paired = useNarrowPairRescue && (rows == 4 || (rows == 3 && rescueSplit != nil))
let rescueGroups = paired ? 2 : (rescueSplit == nil ? 1 : 4)
let scorer = paired ? narrowPairRescueKernel : (rescueSplit ?? rescueV3Kernel)
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", partCount),
]
let scanKernelForMode = f16Factors
? (fp16 ? scanV3FP16F16Kernel : scanV3F16Kernel)
: (fp16 ? scanV3FP16Kernel : scanV3Kernel)
return Route(
terms: termsV3Kernel.prepare(
template: [("T", DType.bfloat16)],
grid: (256, rows, 1), threadGroup: (256, 1, 1),
outputShapes: [[rows, 8, 288], [rows, 8, 256], [rows, 8, 32], [rows, 16]],
outputDTypes: [.float32, .float16, .float32, .float32]),
scan: scanKernelForMode.prepare(
template: shape, grid: (32, 4, partCount), threadGroup: (32, 4, 1),
outputShapes: [[partCount * 4, rows], [partCount, rows]],
outputDTypes: [.uint16, .uint32]),
top: nil,
seeds: (seedWide ?? seedV3Kernel).prepare(
template: shape,
grid: (seedWide == nil ? 256 : 1024, 1, rows),
threadGroup: (seedWide == nil ? 256 : 1024, 1, 1),
outputShapes: [[rows]], outputDTypes: [.uint32]),
rescue: scorer.prepare(
template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit)],
grid: (32, rescueGroups, (limit + 127) / 128),
threadGroup: (32, rescueGroups, 1),
outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
merge: mergeKernel.prepare(
template: [("TC", rows)],
grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
}
private static func route3(rows: Int, limit: Int) -> Route {
let shape: [(String, any KernelTemplateArg)] = [
("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
]
let groups = ((limit + 3) / 4 + rescueSpan3 - 1) / rescueSpan3
return Route(
terms: termsKernel3.prepare(
template: [("T", DType.bfloat16), ("TC", rows)],
grid: (256, rows, 1), threadGroup: (256, 1, 1),
outputShapes: [[2, rows, 8, 288], [rows]], outputDTypes: [.float32, .float32]),
scan: scanKernel3.prepare(
template: shape, grid: (32, 2, (limit + 7) / 8), threadGroup: (32, 2, 1),
outputShapes: [[(limit + 7) / 8 * 2, rows], [(limit + 7) / 8 * 2, rows]],
outputDTypes: [.uint16, .uint16]),
top: topKernel.prepare(
template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0),
seeds: seedKernel3.prepare(
template: shape, grid: (32, 1, rows), threadGroup: (32, 1, 1),
outputShapes: [[rows]], outputDTypes: [.uint32]),
rescue: rescueKernel3.prepare(
template: shape + [("SPAN", rescueSpan3), ("GROUPS", groups)],
grid: (32, 1, groups), threadGroup: (32, 1, 1),
outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
merge: mergeKernel.prepare(
template: [("TC", rows)],
grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
}
/// Synthetic windows: clear winners, near ties between two real rows,
/// noise that certifies nothing, all-equal logits and non-finite input.
private static func probes(rows: Int, limit: Int, sources: [MLXArray])
-> [MLXArray]
{
func unit(_ v: MLXArray) -> MLXArray {
v / sqrt(sum(v * v, axis: -1, keepDims: true))
}
func vectors(_ ids: [Int]) -> MLXArray {
let at = MLXArray(ids.map { Int32($0) })
return unit(
dequantized(
sources[0][at], scales: sources[1][at], biases: sources[2][at],
groupSize: 64, bits: 6
).asType(.float32))
}
func noise(_ key: Int) -> MLXArray {
unit(MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(0x504C_4100 + key))))
}
func window(_ v: MLXArray) -> MLXArray {
v.asType(.bfloat16).reshaped([1, rows, 2048])
}
var out: [MLXArray] = []
func add(_ x: MLXArray) { out.append(window(x)) }
for i in 0 ..< 48 {
let a = (0 ..< rows).map { (i * 7_919 + $0 * 60_013 + 11) % limit }
// The timed probes should leave about as many tiles as real text.
let cosine =
bits == 3 && i < 3
? [Float(0.5), 0.48, 0.46][i] : [Float(0.5), 0.4, 0.3, 0.2][i < 3 ? i : i % 4]
let scale = [Float(60), 100, 20, 300][i % 4]
add((vectors(a) * cosine + noise(i) * (1 - cosine * cosine).squareRoot()) * scale)
}
for i in 0 ..< 48 {
// Near ties, half of them between neighbours in one tile.
let a = (0 ..< rows).map { (i * 5_003 + $0 * 41_011 + 3) % (limit - 8) }
let b = a.map { i % 2 == 0 ? $0 + 1 : ($0 * 31 + 17) % limit }
add((vectors(a) + vectors(b) + noise(1_000 + i) * 0.05) * 50)
}
for i in 0 ..< 4 { add(noise(2_000 + i) * 80) }
add(MLXArray.zeros([rows, 2048]))
for bad in [Float.nan, .infinity, 1e30] {
var values = [Float](repeating: 0.25, count: 2048 * rows)
values[700] = bad
add(MLXArray(values, [rows, 2048]))
}
return out
}
private static let pack = MLXFast.metalKernel(
name: "qwen4_plane_head_pack",
inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
source: packSource, ensureRowContiguous: true)
private static let termsKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_terms",
inputNames: ["x"], outputNames: ["terms", "norms"],
source: termsSource, header: header, ensureRowContiguous: true)
private static let scanKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_scan",
inputNames: ["terms", "norms", "bank"], outputNames: ["limits"],
source: scanSource, header: header, ensureRowContiguous: true)
private static let topKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_top",
inputNames: ["limits"], outputNames: ["best"],
source: topSource, header: header, ensureRowContiguous: true, atomicOutputs: true)
private static let seedKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_seed",
inputNames: ["terms", "best", "bank"], outputNames: ["seeds"],
source: seedSource, header: header, ensureRowContiguous: true)
private static let rescueKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_rescue",
inputNames: ["terms", "limits", "seeds", "bank"], outputNames: ["state"],
source: rescueSource, header: header, ensureRowContiguous: true, atomicOutputs: true)
private static let mergeKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_merge",
inputNames: ["state"], outputNames: ["tokens", "flags"],
source: mergeSource, ensureRowContiguous: true)
// Upper region, per tile: eight blocks of 32 uint4 (one uint per row:
// weights 0...3 in the low nibbles, 4...7 in the high ones), 128 bf16 pairs
// (scale, bias) and one float4 of limits. Lower region: eight blocks of 32
// ushort4, two bits a weight.
	static let packSource = """
        constexpr uint TILES = 62080;
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        threadgroup float4 parts[8];
        threadgroup float4 sizes[8];
        device uint* upper = bank + tile * 1168;
        device uint* lower = bank + TILES * 1168 + tile * 512;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 high = uint4(0);
        ushort4 low = ushort4(0);
        float4 rest = float4(0.0f);
        float4 size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint index = (tile * 4 + r) * 32 + block * 4 + lane / 8;
          const float s = metal::abs(float(scales[index]));
          const float b = metal::abs(float(biases[index]));
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            high[r] |= (q >> 2) << (8 * (i % 4) + 4 * (i / 4));
            low[r] |= ushort((q & 3u) << (2 * i));
            // 1/64 of 1.5 covers the rounding of the lane sum in bf16.
            const float d = s * (metal::abs(float(q & 3u) - 1.5f) + 0.0234375f);
            rest[r] += d * d;
            const float a = 63.0f * s + b;
            size[r] += a * a;
          }
        }
        ((device uint4*)(upper + block * 128))[lane] = high;
        ((device ushort4*)(lower + block * 64))[lane] = low;
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          upper[1024 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        if (lane < 12 && block == 0) upper[1156 + lane] = 0;
        rest = simd_sum(rest);
        size = simd_sum(size);
        if (lane == 0) {
          parts[block] = rest;
          sizes[block] = size;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          for (uint k = 1; k < 8; ++k) {
            rest += parts[k];
            size += sizes[k];
          }
          // 2^-15 of the term sizes is over four times the rounding error of
          // both fp32 sums; the last factor covers this arithmetic itself.
          const float4 limit =
              (metal::sqrt(rest) + metal::sqrt(size) * 0x1p-15f) * (1.0f + 0x1p-10f);
          *(device float4*)(upper + 1152) = limit;
        }
        """
// `plane_lane_sum` and `plane_dot` are the packed head's `load_head_input`
// sum and `head_dot` (MLX, Copyright © 2023 Apple Inc., MIT).
	static let header = """
        using namespace metal;

        template <typename T>
        inline float plane_lane_sum(const device T* x) {
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            }
            return sum;
        }

        inline void plane_scale(thread float* xt) {
            for (int i = 0; i < 8; i += 4) {
                xt[i + 1] = xt[i + 1] / 64.0f;
                xt[i + 2] = xt[i + 2] / 16.0f;
                xt[i + 3] = xt[i + 3] / 4.0f;
            }
        }

        // The twelve fragments of eight 6-bit weights, from the two planes.
        inline void plane_fragments(uint high, ushort low, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) {
                    q[j] = (((high >> (8 * j + 4 * i)) & 15u) << 2)
                        | ((uint(low) >> (2 * j + 8 * i)) & 3u);
                }
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        inline float plane_dot(const thread float* wf, const thread float* xt,
                               float scale, float bias, float sum) {
            float accum = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
            return scale * accum + sum * bias;
        }

        // The packed head's partial sums of one lane for the four rows of a
        // tile and the window positions in `open`.
        template <typename T, int TC, int TILES>
        inline void plane_exact(const device uint* bank, const device float* terms, uint tile,
                                uint open, uint lane, thread float (&result)[TC][4]) {
            const device uint* upper = bank + tile * 1168;
            const device uint* lower = bank + uint(TILES) * 1168 + tile * 512;
            const device uint4* factors = (const device uint4*)(upper + 1024);
            for (uint k = 0; k < 8; ++k) {
                const uint4 codes = ((const device uint4*)(upper + k * 128))[lane];
                const ushort4 rest = ((const device ushort4*)(lower + k * 64))[lane];
                const uint4 f = factors[k * 4 + lane / 8];
                float wf[4][12];
                for (int r = 0; r < 4; ++r) plane_fragments(codes[r], rest[r], wf[r]);
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8 + k) * 288;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8 * lane + i];
                    plane_scale(xt);
                    const float sum = p[256 + lane];
                    for (int r = 0; r < 4; ++r) {
                        const ushort2 pair = as_type<ushort2>(f[r]);
                        result[t][r] += plane_dot(wf[r], xt, float(as_type<T>(pair.x)),
                                                  float(as_type<T>(pair.y)), sum);
                    }
                }
            }
        }

        // Order of bf16 values as integers; -0 equals +0, NaN is above all.
        inline uint plane_key(bfloat v) {
            ushort u = as_type<ushort>(v);
            if ((u & 0x7fff) > 0x7f80) return 0xffffu;
            if ((u & 0x7fff) == 0) u = 0;
            return (u & 0x8000) ? uint(ushort(~u)) : uint(u) | 0x8000u;
        }
        inline bool plane_finite(bfloat v) {
            return (as_type<ushort>(v) & 0x7f80) != 0x7f80;
        }
        """
	static let termsSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8];
        const device T* v = x + (t * 8 + block) * 256 + lane * 8;
        device float* p = terms + (t * 8 + block) * 288;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2 * lane] = a;
        ((device float4*)p)[2 * lane + 1] = b;
        p[256 + lane] = plane_lane_sum(v);
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          float total = part;
          for (uint k = 1; k < 8; ++k) total += parts[k];
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          // Huge, infinite or NaN: no row may be dropped. Tiny: squares may
          // have been flushed, so keep a floor far below any useful norm.
          norms[t] = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
        }
        """
/// The best exact logit of the four rows with the highest limit.
	static let seedSource = """
        const uint t = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = 65535u - (best[t] & 65535u);
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[TC][4] = {};
          plane_exact<T, TC, TILES>(bank, terms, tile, 1u << t, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[t][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
          }
        }
        if (lane == 0) seeds[t] = key;
        """
// limits: the highest limit of each tile, as an ordered bf16 key.
	static let scanSource = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 1168;
        const device uint4* factors = (const device uint4*)(upper + 1024);
        float4 partial[TC];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) partial[t] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = ((const device uint4*)(upper + k * 128))[lane];
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[TC], b[TC];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device float* p = terms + (uint(t) * 8 + k) * 288;
            a[t] = ((const device float4*)p)[2 * lane];
            b[t] = ((const device float4*)p)[2 * lane + 1];
            sums[t] = p[256 + lane];
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const uchar4 c = as_type<uchar4>(codes[r]);
            const float4 lo = float4(c & uchar4(15));
            const float4 hi = float4(c >> uchar4(4));
            const ushort2 pair = as_type<ushort2>(f[r]);
            const float s = float(as_type<T>(pair.x));
            const float s4 = 4.0f * s;
            const float mid = float(as_type<T>(pair.y)) + 1.5f * s;
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              partial[t][r] += s4 * (dot(lo, a[t]) + dot(hi, b[t])) + mid * sums[t];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 1152);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          const float4 top = simd_sum(partial[t]) + reach * norms[t];
          if (lane != 0) continue;
          uint most = 0;
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            if (r < ids) most = metal::max(most, plane_key(bfloat(top[r])));
          }
          limits[tile * TC + t] = ushort(most);
        }
        """
/// The tile with the highest limit, the lowest one on a tie.
	static let topSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint tile = threadgroup_position_in_grid.z * 32 + lane;
        for (int t = 0; t < TC; ++t) {
          const uint word = simd_max(tile * 4 < uint(LIMIT)
              ? (uint(limits[tile * TC + t]) << 16) | (65535u - tile) : 0u);
          if (lane == 0) atomic_fetch_max_explicit(&best[t], word, memory_order_relaxed);
        }
        """
// state: [TC][4] best (key << 16 | inverted low id) per 65,536 ids, [TC]
// non-finite flags, [1] tiles scored exactly.
	static let rescueSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 32;
        uint wanted = 0;
        if ((first + lane) * 4 < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[(first + lane) * TC + t]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0 ? 1u << lane : 0u);
        if (hits == 0) return;
        if (lane == 0) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0) {
          const uint at = ctz(hits);
          hits &= hits - 1;
          const uint tile = first + at;
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC][4] = {};
          plane_exact<T, TC, TILES>(bank, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0) continue;
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[t][r]));
              if (lane != 0) continue;
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4 + uint(r);
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + id / 65536u],
                  (key << 16) | (65535u - id % 65536u), memory_order_relaxed);
            }
          }
        }
        """
	static let mergeSource = """
        const uint t = thread_position_in_grid.x;
        uint best = 0, id = 0;
        for (uint s = 0; s < 4; ++s) {
          const uint word = state[t * 4 + s];
          if ((word >> 16) > best) {
            best = word >> 16;
            id = s * 65536u + (65535u - (word & 65535u));
          }
        }
        tokens[t] = int(id);
        flags[t] = int(state[TC * 4 + t]);
        """
// MARK: Three upper bits. `top` and `merge` are shared.
private static let pack3 = MLXFast.metalKernel(
name: "qwen4_plane_head_pack3",
inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
source: packSource3, header: header3, ensureRowContiguous: true)
private static let termsKernel3 = MLXFast.metalKernel(
name: "qwen4_plane_head_terms3",
inputNames: ["x"], outputNames: ["terms", "norms"],
source: termsSource3, header: header3, ensureRowContiguous: true)
private static let scanKernel3 = MLXFast.metalKernel(
name: "qwen4_plane_head_scan3",
inputNames: ["terms", "norms", "bank"], outputNames: ["limits", "guess"],
source: scanSource3, header: header3, ensureRowContiguous: true)
private static let seedKernel3 = MLXFast.metalKernel(
name: "qwen4_plane_head_seed3",
inputNames: ["terms", "best", "bank"], outputNames: ["seeds"],
source: seedSource3, header: header3, ensureRowContiguous: true)
private static let rescueKernel3 = MLXFast.metalKernel(
name: "qwen4_plane_head_rescue3",
inputNames: ["terms", "limits", "seeds", "bank"], outputNames: ["state"],
source: rescueSource3, header: header3, ensureRowContiguous: true, atomicOutputs: true)
private static let header3 = header + "\n" + splitHeader
	static let splitHeader = """
        inline uint4 plane_unpack3(const device uint* p) {
            const uint3 w = uint3(p[0], p[1], p[2]);
            return uint4(w, (w.x >> 24) | ((w.y >> 24) << 8) | ((w.z >> 24) << 16));
        }

        // `plane_fragments` for three upper and three lower bits.
        inline void plane_fragments3(uint high, uint low, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) {
                    const int at = 3 * (j + 4 * i);
                    q[j] = (((high >> at) & 7u) << 3) | ((low >> at) & 7u);
                }
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        template <typename T, int TC, int TILES>
        inline void plane_exact3(const device uint* bank, const device float* terms, uint tile,
                                uint open, uint lane, thread float (&result)[TC][4]) {
            const device uint* upper = bank + tile * 912;
            const device uint* lower = bank + uint(TILES) * 912 + tile * 768;
            const device uint4* factors = (const device uint4*)(upper + 768);
            for (uint k = 0; k < 8; ++k) {
                const uint4 codes = plane_unpack3(upper + k * 96 + lane * 3);
                const uint4 rest = plane_unpack3(lower + k * 96 + lane * 3);
                const uint4 f = factors[k * 4 + lane / 8];
                float wf[4][12];
                for (int r = 0; r < 4; ++r) plane_fragments3(codes[r], rest[r], wf[r]);
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8 + k) * 288;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8 * lane + i];
                    plane_scale(xt);
                    const float sum = p[256 + lane];
                    for (int r = 0; r < 4; ++r) {
                        const ushort2 pair = as_type<ushort2>(f[r]);
                        result[t][r] += plane_dot(wf[r], xt, float(as_type<T>(pair.x)),
                                                  float(as_type<T>(pair.y)), sum);
                    }
                }
            }
        }
        """
// Upper and lower region alike: eight blocks of 32 x 3 uints, 24 bits a row.
	static let packSource3 = """
        constexpr uint TILES = 62080;
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        threadgroup float4 parts[8];
        threadgroup float4 sizes[8];
        device uint* upper = bank + tile * 912;
        device uint* lower = bank + TILES * 912 + tile * 768;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 high = uint4(0), low = uint4(0);
        float4 rest = float4(0.0f);
        float4 size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint index = (tile * 4 + r) * 32 + block * 4 + lane / 8;
          const float s = metal::abs(float(scales[index]));
          const float b = metal::abs(float(biases[index]));
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            high[r] |= (q >> 3) << (3 * i);
            low[r] |= (q & 7u) << (3 * i);
            // 1/64 of 3.5 covers the rounding of the lane sum in bf16.
            const float d = s * (metal::abs(float(q & 7u) - 3.5f) + 0.0546875f);
            rest[r] += d * d;
            const float a = 63.0f * s + b;
            size[r] += a * a;
          }
        }
        // Rows 0...2 in the low 24 bits of three uints, row 3 in their top bytes.
        for (uint i = 0; i < 3; ++i) {
          upper[block * 96 + lane * 3 + i] = high[i] | (((high.w >> (8 * i)) & 255u) << 24);
          lower[block * 96 + lane * 3 + i] = low[i] | (((low.w >> (8 * i)) & 255u) << 24);
        }
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          upper[768 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        if (lane < 12 && block == 0) upper[900 + lane] = 0;
        rest = simd_sum(rest);
        size = simd_sum(size);
        if (lane == 0) {
          parts[block] = rest;
          sizes[block] = size;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          for (uint k = 1; k < 8; ++k) {
            rest += parts[k];
            size += sizes[k];
          }
          // 2^-15 of the term sizes is over four times the rounding error of
          // both fp32 sums; the last factor covers this arithmetic itself.
          const float4 limit =
              (metal::sqrt(rest) + metal::sqrt(size) * 0x1p-15f) * (1.0f + 0x1p-10f);
          *(device float4*)(upper + 896) = limit;
        }
        """
	static let termsSource3 = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8];
        const device T* v = x + (t * 8 + block) * 256 + lane * 8;
        device float* p = terms + (t * 8 + block) * 288;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2 * lane] = a;
        ((device float4*)p)[2 * lane + 1] = b;
        p[256 + lane] = plane_lane_sum(v);
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          float total = part;
          for (uint k = 1; k < 8; ++k) total += parts[k];
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          // Huge, infinite or NaN: no row may be dropped. Tiny: squares may
          // have been flushed, so keep a floor far below any useful norm.
          norms[t] = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
        }
        // The same for the 3-bit scan: element i of eight divided by 8^i, exactly.
        device float4* scaled = (device float4*)(terms + ((TC + t) * 8 + block) * 288);
        scaled[2 * lane] = a * float4(1.0f, 0x1p-3f, 0x1p-6f, 0x1p-9f);
        scaled[2 * lane + 1] = b * float4(0x1p-12f, 0x1p-15f, 0x1p-18f, 0x1p-21f);
        terms[((TC + t) * 8 + block) * 288 + 256 + lane] = p[256 + lane];
        """
// guess: the highest partial logit of each tile, as a key.
	static let scanSource3 = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 912;
        const device uint4* factors = (const device uint4*)(upper + 768);
        float4 partial[TC];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) partial[t] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = plane_unpack3(upper + k * 96 + lane * 3);
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[TC], b[TC];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device float* p = terms + (uint(TC + t) * 8 + k) * 288;
            a[t] = ((const device float4*)p)[2 * lane];
            b[t] = ((const device float4*)p)[2 * lane + 1];
            sums[t] = p[256 + lane];
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            // Each field keeps its place: `terms` holds x divided by its power of 8.
            const float4 lo = float4(codes[r] & uint4(7u, 56u, 448u, 3584u));
            const float4 hi = float4(codes[r] & uint4(28672u, 229376u, 1835008u, 14680064u));
            const ushort2 pair = as_type<ushort2>(f[r]);
            const float s = float(as_type<T>(pair.x));
            const float s8 = 8.0f * s;
            const float mid = float(as_type<T>(pair.y)) + 3.5f * s;
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              partial[t][r] += s8 * (dot(lo, a[t]) + dot(hi, b[t])) + mid * sums[t];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 896);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          const float4 sums = simd_sum(partial[t]);
          const float4 top = sums + reach * norms[t];
          if (lane != 0) continue;
          uint most = 0, likely = 0;
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            if (r < ids) {
              most = metal::max(most, plane_key(bfloat(top[r])));
              likely = metal::max(likely, plane_key(bfloat(sums[r])));
            }
          }
          limits[tile * TC + t] = ushort(most);
          guess[tile * TC + t] = ushort(likely);
        }
        """
	static let seedSource3 = """
        const uint t = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = 65535u - (best[t] & 65535u);
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[TC][4] = {};
          plane_exact3<T, TC, TILES>(bank, terms, tile, 1u << t, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[t][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
          }
        }
        if (lane == 0) seeds[t] = key;
        """
	static let rescueSource3 = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z;
        uint wanted = 0;
        const uint mine = first + lane * uint(GROUPS);
        if (lane < uint(SPAN) && mine * 4 < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[mine * TC + t]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0 ? 1u << lane : 0u);
        if (hits == 0) return;
        if (lane == 0) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0) {
          const uint at = ctz(hits);
          hits &= hits - 1;
          const uint tile = first + at * uint(GROUPS);
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC][4] = {};
          plane_exact3<T, TC, TILES>(bank, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0) continue;
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[t][r]));
              if (lane != 0) continue;
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4 + uint(r);
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + id / 65536u],
                  (key << 16) | (65535u - id % 65536u), memory_order_relaxed);
            }
          }
        }
        """
// MARK: V3 4-bit upper-only plane (no lower plane, 8-block CS, FP16 inner-dot, draft-seeded).
static let headerV3 = header + "\n" + Qwen4ExpLaneSums.header + "\n" + v3Helpers + "\n"
private static let headerV3F16 = headerV3 + v3F16Helpers + "\n"
private static let packV3 = MLXFast.metalKernel(
name: "qwen4_plane_head_pack_v3",
inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
source: makePackV3Source(f16Factors: false), header: headerV3, ensureRowContiguous: true)
private static let packV3F16 = MLXFast.metalKernel(
name: "qwen4_plane_head_pack_v3_f16",
inputNames: ["w", "scales", "biases"], outputNames: ["bank", "tile_inexact"],
source: makePackV3Source(f16Factors: true), header: headerV3F16, ensureRowContiguous: true)
private static let termsV3Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_terms_v3",
inputNames: ["x"], outputNames: ["terms", "scan_x", "sums_hat", "meta"],
source: termsV3Source, header: headerV3, ensureRowContiguous: true)
private static func makeScanV3Kernel(
_ name: String, fp16: Bool, f16: Bool
) -> MLXFast.MLXFastKernel {
MLXFast.metalKernel(
name: name, inputNames: ["scan_x", "sums_hat", "meta", "bank"],
outputNames: ["limits", "part_best"],
source: makeScanV3Source(fp16: fp16, f16Factors: f16),
header: f16 ? headerV3F16 : headerV3, ensureRowContiguous: true)
}
private static let scanV3Kernel = makeScanV3Kernel("qwen4_plane_head_scan_v3", fp16: false, f16: false)
private static let scanV3FP16Kernel = makeScanV3Kernel("qwen4_plane_head_scan_v3_fp16", fp16: true, f16: false)
private static let scanV3F16Kernel = makeScanV3Kernel("qwen4_plane_head_scan_v3_f16", fp16: false, f16: true)
private static let scanV3FP16F16Kernel = makeScanV3Kernel("qwen4_plane_head_scan_v3_fp16_f16", fp16: true, f16: true)
private static let seedV3Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_seed_v3",
inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"],
outputNames: ["seeds"],
source: seedV3Source, header: headerV3, ensureRowContiguous: true)
private static let rescueV3Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_rescue_v3",
inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"], outputNames: ["state"],
source: rescueV3Source, header: headerV3, ensureRowContiguous: true, atomicOutputs: true)
// MARK: K2 head items (each on by default, `=0` keeps today's launch)
/// K2-1: the V3 rescue with four SIMD groups per 32 tiles. Every group
/// finds the same survivors; group g scores the hits whose rank is g mod 4,
/// so a cluster of survivors is scored four at a time instead of one after
/// another. Each tile's sums are unchanged and the results meet only in
/// `atomic_fetch_max` / a constant store, so the state is the same bits.
/// `DARKBLOOM_QWEN4_K2_RESCUE_SPLIT=0` keeps one SIMD group.
static let k2RescueSplit = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_K2_RESCUE_SPLIT")
/// K2-2: the V3 seed reduces `part_best` with 1,024 threads instead of 256
/// (a max, so any order gives the same word).
/// `DARKBLOOM_QWEN4_K2_SEED_WIDE=0` keeps 256.
static let k2SeedWide = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_K2_SEED_WIDE")
static let rescueV3SplitSource: String? = {
var text = rescueV3Source
for (old, new) in [
(
"const uint lane = thread_index_in_simdgroup;\n",
"const uint lane = thread_index_in_simdgroup;\nconst uint k2_sg = simdgroup_index_in_threadgroup;\n"
),
("if (lane == 0u) {\n  atomic_fetch_add_explicit", "if (lane == 0u && k2_sg == 0u) {\n  atomic_fetch_add_explicit"),
("while (hits != 0u) {\n", "uint k2_rank = 0u;\nwhile (hits != 0u) {\n"),
("hits &= hits - 1u;\n", "hits &= hits - 1u;\nif ((k2_rank++ & 3u) != k2_sg) continue;\n"),
] {
guard text.components(separatedBy: old).count == 2 else { return nil }
text = text.replacingOccurrences(of: old, with: new)
}
return text
}()
static let seedV3WideSource: String? = {
var text = seedV3Source
for (old, new) in [
("threadgroup uint sg_best[8];", "threadgroup uint sg_best[32];"),
("i += 256u)", "i += 1024u)"),
("simd_max(lane < 8u ? sg_best[lane] : 0u)", "simd_max(sg_best[lane])"),
] {
guard text.components(separatedBy: old).count == 2 else { return nil }
text = text.replacingOccurrences(of: old, with: new)
}
return text
}()
private static let rescueV3SplitKernel: MLXFast.MLXFastKernel? = rescueV3SplitSource.map {
MLXFast.metalKernel(
name: "qwen4_plane_head_rescue_v3_split4",
inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"],
outputNames: ["state"],
source: $0, header: headerV3, ensureRowContiguous: true, atomicOutputs: true)
}
private static let seedV3WideKernel: MLXFast.MLXFastKernel? = seedV3WideSource.map {
MLXFast.metalKernel(
name: "qwen4_plane_head_seed_v3_wide",
inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"],
outputNames: ["seeds"],
source: $0, header: headerV3, ensureRowContiguous: true)
}
	private static let v3Helpers = """
        inline half plane_half_up(float v) {
            if (!(v > 0.0f)) return half(0.0h);
            if (v >= 65504.0f || !isfinite(v)) return half(INFINITY);
            half h = half(v);
            if (float(h) < v) h = as_type<half>(ushort(as_type<ushort>(h) + 1u));
            return h;
        }

        // Four six-bit codes occupy three bytes. plane_dot uses each
        // byte fragment at its stored offset, so extract them in place.
        inline void plane_fragments_raw(const device ushort* v, thread float* wf) {
            const device uchar* bytes = (const device uchar*)v;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 2; ++i) {
                const uint a = bytes[3*i], b = bytes[3*i+1], c = bytes[3*i+2];
                wf[6*i]     = float(a & 63u);
                wf[6*i + 1] = float(a & 192u);
                wf[6*i + 2] = float(b & 15u);
                wf[6*i + 3] = float(b & 240u);
                wf[6*i + 4] = float(c & 3u);
                wf[6*i + 5] = float(c & 252u);
            }
        }

        // Single-token 4-row exact 6-bit tile evaluation (0 B register spill in seed).
        template <typename T>
        inline void plane_exact_tile_1t_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint tile, uint t, uint lane,
            thread float (&result)[4]
        ) {
            const device ushort* base_w = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
            for (uint k = 0; k < 8; ++k) {
                const device float* p = terms + (t * 8u + k) * 288u;
                float xt[8];
                for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                plane_scale(xt);
                const float sum = p[256u + lane];
                const device ushort* src = base_w + k * 96u;
                for (uint r = 0; r < 4; ++r) {
                    const device ushort* v = src + r * 768u;
                    float wf[12];
                    plane_fragments_raw(v, wf);
                    const uint idx = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
                    result[r] += plane_dot(wf, xt, float(scales[idx]), float(biases[idx]), sum);
                }
            }
        }

        // Single-row exact 6-bit logit for draft token seeding directly from checkpoint.
        template <typename T>
        inline float plane_exact_row_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint row_id, uint t, uint lane
        ) {
            const device ushort* base_w = (const device ushort*)w + row_id * 768u + lane * 3u;
            float acc = 0.0f;
            for (uint k = 0; k < 8; ++k) {
                const device ushort* v = base_w + k * 96u;
                float wf[12];
                plane_fragments_raw(v, wf);
                const uint idx = row_id * 32u + k * 4u + lane / 8u;
                const device float* p = terms + (t * 8u + k) * 288u;
                float xt[8];
                for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                plane_scale(xt);
                acc += plane_dot(wf, xt, float(scales[idx]), float(biases[idx]), p[256u + lane]);
            }
            return simd_sum(acc);
        }

        // Exact 6-bit packed-head partials directly from checkpoint weights (zero lower plane).
        template <typename T, int TC>
        inline void plane_exact_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint tile, uint open, uint lane,
            thread float (&result)[TC][4]
        ) {
            const device ushort* base_w = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
            for (uint k = 0; k < 8; ++k) {
                const device ushort* src = base_w + k * 96u;
                float wf[4][12], sc[4], bi[4];
                for (uint r = 0; r < 4; ++r) {
                    const device ushort* v = src + r * 768u;
                    plane_fragments_raw(v, wf[r]);
                    const uint idx = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
                    sc[r] = float(scales[idx]);
                    bi[r] = float(biases[idx]);
                }
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8u + k) * 288u;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                    plane_scale(xt);
                    const float sum = p[256u + lane];
                    for (int r = 0; r < 4; ++r) {
                        result[t][r] += plane_dot(wf[r], xt, sc[r], bi[r], sum);
                    }
                }
            }
        }
        """
/// 16-bit exact factor codec (`s == bf16(-b / n)`, `n in [29, 60]`).
	private static let v3F16Helpers = """
        constant float kPlaneRcp[32] = {
          1.f/29.f,1.f/30.f,1.f/31.f,1.f/32.f,1.f/33.f,1.f/34.f,1.f/35.f,1.f/36.f,
          1.f/37.f,1.f/38.f,1.f/39.f,1.f/40.f,1.f/41.f,1.f/42.f,1.f/43.f,1.f/44.f,
          1.f/45.f,1.f/46.f,1.f/47.f,1.f/48.f,1.f/49.f,1.f/50.f,1.f/51.f,1.f/52.f,
          1.f/53.f,1.f/54.f,1.f/55.f,1.f/56.f,1.f/57.f,1.f/58.f,1.f/59.f,1.f/60.f
        };
        inline half2 plane_decode_f16(ushort code) {
          const ushort bu = (code & 0x8000u) | (ushort((code >> 5u) & 0x03ffu) + ushort(118u << 7u));
          const float b = as_type<float>(uint(bu) << 16u);
          const float s = float(bfloat(-b * kPlaneRcp[code & 31u]));
          return half2(half(4.0f * s), half(b + 1.5f * s));
        }
        """
private static func makePackV3Source(f16Factors: Bool) -> String {
let strideU = f16Factors ? "1104u" : "1168u"
let reachOff = f16Factors ? "1088u" : "1152u"
let badDecl = f16Factors ? "threadgroup uint tg_bad[8];" : ""
		let factorStore = f16Factors ? """
            uint bad = 0u;
            if (lane < 16u) {
              const uint idx = (tile * 4u + lane % 4u) * 32u + block * 4u + lane / 4u;
              const bfloat sb = scales[idx], bb = biases[idx];
              const float s = float(sb), b = float(bb);
              const half h_s4 = half(4.0f * s), h_mid = half(b + 1.5f * s);
              const ushort bu = as_type<ushort>(bb);
              const uint bexp = (uint(bu) >> 7u) & 0xffu;
              ushort code = 0u; bool exact = false;
              if (bexp >= 118u && bexp <= 125u && isfinite(s) && s != 0.0f && isfinite(h_s4) && isfinite(h_mid)
                  && (!FP16 || metal::abs(float(h_s4)) <= 0.03125f)) {
                const int nc = int(metal::rint(-b / s));
                const ushort base_code = (bu & 0x8000u) | ushort((bexp - 118u) << 12u) | ushort((bu & 0x7fu) << 5u);
                const uint want_bits = as_type<uint>(half2(h_s4, h_mid));
                for (int d = 0; d < 3; ++d) {
                  const int cand = nc + (d == 0 ? 0 : (d == 1 ? -1 : 1));
                  if (cand < 29 || cand > 60) continue;
                  const ushort tc = base_code | ushort(cand - 29);
                  if (as_type<uint>(plane_decode_f16(tc)) == want_bits) { code = tc; exact = true; break; }
                }
              }
              ((device ushort*)(upper + 1024u))[block * 16u + lane] = code;
              if (!exact) bad = 1u;
            }
            bad = simd_sum(bad);
            if (lane == 0u) tg_bad[block] = bad;
            """ : """
            if (lane < 16u) {
              const uint idx = (tile * 4u + lane % 4u) * 32u + block * 4u + lane / 4u;
              const float s = float(scales[idx]), b = float(biases[idx]);
              upper[1024u + block * 16u + lane] = as_type<uint>(half2(half(4.0f * s), half(b + 1.5f * s)));
            }
            """
		let badEpilogue = f16Factors ? """
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && block == 0u) {
              uint tot = 0u; for (uint k = 0; k < 8u; ++k) tot += tg_bad[k];
              tile_inexact[tile] = tot;
            }
            """ : ""
		return """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        \(badDecl)
        device uint* upper = bank + tile * \(strideU);
        const device ushort* src = (const device ushort*)w + tile * 4u * 768u + block * 96u + lane * 3u;
        uint4 high = uint4(0);
        float4 rest = float4(0.0f), hi_sq = float4(0.0f), size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768u;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint idx = (tile * 4u + r) * 32u + block * 4u + lane / 8u;
          const float s_raw = float(scales[idx]), b_raw = float(biases[idx]);
          const half h_s4 = half(4.0f * s_raw), h_mid = half(b_raw + 1.5f * s_raw);
          const float s4_h = float(h_s4), mid_h = float(h_mid);
          if (!isfinite(h_s4) || !isfinite(h_mid) || (FP16 && metal::abs(s4_h) > 0.03125f)) rest[r] = INFINITY;
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u, hi = q >> 2;
            high[r] |= hi << (8 * (i % 4) + 4 * (i / 4));
            const float d = metal::abs((float(q) * s_raw + b_raw) - (float(hi) * s4_h + mid_h))
                + metal::abs(mid_h - b_raw) * 0.015625f;
            rest[r] += d * d;
            const float wh = metal::abs(float(hi) * s4_h);
            hi_sq[r] += wh * wh;
            const float a = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
            size[r] += a * a;
          }
        }
        ((device uint4*)(upper + block * 128u))[lane] = high;
        \(factorStore)
        rest = simd_sum(rest); hi_sq = simd_sum(hi_sq); size = simd_sum(size);
        if (lane == 0u) {
          const float hi_fac = FP16 ? 0x1.4p-8f : 0x1p-11f;
          const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * hi_fac
              + metal::sqrt(size) * 0x1p-14f) * (1.0f + 0x1p-9f);
          half4 hb; for (uint r = 0; r < 4; ++r) hb[r] = plane_half_up(bound[r]);
          ((device half4*)(upper + \(reachOff)))[block] = hb;
        }
        \(badEpilogue)
        """
}
	private static let termsV3Source = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8];
        threadgroup float tg_inv[1];
        const device T* v = x + (t * 8u + block) * 256u + lane * 8u;
        device float* p = terms + (t * 8u + block) * 288u;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2u * lane] = a;
        ((device float4*)p)[2u * lane + 1u] = b;
        const float lsum = plane_lane_sum(v);
        p[256u + lane] = lsum;
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0u) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float tot = parts[0];
          for (uint k = 1; k < 8; ++k) tot += parts[k];
          const float norm = metal::sqrt(tot) * (1.0f + 0x1p-10f);
          const bool ok = isfinite(norm) && norm < 1.0e15f && tot > 0.0f;
          const float sn = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
          const float inv = ok ? (1.0f / sn) : 0.0f;
          tg_inv[0] = inv;
          for (uint k = 0; k < 8; ++k) {
            meta[t * 16u + k] = ok ? (metal::sqrt(metal::max(parts[k], 0.0f)) * inv + 1.0e-5f) : 1.0f;
          }
          meta[t * 16u + 8u] = sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_inv[0];
        device half4* hx = (device half4*)(scan_x + (t * 8u + block) * 256u);
        hx[2u * lane] = half4(a * inv);
        hx[2u * lane + 1u] = half4(b * inv);
        sums_hat[(t * 8u + block) * 32u + lane] = lsum * inv;
        """
private static func makeScanV3Source(fp16: Bool, f16Factors: Bool) -> String {
let unpack = fp16
			? """
              const uint cw = codes[r];
              const half2 lo0 = as_type<half2>((cw & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 lo1 = as_type<half2>(((cw >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 hi0 = as_type<half2>(((cw >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 hi1 = as_type<half2>(((cw >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half4 lo(lo0.x, lo1.x, lo0.y, lo1.y);
              const half4 hi(hi0.x, hi1.x, hi0.y, hi1.y);
              """
			: """
              const uint cw = codes[r];
              const half2 lo0 = as_type<half2>((cw & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 lo1 = as_type<half2>(((cw >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 hi0 = as_type<half2>(((cw >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 hi1 = as_type<half2>(((cw >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const float4 lo(float(lo0.x), float(lo1.x), float(lo0.y), float(lo1.y));
              const float4 hi(float(hi0.x), float(hi1.x), float(hi0.y), float(hi1.y));
              """
let accum = fp16
			? """
              const half d8 = dot(lo, a[t]) + dot(hi, b[t]);
              partial[t][r] = fma(s4, float(d8), fma(mid, sums[t], partial[t][r]));
              """
			: """
              partial[t][r] += s4 * (dot(lo, float4(a[t])) + dot(hi, float4(b[t])))
                  + mid * sums[t];
              """
// Additive subnormal slack: 8 blocks x 0x1p-15f = 0x1p-12f for FP16 inner-dot.
let errInit = fp16 ? "0x1p-12f" : "0.0f"
let tgFacDecl = f16Factors ? "threadgroup half2 tg_fac[4][128];" : ""
let tileSetup = f16Factors
			? """
              const device uint* upper = bank + tile * 1104u;
              const ushort4 c4 = ((const device ushort4*)(upper + 1024u))[lane];
              tg_fac[sg][lane * 4u + 0u] = plane_decode_f16(c4.x);
              tg_fac[sg][lane * 4u + 1u] = plane_decode_f16(c4.y);
              tg_fac[sg][lane * 4u + 2u] = plane_decode_f16(c4.z);
              tg_fac[sg][lane * 4u + 3u] = plane_decode_f16(c4.w);
              simdgroup_barrier(mem_flags::mem_threadgroup);
              """
			: """
              const device uint* upper = bank + tile * 1168u;
              const device uint4* factors = (const device uint4*)(upper + 1024u);
              """
let factorPrep = f16Factors
? "const uint fbase = k * 16u + (lane >> 3u) * 4u;"
: "const uint4 f = factors[k * 4u + lane / 8u];"
let factorLoad = f16Factors
? "const half2 sm = tg_fac[sg][fbase + uint(r)];"
: "const half2 sm = as_type<half2>(f[r]);"
let reachOffset = f16Factors ? "1088u" : "1152u"
		return """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tg = threadgroup_position_in_grid.z;
            const uint tile = tg * 4u + sg;
            threadgroup uint tg_words[TC][4];
            \(tgFacDecl)
            if (tile * 4u < uint(LIMIT)) {
              \(tileSetup)
              float partial[TC][4];
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                partial[t][0] = 0.0f; partial[t][1] = 0.0f;
                partial[t][2] = 0.0f; partial[t][3] = 0.0f;
              }
              for (uint k = 0; k < 8; ++k) {
                const uint4 codes = ((const device uint4*)(upper + k * 128u))[lane];
                \(factorPrep)
                half4 a[TC], b[TC];
                float sums[TC];
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                  const device half4* hx = (const device half4*)(scan_x + (uint(t) * 8u + k) * 256u);
                  a[t] = hx[2u * lane];
                  b[t] = hx[2u * lane + 1u];
                  sums[t] = sums_hat[(uint(t) * 8u + k) * 32u + lane];
                }
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 4; ++r) {
                  \(unpack)
                  \(factorLoad)
                  const float s4 = float(sm.x), mid = float(sm.y);
                  _Pragma("clang loop unroll(full)")
                  for (int t = 0; t < TC; ++t) {
                    \(accum)
                  }
                }
              }
              const device half* reach_h = (const device half*)(upper + \(reachOffset));
              const uint ids = uint(metal::min(4, LIMIT - int(tile) * 4));
              constexpr int LS = (TC <= 2) ? 8 : 16;
              float flat[LS];
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < LS; ++i) flat[i] = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                for (int r = 0; r < 4; ++r) flat[t * 4 + r] = partial[t][r];
              }
              const float val_hat = qwen4_lane_sum<LS>(flat, lane);
              const uint t_me = lane >> 2u, r_me = lane & 3u;
              uint key_r = 0u, seed_r = 0u;
              if (lane < uint(TC * 4) && r_me < ids) {
                const device float* mt = meta + t_me * 16u;
                const float norm_t = mt[8u];
                float top_r;
                if (isfinite(norm_t)) {
                  float err = \(errInit);
                  _Pragma("clang loop unroll(full)")
                  for (uint b = 0; b < 8; ++b) err += float(reach_h[b * 4u + r_me]) * mt[b];
                  top_r = (val_hat + err) * norm_t;
                  seed_r = plane_key(bfloat(val_hat * norm_t));
                } else {
                  top_r = INFINITY;
                }
                key_r = plane_key(bfloat(top_r));
              }
              key_r = metal::max(key_r, simd_shuffle_down(key_r, 2));
              key_r = metal::max(key_r, simd_shuffle_down(key_r, 1));
              seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 2));
              seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 1));
              if ((lane & 3u) == 0u && t_me < uint(TC)) {
                limits[tile * uint(TC) + t_me] = ushort(key_r);
                tg_words[t_me][sg] = (seed_r << 16) | (65535u - tile);
              }
            } else if (lane < uint(TC)) {
              limits[tile * uint(TC) + lane] = 0;
              tg_words[lane][sg] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < uint(TC)) {
              part_best[tg * uint(TC) + lane] = metal::max(
                  metal::max(tg_words[lane][0], tg_words[lane][1]),
                  metal::max(tg_words[lane][2], tg_words[lane][3]));
            }
            """
}
	private static let seedV3Source = """
        const uint t = threadgroup_position_in_grid.z;
        const uint tid_x = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uint sg_best[8];
        uint bw = 0u;
        for (uint i = tid_x; i < uint(PART_COUNT); i += 256u) {
          bw = metal::max(bw, part_best[i * uint(TC) + t]);
        }
        bw = simd_max(bw);
        if (lane == 0u) sg_best[sg] = bw;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        const uint tw = simd_max(lane < 8u ? sg_best[lane] : 0u);
        const uint tile = 65535u - (tw & 65535u);
        uint key = 0u;
        if (tile * 4u < uint(LIMIT)) {
          float result[4] = {};
          plane_exact_tile_1t_raw<T>(w, scales, biases, terms, tile, t, lane, result);
          const float val = qwen4_lane_sum<4>(result, lane);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          uint k_me = 0u;
          if (int(lane) < ids) {
            const T value = T(val);
            if (plane_finite(value)) k_me = plane_key(value);
          }
          k_me = metal::max(k_me, simd_shuffle_down(k_me, 2));
          k_me = metal::max(k_me, simd_shuffle_down(k_me, 1));
          key = k_me;
        }
        const int draft_id = seed_tokens[t];
        if (draft_id >= 0 && draft_id < LIMIT && (uint(draft_id) >> 2u) != tile) {
          const float dval = plane_exact_row_raw<T>(w, scales, biases, terms, uint(draft_id), t, lane);
          const T dv = T(dval);
          if (plane_finite(dv)) key = metal::max(key, plane_key(dv));
        }
        if (lane == 0u) seeds[t] = key;
        """
	private static let rescueV3Source = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 32u;
        uint wanted = 0u;
        if ((first + lane) * 4u < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[(first + lane) * uint(TC) + uint(t)]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0u ? 1u << lane : 0u);
        if (hits == 0u) return;
        if (lane == 0u) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0u) {
          const uint at = ctz(hits);
          hits &= hits - 1u;
          const uint tile = first + at;
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC][4] = {};
          plane_exact_raw<T, TC>(w, scales, biases, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0u) continue;
            const float val = qwen4_lane_sum<4>(result[t], lane);
            if (int(lane) < ids) {
              const T value = T(val);
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4u + lane;
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + int(id >> 16)],
                  (key << 16) | (65535u - (id & 65535u)), memory_order_relaxed);
            }
          }
        }
        """
// MARK: Paired 8-row Metal 4.1 NAX fp4_e2m1 screening + exact 6-bit rescue
private static func preparePair8(
sources: [MLXArray], planes: MLXArray, route4: Route, limit: Int,
full: @escaping (MLXArray) -> MLXArray
) -> Pair8? {
let built: Pair8? = try? withError { error -> Pair8? in
let colScale = Self.pair8ColumnScales(sources)
let packed = packNAXFP4Kernel(
sources + [colScale],
grid: (32, 8, Self.n), threadGroup: (32, 8, 1),
outputShapes: [[Self.n, 1024], [Self.n], [Self.n, 8]],
outputDTypes: [.uint8, .float32, .float16])
guard packed.count == 3 else { return nil }
try error.check()
CBv2DeferredHostFill.resolveBeforeEvaluation()
try checkedEval(packed)
let pc = (limit + 63) / 64
let limTiles = max(Self.tiles, pc * 16)
let baseScan = scanPair8NAXFP4Kernel.prepare(
template: [
("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n),
],
grid: (128, 1, pc), threadGroup: (128, 1, 1),
outputShapes: [[limTiles, 8], [pc, 8]],
outputDTypes: [.uint16, .uint32])
let baseSeeds = ((Self.k2SeedWide ? seedV3WideKernel : nil) ?? seedV3Kernel).prepare(
template: [
("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", pc),
],
grid: (Self.k2SeedWide && seedV3WideKernel != nil ? 1024 : 256, 1, 8),
threadGroup: (Self.k2SeedWide && seedV3WideKernel != nil ? 1024 : 256, 1, 1),
outputShapes: [[8]], outputDTypes: [.uint32])
let baseCand = Pair8(
wNAX: packed[0], rowScale: packed[1], bounds: packed[2], colScale: colScale,
terms: termsPair8NAXKernel.prepare(
template: [("T", DType.bfloat16)],
grid: (256, 8, 1), threadGroup: (256, 1, 1),
outputShapes: [[8, 8, 288], [8, 2048], [8, 16]],
outputDTypes: [.float32, .float16, .float32]),
scan: baseScan,
seeds: baseSeeds,
runScan: baseScan,
runSeeds: baseSeeds,
rescue: ((Self.k2RescueSplit ? rescueV3SplitKernel : nil) ?? rescueV3Kernel).prepare(
template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit)],
grid: (
32, Self.k2RescueSplit && rescueV3SplitKernel != nil ? 4 : 1,
(limit + 127) / 128
),
threadGroup: (32, Self.k2RescueSplit && rescueV3SplitKernel != nil ? 4 : 1, 1),
outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0),
merge: mergePair8Kernel.prepare(
grid: (8, 1, 1), threadGroup: (8, 1, 1),
outputShapes: [[4], [4], [4], [4]],
outputDTypes: [.int32, .int32, .int32, .int32]))
var cand = baseCand
try error.check()
let probes8 = Self.probes(rows: 8, limit: limit, sources: sources)
var pairs: [(MLXArray, MLXArray)] = []
pairs.reserveCapacity(probes8.count)
for (probeIndex, x) in probes8.enumerated() {
let pa = contiguous(x[0..., 0 ..< 4, 0...])
let pb = contiguous(x[0..., 4 ..< 8, 0...])
let out = cand.run(pa, pb, sources)
guard out.count == 5,
let reference = CBv2ParallelArgMax.pick(
full(x).reshaped([8, Self.n]), validVocab: limit)
else {
FileHandle.standardError.write(
Data("[qwen4-plane-head-pair8] nax fp4: probe execution failed, disabled\n".utf8))
return nil
}
let gotTokens = concatenated([out[0], out[2]], axis: 0)
let gotFlags = concatenated([out[1], out[3]], axis: 0)
var checks = [
all(gotFlags .== reference.nonFinite),
all((gotTokens .== reference.tokens) .|| (reference.nonFinite .!= 0)),
]
if probeIndex < 6 || (probeIndex >= 48 && probeIndex < 54) || probeIndex >= 96 {
let seedHint: MLXArray
if probeIndex % 3 == 0 {
seedHint = reference.tokens
} else if probeIndex % 3 == 1 {
seedHint = MLXArray((0 ..< 8).map {
Int32($0 == 7 ? -1 : ($0 == 0 ? limit : (probeIndex * 131 + $0 * 997) % limit))
})
} else {
seedHint = MLXArray((0 ..< 8).map {
Int32($0 % 2 == 0 ? (Self.n - 1) : ((probeIndex * 503 + $0 * 17) % limit))
})
}
let seeded = cand.run(pa, pb, sources, seedTokens: seedHint)
guard seeded.count == 5 else { return nil }
let sTokens = concatenated([seeded[0], seeded[2]], axis: 0)
let sFlags = concatenated([seeded[1], seeded[3]], axis: 0)
checks.append(all(sFlags .== reference.nonFinite))
checks.append(all((sTokens .== reference.tokens) .|| (reference.nonFinite .!= 0)))
}
try error.check()
try checkedEval(checks)
guard checks.allSatisfy({ $0.item(Bool.self) }) else {
FileHandle.standardError.write(
Data("[qwen4-plane-head-pair8] nax fp4: probe MISMATCH, disabled\n".utf8))
return nil
}
pairs.append((pa, pb))
}
if let tuned = Self.choosePair8ScanTile(baseCand, pairs: pairs, sources: sources, limit: limit) {
cand = Pair8(
wNAX: baseCand.wNAX, rowScale: baseCand.rowScale, bounds: baseCand.bounds,
colScale: baseCand.colScale, terms: baseCand.terms,
scan: baseCand.scan, seeds: baseCand.seeds,
runScan: tuned.scan, runSeeds: tuned.seeds,
rescue: baseCand.rescue, merge: baseCand.merge)
}
let faster = try Self.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
"plane head pair8 nax vs 2x4", outputs: 4
) { alternative, i in
let (pa, pb) = pairs[i % 3]
if alternative {
return Array(cand.run(pa, pb, sources).prefix(4))
}
let ra = route4.run(pa, planes, sources)
let rb = route4.run(pb, planes, sources)
guard ra.count == 3, rb.count == 3 else { return [] }
return [ra[0], ra[1], rb[0], rb[1]]
}
try error.check()
FileHandle.standardError.write(
Data(
("[qwen4-plane-head-pair8] nax fp4: \(probes8.count)/\(probes8.count) probes ok, "
+ "selected=\(faster ? "yes" : "no")\n").utf8))
return faster ? cand : nil
}
if built == nil {
FileHandle.standardError.write(
Data("[qwen4-plane-head-pair8] nax fp4: off\n".utf8))
}
return built
}
private static func pair8ColumnScales(_ sources: [MLXArray]) -> MLXArray {
let ones = MLXArray([Float](repeating: 1, count: 2048))
guard pair8ColEq, sources.count == 3 else { return ones }
let at = MLXArray(Array(stride(from: Int32(0), to: Int32(Self.n), by: 61)))
let d = dequantized(
sources[0][at], scales: sources[1][at], biases: sources[2][at],
groupSize: 64, bits: 6
).asType(.float32)
let rms = sqrt(mean(d * d, axis: 0))
eval(rms)
let r = rms.asArray(Float.self)
guard r.count == 2048, r.allSatisfy({ $0.isFinite && $0 > 0 }) else { return ones }
let p = r.map { powf($0, 0.75) }
guard let lo = p.min(), lo.isFinite, lo > 0 else { return ones }
let s = p.map { Swift.min(Swift.max($0 / lo, 1), 4) }
guard s.allSatisfy({ $0.isFinite && $0 >= 1 }) else { return ones }
return MLXArray(s)
}
	private static let fp4QuantHelper = """
        inline uint fp4_quant_code(float v, thread float& qval) {
            const uint sign = v < 0.0f ? 8u : 0u;
            const float a = metal::abs(v);
            uint c;
            if (a < 0.25f)      { c = 0u; qval = 0.0f; }
            else if (a < 0.75f) { c = 1u; qval = 0.5f; }
            else if (a < 1.25f) { c = 2u; qval = 1.0f; }
            else if (a < 1.75f) { c = 3u; qval = 1.5f; }
            else if (a < 2.5f)  { c = 4u; qval = 2.0f; }
            else if (a < 3.5f)  { c = 5u; qval = 3.0f; }
            else if (a < 5.0f)  { c = 6u; qval = 4.0f; }
            else                { c = 7u; qval = 6.0f; }
            if (sign) qval = -qval;
            return sign | c;
        }
        """
static let headerPair8NAX =
"#include <metal_tensor>\n"
+ "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
+ headerV3 + "\n"
+ "using namespace mpp::tensor_ops;\n"
private static let packNAXFP4Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_pack_nax_fp4_l2opt_cs",
inputNames: ["w", "scales", "biases", "col_s"],
outputNames: ["w_out", "row_scale", "bounds"],
source: packNAXFP4Source,
header: headerV3 + "\n" + fp4QuantHelper + "\n",
ensureRowContiguous: true)
private static let termsPair8NAXKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_terms_pair8_nax_cs",
inputNames: ["a", "b", "col_s"],
outputNames: ["terms", "scan_x", "meta"],
source: termsPair8NAXSource,
header: headerV3,
ensureRowContiguous: true)
private static let scanPair8NAXFP4Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_scan_pair8_nax_fp4",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: scanPair8NAXFP4Source,
header: headerPair8NAX,
ensureRowContiguous: true)
static let mergePair8Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_merge_pair8",
inputNames: ["state"],
outputNames: ["tokens_a", "flags_a", "tokens_b", "flags_b"],
source: mergePair8Source,
ensureRowContiguous: true)
	private static let packNAXFP4Source = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint row = threadgroup_position_in_grid.z;
        threadgroup float tg_m[8], tg_wc[8], tg_cc[8], tg_sc[1], tg_best[1];
        const device ushort* src = (const device ushort*)w + row * 768u + block * 96u + lane * 3u;
        const ulong bits = ulong(src[0]) | (ulong(src[1]) << 16) | (ulong(src[2]) << 32);
        const uint g = block * 4u + (lane >> 3u);
        const uint idx = row * 32u + g;
        const float s_raw = float(scales[idx]);
        const float b_raw = float(biases[idx]);
        const device float* csrc = col_s + block * 256u + lane * 8u;
        float wx[8], cs[8], ux[8];
        float lmax = 0.0f;
        for (uint i = 0; i < 8; ++i) {
          const uint q = uint(bits >> (6 * i)) & 63u;
          wx[i] = float(q) * s_raw + b_raw;
          cs[i] = csrc[i];
          ux[i] = wx[i] / cs[i];
          lmax = metal::max(lmax, metal::abs(ux[i]));
        }
        lmax = simd_max(lmax);
        if (lane == 0u) tg_m[block] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float am = tg_m[0];
          for (uint k = 1; k < 8; ++k) am = metal::max(am, tg_m[k]);
          tg_m[0] = am;
          tg_sc[0] = am / 6.0f + 1.0e-12f;
          tg_best[0] = -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float am = tg_m[0];
        for (int pass = 0; pass < 11; ++pass) {
          const float mult = (pass == 8) ? 1.00f : (0.38f + 0.0725f * float(pass));
          const float inv_a = 1.0f / ((pass < 9) ? ((am * mult) / 6.0f + 1.0e-12f) : tg_sc[0]);
          float wc = 0.0f, cc = 0.0f;
          for (uint i = 0; i < 8; ++i) {
            float qv;
            fp4_quant_code(ux[i] * inv_a, qv);
            const float cq = cs[i] * qv;
            wc += wx[i] * cq;
            cc += cq * cq;
          }
          wc = simd_sum(wc);
          cc = simd_sum(cc);
          if (lane == 0u) { tg_wc[block] = wc; tg_cc[block] = cc; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (lane == 0u && block == 0u) {
            float swc = 0.0f, scc = 0.0f;
            for (uint k = 0; k < 8; ++k) { swc += tg_wc[k]; scc += tg_cc[k]; }
            if (scc > 0.0f && swc > 0.0f) {
              const float a_opt = swc / scc;
              const float score = swc * a_opt;
              if (score > tg_best[0]) { tg_best[0] = score; tg_sc[0] = a_opt; }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float alpha = tg_sc[0];
        const bool alpha_ok = isfinite(alpha) && alpha > 0.0f;
        const float inv_a = alpha_ok ? (1.0f / alpha) : 0.0f;
        float rest = alpha_ok ? 0.0f : INFINITY;
        float hi_sq = 0.0f, size = 0.0f;
        uint packed = 0u;
        for (uint i = 0; i < 8; ++i) {
          float qv;
          const uint c = fp4_quant_code(ux[i] * inv_a, qv);
          packed |= c << (4u * i);
          const float w_ap = (qv * alpha) * cs[i];
          const float d = metal::abs(wx[i] - w_ap);
          rest += d * d;
          hi_sq += w_ap * w_ap;
          const float a = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
          size += a * a;
        }
        ((device uint*)(w_out + row * 1024u + block * 128u))[lane] = packed;
        if (lane == 0u && block == 0u) row_scale[row] = alpha;
        rest = simd_sum(rest);
        hi_sq = simd_sum(hi_sq);
        size = simd_sum(size);
        const float bias_sq = simd_sum(b_raw * b_raw);  // over the 32 lanes
        if (lane == 0u) {
          const float hnorm = metal::sqrt(hi_sq);
          // 2^-17 of `size` is 128 roundings in FP32; the exact row and the norm have at most 67 one after another.
          // The scan's own sums and halves are paid for by the 2^-10 of `hnorm`.
          const float bound = (metal::sqrt(rest) + hnorm * (0x1p-10f + 0x1p-19f)
              + metal::sqrt(size) * 0x1p-17f) * (1.0f + 0x1p-9f);
          // Never below a twelfth of the norm of the lanes' biases: the terms' `lost` rests on it.
          bounds[row * 8u + block] = plane_half_up(metal::max(bound, metal::sqrt(bias_sq) * ((1.0f + 0x1p-9f) / 12.0f)));
        }
        """
	/// `meta`: for each block the norm of x and what the head's own lane sums lose, then the norm of the row.
	/// The head adds the four values of a half lane in bf16, each of the three additions rounded, the two halves in FP32, and multiplies
	/// that sum by the lane's bias. The scan reads x itself. So a block's part of a logit differs from the scan's exact counterpart by
	/// the sum over its 32 lanes of bias * ld, ld = the head's lane sum less the true one, besides the FP32 roundings that 2^-17 of
	/// `size` pays for (the error of the FP32 sum subtracted below is among them). By Cauchy-Schwarz that sum is at most |biases| |ld|,
	/// and `bounds` is at least |biases| / 12 in every row and block. So 12 |ld| beside |x| pays for it wherever `bounds` times `meta` is
	/// the allowance: at every width and in every form of the FP4 scan. |ld| is measured, not estimated.
	/// Below a norm of 2^-30 squares may vanish: there the row counts as not finite and every tile is opened.
	private static let termsPair8NAXSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8], lost[8];
        threadgroup float tg_inv[1];
        const device T* xsrc = (t < 4u) ? a : b;
        const uint tl = t & 3u;
        const device T* v = xsrc + (tl * 8u + block) * 256u + lane * 8u;
        device float* p = terms + (t * 8u + block) * 288u;
        const float4 va = float4(v[0], v[1], v[2], v[3]);
        const float4 vb = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2u * lane] = va;
        ((device float4*)p)[2u * lane + 1u] = vb;
        const float lsum = plane_lane_sum(v);
        p[256u + lane] = lsum;
        const float part = simd_sum(dot(va, va) + dot(vb, vb));
        const float off = lsum - ((va.x + va.y + va.z + va.w) + (vb.x + vb.y + vb.z + vb.w));
        const float off_sq = simd_sum(off * off);
        if (lane == 0u) { parts[block] = part; lost[block] = off_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float tot = parts[0];
          for (uint k = 1; k < 8; ++k) tot += parts[k];
          const float norm = metal::sqrt(tot) * (1.0f + 0x1p-10f);
          const bool ok = isfinite(norm) && norm < 1.0e15f && tot >= 0x1p-60f;
          const float sn = ok ? norm : INFINITY;
          const float inv = ok ? (1.0f / sn) : 0.0f;
          tg_inv[0] = inv;
          for (uint k = 0; k < 8; ++k) {
            float size = metal::sqrt(metal::max(parts[k], 0.0f));
            size += 12.0f * metal::sqrt(lost[k]);
            meta[t * 16u + k] = ok ? (size * inv + 1.0e-5f) : 1.0f;
          }
          meta[t * 16u + 8u] = sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_inv[0];
        device half4* hx = (device half4*)(scan_x + (t * 8u + block) * 256u);
        const device float4* cs4 = (const device float4*)(col_s + block * 256u + lane * 8u);
        hx[2u * lane] = half4((va * inv) * cs4[0]);
        hx[2u * lane + 1u] = half4((vb * inv) * cs4[1]);
        """
	private static let scanPair8NAXFP4Source = """
        const uint tg = threadgroup_position_in_grid.z;
        const uint row0 = tg * 64u;
        constexpr auto desc = matmul2d_descriptor(
            8, 64, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
            const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, 8));
        typedef extents<int32_t, 2048, dynamic_extent> wext;
        tensor<device metal_fp4_e2m1_format, wext, tensor_inline> W(
            const_cast<device uchar*>(w_nax), wext(N_ROWS));
        auto mW = W.slice(0, int(row0));
        auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(mW), float>();
        op.run(X, mW, acc);
        threadgroup ushort tg_key[8][64];
        threadgroup ushort tg_seed[8][64];
        const uint tid = thread_position_in_threadgroup.x;
        for (uint z = tid; z < 512u; z += 128u) {
          tg_key[z >> 6u][z & 63u] = 0u;
          tg_seed[z >> 6u][z & 63u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(idx[0]);
            const uint m = uint(idx[1]);
            if (m < 8u && (row0 + n) < uint(LIMIT)) {
              const float rs = row_scale[row0 + n];
              const float val_hat = acc[i] * rs;
              const device float* mt = meta + m * 16u;
              const float norm_t = mt[8u];
              uint kr = 0u, sr = 0u;
              if (isfinite(norm_t) && isfinite(rs) && isfinite(val_hat)) {
                const device half4* bd4 = (const device half4*)(bounds + (row0 + n) * 8u);
                const device float4* mt4 = (const device float4*)mt;
                const float4 b0 = float4(bd4[0]), b1 = float4(bd4[1]);
                const float4 m0 = mt4[0], m1 = mt4[1];
                float err = 0x1p-19f;
                err += b0[0] * m0[0]; err += b0[1] * m0[1]; err += b0[2] * m0[2]; err += b0[3] * m0[3];
                err += b1[0] * m1[0]; err += b1[1] * m1[1]; err += b1[2] * m1[2]; err += b1[3] * m1[3];
                kr = plane_key(bfloat((val_hat + err) * norm_t));
                sr = plane_key(bfloat(val_hat * norm_t));
              } else {
                kr = 0xffffu;
              }
              tg_key[m][n] = ushort(kr);
              tg_seed[m][n] = ushort(sr);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          const uint t = tid >> 4u;
          const uint lt = tid & 15u;
          const uint tile = (row0 >> 2u) + lt;
          if (tile * 4u < uint(LIMIT)) {
            const uint base_n = lt * 4u;
            ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);
            ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);
            limits[tile * 8u + t] = metal::max(k0, k1);
          } else {
            limits[tile * 8u + t] = 0;
          }
        }
        if (tid < 8u) {
          const uint t = tid;
          uint best_w = 0u;
          for (uint lt = 0; lt < 16u; ++lt) {
            const uint tile = (row0 >> 2u) + lt;
            if (tile * 4u < uint(LIMIT)) {
              const uint base_n = lt * 4u;
              uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));
              uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));
              uint sm = metal::max(s0, s1);
              best_w = metal::max(best_w, (sm << 16) | (65535u - tile));
            }
          }
          part_best[tg * 8u + t] = best_w;
        }
        """
private struct Wide {
let pair8: Pair8
let terms: MLXFast.MLXFastKernel.Launch
let scan: MLXFast.MLXFastKernel.Launch
let runScan: MLXFast.MLXFastKernel.Launch
let runSeeds: MLXFast.MLXFastKernel.Launch
let rescue: MLXFast.MLXFastKernel.Launch
let merge: MLXFast.MLXFastKernel.Launch
let rows: Int
typealias Screen = (terms: MLXArray, limits: MLXArray, best: MLXArray)
func screen(_ mixed: MLXArray, launch: MLXFast.MLXFastKernel.Launch? = nil) -> Screen? {
let p = terms([mixed, pair8.colScale])
guard p.count == 3 else { return nil }
let r = (launch ?? scan)([p[1], p[2], pair8.wNAX, pair8.rowScale, pair8.bounds])
return r.count == 2 ? (p[0], r[0], r[1]) : nil
}
func run(_ s: Screen, _ sources: [MLXArray], seedTokens: MLXArray?) -> [MLXArray] {
guard sources.count == 3 else { return [] }
let hint = seedTokens.flatMap {
$0.dtype == .int32 && $0.size == rows ? $0.reshaped([rows]) : nil
}
let ids = Route.normalizedSeeds(hint, rows: rows)
guard let bar = runSeeds([s.terms, s.best, ids] + sources).first,
let state = rescue([s.terms, s.limits, bar] + sources).first
else { return [] }
let out = merge([state])
return out.count == 2 ? [out[0], out[1], state] : []
}
}
private static let wideTermsSource = Qwen4ExpWideWindows.edited(termsPair8NAXSource, [
("const device T* xsrc = (t < 4u) ? a : b;", "const device T* xsrc = x;"),
("const uint tl = t & 3u;", "const uint tl = t;"),
])
// A part contributes eight contiguous guesses. Fetch four at a time,
// reduce each position independently, then use one SIMD group per
// position for the same exact tile, draft score and finite checks.
private static let fourSeedsKernel: MLXFast.MLXFastKernel? = {
guard let suffix = seedV3Source.range(of: "const uint tile =") else { return nil }
let start = """
        const uint plane = threadgroup_position_in_grid.y;
        auto terms = all_terms + plane * 8u * 8u * 288u;
        auto part_best = best + plane * 8u * uint(PART_COUNT);
        auto seed_tokens = hints + plane * 8u;
        auto seeds = bars + plane * 8u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 4u;
        threadgroup uint winners[4][8];
        uint4 hi0 = 0u;
        for (uint i = tid; i < uint(PART_COUNT); i += 256u) {
          hi0 = metal::max(hi0, *(const device uint4*)(part_best + i * 8u + first + 0u));
        }
        const uint key0 = simd_max(hi0[0]);
        if (lane == 0u) winners[0][sg] = key0;
        const uint key1 = simd_max(hi0[1]);
        if (lane == 0u) winners[1][sg] = key1;
        const uint key2 = simd_max(hi0[2]);
        if (lane == 0u) winners[2][sg] = key2;
        const uint key3 = simd_max(hi0[3]);
        if (lane == 0u) winners[3][sg] = key3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4u) return;
        const uint t = first + sg;
        const uint tw = simd_max(lane < 8u ? winners[sg][lane] : 0u);
        """
return MLXFast.metalKernel(
name: "qwen4_plane_seeds_four_positions",
inputNames: ["all_terms", "best", "hints", "w", "scales", "biases"],
outputNames: ["bars"],
source: start + "\n" + String(seedV3Source[suffix.lowerBound...]),
header: headerV3, ensureRowContiguous: true)
}()
private static let wideSeeds32Kernel: MLXFast.MLXFastKernel = {
let seed = k2SeedWide ? seedV3WideSource : nil
return MLXFast.metalKernel(
name: "qwen4_plane_seeds32",
inputNames: ["all_terms", "best", "hints", "w", "scales", "biases"],
outputNames: ["bars"],
			source: """
                const uint plane = threadgroup_position_in_grid.y;
                auto terms = all_terms + plane * 8u * 8u * 288u;
                auto part_best = best + plane * 8u * uint(PART_COUNT);
                auto seed_tokens = hints + plane * 8u;
                auto seeds = bars + plane * 8u;

                """ + (seed ?? seedV3Source),
header: headerV3, ensureRowContiguous: true)
}()
// Leave the previously checked single-SIMD and split implementations
// available. The existing width-specific comparison still gates this path.
private static let useWidePairRescue = k2RescueSplit
	&& ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_WIDE_PAIR_RESCUE"] != "0"
private static let widePairRescueHeader = """
        // One or two requested positions share four physical weight rows.
        // Three bytes encode four 6-bit weights. Mask the six fragments of
        // these same bytes directly, in the order consumed by plane_dot.
        template <typename T, int B>
        inline void plane_compact(const device uint* w, const device T* scales, const device T* biases,
                                  const device float* terms, uint tile, uint a, uint b, uint lane,
                                  thread float (&r0)[4], thread float (&r1)[4]) {
          const device ushort* base = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
          for (uint k = 0; k < 8; ++k) {
            const device float* x0 = terms + (a * 8u + k) * 288u;
            const device float* x1 = terms + (b * 8u + k) * 288u;
            float xt[8], yt[8];
            _Pragma("clang loop unroll(full)") for (uint i = 0; i < 8; ++i) {
              xt[i] = x0[8u * lane + i];
              if constexpr (B == 2) yt[i] = x1[8u * lane + i];
            }
            plane_scale(xt);
            if constexpr (B == 2) plane_scale(yt);
            const float sum0 = x0[256u + lane];
            const float sum1 = (B == 2) ? x1[256u + lane] : 0.0f;
            _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; ++r) {
              const device ushort* v = base + k * 96u + r * 768u;
              float wf[12];
              plane_fragments_raw(v, wf);
              const uint ix = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
              const float scale = float(scales[ix]), bias = float(biases[ix]);
              r0[r] += plane_dot(wf, xt, scale, bias, sum0);
              if constexpr (B == 2) r1[r] += plane_dot(wf, yt, scale, bias, sum1);
            }
          }
        }
        template <typename T, int N>
        inline void plane_compact_store(device atomic_uint* out, uint threshold, uint tile,
                                        uint pos, uint lane, int count, thread float (&partial)[4]) {
          const T value = T(qwen4_lane_sum<4>(partial, lane));
          if (int(lane) < count) {
            if (!plane_finite(value)) {
              atomic_store_explicit(&out[4u * uint(N) + pos], 1u, memory_order_relaxed);
            } else {
              const uint key = plane_key(value);
              if (key >= threshold) {
                const uint id = tile * 4u + lane;
                atomic_fetch_max_explicit(&out[pos * 4u + (id >> 16)], (key << 16) | (65535u - (id & 65535u)),
                                          memory_order_relaxed);
              }
            }
          }
        }
        """
private static let widePairRescueBody = """
        static_assert(TC == 3 || TC == 4 || TC == 8, "Invalid number of rescue positions");
        const uint lane = thread_index_in_simdgroup;
        const uint k2_sg = simdgroup_index_in_threadgroup;
        const uint first = threadgroup_position_in_grid.z * 32u;
        uint wanted = 0u;
        if ((first + lane) * 4u < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[(first + lane) * uint(TC) + uint(t)]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0u ? 1u << lane : 0u);
        if (hits == 0u) return;
        if (lane == 0u && k2_sg == 0u) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        // Two groups for 3/4 rows, four for 8 rows. A single group owns each
        // tile and each pair is visited in ascending token order.
        uint k2_rank = 0u;
        while (hits != 0u) {
          const uint at = ctz(hits);
          hits &= hits - 1u;
          if ((k2_rank++ & (TC == 8 ? 3u : 1u)) != k2_sg) continue;
          const uint tile = first + at;
          const uint open = simd_shuffle(wanted, ushort(at));
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          uint mask = open;
          while (mask != 0u) {
            const uint a = ctz(mask);
            mask &= mask - 1u;
            const uint b = mask != 0u ? ctz(mask) : a;
            float u[4] = {}, v[4] = {};
            if (mask == 0u) {
              plane_compact<T, 1>(w, scales, biases, terms, tile, a, a, lane, u, v);
            } else {
              plane_compact<T, 2>(w, scales, biases, terms, tile, a, b, lane, u, v);
            }
            plane_compact_store<T, TC>(state, seeds[a], tile, a, lane, ids, u);
            if (mask != 0u) {
              plane_compact_store<T, TC>(state, seeds[b], tile, b, lane, ids, v);
              mask &= mask - 1u;
            }
          }
        }
        """
private static let useNarrowPairRescue = k2RescueSplit
	&& ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_NARROW_PAIR_RESCUE"] != "0"

private static let narrowPairRescueKernel = MLXFast.metalKernel(
	name: "qwen4_plane_rescue_narrow_pairs",
	inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"],
	outputNames: ["state"],
	source: widePairRescueBody, header: headerV3 + widePairRescueHeader + "\n",
	ensureRowContiguous: true, atomicOutputs: true)

private static let wideRescue32Kernel: MLXFast.MLXFastKernel = {
let split = k2RescueSplit ? rescueV3SplitSource : nil
let pair = useWidePairRescue
let prelude = pair ? headerV3 + widePairRescueHeader + "\n" : headerV3
let body = pair ? widePairRescueBody : (split ?? rescueV3Source)
return MLXFast.metalKernel(
name: pair ? "qwen4_plane_rescue_pairs" : "qwen4_plane_rescue32",
inputNames: ["all_terms", "bounds", "bars", "w", "scales", "biases"],
outputNames: ["states"],
			source: """
                const uint plane = threadgroup_position_in_grid.y;
                auto terms = all_terms + plane * 8u * 8u * 288u;
                auto limits = bounds + plane * 8u * uint(LT);
                auto seeds = bars + plane * 8u;
                auto state = states + plane * 41u;

                """ + body,
header: prelude, ensureRowContiguous: true, atomicOutputs: true)
}()
private static func wideSeedsRescueLaunches(rows: Int, limit: Int, pc: Int, limTiles: Int, grouped: Bool = false)
-> (seeds: MLXFast.MLXFastKernel.Launch, rescue: MLXFast.MLXFastKernel.Launch)
{
let planes = rows / 8
let four = grouped && k2SeedWide ? fourSeedsKernel : nil
let nx = four != nil ? 256 : (k2SeedWide ? 1024 : 256)
let ny = k2RescueSplit ? 4 : 1
return (
(four ?? wideSeeds32Kernel).prepare(
template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", pc)],
grid: (nx, planes, four != nil ? 2 : 8), threadGroup: (nx, 1, 1),
outputShapes: [[rows]], outputDTypes: [.uint32]),
wideRescue32Kernel.prepare(
template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("LT", limTiles)],
grid: (32, ny * planes, (limit + 127) / 128), threadGroup: (32, ny, 1),
outputShapes: [[planes, 41]], outputDTypes: [.uint32], initValue: 0)
)
}
/// Direct checked launches at 64 and 96 rows; they serve only where they also beat the 32-row
/// slices at load. Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_WIDE_EXT=0`.
static let wideExtEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLANE_HEAD_WIDE_EXT")
private static func wideLaunches(_ pair8: Pair8, rows: Int, limit: Int) -> Wide? {
guard rows == 32 || rows == CBv2CopiedWide.opening || (wideExtEnabled && (rows == 64 || rows == 96 || ((rows == 104 || rows == 128) && wideSingleEnabled))),
let wideTermsSource else { return nil }
let pc = (limit + 63) / 64, limTiles = max(Self.tiles, pc * 16), planes = rows / 8
let terms = MLXFast.metalKernel(
name: "qwen4_plane_terms\(rows)", inputNames: ["x", "col_s"],
outputNames: ["terms", "scan_x", "meta"], source: wideTermsSource,
header: headerV3, ensureRowContiguous: true)
let merge = MLXFast.metalKernel(
name: "qwen4_plane_merge\(rows)", inputNames: ["states"], outputNames: ["tokens", "flags"],
			source: """
                const uint i = thread_position_in_grid.x, t = i & 7u;
                auto state = states + (i >> 3u) * 41u;
                uint best = 0, id = 0;
                for (uint s = 0; s < 4; ++s) {
                  const uint word = state[t * 4u + s];
                  if ((word >> 16) > best) {
                    best = word >> 16;
                    id = s * 65536u + (65535u - (word & 65535u));
                  }
                }
                tokens[i] = int(id);
                flags[i] = int(state[32u + t]);
                """, ensureRowContiguous: true)
let sg4 = rows == 96 && wideSingleEnabled && compactScan96
let sg8 = rows > 32 && wideSingleEnabled && !sg4, threads = sg8 ? 256 : 128
let baseScan = (sg4 ? scanWideSG4Kernel : sg8 ? scanWideSG8Kernel : (rows == 96 ? scanWide96Kernel : scanWideNAXFP4Kernel)).prepare(
template: [("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n),
("WD", rows), ("LT", limTiles), ("PC", pc)],
grid: (threads, 1, pc), threadGroup: (threads, 1, 1),
outputShapes: [[planes, limTiles, 8], [planes, pc, 8]], outputDTypes: [.uint16, .uint32])
let sr = wideSeedsRescueLaunches(rows: rows, limit: limit, pc: pc, limTiles: limTiles)
return Wide(
pair8: pair8,
terms: terms.prepare(
template: [("T", DType.bfloat16)], grid: (256, rows, 1), threadGroup: (256, 1, 1),
outputShapes: [[rows, 8, 288], [rows, 2048], [rows, 16]],
outputDTypes: [.float32, .float16, .float32]),
scan: baseScan, runScan: baseScan, runSeeds: sr.seeds, rescue: sr.rescue,
merge: merge.prepare(
grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]),
rows: rows)
}
/// Keeps a checked direct 64/96/104-row launch only where it beats the slices that serve
/// otherwise (split head where it serves 32 rows, else the plane head; 104 rows: the widest
/// kept chunk, then 8-row pairs). Both are exact. Widths race in increasing order, so the
/// 104-row slices use the 64/96-row decisions already made.
private static func raceWideDirect(_ bank: Bank, probes8: [MLXArray]) -> [Int: Wide] {
var wide = bank.wide
for rows in wide.keys.sorted() where rows > 32 {
if turnedScreen(rows) != nil {
Qwen4ExpWideWindows.report("plane head wide \(rows) serve", "direct turned")
continue
}
let planes = rows / 8, groups = min(2, probes8.count / planes)
let inputs = (0 ..< groups).map { g in
concatenated(probes8[(g * planes) ..< ((g + 1) * planes)], axis: 1)
}
let current: Bank = { var b = bank; b.wide = wide; return b }()
let faster = groups > 0 && ((try? withError { error -> Bool in
let r = try Qwen4ExpKernelChoice.preferAlternative(
// With an INT8 screen installed the 104-row direct launch is another kernel: its own (unpinned) label, so the FP4
// pin ("plane head wide 104 direct vs chunks": false) does not decide for it. 64/96/128 keep their pinned labels:
// an INT8 screen is installed only where it beat that same direct launch.
"plane head wide \(rows) direct\(rows % 32 != 0 && i8Screen(rows) != nil ? " i8" : "") vs \(rows % 32 == 0 ? "32-row slices" : "chunks")",
outputs: 2, trials: 12, cutoff: 0.985
) { alt, i in
guard let r = serveWide(current, inputs[i % groups], seedTokens: nil, direct: alt) else { return [] }
return [r.tokens, r.nonFinite]
}
try error.check()
return r
}) ?? false)
if !faster { wide[rows] = nil; i8Drop(rows) }
let scanTag = rows > 32 ? " scan=\(scanWideLabel(rows))" : ""
Qwen4ExpWideWindows.report(
"plane head wide \(rows) serve", faster ? "direct\(scanTag)\(i8Screen(rows) != nil ? " i8" : "")" : "slices")
}
return wide
}
private static func prepareWide(_ pair8: Pair8, sources: [MLXArray], limit: Int) -> [Int: Wide] {
guard Qwen4ExpWideWindows.headEnabled else { return [:] }
guard scanWideNAXFP4Source != nil else {
Qwen4ExpWideWindows.report("plane head wide", "scanWideNAXFP4Source anchors missing, off")
return [:]
}
let pc = (limit + 63) / 64
let probes8 = Self.probes(rows: 8, limit: limit, sources: sources)
var out: [Int: Wide] = [:]
let allWidths = wideExtEnabled
? [32] + CBv2CopiedWide.widths.filter { $0 == 64 || $0 == 96 || (($0 == 104 || $0 == 128) && wideSingleEnabled) }.sorted()
: [32]
for rows in Array(Set(allWidths + (CBv2CopiedWide.opening.map { [$0] } ?? []))).sorted() {
let planes = rows / 8
guard let wide = wideLaunches(pair8, rows: rows, limit: limit) else { continue }
var groups = 0
let ok = (try? withError { error -> Bool in
// Whole groups of `planes` probes, then the last `planes` probes when the count is not a
// multiple, so the final zero / non-finite probes are checked at every width.
var slices = (0 ..< (probes8.count / planes)).map { ($0 * planes) ..< (($0 + 1) * planes) }
if probes8.count % planes != 0, probes8.count >= planes {
slices.append((probes8.count - planes) ..< probes8.count)
}
for range in slices {
var windows: [MLXArray] = []
for x in probes8[range] {
windows += [contiguous(x[0..., 0 ..< 4, 0...]), contiguous(x[0..., 4 ..< 8, 0...])]
}
let seeds: MLXArray? = groups % 3 == 1
? MLXArray((0 ..< rows).map { Int32(($0 * 7_919 + groups * 131) % limit) })
: nil
guard let screened = wide.screen(concatenated(windows, axis: 1)) else { return false }
let got = wide.run(screened, sources, seedTokens: seeds)
guard got.count == 3 else { return false }
var want: [MLXArray] = [], have: [MLXArray] = []
for h in 0 ..< planes {
let p = pair8.terms([windows[2 * h], windows[2 * h + 1], pair8.colScale])
guard p.count == 3 else { return false }
let alone = pair8.scan([p[1], p[2], pair8.wNAX, pair8.rowScale, pair8.bounds])
let r = pair8.run(windows[2 * h], windows[2 * h + 1], sources,
seedTokens: seeds?[(8 * h) ..< (8 * h + 8)])
guard alone.count == 2, r.count == 5 else { return false }
let lo = 8 * h, mid = lo + 4, hi = lo + 8
want += [p[0], alone[0][0 ..< (pc * 16)], alone[1]] + r
have += [screened.terms[lo ..< hi], screened.limits[h][0 ..< (pc * 16)],
screened.best[h], got[0][lo ..< mid], got[1][lo ..< mid],
got[0][mid ..< hi], got[1][mid ..< hi], got[2][h]]
}
try error.check()
guard try Qwen4ExpWideWindows.bitEqual(want, have) else { return false }
groups += 1
}
return groups > 0
}) ?? false
if ok {
// Large windows offer a separate set of screens with their exact
// seeds. The original, fully checked launch remains the default.
if (rows <= 32 || wideSingleEnabled), let tuned = Self.chooseWideScanTile(wide, probes8: probes8, sources: sources, limit: limit) {
out[rows] = Wide(
pair8: pair8, terms: wide.terms, scan: wide.scan, runScan: tuned.scan,
runSeeds: tuned.seeds, rescue: tuned.rescue, merge: wide.merge, rows: rows)
} else {
out[rows] = wide
}
}
let scanTag = rows > 32 ? " scan=\(scanWideLabel(rows))" : ""
Qwen4ExpWideWindows.report(
"plane head wide \(rows) (\(groups) groups)\(scanTag)", ok ? "bit-exact, used" : "MISMATCH, off")
}
if i8Enabled {
let i8Widths = [128, 104] + (i8SmallEnabled ? [32, 24] : [])
for rows in i8Widths {
if let served = out[rows] {
prepareI8(served, rows: rows, sources: sources, probes8: probes8, limit: limit, releaseIfEmpty: false)
}
}
prepareI4(out, sources: sources, probes8: probes8, limit: limit)
prepareI8Cut(out, sources: sources, probes8: probes8, limit: limit)
prepareTurned(out, sources: sources, probes8: probes8, limit: limit)
i8Lock.withLock { if i8Screens.values.allSatisfy({ $0.order != nil }) { i8Tables = nil } }
}
return out
}
private static func makeScanPair8TiledSource(tileN: Int, simdgroups: Int) -> String? {
let marker = "threadgroup_barrier(mem_flags::mem_threadgroup);\n{"
let parts = scanPair8NAXFP4Source.components(separatedBy: marker)
guard parts.count == 2 else { return nil }
let thr = simdgroups * 32
var head = parts[0]
let shift = tileN == 64 ? 6 : (tileN == 128 ? 7 : 8)
for (old, new, count) in [
("8, 64, static_cast<int>(dynamic_extent)", "8, \(tileN), static_cast<int>(dynamic_extent)", 1),
("execution_simdgroups<4>", "execution_simdgroups<\(simdgroups)>", 1),
("tg * 64u", "tg * \(tileN)u", 1),
("tg_key[8][64]", "tg_key[8][\(tileN)]", 1),
("tg_seed[8][64]", "tg_seed[8][\(tileN)]", 1),
("z < 512u", "z < \(8 * tileN)u", 1),
("z >> 6u", "z >> \(shift)u", 2),
("z & 63u", "z & \(tileN - 1)u", 2),
("z += 128u", "z += \(thr)u", 1),
] {
guard head.components(separatedBy: old).count == count + 1 else { return nil }
head = head.replacingOccurrences(of: old, with: new)
}
let epi: String
if tileN == 64 && simdgroups == 4 {
			epi = """
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                  const uint t = tid >> 4u;
                  const uint lt = tid & 15u;
                  const uint tile = (row0 >> 2u) + lt;
                  uint best_w = 0u;
                  if (tile * 4u < uint(LIMIT)) {
                    const uint base_n = lt * 4u;
                    const ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);
                    const ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);
                    limits[tile * 8u + t] = metal::max(k0, k1);
                    const uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));
                    const uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));
                    best_w = (metal::max(s0, s1) << 16) | (65535u - tile);
                  } else {
                    limits[tile * 8u + t] = 0;
                  }
                  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 8));
                  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 4));
                  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 2));
                  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 1));
                  if (lt == 0u) part_best[tg * 8u + t] = best_w;
                }
                """
} else if tileN == 128 && simdgroups == 8 {
			epi = """
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                  const uint t = tid >> 5u;
                  const uint lt = tid & 31u;
                  const uint tile = (row0 >> 2u) + lt;
                  uint best_w = 0u;
                  if (tile * 4u < uint(LIMIT)) {
                    const uint base_n = lt * 4u;
                    const ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);
                    const ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);
                    limits[tile * 8u + t] = metal::max(k0, k1);
                    const uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));
                    const uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));
                    best_w = (metal::max(s0, s1) << 16) | (65535u - tile);
                  } else {
                    limits[tile * 8u + t] = 0;
                  }
                  best_w = simd_max(best_w);
                  if (lt == 0u) part_best[tg * 8u + t] = best_w;
                }
                """
} else if tileN == 256 && simdgroups == 8 {
			epi = """
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                  const uint t = tid >> 5u;
                  const uint lane = tid & 31u;
                  uint best_w = 0u;
                  for (uint h = 0u; h < 2u; ++h) {
                    const uint lt = h * 32u + lane;
                    const uint tile = (row0 >> 2u) + lt;
                    if (tile * 4u < uint(LIMIT)) {
                      const uint base_n = lt * 4u;
                      const ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);
                      const ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);
                      limits[tile * 8u + t] = metal::max(k0, k1);
                      const uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));
                      const uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));
                      best_w = metal::max(best_w, (metal::max(s0, s1) << 16) | (65535u - tile));
                    } else {
                      limits[tile * 8u + t] = 0;
                    }
                  }
                  best_w = simd_max(best_w);
                  if (lane == 0u) part_best[tg * 8u + t] = best_w;
                }
                """
} else {
return nil
}
return head + epi
}
private static let scanPair8TiledKernels: [(label: String, n: Int, sg: Int, kernel: MLXFast.MLXFastKernel)] = {
var out: [(String, Int, Int, MLXFast.MLXFastKernel)] = []
for (label, n, sg) in [("n64_s4_simd", 64, 4), ("n128_s8_simd", 128, 8), ("n256_s8_simd", 256, 8)] {
if let src = makeScanPair8TiledSource(tileN: n, simdgroups: sg) {
let k = MLXFast.metalKernel(
name: "qwen4_plane_head_scan_pair8_\(label)",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: src, header: headerPair8NAX, ensureRowContiguous: true)
out.append((label, n, sg, k))
}
}
return out
}()
private static func choosePair8ScanTile(
_ base: Pair8, pairs: [(MLXArray, MLXArray)], sources: [MLXArray], limit: Int
) -> (scan: MLXFast.MLXFastKernel.Launch, seeds: MLXFast.MLXFastKernel.Launch)? {
let mode = Self.scanTileMode
guard !["0", "false", "no", "none", "off"].contains(mode), !pairs.isEmpty, sources.count == 3
else { return nil }
let checkCount = min(pairs.count, 16)
var prepared: [[MLXArray]] = []
prepared.reserveCapacity(checkCount)
var refs: [(MLXArray, MLXArray)] = []
refs.reserveCapacity(checkCount)
guard (try? withError { error in
for (pa, pb) in pairs.prefix(checkCount) {
let p = base.terms([pa, pb, base.colScale])
guard p.count == 3 else { return }
let r = base.scan([p[1], p[2], base.wNAX, base.rowScale, base.bounds])
guard r.count == 2 else { return }
try error.check()
try checkedEval(p + r)
prepared.append(p)
refs.append((r[0], r[1].max(axis: 0)))
}
}) != nil, prepared.count == checkCount else { return nil }
let seedKernel = (Self.k2SeedWide ? seedV3WideKernel : nil) ?? seedV3Kernel
let seedThr = Self.k2SeedWide && seedV3WideKernel != nil ? 1024 : 256
let seedHint = Route.normalizedSeeds(nil, rows: 8)
let cmpTiles = (limit + 3) / 4
var exact: [(label: String, n: Int, scan: MLXFast.MLXFastKernel.Launch, seeds: MLXFast.MLXFastKernel.Launch)] = []
var report: [String] = []
for entry in scanPair8TiledKernels {
guard Self.n % entry.n == 0 else { continue }
let pc = (limit + entry.n - 1) / entry.n
let limTiles = max(Self.tiles, pc * (entry.n / 4))
let cScan = entry.kernel.prepare(
template: [("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n)],
grid: (entry.sg * 32, 1, pc), threadGroup: (entry.sg * 32, 1, 1),
outputShapes: [[limTiles, 8], [pc, 8]], outputDTypes: [.uint16, .uint32])
let cSeeds = seedKernel.prepare(
template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", pc)],
grid: (seedThr, 1, 8), threadGroup: (seedThr, 1, 1),
outputShapes: [[8]], outputDTypes: [.uint32])
let ok = (try? withError { error -> Bool in
for i in 0 ..< checkCount {
let p = prepared[i]
let g = cScan([p[1], p[2], base.wNAX, base.rowScale, base.bounds])
guard g.count == 2 else { return false }
let checks = [
all(g[0][0 ..< cmpTiles] .== refs[i].0[0 ..< cmpTiles]),
all(g[1].max(axis: 0) .== refs[i].1),
]
try error.check()
try checkedEval(checks)
guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
}
return true
}) ?? false
report.append("\(entry.label)=\(ok ? "exact" : "MISMATCH")")
if ok { exact.append((entry.label, entry.n, cScan, cSeeds)) }
}
guard !exact.isEmpty else {
FileHandle.standardError.write(
Data("[qwen4-plane-head-scan-tile] winner=n64_s4 exact=[\(report.joined(separator: " "))]\n".utf8))
return nil
}
if let wantN = Int(mode), let forced = exact.first(where: { $0.n == wantN }) {
FileHandle.standardError.write(
Data("[qwen4-plane-head-scan-tile] forced=\(forced.label) exact=[\(report.joined(separator: " "))]\n".utf8))
return (forced.scan, forced.seeds)
}
let nRace = min(3, prepared.count)
var bestLabel = "n64_s4"
var best = (scan: base.scan, seeds: base.seeds)
for cand in exact {
let faster = (try? Qwen4ExpKernelChoice.preferAlternative(
"plane head scan \(cand.label) vs \(bestLabel)", outputs: 2,
timeGraphConstruction: false, trials: 12, cutoff: 0.985
) { alt, i in
let p = prepared[i % nRace]
let sc = (alt ? cand.scan : best.scan)([p[1], p[2], base.wNAX, base.rowScale, base.bounds])
guard sc.count == 2,
let bar = (alt ? cand.seeds : best.seeds)([
p[0], sc[1], seedHint, sources[0], sources[1], sources[2],
]).first
else { return [] }
return [sc[0], bar]
}) ?? false
if faster {
bestLabel = cand.label
best = (cand.scan, cand.seeds)
}
}
FileHandle.standardError.write(
Data("[qwen4-plane-head-scan-tile] winner=\(bestLabel) exact=[\(report.joined(separator: " "))]\n".utf8))
return bestLabel == "n64_s4" ? nil : best
}
private static let scanWideNAXFP4Source: String? = {
guard let head = Qwen4ExpWideWindows.edited(
scanPair8NAXFP4Source,
[
("matmul2d_descriptor(\n    8, 64,", "matmul2d_descriptor(\n    WD, 64,"),
("dextents<int32_t, 2>(2048, 8)", "dextents<int32_t, 2>(2048, WD)"),
("if (m < 8u &&", "if (m < uint(WD) &&"),
("tg_key[8][64]", "tg_key[WD][64]"),
("tg_seed[8][64]", "tg_seed[WD][64]"),
("z < 512u", "z < uint(WD) * 64u"),
]),
let tail = head.range(of: "{\n  const uint t = tid >> 4u;"),
head.components(separatedBy: "{\n  const uint t = tid >> 4u;").count == 2
else { return nil }
		return String(head[..<tail.lowerBound]) + """
            for (uint t = tid >> 4u; t < uint(WD); t += 8u) {
              const uint lt = tid & 15u;
              const uint tile = (row0 >> 2u) + lt;
              device ushort* lim = limits + ((t >> 3u) * uint(LT) + tile) * 8u + (t & 7u);
              if (tile * 4u < uint(LIMIT)) {
                const uint base_n = lt * 4u;
                ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);
                ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);
                *lim = metal::max(k0, k1);
              } else { *lim = 0; }
            }
            for (uint t = tid; t < uint(WD); t += 128u) {
              uint best_w = 0u;
              for (uint lt = 0; lt < 16u; ++lt) {
                const uint tile = (row0 >> 2u) + lt;
                if (tile * 4u < uint(LIMIT)) {
                  const uint base_n = lt * 4u;
                  uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));
                  uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));
                  uint sm = metal::max(s0, s1);
                  best_w = metal::max(best_w, (sm << 16) | (65535u - tile));
                }
              }
              part_best[((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u)] = best_w;
            }
            """
}()
private static let scanWideNAXFP4Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_nax_fp4",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: scanWideNAXFP4Source ?? scanPair8NAXFP4Source,
header: headerPair8NAX, ensureRowContiguous: true)
/// Rows == 96: the same matmul and per-element keys, staged as threadgroup atomic max over
/// [96][16] tiles (12 KiB, not 24 KiB of ushort rows); max is order-free and the zero init is the
/// same, so limits and part_best are bit-identical. Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_SCAN_ATOM=0`.
static let scanAtomEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLANE_HEAD_SCAN_ATOM")
private static let scanWideAtomKernel: MLXFast.MLXFastKernel? = scanWideNAXFP4Source.flatMap {
Qwen4ExpWideWindows.edited($0, [
("threadgroup ushort tg_key[WD][64];\nthreadgroup ushort tg_seed[WD][64];\nconst uint tid = thread_position_in_threadgroup.x;\nfor (uint z = tid; z < uint(WD) * 64u; z += 128u) {\n  tg_key[z >> 6u][z & 63u] = 0u;\n  tg_seed[z >> 6u][z & 63u] = 0u;\n}",
"threadgroup atomic_uint tg_kt[WD][16];\nthreadgroup atomic_uint tg_st[WD][16];\nconst uint tid = thread_position_in_threadgroup.x;\nfor (uint z = tid; z < uint(WD) * 16u; z += 128u) {\n  atomic_store_explicit(&tg_kt[z >> 4u][z & 15u], 0u, memory_order_relaxed);\n  atomic_store_explicit(&tg_st[z >> 4u][z & 15u], 0u, memory_order_relaxed);\n}"),
("      tg_key[m][n] = ushort(kr);\n      tg_seed[m][n] = ushort(sr);",
"      atomic_fetch_max_explicit(&tg_kt[m][n >> 2u], kr & 0xffffu, memory_order_relaxed);\n      atomic_fetch_max_explicit(&tg_st[m][n >> 2u], sr & 0xffffu, memory_order_relaxed);"),
("    const uint base_n = lt * 4u;\n    ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);\n    ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);\n    *lim = metal::max(k0, k1);",
"    *lim = ushort(atomic_load_explicit(&tg_kt[t][lt], memory_order_relaxed));"),
("      const uint base_n = lt * 4u;\n      uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));\n      uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));\n      uint sm = metal::max(s0, s1);",
"      uint sm = atomic_load_explicit(&tg_st[t][lt], memory_order_relaxed);"),
])
}.map {
MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_nax_fp4_atom",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"], source: $0, header: headerPair8NAX, ensureRowContiguous: true)
}
private static var scanWide96Kernel: MLXFast.MLXFastKernel {
(scanAtomEnabled ? scanWideAtomKernel : nil) ?? scanWideNAXFP4Kernel
}
private static var scanWide96Label: String {
scanAtomEnabled ? (scanWideAtomKernel == nil ? "direct (atom96 anchors missing)" : "atom96") : "direct"
}
/// Eight SIMD groups for the 64-, 96- and 104-row screens (104 only with them), else the
/// four-group scans above.
/// Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_WIDE_SINGLE=0`.
static let wideSingleEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLANE_HEAD_WIDE_SINGLE")
private static func scanWideLabel(_ rows: Int) -> String {
wideSingleEnabled ? (rows == 96 && compactScan96 ? "sg4" : "sg8") : (rows == 96 ? scanWide96Label : "direct")
}
/// The wide screen for `W=64/96/104` (default): the same keys as `scanWideNAXFP4Source`,
/// from eight SIMD groups (256 threads) per 64 vocabulary rows. Each key goes
/// straight into its 4-row tile's maximum (`[WD][16]` threadgroup atomics, two
/// arrays), so the tile memory stays at 8, 12 or 13 KiB, and sixteen lanes reduce
/// a row's sixteen tiles with shuffles.
private static let scanWideSG8Source = """
const uint tg = threadgroup_position_in_grid.z, row0 = tg * 64u;
constexpr auto desc = matmul2d_descriptor(
    WD, 64, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<8>> op;
tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
    const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, WD));
typedef extents<int32_t, 2048, dynamic_extent> wext;
tensor<device metal_fp4_e2m1_format, wext, tensor_inline> W(
    const_cast<device uchar*>(w_nax), wext(N_ROWS));
auto mW = W.slice(0, int(row0));
auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(mW), float>();
op.run(X, mW, acc);
threadgroup atomic_uint tg_kt[WD][16], tg_st[WD][16];
const uint tid = thread_position_in_threadgroup.x;
for (uint z = tid; z < uint(WD) * 16u; z += 256u) {
  atomic_store_explicit(&tg_kt[z >> 4u][z & 15u], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_st[z >> 4u][z & 15u], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  if (acc.is_valid_element(i)) {
    auto idx = acc.get_multidimensional_index(i);
    const uint n = uint(idx[0]), m = uint(idx[1]);
    if (m < uint(WD) && (row0 + n) < uint(LIMIT)) {
      const float rs = row_scale[row0 + n], val_hat = acc[i] * rs;
      const device float* mt = meta + m * 16u;
      const float norm_t = mt[8u];
      uint kr = 0xffffu, sr = 0u;
      if (isfinite(norm_t) && isfinite(rs) && isfinite(val_hat)) {
        const device half4* bd4 = (const device half4*)(bounds + (row0 + n) * 8u);
        const device float4* mt4 = (const device float4*)mt;
        const float4 b0 = float4(bd4[0]), b1 = float4(bd4[1]), m0 = mt4[0], m1 = mt4[1];
        float err = 0x1p-19f;
        err += b0[0] * m0[0]; err += b0[1] * m0[1]; err += b0[2] * m0[2]; err += b0[3] * m0[3];
        err += b1[0] * m1[0]; err += b1[1] * m1[1]; err += b1[2] * m1[2]; err += b1[3] * m1[3];
        kr = plane_key(bfloat((val_hat + err) * norm_t));
        sr = plane_key(bfloat(val_hat * norm_t));
      }
      atomic_fetch_max_explicit(&tg_kt[m][n >> 2u], kr & 0xffffu, memory_order_relaxed);
      atomic_fetch_max_explicit(&tg_st[m][n >> 2u], sr & 0xffffu, memory_order_relaxed);
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint t = tid >> 4u; t < uint(WD); t += 16u) {
  const uint lt = tid & 15u, tile = (row0 >> 2u) + lt;
  device ushort* lim = limits + ((t >> 3u) * uint(LT) + tile) * 8u + (t & 7u);
  uint best_w = 0u;
  if (tile * 4u < uint(LIMIT)) {
    *lim = ushort(atomic_load_explicit(&tg_kt[t][lt], memory_order_relaxed));
    best_w = (atomic_load_explicit(&tg_st[t][lt], memory_order_relaxed) << 16) | (65535u - tile);
  } else { *lim = 0; }
  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 8));
  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 4));
  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 2));
  best_w = metal::max(best_w, simd_shuffle_xor(best_w, 1));
  if (lt == 0u) part_best[((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u)] = best_w;
}
"""
// A 96 by 64 tile spreads evenly over four SIMD groups. Match both
// the atomic initialisation and the final sixteen-lane sweeps to 128 threads.
private static let compactScan96 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLANE_SCAN4")
private static let scanWideSG4Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_sg4",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: scanWideSG8Source
	.replacingOccurrences(of: "simdgroups<8>", with: "simdgroups<4>")
	.replacingOccurrences(of: "z += 256u", with: "z += 128u")
	.replacingOccurrences(of: "t += 16u", with: "t += 8u"),
header: headerPair8NAX, ensureRowContiguous: true)
private static let scanWideSG8Kernel = MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_sg8",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: scanWideSG8Source,
header: headerPair8NAX, ensureRowContiguous: true)
private static func makeScanWideTiledSource(tileN: Int, simdgroups: Int) -> String? {
let marker = "threadgroup_barrier(mem_flags::mem_threadgroup);\n{"
let parts = scanPair8NAXFP4Source.components(separatedBy: marker)
guard parts.count == 2 else { return nil }
let thr = simdgroups * 32, shift = tileN == 64 ? 6 : 7
var head = parts[0]
for (old, new, count) in [
("8, 64, static_cast<int>(dynamic_extent)", "WD, \(tileN), static_cast<int>(dynamic_extent)", 1),
("execution_simdgroups<4>", "execution_simdgroups<\(simdgroups)>", 1),
("tg * 64u", "tg * \(tileN)u", 1),
("dextents<int32_t, 2>(2048, 8)", "dextents<int32_t, 2>(2048, WD)", 1),
("tg_key[8][64]", "tg_key[WD][\(tileN)]", 1),
("tg_seed[8][64]", "tg_seed[WD][\(tileN)]", 1),
("z < 512u", "z < uint(WD * \(tileN))", 1),
("z >> 6u", "z >> \(shift)u", 2),
("z & 63u", "z & \(tileN - 1)u", 2),
("z += 128u", "z += \(thr)u", 1),
("if (m < 8u &&", "if (m < uint(WD) &&", 1),
] {
guard head.components(separatedBy: old).count == count + 1 else { return nil }
head = head.replacingOccurrences(of: old, with: new)
}
let reduce = tileN == 64
? "bw = metal::max(bw, simd_shuffle_xor(bw, 8));\nbw = metal::max(bw, simd_shuffle_xor(bw, 4));\nbw = metal::max(bw, simd_shuffle_xor(bw, 2));\nbw = metal::max(bw, simd_shuffle_xor(bw, 1));"
: "bw = simd_max(bw);"
let tShift = tileN == 64 ? 4 : 5, ltMask = tileN / 4 - 1
		return head + """
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint z = tid; z < uint(WD * \(tileN / 4)); z += \(thr)u) {
              const uint t = z >> \(tShift)u, lt = z & \(ltMask)u, tile = (row0 >> 2u) + lt;
              device ushort* lim = limits + ((t >> 3u) * uint(LT) + tile) * 8u + (t & 7u);
              uint bw = 0u;
              if (tile * 4u < uint(LIMIT)) {
                const uint bn = lt * 4u;
                *lim = metal::max(metal::max(tg_key[t][bn], tg_key[t][bn + 1u]),
                                  metal::max(tg_key[t][bn + 2u], tg_key[t][bn + 3u]));
                const uint sm = metal::max(metal::max(uint(tg_seed[t][bn]), uint(tg_seed[t][bn + 1u])),
                                           metal::max(uint(tg_seed[t][bn + 2u]), uint(tg_seed[t][bn + 3u])));
                bw = (sm << 16) | (65535u - tile);
              } else { *lim = 0; }
              \(reduce)
              if (lt == 0u) part_best[((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u)] = bw;
            }
            """
}
// At 24 or 32 positions the matrix is short. Offer twice as many
// vocabulary rows per SIMD group. Both keep the existing four-row
// limits and seed order. As with the other scans, compare all limits
// and the winning keys before racing the scan plus seed lookup.
// A short vocabulary tile leaves room for both 16-bit keys for every
// column. One thread reduces four keys after a single barrier. This
// avoids the initialization barrier and atomic maxima of the 64-tile scan.
	private static let scanWide32Columns = """
        const uint tg = threadgroup_position_in_grid.z, row0 = tg * 32u;
        constexpr auto desc = matmul2d_descriptor(
            WD, 32, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
            const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, WD));
        typedef extents<int32_t, 2048, dynamic_extent> wext;
        tensor<device metal_fp4_e2m1_format, wext, tensor_inline> W(
            const_cast<device uchar*>(w_nax), wext(N_ROWS));
        auto mW = W.slice(0, int(row0));
        auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(mW), float>();
        op.run(X, mW, acc);
        threadgroup ushort2 keys[WD][32];
        const uint tid = thread_position_in_threadgroup.x;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(idx[0]), m = uint(idx[1]);
            if (m < uint(WD) && (row0 + n) < uint(LIMIT)) {
              const float rs = row_scale[row0 + n], val_hat = acc[i] * rs;
              const device float* mt = meta + m * 16u;
              const float norm_t = mt[8u];
              uint kr = 0xffffu, sr = 0u;
              if (isfinite(norm_t) && isfinite(rs) && isfinite(val_hat)) {
                const device half4* bd4 = (const device half4*)(bounds + (row0 + n) * 8u);
                const device float4* mt4 = (const device float4*)mt;
                const float4 b0 = float4(bd4[0]), b1 = float4(bd4[1]), m0 = mt4[0], m1 = mt4[1];
                float err = 0x1p-19f;
                err += b0[0] * m0[0]; err += b0[1] * m0[1]; err += b0[2] * m0[2]; err += b0[3] * m0[3];
                err += b1[0] * m1[0]; err += b1[1] * m1[1]; err += b1[2] * m1[2]; err += b1[3] * m1[3];
                kr = plane_key(bfloat((val_hat + err) * norm_t));
                sr = plane_key(bfloat(val_hat * norm_t));
              }
              keys[m][n] = ushort2(ushort(kr), ushort(sr));
            } else if (m < uint(WD) && n < 32u) {
              keys[m][n] = ushort2(0);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = tid >> 3u; t < uint(WD); t += 16u) {
          const uint lt = tid & 7u, tile = (row0 >> 2u) + lt;
          device ushort* lim = limits + ((t >> 3u) * uint(LT) + tile) * 8u + (t & 7u);
          uint best_w = 0u;
          if (tile * 4u < uint(LIMIT)) {
            const uint base = lt * 4u;
            const ushort2 ka = metal::max(keys[t][base], keys[t][base + 1u]);
            const ushort2 kb = metal::max(keys[t][base + 2u], keys[t][base + 3u]);
            const ushort2 winner = metal::max(ka, kb);
            *lim = winner.x;
            best_w = (uint(winner.y) << 16) | (65535u - tile);
          } else { *lim = 0; }
          best_w = metal::max(best_w, simd_shuffle_xor(best_w, 4));
          best_w = metal::max(best_w, simd_shuffle_xor(best_w, 2));
          best_w = metal::max(best_w, simd_shuffle_xor(best_w, 1));
          if (lt == 0u) part_best[((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u)] = best_w;
        }
        """
// Sixteen vocabulary rows mean four adjacent quartets, hence four
// cooperating lanes per token. The last two exchanges still select
// the same first maximum. Keep the scan and its seed launch together
// since the smaller tile increases the number of partial winners.
private static func smallColumnScan(_ groups: Int, compact: Bool = false) -> MLXFast.MLXFastKernel? {
guard groups == 1 || groups == 2,
	let source = Qwen4ExpWideWindows.edited(scanWide32Columns, [
		("tg * 32u", "tg * 16u"),
		("WD, 32,", "WD, 16,"),
		("simdgroups<4>", "simdgroups<\(groups)>"),
		("keys[WD][32]", "keys[WD][16]"),
		("n < 32u", "n < 16u"),
		("tid >> 3u", "tid >> 2u"),
		("tid & 7u", "tid & 3u"),
		("t += 16u", "t += \(groups * 8)u"),
		("best_w = metal::max(best_w, simd_shuffle_xor(best_w, 4));", "")
	]) else { return nil }
// On a single SIMD group the 104-row epilogue has 52 values per
// lane. Restrict unrolling to shorten the live ranges for each bound.
let body = compact ? source.replacingOccurrences(
	of: "clang loop unroll(full)", with: "clang loop unroll_count(8)") : source
let suffix = compact ? "_u8" : ""
return MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_n16_s\(groups)\(suffix)",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: body, header: headerPair8NAX, ensureRowContiguous: true)
}
private static func columnScan(_ groups: Int) -> MLXFast.MLXFastKernel {
// The epilogue consumes eight adjacent lanes per row. Each extra
// SIMD group therefore covers four more rows before the next pass.
let source = groups == 4 ? scanWide32Columns : scanWide32Columns
	.replacingOccurrences(of: "simdgroups<4>", with: "simdgroups<\(groups)>")
	.replacingOccurrences(of: "t += 16u", with: "t += \(groups * 4)u")
return MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_n32_s\(groups)",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: source, header: headerPair8NAX, ensureRowContiguous: true)
}
private static let scanWideTiledKernels: [(label: String, n: Int, sg: Int, kernel: MLXFast.MLXFastKernel)] =
[("n64_s4_simd", 64, 4), ("n128_s8_simd", 128, 8),
 ("n64_s2_simd", 64, 2), ("n128_s4_simd", 128, 4)].compactMap { (label, n, sg) in
makeScanWideTiledSource(tileN: n, simdgroups: sg).map {
(label, n, sg, MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_\(label)",
inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
outputNames: ["limits", "part_best"],
source: $0, header: headerPair8NAX, ensureRowContiguous: true))
}
}
private static func chooseWideScanTile(
_ wide: Wide, probes8: [MLXArray], sources: [MLXArray], limit: Int
) -> (scan: MLXFast.MLXFastKernel.Launch, seeds: MLXFast.MLXFastKernel.Launch, rescue: MLXFast.MLXFastKernel.Launch)? {
let mode = Self.scanTileMode
let planes = wide.rows / 8
let nGroups = min(4, probes8.count / planes)
guard !["0", "false", "no", "none", "off"].contains(mode), nGroups > 0, sources.count == 3
else { return nil }
var inputs: [(MLXArray, MLXArray, MLXArray)] = []
var refs: [(MLXArray, MLXArray)] = []
let cmpTiles = (limit + 3) / 4
guard (try? withError { error in
for g in 0 ..< nGroups {
var ps: [[MLXArray]] = []
for x in probes8[(g * planes) ..< ((g + 1) * planes)] {
let p = wide.pair8.terms([contiguous(x[0..., 0 ..< 4, 0...]), contiguous(x[0..., 4 ..< 8, 0...]), wide.pair8.colScale])
guard p.count == 3 else { return }
ps.append(p)
}
let sx = concatenated(ps.map { $0[1] }, axis: 0), mt = concatenated(ps.map { $0[2] }, axis: 0)
let r = wide.scan([sx, mt, wide.pair8.wNAX, wide.pair8.rowScale, wide.pair8.bounds])
guard r.count == 2 else { return }
try error.check()
try checkedEval([sx, mt] + r)
inputs.append((sx, mt, ps[0][0]))
refs.append((r[0][0..., 0 ..< cmpTiles, 0...], r[1].max(axis: 1)))
}
}) != nil, inputs.count == nGroups else { return nil }
let seedHint = Route.normalizedSeeds(nil, rows: wide.rows)
let fullTerms: [MLXArray] = (0 ..< nGroups).compactMap { g in
let mixed = concatenated(probes8[(g * planes) ..< ((g + 1) * planes)], axis: 1)
let p = wide.terms([mixed, wide.pair8.colScale])
guard p.count == 3 else { return nil }
eval(p[0]); return p[0]
}
guard fullTerms.count == nGroups else { return nil }
var exact: [(label: String, n: Int, scan: MLXFast.MLXFastKernel.Launch, seeds: MLXFast.MLXFastKernel.Launch, rescue: MLXFast.MLXFastKernel.Launch)] = []
var report: [String] = []
var options = scanWideTiledKernels
if wide.rows > 32 {
let groups = wide.rows == 64 ? 2 : 4
options = [
("n32_s\(groups)_four", 32, groups, columnScan(groups)),
("n64_s4_four", 64, 4, scanWideSG4Kernel),
]
if wide.rows == 128 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLANE_HEAD_COLUMNS_8") {
	options.append(("n32_s8_four", 32, 8, columnScan(8)))
}
if (wide.rows == 64 || wide.rows == 96 || wide.rows == 104 || wide.rows == 128),
	Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLANE_HEAD_COLUMNS_16") {
	let smallGroups = wide.rows == 128 ? 2 : 1
	if let scan = smallColumnScan(smallGroups) {
		options.append(("n16_s\(smallGroups)_four", 16, smallGroups, scan))
	}
	if wide.rows != 128, let scan = smallColumnScan(1, compact: true) {
		options.append(("n16_s1_u8_four", 16, 1, scan))
	}
}
}
for entry in options where Self.n % entry.n == 0 {
let pc = (limit + entry.n - 1) / entry.n
let limTiles = max(Self.tiles, pc * (entry.n / 4))
let cScan = entry.kernel.prepare(
template: [("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n),
("WD", wide.rows), ("LT", limTiles), ("PC", pc)],
grid: (entry.sg * 32, 1, pc), threadGroup: (entry.sg * 32, 1, 1),
outputShapes: [[planes, limTiles, 8], [planes, pc, 8]], outputDTypes: [.uint16, .uint32])
let sr = wideSeedsRescueLaunches(rows: wide.rows, limit: limit, pc: pc, limTiles: limTiles, grouped: wide.rows > 32)
let ok = (try? withError { error -> Bool in
for i in 0 ..< nGroups {
let g = cScan([inputs[i].0, inputs[i].1, wide.pair8.wNAX, wide.pair8.rowScale, wide.pair8.bounds])
guard g.count == 2 else { return false }
var checks = [all(g[0][0..., 0 ..< cmpTiles, 0...] .== refs[i].0), all(g[1].max(axis: 1) .== refs[i].1)]
if wide.rows > 32 {
let hint = i % 2 == 0 ? seedHint
	: MLXArray((0 ..< wide.rows).map { Int32(($0 * 7_919 + i * 131) % limit) })
let base = wide.scan([inputs[i].0, inputs[i].1, wide.pair8.wNAX, wide.pair8.rowScale, wide.pair8.bounds])
guard base.count == 2,
let a = wide.runSeeds([fullTerms[i], base[1], hint] + sources).first,
let b = sr.seeds([fullTerms[i], g[1], hint] + sources).first else { return false }
checks.append(all(a .== b))
}
try error.check(); try checkedEval(checks)
guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
}
return true
}) ?? false
report.append("\(entry.label)=\(ok ? "exact" : "MISMATCH")")
if ok { exact.append((entry.label, entry.n, cScan, sr.seeds, sr.rescue)) }
}
let initial = wide.rows > 32 ? scanWideLabel(wide.rows) : "n64_s4"
guard !exact.isEmpty else {
Qwen4ExpWideWindows.report("plane head wide \(wide.rows) scan", "kept \(initial) exact=[\(report.joined(separator: " "))]")
return nil
}
if let wantN = Int(mode), let forced = exact.first(where: { $0.n == wantN }) {
Qwen4ExpWideWindows.report("plane head wide \(wide.rows) scan", "forced=\(forced.label) exact=[\(report.joined(separator: " "))]")
return (forced.scan, forced.seeds, forced.rescue)
}
var bestLabel = initial, best = (scan: wide.scan, seeds: wide.runSeeds, rescue: wide.rescue)
for cand in exact {
let faster = (try? Qwen4ExpKernelChoice.preferAlternative(
"plane head wide \(wide.rows) scan \(cand.label) vs \(bestLabel)", outputs: 2,
timeGraphConstruction: false, trials: 8, cutoff: 0.985
) { alt, i in
let idx = i % nGroups, inp = inputs[idx]
let sc = (alt ? cand.scan : best.scan)([inp.0, inp.1, wide.pair8.wNAX, wide.pair8.rowScale, wide.pair8.bounds])
guard sc.count == 2,
let bar = (alt ? cand.seeds : best.seeds)([fullTerms[idx], sc[1], seedHint, sources[0], sources[1], sources[2]]).first
else { return [] }
return [sc[0], bar]
}) ?? false
if faster { bestLabel = cand.label; best = (cand.scan, cand.seeds, cand.rescue) }
}
Qwen4ExpWideWindows.report("plane head wide \(wide.rows) scan", "winner=\(bestLabel) exact=[\(report.joined(separator: " "))]")
return bestLabel == initial ? nil : best
}
	private static let mergePair8Source = """
        const uint t = thread_position_in_grid.x;
        uint best = 0, id = 0;
        for (uint s = 0; s < 4; ++s) {
          const uint word = state[t * 4 + s];
          if ((word >> 16) > best) {
            best = word >> 16;
            id = s * 65536u + (65535u - (word & 65535u));
          }
        }
        if (t < 4u) {
          tokens_a[t] = int(id);
          flags_a[t] = int(state[32u + t]);
        } else {
          tokens_b[t - 4u] = int(id);
          flags_b[t - 4u] = int(state[32u + t]);
        }
        """
}

// MARK: INT8 x INT8 wide screen in eight column blocks
// `DARKBLOOM_QWEN4_HEAD_INT8_SCREEN=1` on a machine with at least 96 GiB (`=force`: any machine, lab only; `=0`: off): W104 and W128
// windows screen with INT8 x INT8 products of the head re-encoded per 4-row tile at load (+510.9 MB). The columns go through in eight blocks
// of 256, each with its own scale per window row, so that a large channel costs precision in its own block only. Whole-number products
// are exact in any order. A limit adds, block by block (Cauchy-Schwarz), what both re-encodings leave out, the FP32 combination, and the
// rounding of the 6-bit head itself: the head adds each lane's inputs in bf16 before a bias is applied, and that rounding is measured
// for every window and charged against the norm of the biases. The scan writes each tile's largest screened value and one limit per part
// of 64 rows, from the largest norms in the part. The rescue opens the parts whose limit reaches the bar, tests their tiles one by one
// with the tile's own norms, and scores the tiles that remain with the head's own arithmetic, so tokens and flags are the full head's.
// Each width serves only after its tokens and flags equal the FP4 screen's on every probe and it wins a load race.
extension Qwen4ExpPlaneHead {
/// `DARKBLOOM_QWEN4_HEAD_INT8_SCREEN`, else `DARKBLOOM_QWEN4_PLANE_HEAD_I8`. `1`, `true`, `on`, `yes`: on, with at least 96 GiB;
/// `force`: on any machine (lab); anything else: off. Neither set: `i8DefaultOn`, with at least 96 GiB.
static let i8DefaultOn = true
static let i8Mode: String = {
	let read = { (k: String) in Qwen4ExpEnvironment.snapshot[k]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
	guard let v = read("DARKBLOOM_QWEN4_HEAD_INT8_SCREEN") ?? read("DARKBLOOM_QWEN4_PLANE_HEAD_I8") else { return i8DefaultOn ? "1" : "0" }
	return ["1", "true", "on", "yes"].contains(v) ? "1" : (v == "force" ? v : "0")
}()
static let i8Enabled: Bool = i8Mode == "force"
	|| (i8Mode == "1" && ProcessInfo.processInfo.physicalMemory >= (96 << 30))
/// Extend the INT8 output-head screen to 24-row opening and 32-row windows (0 extra weight bytes: reuses the packed table).
/// Kill: `DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_SMALL=0`.
static let i8SmallEnabled = i8Enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_SMALL")
private struct WideI8 {
/// Codes, tile scales, limits of what each block of a tile's rows leaves out, norms of their codes or biases, and the largest of both
/// norms in each part of 64 rows.
let tables: [MLXArray]
let terms: MLXFast.MLXFastKernel.Launch
let scan: MLXFast.MLXFastKernel.Launch
/// Set: the scan writes the tiles' largest values alone, and this launch forms seed tiles and part limits from them.
let limits: MLXFast.MLXFastKernel.Launch?
/// The seeds and merge behind this screen. The seeds read one winner a part, so they are launched for this scan's own parts of
/// 64 rows, not for those of the FP4 tile that won at load.
let tail: Wide
/// Opens parts, then tiles, then scores them.
let rescue: MLXFast.MLXFastKernel.Launch
/// Set: the codes hold the columns in this order, and the scan leaves the last block of them out.
var order: MLXArray? = nil
/// Tokens, flags and the merged state, as `Wide.run`; empty when a launch did not return all its outputs.
func run(_ mixed: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray?) -> [MLXArray] {
guard tables.count == 5, sources.count == 3 else { return [] }
let p = terms(order.map { [mixed, $0] } ?? [mixed])  // terms, codes, meta, block scales, what the codes and the lane sums leave out
guard p.count == 5 else { return [] }
let r: [MLXArray]  // largest values, seed tiles, part limits
if let limits {
guard let raw = scan([p[1], tables[0], tables[1], p[3]]).first else { return [] }
r = [raw] + limits([raw, p[2], p[4], tables[4]])
} else {
r = scan([p[1], p[2], tables[0], tables[1], tables[4], p[3], p[4]])
}
guard r.count == 3 else { return [] }
let hint = seedTokens.flatMap { $0.dtype == .int32 && $0.size == tail.rows ? $0.reshaped([tail.rows]) : nil }
let ids = Route.normalizedSeeds(hint, rows: tail.rows)
guard let bar = tail.runSeeds([p[0], r[1], ids] + sources).first,
let state = rescue([p[0], r[0], r[2], bar, p[2], p[4], tables[2], tables[3]] + sources).first
else { return [] }
let out = tail.merge([state])
return out.count == 2 ? [out[0], out[1], state] : []
}
}
private static let i8Lock = NSLock()
nonisolated(unsafe) private static var i8Screens: [Int: WideI8] = [:]
nonisolated(unsafe) private static var i8Tables: [MLXArray]? = nil
private static func i8Screen(_ width: Int) -> WideI8? { i8Lock.withLock { i8Screens[width] } }
/// The screens belong to the head and limit they were packed from: a new `prepare` starts without them.
private static func i8Reset() { i8Lock.withLock { i8Screens = [:]; i8Tables = nil; i4Screens = [:]; turnedScreens = [:] } }
/// A width that lost its direct race serves slices or chunks and never reads its INT8 screen: drop the screen, and
/// the packed head (+510.9 MB) with the last one.
private static func i8Drop(_ width: Int) {
i8Lock.withLock { if i8Screens.removeValue(forKey: width) != nil, i8Screens.values.allSatisfy({ $0.order != nil }) { i8Tables = nil } }
}
private static let i8PackSource = """
const uint lane = thread_position_in_threadgroup.x;
const uint block = thread_position_in_threadgroup.y & 7u, sub = thread_position_in_threadgroup.y >> 3u;  // 32 SIMD groups: 4 rows x 8 blocks
const uint tile = threadgroup_position_in_grid.z, row = tile * 4u + sub;
threadgroup float tg_m[32], tg_r[32], tg_c[32];
const device ushort* src = (const device ushort*)w + row * 768u + block * 96u + lane * 3u;
const ulong bits = ulong(src[0]) | (ulong(src[1]) << 16) | (ulong(src[2]) << 32);
const uint idx = row * 32u + block * 4u + (lane >> 3u);
const float s_raw = float(scales[idx]), b_raw = float(biases[idx]);
float wx[8];
float lmax = 0.0f;
for (uint i = 0; i < 8; ++i) {
  const uint q = uint(bits >> (6 * i)) & 63u;
  wx[i] = float(q) * s_raw + b_raw;
  lmax = metal::max(lmax, metal::abs(wx[i]));
}
lmax = simd_max(lmax);
if (lane == 0u) tg_m[sub * 8u + block] = lmax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float am = tg_m[0];
for (uint k = 1; k < 32; ++k) am = metal::max(am, tg_m[k]);
const float alpha = am > 0.0f ? am / 127.0f : 1.0f;
float rest = 0.0f, hi_sq = 0.0f, cc = 0.0f, size = 0.0f;
const float bb = simd_sum(b_raw * b_raw);  // each bias times its lanes' sums: eight lanes a bias
uint lo4 = 0u, hi4 = 0u;
for (uint i = 0; i < 8; ++i) {
  const float c = metal::clamp(metal::rint(wx[i] / alpha), -127.0f, 127.0f);
  const float ap = alpha * c, d = wx[i] - ap;
  rest += d * d;
  hi_sq += ap * ap;
  cc += c * c;
  const float a2 = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
  size += a2 * a2;
  const uint byte = uint(int(c)) & 0xffu;
  if (i < 4u) lo4 |= byte << (8u * i); else hi4 |= byte << (8u * (i - 4u));
}
*(device uint2*)(w8 + row * 2048u + block * 256u + lane * 8u) = uint2(lo4, hi4);
if (lane == 0u && block == 0u && sub == 0u) tile_alpha[tile] = alpha;
rest = simd_sum(rest);
hi_sq = simd_sum(hi_sq);
cc = simd_sum(cc);
size = simd_sum(size);
if (lane == 0u) {
  const float hn = metal::sqrt(hi_sq);
  tg_r[sub * 8u + block] = (metal::sqrt(rest) + hn * (0x1p-10f + 0x1p-19f) + metal::sqrt(size) * 0x1p-12f) * (1.0f + 0x1p-9f);
  tg_c[sub * 8u + block] = metal::max(alpha * metal::sqrt(cc), metal::sqrt(bb)) * (1.0f + 0x1p-9f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && sub == 0u) {
  float r = tg_r[block], c = tg_c[block];
  for (uint k = 1; k < 4; ++k) { r = metal::max(r, tg_r[k * 8u + block]); c = metal::max(c, tg_c[k * 8u + block]); }
  rb[tile * 8u + block] = plane_half_up(r);
  cn[tile * 8u + block] = plane_half_up(c);
}
"""
private static let i8PackKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_i8_pack", inputNames: ["w", "scales", "biases"],
outputNames: ["w8", "tile_alpha", "rb", "cn"], source: i8PackSource,
header: headerV3, ensureRowContiguous: true)
/// The largest `rb` and `cn` of each block over the 16 tiles of a part.
private static let i8PartsKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_i8_parts", inputNames: ["rb", "cn"], outputNames: ["caps"], source: """
const uint j = thread_position_in_grid.x, part = thread_position_in_grid.y;
half most = 0.0h;
for (uint i = 0; i < 16u; ++i) most = metal::max(most, j < 8u ? rb[(part * 16u + i) * 8u + j] : cn[(part * 16u + i) * 8u + j - 8u]);
caps[part * 16u + j] = most;
""",
ensureRowContiguous: true)
/// The FP4 screen's terms, with the window as INT8 codes in place of its FP16 copy. nil when that text has changed.
/// `eps` holds, for each block, what the codes leave out plus the rounding of the head's bf16 lane sums (`lsum` against the FP32 sum).
private static let i8TermsSource = Qwen4ExpWideWindows.edited(termsPair8NAXSource, [
("const device T* xsrc = (t < 4u) ? a : b;", "const device T* xsrc = x;"),
("const uint tl = t & 3u;", "const uint tl = t;"),
("size += 12.0f * metal::sqrt(lost[k]);", ""),  // here `eps` pays for it, against the biases' own norm
("device half4* hx = (device half4*)(scan_x + (t * 8u + block) * 256u);", ""),
("const device float4* cs4 = (const device float4*)(col_s + block * 256u + lane * 8u);", ""),
("hx[2u * lane] = half4((va * inv) * cs4[0]);", ""),
("hx[2u * lane + 1u] = half4((vb * inv) * cs4[1]);", i8Codes),
])
private static let i8TermsKernel: MLXFast.MLXFastKernel? = i8TermsSource.map {
MLXFast.metalKernel(
name: "qwen4_plane_terms_i8", inputNames: ["x"], outputNames: ["terms", "scan_x", "meta", "sx", "eps"],
source: $0, header: headerV3, ensureRowContiguous: true)
}
private static let i8Codes = """
const float4 a0=va*inv, a1=vb*inv;
const float4 m=metal::max(abs(a0),abs(a1));
const float hi=simd_max(max(max(m.x,m.y),max(m.z,m.w)));
const float sig=hi>0.0f ? hi/127.0f : 1.0f;
float4 q0=clamp(rint(a0/sig),-127.f,127.f), q1=clamp(rint(a1/sig),-127.f,127.f);
if (!isfinite(hi) || !isfinite(inv) || sig==0.0f) { q0=float4(0); q1=float4(0); }
device char4* dest=(device char4*)(scan_x+(8u*t+block)*256u+lane*8u);
dest[0]=char4(q0); dest[1]=char4(q1);
float4 e0=a0-sig*q0, e1=a1-sig*q1;
const float ld=(lsum-((va.x+va.y+va.z+va.w)+(vb.x+vb.y+vb.z+vb.w)))*inv;
const float err2=simd_sum(dot(e0,e0)+dot(e1,e1)), ld2=simd_sum(ld*ld);
if (lane==0) {
 sx[8u*t+block]=sig;
 eps[8u*t+block]=(sqrt(err2)+sqrt(ld2))*(1.f+0x1p-9f)+1.e-7f;
}
"""
private static let i8Keys = """
// Upward: half(v) or the next half above it.
inline half v4_up(float v) {
  half h = half(v);
  if (float(h) < v) h = as_type<half>(ushort(h < 0.0h ? as_type<ushort>(h) - 1 : (as_type<ushort>(h) & 0x7fffu) + 1));
  return h;
}
// bf16 rounded up, as the ordered key of `plane_key`, and back.
inline uint v4_key_up(float v) { const uint u = as_type<uint>(v); return plane_key(as_type<bfloat>(ushort((u & 0x80000000u) ? u >> 16u : (u + 0xffffu) >> 16u))); }
inline float v4_value(uint key) { return float(as_type<bfloat>(ushort((key & 0x8000u) ? key ^ 0x8000u : ~key))); }

"""
/// From `15b2940f` (akki-rock05): four SIMD groups form a part at 128 rows too, the loop over the blocks unrolled. Races against the eight.
/// Not at 104 rows, where it takes 1.39 of their time. `DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_FOUR=0`: no.
private static let i8FourEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_FOUR")
private static let i8ScanKernel = i8Scan(unrolled: false), i8ScanUnrolledKernel = i8Scan(unrolled: true)
/// The scan in two launches: the products with each tile's largest value, whose lanes read every block's codes first, then the parts. In one
/// launch the reduction over the parts holds the products back by more than the second launch takes. Races against the winner of the others.
/// `DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_TILES=0`: no.
private static let i8TilesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_TILES")
private static let i8TilesKernel = i8Tiles(unrolled: false), i8TilesUnrolledKernel = i8Tiles(unrolled: true)
private static func i8Tiles(unrolled: Bool, blocks: Int = 8) -> MLXFast.MLXFastKernel? {
guard let end = i8ScanSource.range(of: "threadgroup atomic_uint tg_row[WD]"),
let text = readFirst(String(i8ScanSource[..<end.lowerBound]) + i8TilesEnd, codes: "w_i8", rowBytes: 2048) else { return nil }
let loop = "for (int b = 0; b < 8; ++b) {"
guard text.contains(loop) else { return nil }
return MLXFast.metalKernel(
name: "qwen4_plane_head_tiles_wide_i8" + (unrolled ? "_unrolled" : "") + (blocks < 8 ? "_\(blocks)" : ""),
inputNames: ["scan_x", "w_i8", "alpha", "sx"], outputNames: ["raw"],
source: unrolled ? text.replacingOccurrences(of: loop, with: "_Pragma(\"clang loop unroll_count(8)\")\n" + loop)
	: text.replacingOccurrences(of: loop, with: "for (int b = 0; b < \(blocks); ++b) {"),
header: headerPair8NAX + i8Keys, ensureRowContiguous: true)
}
/// A layout other than the expected one, or a value that is not finite, writes infinity: the tile is opened.
private static let i8TilesEnd = """
bool placed = (uint(acc.get_capacity()) & 3u) == 0u;
placed = placed && uint(acc.get_capacity()) <= CAP;
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) {
  if (4 * c + 3 < acc.get_capacity() && acc.is_valid_element(4 * c)) {
    const auto p = acc.get_multidimensional_index(4 * c);
    const uint n = uint(p[0]), m = uint(p[1]), tile = (row0 + n) >> 2u;
    bool here = placed && (n & 3u) == 0u;
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 1; j < 4; ++j) {
      const auto o = acc.get_multidimensional_index(4 * c + j);
      here = here && uint(o[0]) == n + j && uint(o[1]) == m;
    }
    if (m < uint(WD) && tile * 4u < uint(LIMIT)) {
      const float v = alpha[tile] * metal::max(metal::max(accf[c].x, accf[c].y), metal::max(accf[c].z, accf[c].w));
      raw[((m >> 3u) * uint(LT) + tile) * 8u + (m & 7u)] = here && isfinite(v) ? v4_up(v) : half(INFINITY);
    }
  }
}
"""
/// One thread a part and eight positions: the largest of the 16 tiles (the first among equals), its seed key and the part's limit, from the
/// largest norms in the part as in the scan above. The values were rounded up before.
private static let i8LimitsKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_limits_wide_i8", inputNames: ["raw", "meta", "eps", "caps"], outputNames: ["part_best", "plim"], source: """
const uint part = thread_position_in_grid.x, plane = thread_position_in_grid.y;
half4 most[2] = {half4(-INFINITY), half4(-INFINITY)};
uint4 at[2] = {uint4(part * 16u), uint4(part * 16u)};
_Pragma("clang loop unroll(full)")
for (uint i = 0; i < 16u; ++i) {
  const uint tile = part * 16u + i;
  if (tile * 4u >= uint(LIMIT)) break;
  const device half4* v = (const device half4*)(raw + (plane * uint(LT) + tile) * 8u);
  _Pragma("clang loop unroll(full)")
  for (uint h = 0; h < 2u; ++h) {
    const half4 x = v[h];
    const bool4 more = x > most[h];
    most[h] = select(most[h], x, more);
    at[h] = select(at[h], uint4(tile), more);
  }
}
const device half4* fc = (const device half4*)(caps + part * 16u);
const float4 f0 = float4(fc[0]), f1 = float4(fc[1]), f2 = float4(fc[2]), f3 = float4(fc[3]);
for (uint t = 0; t < 8u; ++t) {
  const uint m = plane * 8u + t, to = (plane * uint(PC) + part) * 8u + t;
  const device float4* mt = (const device float4*)(meta + m * 16u);
  const device float4* et = (const device float4*)(eps + m * 8u);
  const float norm_t = meta[m * 16u + 8u], v = float(most[t >> 2u][t & 3u]);
  uint kr = 0xffffu, sr = 0u;
  if (isfinite(norm_t) && isfinite(v)) {
    const float err = 0x1p-19f + metal::abs(v) * 0x1p-20f
      + (dot(f0, mt[0]) + dot(f1, mt[1]) + dot(f2, et[0]) + dot(f3, et[1])) * (1.0f + 0x1p-18f);
    kr = plane_key(bfloat((v + err) * norm_t));
    sr = plane_key(bfloat(v * norm_t));
  }
  plim[to] = ushort(kr);
  part_best[to] = (sr << 16) | (65535u - at[t >> 2u][t & 3u]);
}
""",
header: headerV3, ensureRowContiguous: true)
/// The lanes of all SIMD groups read a block's codes side by side, one 16-byte word a lane; the products' own load then finds them in the
/// cache. The words are folded into one that `placed` tests, so the reads stay; a match would only open the part whole.
private static func readFirst(_ text: String, codes: String, rowBytes: Int) -> String? {
let loop = "for (int b = 0; b < 8; ++b) {", words = rowBytes / 128, placed = "bool placed = (uint(acc.get_capacity()) & 3u) == 0u"
return Qwen4ExpWideWindows.edited(text, [
("float4 accf[C];", "float4 accf[C];\nuint4 seen = 0u;"),
(loop, loop + """

  for (uint i = thread_position_in_threadgroup.x; i < 64u * \(words)u; i += uint(SG) * 32u)
    seen ^= *(const device uint4*)((const device uchar*)\(codes) + (row0 + i / \(words)u) * \(rowBytes)u + uint(b) * \(rowBytes / 8)u + (i % \(words)u) * 16u);
"""),
(placed, placed + " && !all(seen == uint4(0x9e3779b9u))"),
])
}
private static func i8Scan(unrolled: Bool) -> MLXFast.MLXFastKernel {
let loop = "for (int b = 0; b < 8; ++b) {"
return MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_i8" + (unrolled ? "_unrolled" : ""),
inputNames: ["scan_x", "meta", "w_i8", "alpha", "caps", "sx", "eps"],
outputNames: ["raw", "part_best", "plim"],
source: unrolled ? i8ScanSource.replacingOccurrences(of: loop, with: "_Pragma(\"clang loop unroll_count(8)\")\n" + loop) : i8ScanSource,
header: headerPair8NAX + i8Keys, ensureRowContiguous: true)
}
private static let i8ScanSource = """
const uint tg = threadgroup_position_in_grid.z, row0 = tg * 64u;
constexpr auto desc = matmul2d_descriptor(WD, 64, 256, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<SG>> op;
typedef extents<int32_t, 2048, dynamic_extent> wext;
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> X(const_cast<device int8_t*>(scan_x), dextents<int32_t, 2>(2048, WD));
tensor<device int8_t, wext, tensor_inline> W(const_cast<device int8_t*>(w_i8), wext(N_ROWS));
auto mW0 = W.slice(0, int(row0));
auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(mW0), int>();
constexpr uint CAP = (((uint(WD) + 31u) & ~31u) * 2u) / uint(SG);  // SG SGs x 32 lanes over a padded WD x 64 tile
constexpr uint C = CAP / 4u;
// Four neighbouring rows of one tile for one window position sit together in a lane. Checked here: if not, the part opens every tile.
float4 accf[C];
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) accf[c] = 0.0f;
for (int b = 0; b < 8; ++b) {
  auto xb = X.slice(b * 256, 0);
  auto wb = W.slice(b * 256, int(row0));
  auto part = op.template get_destination_cooperative_tensor<decltype(xb), decltype(wb), int>();
  op.run(xb, wb, part);
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < uint16_t(C); ++c) {
    if (4 * c + 3 < part.get_capacity() && part.is_valid_element(4 * c)) {
      const uint m = uint(part.get_multidimensional_index(4 * c)[1]);
      accf[c] = fma(float4(int4(part[4 * c], part[4 * c + 1], part[4 * c + 2], part[4 * c + 3])), sx[min(m, uint(WD - 1)) * 8u + uint(b)], accf[c]);
    }
  }
}
threadgroup atomic_uint tg_row[WD], tg_bad[1];
const uint tid = thread_position_in_threadgroup.x;
if (tid < uint(WD)) atomic_store_explicit(&tg_row[tid], 0u, memory_order_relaxed);
if (tid == 0u) atomic_store_explicit(&tg_bad[0], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
bool placed = (uint(acc.get_capacity()) & 3u) == 0u;
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) {
  if (4 * c + 3 < acc.get_capacity()) {
    const bool own = acc.is_valid_element(4 * c);
    const auto p = acc.get_multidimensional_index(4 * c);
    const uint n = uint(p[0]), m = uint(p[1]), tile = (row0 + n) >> 2u;
    placed = placed && (!own || (n & 3u) == 0u);
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 1; j < 4; ++j) {
      const auto o = acc.get_multidimensional_index(4 * c + j);
      placed = placed && acc.is_valid_element(4 * c + j) == own && (!own || (uint(o[0]) == n + j && uint(o[1]) == m));
    }
    if (own && m < uint(WD) && tile * 4u < uint(LIMIT)) {
      const float v = alpha[tile] * metal::max(metal::max(accf[c].x, accf[c].y), metal::max(accf[c].z, accf[c].w));
      raw[((m >> 3u) * uint(LT) + tile) * 8u + (m & 7u)] = v4_up(v);
      atomic_fetch_max_explicit(&tg_row[m], (v4_key_up(v) << 16) | (65535u - tile), memory_order_relaxed);
    }
  }
}
for (uint16_t j = uint16_t(CAP); j < acc.get_capacity(); ++j) placed = placed && !acc.is_valid_element(j);
if (!placed) atomic_store_explicit(&tg_bad[0], 1u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < uint(WD)) {
  const uint t = tid, word = atomic_load_explicit(&tg_row[t], memory_order_relaxed), at = ((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u);
  const device float4* mt = (const device float4*)(meta + t * 16u);
  const device float4* et = (const device float4*)(eps + t * 8u);
  const device half4* fc = (const device half4*)(caps + tg * 16u);
  const float norm_t = meta[t * 16u + 8u], v = v4_value(word >> 16u);
  uint kr = 0xffffu, sr = 0u;
  if (atomic_load_explicit(&tg_bad[0], memory_order_relaxed) == 0u && isfinite(norm_t) && isfinite(v)) {
    const float err = 0x1p-19f + metal::abs(v) * 0x1p-20f
      + (dot(float4(fc[0]), mt[0]) + dot(float4(fc[1]), mt[1]) + dot(float4(fc[2]), et[0]) + dot(float4(fc[3]), et[1])) * (1.0f + 0x1p-18f);
    kr = plane_key(bfloat((v + err) * norm_t));
    sr = plane_key(bfloat(v * norm_t));
  }
  plim[at] = ushort(kr);
  part_best[at] = (sr << 16) | (word != 0u ? word & 65535u : 65535u - tg * 16u);  // never a tile past the end, whatever the layout
}
"""
/// The paired rescue behind the INT8 scan, one group per eight positions and 32 parts. nil when the shipped text has changed.
private static let i8RescueSource: String? = Qwen4ExpWideWindows.edited(widePairRescueBody, [
("""
const uint first = threadgroup_position_in_grid.z * 32u;
uint wanted = 0u;
if ((first + lane) * 4u < uint(LIMIT)) {
  for (int t = 0; t < TC; ++t) {
    if (uint(limits[(first + lane) * uint(TC) + uint(t)]) >= seeds[t]) wanted |= 1u << t;
  }
}
uint hits = simd_or(wanted != 0u ? 1u << lane : 0u);
if (hits == 0u) return;
""", """
const uint base = threadgroup_position_in_grid.z * 32u;
// One lane a part of 64 rows: the positions whose limit for the part reaches their bar, and those that open it whole.
uint near = 0u, whole = 0u;
if (base + lane < uint(PC)) {
  for (int t = 0; t < TC; ++t) {
    const uint key = uint(parts[(base + lane) * uint(TC) + uint(t)]);
    if (key >= seeds[t]) near |= 1u << t;
    if (key == 0xffffu) whole |= 1u << t;
  }
}
const uint some = simd_or(near != 0u ? 1u << lane : 0u);
uint twos = (some | (some >> 1u)) & 0x55555555u, k2_rank = 0u;
while (twos != 0u) {
// Two parts, one lane a tile: the tile's own bound on its largest value.
const uint two = ctz(twos), first = (base + two) * 16u;
twos &= twos - 1u;
const ushort from = ushort(two + (lane >> 4u));
uint left = simd_shuffle(near, from), wanted = left & simd_shuffle(whole, from);
if ((first + lane) * 4u < uint(LIMIT)) {
  left &= ~wanted;
  while (left != 0u) {
    const uint t = ctz(left), at = plane * 8u + t;
    left &= left - 1u;
    const device float4* mt = (const device float4*)(meta + at * 16u);
    const device float4* et = (const device float4*)(eps + at * 8u);
    const device half4* r4 = (const device half4*)(rb + (first + lane) * 8u);
    const device half4* c4 = (const device half4*)(cn + (first + lane) * 8u);
    const float v = float(tops[(first + lane) * uint(TC) + t]);
    const float err = 0x1p-19f + metal::abs(v) * 0x1p-20f
      + (dot(float4(r4[0]), mt[0]) + dot(float4(r4[1]), mt[1]) + dot(float4(c4[0]), et[0]) + dot(float4(c4[1]), et[1])) * (1.0f + 0x1p-18f);
    if (plane_key(bfloat((v + err) * meta[at * 16u + 8u])) >= seeds[t]) wanted |= 1u << t;
  }
} else {
  wanted = 0u;
}
uint hits = simd_or(wanted != 0u ? 1u << lane : 0u);
if (hits == 0u) continue;
"""),
("uint k2_rank = 0u;\nwhile (hits != 0u) {", "while (hits != 0u) {"),
]).map {
"""
const uint plane = threadgroup_position_in_grid.y;
auto terms = all_terms + plane * 8u * 8u * 288u;
auto tops = raw + plane * 8u * uint(LT);
auto parts = plim + plane * 8u * uint(PC);
auto seeds = bars + plane * 8u;
auto state = states + plane * 41u;

""" + $0 + "\n}"
}
private static func i8Rescue(_ name: String, _ source: String) -> MLXFast.MLXFastKernel {
MLXFast.metalKernel(
name: name, inputNames: ["all_terms", "raw", "plim", "bars", "meta", "eps", "rb", "cn", "w", "scales", "biases"],
outputNames: ["states"], source: source, header: headerV3 + widePairRescueHeader + "\n", ensureRowContiguous: true, atomicOutputs: true)
}
private static let i8RescueKernel = i8RescueSource.map { i8Rescue("qwen4_plane_rescue_i8_parts", $0) }
/// Whole windows of `rows` positions from the 8-row probes.
private static func i8Windows(_ probes8: [MLXArray], rows: Int) -> [MLXArray] {
let planes = rows / 8
var inputs = (0 ..< (probes8.count / planes)).map { g in
concatenated(probes8[(g * planes) ..< ((g + 1) * planes)], axis: 1)
}
// As for the FP4 screen: the last `planes` probes too, so that the noise, zero and non-finite windows are checked at
// 128 rows as well. The races read the first groups only.
if probes8.count % planes != 0, probes8.count >= planes {
inputs.append(concatenated(probes8[(probes8.count - planes)...], axis: 1))
}
return inputs
}
/// The INT8 re-encode of the head rows (once per process), then the screen for `rows`: installed only where its
/// tokens and flags equal the FP4 screen's on every probe window and it wins `plane head wide <rows> i8 vs fp4`.
private static func prepareI8(
	_ wide: Wide, rows: Int, sources: [MLXArray], probes8: [MLXArray], limit: Int, releaseIfEmpty: Bool = true
) {
let allowedWidth = rows == 104 || rows == 128 || (i8SmallEnabled && (rows == 24 || rows == 32))
guard i8Enabled, allowedWidth, sources.count == 3, Self.tiles % 16 == 0, (limit + 63) / 64 <= Self.tiles / 16,
let i8TermsKernel, let i8RescueKernel else { return }
let tables: [MLXArray]? = i8Lock.withLock { i8Tables } ?? (try? withError { error -> [MLXArray]? in
guard Memory.activeMemory + Self.n * 2048 + (16 << 30)
	< min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)) else { return nil }
var t = i8PackKernel(
sources, grid: (32, 32, Self.tiles), threadGroup: (32, 32, 1),
outputShapes: [[Self.n, 2048], [Self.tiles], [Self.tiles, 8], [Self.tiles, 8]],
outputDTypes: [.int8, .float32, .float16, .float16])
guard t.count == 4 else { return nil }
t += i8PartsKernel(
[t[2], t[3]], grid: (16, Self.tiles / 16, 1), threadGroup: (16, 1, 1),
outputShapes: [[Self.tiles / 16, 16]], outputDTypes: [.float16])
try error.check()
try checkedEval(t)
return t.count == 5 ? t : nil
} ?? nil)
guard let tables else {
Qwen4ExpWideWindows.report("plane head wide \(rows) i8", "off: memory or pack")
return
}
i8Lock.withLock { i8Tables = tables }
let pc = (limit + 63) / 64, limTiles = max(Self.tiles, pc * 16)
let own = wideSeedsRescueLaunches(rows: rows, limit: limit, pc: pc, limTiles: limTiles, grouped: true)
let i8Terms = i8TermsKernel.prepare(template: [("T", DType.bfloat16)], grid: (256, rows, 1), threadGroup: (256, 1, 1),
	outputShapes: [[rows, 8, 288], [rows, 2048], [rows, 16], [rows, 8], [rows, 8]],
	outputDTypes: [.float32, .int8, .float32, .float32, .float32])
let i8Tail = Wide(
	pair8: wide.pair8, terms: wide.terms, scan: wide.scan, runScan: wide.runScan,
	runSeeds: own.seeds, rescue: own.rescue, merge: wide.merge, rows: rows)
let i8Rescue = i8RescueKernel.prepare(
	template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("LT", limTiles), ("PC", pc)],
	grid: (32, 4 * (rows / 8), (pc + 31) / 32), threadGroup: (32, 4, 1),
	outputShapes: [[rows / 8, 41]], outputDTypes: [.uint32], initValue: 0)
let shapes = [[rows / 8, limTiles, 8], [rows / 8, pc, 8], [rows / 8, pc, 8]], types: [DType] = [.float16, .uint32, .uint16]
func makeScreen(sg: Int, tiles: MLXFast.MLXFastKernel? = nil) -> WideI8 {
	WideI8(
		tables: tables,
		terms: i8Terms,
		scan: (tiles ?? (rows > 32 && sg == 4 ? i8ScanUnrolledKernel : i8ScanKernel)).prepare(
			template: [("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("LT", limTiles)] + (tiles == nil ? [("PC", pc)] : []) + [("SG", sg)],
			grid: (32 * sg, 1, pc), threadGroup: (32 * sg, 1, 1),
			outputShapes: tiles == nil ? shapes : [shapes[0]], outputDTypes: tiles == nil ? types : [types[0]]),
		limits: tiles == nil ? nil : i8LimitsKernel.prepare(
			template: [("LIMIT", limit), ("LT", limTiles), ("PC", pc)],
			grid: (pc, rows / 8, 1), threadGroup: (128, 1, 1),
			outputShapes: [shapes[1], shapes[2]], outputDTypes: [types[1], types[2]]),
		tail: i8Tail,
		rescue: i8Rescue)
}
let inputs = i8Windows(probes8, rows: rows)
let candidateSGs = rows <= 32 ? [4, 8] : (i8FourEnabled && rows == 128 ? [8, 4] : [8])
var candidates = candidateSGs.map { (name: "sg\($0)", screen: makeScreen(sg: $0)) }
if i8TilesEnabled {
	if let kernel = i8TilesKernel { candidates.append(("tiles8", makeScreen(sg: 8, tiles: kernel))) }
	if rows != 104, let kernel = i8TilesUnrolledKernel { candidates.append(("tiles8 unrolled", makeScreen(sg: 8, tiles: kernel))) }
	if rows != 104, let kernel = i8TilesKernel { candidates.append(("tiles4", makeScreen(sg: 4, tiles: kernel))) }
	if rows != 104, let kernel = i8TilesUnrolledKernel { candidates.append(("tiles4 unrolled", makeScreen(sg: 4, tiles: kernel))) }
}
var exactScreens = [(name: String, screen: WideI8)]()
if !inputs.isEmpty {
	for (name, candidate) in candidates {
		let ok = (try? withError { error -> Bool in
			for x in inputs {
				guard let a = wide.screen(x, launch: wide.runScan) else { return false }
				let ra = wide.run(a, sources, seedTokens: nil), rb = candidate.run(x, sources, seedTokens: nil)
				guard ra.count == 3, rb.count == 3 else { return false }
				try error.check()
				guard try Qwen4ExpWideWindows.bitEqual([ra[0], ra[1]], [rb[0], rb[1]]) else { return false }
			}
			return true
		}) ?? false
		if ok { exactScreens.append((name, candidate)) }
	}
}
guard var best = exactScreens.first else {
	if releaseIfEmpty { i8Lock.withLock { if i8Screens.isEmpty { i8Tables = nil } } }
	Qwen4ExpWideWindows.report("plane head wide \(rows) i8", "MISMATCH, off")
	return
}
for challenger in exactScreens.dropFirst() {
	let beats = (try? withError { error -> Bool in
		let r = try Qwen4ExpKernelChoice.preferAlternative(
			"plane head wide \(rows) i8 \(challenger.name) vs \(best.name)", outputs: 2, trials: 12, cutoff: 0.99
		) { alt, i in
			let x = inputs[i % inputs.count]
			let out = (alt ? challenger.screen : best.screen).run(x, sources, seedTokens: nil)
			return out.count == 3 ? [out[0], out[1]] : []
		}
		try error.check()
		return r
	}) ?? false
	if beats { best = challenger }
}
let i8 = best.screen
let faster = (try? withError { error -> Bool in
let r = try Qwen4ExpKernelChoice.preferAlternative(
"plane head wide \(rows) i8 vs fp4", outputs: 2, trials: 12, cutoff: 0.985
) { alt, i in
let x = inputs[i % inputs.count]
let out = alt ? i8.run(x, sources, seedTokens: nil)
	: (wide.screen(x, launch: wide.runScan).map { wide.run($0, sources, seedTokens: nil) } ?? [])
return out.count == 3 ? [out[0], out[1]] : []
}
try error.check()
return r
}) ?? false
// The packed head (+510.9 MB) stays only while some width serves from it.
i8Lock.withLock { if faster { i8Screens[rows] = i8 } else if releaseIfEmpty && i8Screens.isEmpty { i8Tables = nil } }
let sgNote = " \(best.name)"
Qwen4ExpWideWindows.report(
"plane head wide \(rows) i8\(sgNote)", faster ? "bit-exact, used" : "bit-exact, slower, off")
}
}

// MARK: INT8 scan without the head's smallest columns
// `DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_CUT=0`: off. At 104 and 128 positions the products of the INT8 scan above are what it takes. Here the codes hold
// the columns in another order, the 256 below last, and the scan stops before them. Such a block has the codes zero, so what they leave out of
// a row is the row's whole part there, and the limit pays for it as for the rounding of the other blocks:
//   |x . (what the codes leave out)| <= sum over the blocks of |x's block| |the row's rest in the block|.
// The rounding of the head's bf16 lane sums belongs to groups of the stored order: it is charged once for the row, on the block without codes.
// More tiles stay open, and the rescue, which scores them exactly, deals them out over 16 SIMD groups.
extension Qwen4ExpPlaneHead {
private static let i8CutEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_INT8_SCREEN_CUT")
/// Columns of the head whose terms are the smallest on average; they are left to the norm limit.
private static let i8CutColumns: [UInt16] = [
	1, 16, 18, 47, 61, 75, 83, 93, 100, 101, 106, 116, 121, 128, 130, 131, 142, 143, 144, 150, 152, 156, 162, 170,
	172, 189, 194, 212, 231, 235, 236, 240, 250, 263, 265, 269, 284, 289, 306, 322, 324, 336, 338, 341, 348, 362, 376, 401,
	404, 412, 428, 430, 436, 441, 455, 459, 480, 494, 502, 530, 538, 540, 542, 544, 550, 564, 566, 581, 587, 617, 619, 628,
	632, 637, 646, 675, 683, 693, 714, 716, 718, 725, 728, 740, 748, 749, 751, 752, 757, 762, 768, 772, 780, 783, 794, 800,
	806, 815, 818, 821, 834, 835, 863, 871, 874, 877, 901, 923, 932, 936, 939, 948, 959, 979, 980, 981, 991, 1003, 1022, 1054,
	1055, 1065, 1074, 1091, 1094, 1097, 1106, 1108, 1122, 1165, 1171, 1177, 1183, 1192, 1197, 1204, 1210, 1215, 1234, 1236, 1239, 1243, 1251, 1256,
	1275, 1287, 1291, 1299, 1308, 1310, 1314, 1322, 1324, 1325, 1327, 1329, 1335, 1338, 1347, 1355, 1359, 1362, 1368, 1380, 1384, 1385, 1391, 1393,
	1407, 1417, 1420, 1425, 1439, 1442, 1462, 1463, 1472, 1491, 1497, 1503, 1519, 1521, 1545, 1552, 1556, 1558, 1568, 1569, 1580, 1584, 1589, 1600,
	1604, 1608, 1612, 1619, 1637, 1640, 1647, 1654, 1660, 1664, 1673, 1686, 1688, 1699, 1704, 1708, 1718, 1722, 1724, 1746, 1756, 1757, 1768, 1775,
	1777, 1778, 1779, 1785, 1791, 1792, 1801, 1823, 1831, 1846, 1857, 1858, 1859, 1862, 1871, 1872, 1880, 1896, 1900, 1901, 1906, 1914, 1917, 1919,
	1923, 1925, 1935, 1940, 1947, 1950, 1952, 1959, 1981, 1984, 1997, 2001, 2005, 2011, 2013, 2038
]
private static let i8CutOrder: [UInt16] = {
	let last = Set(i8CutColumns)
	return (0 ..< 2048).map { UInt16($0) }.filter { !last.contains($0) } + i8CutColumns
}()
private static let i8CutPackKernel: MLXFast.MLXFastKernel? = Qwen4ExpWideWindows.edited(i8PackSource, [
("const device ushort* src = (const device ushort*)w + row * 768u + block * 96u + lane * 3u;", """
const bool coded = block < 7u;
const device ushort* o = order + block * 256u + lane * 8u;
const device ushort* src = (const device ushort*)w + row * 768u;
"""),
("const ulong bits = ulong(src[0]) | (ulong(src[1]) << 16) | (ulong(src[2]) << 32);\n", ""),
("const uint idx = row * 32u + block * 4u + (lane >> 3u);\n", ""),
("const float s_raw = float(scales[idx]), b_raw = float(biases[idx]);", "const float b_raw = float(biases[row * 32u + lane]);  // the row's 32 groups\nfloat size = 0.0f;"),
("  const uint q = uint(bits >> (6 * i)) & 63u;\n  wx[i] = float(q) * s_raw + b_raw;\n  lmax = metal::max(lmax, metal::abs(wx[i]));", """
  const uint c = o[i], bit = c * 6u, at = bit >> 4u, idx = row * 32u + (c >> 6u);
  const uint two = uint(src[at]) | (uint(src[metal::min(at + 1u, 767u)]) << 16);
  const float s = float(scales[idx]), z = float(biases[idx]), a2 = 63.0f * metal::abs(s) + metal::abs(z);
  wx[i] = float((two >> (bit & 15u)) & 63u) * s + z;
  size += a2 * a2;
  if (coded) lmax = metal::max(lmax, metal::abs(wx[i]));
"""),
("float rest = 0.0f, hi_sq = 0.0f, cc = 0.0f, size = 0.0f;", "float rest = 0.0f, hi_sq = 0.0f, cc = 0.0f;"),
("const float bb = simd_sum(b_raw * b_raw);", "const float bb = coded ? 0.0f : 8.0f * simd_sum(b_raw * b_raw);"),
("const float c = metal::clamp(metal::rint(wx[i] / alpha), -127.0f, 127.0f);", "const float c = coded ? metal::clamp(metal::rint(wx[i] / alpha), -127.0f, 127.0f) : 0.0f;"),
("  const float a2 = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);\n  size += a2 * a2;\n", ""),
]).map {
MLXFast.metalKernel(
name: "qwen4_plane_head_i8_pack_cut", inputNames: ["w", "scales", "biases", "order"],
outputNames: ["w8", "tile_alpha", "rb", "cn"], source: $0, header: headerV3, ensureRowContiguous: true)
}
/// The terms stay in the stored order; codes, norms and scales are those of the blocks in the order of the codes.
private static let i8CutTermsKernel: MLXFast.MLXFastKernel? = i8TermsSource.flatMap { Qwen4ExpWideWindows.edited($0, [
("const float part = simd_sum(dot(va, va) + dot(vb, vb));", """
const device T* line = xsrc + tl * 2048u;
const device ushort* o = order + block * 256u + lane * 8u;
const float4 ca = float4(line[o[0]], line[o[1]], line[o[2]], line[o[3]]);
const float4 cb = float4(line[o[4]], line[o[5]], line[o[6]], line[o[7]]);
const float part = simd_sum(dot(ca, ca) + dot(cb, cb));
"""),
("const float4 a0=va*inv, a1=vb*inv;", "const float4 a0=ca*inv, a1=cb*inv;"),
("const float ld=(lsum-((va.x+va.y+va.z+va.w)+(vb.x+vb.y+vb.z+vb.w)))*inv;\n", ""),
("const float err2=simd_sum(dot(e0,e0)+dot(e1,e1)), ld2=simd_sum(ld*ld);", "float left=simd_sum(dot(e0,e0)+dot(e1,e1));"),
("eps[8u*t+block]=(sqrt(err2)+sqrt(ld2))*(1.f+0x1p-9f)+1.e-7f;", """
 if (block == 7u) { left = 0.0f; for (uint k = 0; k < 8; ++k) left += lost[k] * inv * inv; }
 eps[8u*t+block]=sqrt(left)*(1.f+0x1p-9f)+1.e-7f;
"""),
]) }.map {
MLXFast.metalKernel(
name: "qwen4_plane_terms_i8_cut", inputNames: ["x", "order"], outputNames: ["terms", "scan_x", "meta", "sx", "eps"],
source: $0, header: headerV3, ensureRowContiguous: true)
}
private static let i8CutTilesKernel = i8Tiles(unrolled: false, blocks: 7)
private static let i8CutTilesUnrolledKernel = i8Tiles(unrolled: true, blocks: 7)
private static let i8CutRescueKernel = i8RescueSource
	.flatMap { Qwen4ExpWideWindows.edited($0, [("(k2_rank++ & (TC == 8 ? 3u : 1u)) != k2_sg", "(k2_rank++ & 15u) != k2_sg")]) }
	.map { i8Rescue("qwen4_plane_rescue_i8_parts_16", $0) }
/// Load only, after the other screens: for 104 and 128 rows the shorter scan in place of the INT8 screen that serves, where its tokens and flags equal
/// the FP4 screen's on every probe window and it wins on windows that leave as many tiles open as decoded ones.
private static func prepareI8Cut(_ wides: [Int: Wide], sources: [MLXArray], probes8: [MLXArray], limit: Int) {
let widths = [128, 104].filter { wides[$0] != nil && i8Screen($0) != nil }, pc = (limit + 63) / 64, limTiles = max(Self.tiles, pc * 16)
guard i8CutEnabled, !widths.isEmpty, sources.count == 3, Set(i8CutOrder).count == 2048, i8CutOrder.count == 2048,
let packKernel = i8CutPackKernel, let termsKernel = i8CutTermsKernel, let tilesKernel = i8CutTilesKernel, let rescueKernel = i8CutRescueKernel
else { return }
let order = MLXArray(i8CutOrder)
let tables: [MLXArray]? = (try? withError { error -> [MLXArray]? in
guard Memory.activeMemory + Self.n * 2048 + (16 << 30)
	< min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)) else { return nil }
var t = packKernel(
sources + [order], grid: (32, 32, Self.tiles), threadGroup: (32, 32, 1),
outputShapes: [[Self.n, 2048], [Self.tiles], [Self.tiles, 8], [Self.tiles, 8]],
outputDTypes: [.int8, .float32, .float16, .float16])
guard t.count == 4 else { return nil }
t += i8PartsKernel(
[t[2], t[3]], grid: (16, Self.tiles / 16, 1), threadGroup: (16, 1, 1),
outputShapes: [[Self.tiles / 16, 16]], outputDTypes: [.float16])
try error.check()
try checkedEval(t)
return t.count == 5 ? t : nil
}) ?? nil
guard let tables else { Qwen4ExpWideWindows.report("plane head wide i8 cut", "off: memory or pack"); return }
let scales: [Float] = { var s = [Float](repeating: 1, count: 2048); for c in i8CutColumns { s[Int(c)] = 0.43 }; return s }()
for rows in widths {
guard let wide = wides[rows], let served = i8Screen(rows) else { continue }
let label = "plane head wide \(rows) i8 cut"
let screen = WideI8(
	tables: tables,
	terms: termsKernel.prepare(
		template: [("T", DType.bfloat16)], grid: (256, rows, 1), threadGroup: (256, 1, 1),
		outputShapes: [[rows, 8, 288], [rows, 2048], [rows, 16], [rows, 8], [rows, 8]],
		outputDTypes: [.float32, .int8, .float32, .float32, .float32]),
	scan: tilesKernel.prepare(
		template: [("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("LT", limTiles), ("SG", 8)],
		grid: (256, 1, pc), threadGroup: (256, 1, 1), outputShapes: [[rows / 8, limTiles, 8]], outputDTypes: [.float16]),
	limits: i8LimitsKernel.prepare(
		template: [("LIMIT", limit), ("LT", limTiles), ("PC", pc)], grid: (pc, rows / 8, 1), threadGroup: (128, 1, 1),
		outputShapes: [[rows / 8, pc, 8], [rows / 8, pc, 8]], outputDTypes: [.uint32, .uint16]),
	tail: served.tail,
	rescue: rescueKernel.prepare(
		template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("LT", limTiles), ("PC", pc)],
		grid: (32, 16 * (rows / 8), (pc + 31) / 32), threadGroup: (32, 16, 1),
		outputShapes: [[rows / 8, 41]], outputDTypes: [.uint32], initValue: 0),
	order: order)
let timed = i4TimedWindows(rows: rows, sources: sources, limit: limit, columns: MLXArray(scales)), inputs = i8Windows(probes8, rows: rows)
let exact = !inputs.isEmpty && ((try? withError { error -> Bool in
try checkedEval(timed)
for x in inputs + timed {
guard let a = wide.screen(x, launch: wide.runScan) else { return false }
let want = wide.run(a, sources, seedTokens: nil), got = screen.run(x, sources, seedTokens: nil)
guard want.count == 3, got.count == 3 else { return false }
try error.check()
guard try Qwen4ExpWideWindows.bitEqual([want[0], want[1]], [got[0], got[1]]) else { return false }
}
return true
}) ?? false)
guard exact else { Qwen4ExpWideWindows.report(label, "MISMATCH, off"); continue }
let faster = (try? withError { error -> Bool in
let r = try Qwen4ExpKernelChoice.preferAlternative("\(label) vs i8", outputs: 2, trials: 12, cutoff: 0.985) { alt, i in
let out = (alt ? screen : served).run(timed[i % timed.count], sources, seedTokens: nil)
return out.count == 3 ? [out[0], out[1]] : []
}
try error.check()
return r
}) ?? false
if faster {
var best = screen, bestTag = "sg8"
if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_I8CUT_MULTI_SG") {
let cands: [(String, MLXFast.MLXFastKernel?, Int)] = [("sg4", tilesKernel, 4), ("sg8u", i8CutTilesUnrolledKernel, 8), ("sg4u", i8CutTilesUnrolledKernel, 4)]
for (tag, k, sg) in cands {
guard let k else { continue }
let alt = WideI8(tables: tables, terms: screen.terms, scan: k.prepare(template: [("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("LT", limTiles), ("SG", sg)], grid: (32 * sg, 1, pc), threadGroup: (32 * sg, 1, 1), outputShapes: [[rows / 8, limTiles, 8]], outputDTypes: [.float16]), limits: screen.limits, tail: screen.tail, rescue: screen.rescue, order: order)
let ok = (try? withError { error -> Bool in
for x in inputs.prefix(2) + timed.prefix(1) {
let a = best.run(x, sources, seedTokens: nil), b = alt.run(x, sources, seedTokens: nil)
guard a.count == 3, b.count == 3 else { return false }
try error.check()
guard try Qwen4ExpWideWindows.bitEqual([a[0], a[1]], [b[0], b[1]]) else { return false }
}
let w = try Qwen4ExpKernelChoice.preferAlternative("\(label) \(tag) vs \(bestTag)", outputs: 2, trials: 12, cutoff: 0.985) { useAlt, i in
let out = (useAlt ? alt : best).run(timed[i % timed.count], sources, seedTokens: nil)
return out.count == 3 ? [out[0], out[1]] : []
}
try error.check(); return w
}) ?? false
if ok { best = alt; bestTag = tag }
}
}
i8Lock.withLock { i8Screens[rows] = best }
Qwen4ExpWideWindows.report(label, "bit-exact, used (\(bestTag))")
} else {
Qwen4ExpWideWindows.report(label, "bit-exact, slower, off")
}
}
}
}

// MARK: INT8 x INT4 screen of 24 and 32 positions
// `DARKBLOOM_QWEN4_HEAD_INT4_SCREEN=0`: off. At these widths the INT8 scan above takes the time of reading its codes. Here the head is encoded
// once more, in four bits (+258 MB): one factor for each block of 256 columns of a row. The window's codes, the block sums and the terms of the
// limit are those of the INT8 screen:
//   score = sum over the blocks of (codes x codes) + (what x's codes leave out) . A + x . (what A leaves out) + (rounding of the lane sums) . bias,
// with A the four-bit head. The sums are whole numbers below 2^18, exact in FP32; joining them takes eight fused steps and one product, under
// 2^-19 of |x| |A| in each block. That share, 2^-10 of |x| |W| and 2^-12 of the terms' sizes for the head's own FP32 sums are charged with the
// norm of what the row leaves out, here formed from |A| plus the residual, which is at least |W|. All norms round up.
// Nearly every part of 64 rows holds a row whose limit reaches the bar, so the scan writes the limit of every tile, from the norms of its
// single rows. Several tiles of one group stay open; 16 SIMD groups share their pairs of positions.
// Installed only where tokens and flags equal the FP4 screen's on every probe and the screen wins a load race against the one that serves.
extension Qwen4ExpPlaneHead {
static let i4Enabled = i8Enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_INT4_SCREEN")
private struct WideI4 {
let rows: Int
/// Codes, factors, what each block of a row leaves out, the largest norm of its codes or biases in a tile.
let tables: [MLXArray]
let terms: MLXFast.MLXFastKernel.Launch
let scan: MLXFast.MLXFastKernel.Launch
let seeds: MLXFast.MLXFastKernel.Launch
let rescue: MLXFast.MLXFastKernel.Launch
let merge: MLXFast.MLXFastKernel.Launch
/// Tokens and flags; empty when a launch did not return all its outputs.
func run(_ mixed: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray?) -> [MLXArray] {
guard tables.count == 4, sources.count == 3 else { return [] }
let p = terms([mixed])  // terms, codes, meta, block scales, what the codes and the lane sums leave out
guard p.count == 5 else { return [] }
let r = scan([p[1], p[2]] + tables + [p[3], p[4]])  // limits, seed tiles
guard r.count == 2 else { return [] }
let hint = seedTokens.flatMap { $0.dtype == .int32 && $0.size == rows ? $0.reshaped([rows]) : nil }
guard let bar = seeds([p[0], r[1], Route.normalizedSeeds(hint, rows: rows)] + sources).first,
let state = rescue([p[0], r[0], bar] + sources).first
else { return [] }
let out = merge([state])
return out.count == 2 ? out : []
}
}
nonisolated(unsafe) private static var i4Screens: [Int: WideI4] = [:]
private static func i4Screen(_ width: Int) -> WideI4? { i8Lock.withLock { i4Screens[width] } }
private static let i4PackKernel = MLXFast.metalKernel(
name: "qwen4_plane_head_i4_pack", inputNames: ["w", "scales", "biases"],
outputNames: ["w4", "alpha4", "rb", "cn"], source: """
const uint lane = thread_position_in_threadgroup.x;
const uint block = thread_position_in_threadgroup.y & 7u, sub = thread_position_in_threadgroup.y >> 3u;  // 32 SIMD groups: 4 rows x 8 blocks
const uint tile = threadgroup_position_in_grid.z, row = tile * 4u + sub;
threadgroup float tg_c[32];
const device ushort* src = (const device ushort*)w + row * 768u + block * 96u + lane * 3u;
const ulong bits = ulong(src[0]) | (ulong(src[1]) << 16) | (ulong(src[2]) << 32);
const uint idx = row * 32u + block * 4u + (lane >> 3u);
const float s_raw = float(scales[idx]), b_raw = float(biases[idx]);
float wx[8];
float square = 0.0f;
for (uint i = 0; i < 8; ++i) {
  wx[i] = float(uint(bits >> (6 * i)) & 63u) * s_raw + b_raw;
  square += wx[i] * wx[i];
}
const float rms = metal::sqrt(simd_sum(square) / 256.0f);
// The factor of this row's block: the one of 17 that leaves out least.
float alpha = 1.0f, least = INFINITY;
for (uint z = 0; z < 17u && rms > 0.0f; ++z) {
  const float a = metal::clamp(float(half(rms * (2.0f + 0.125f * float(z)) / 7.0f)), 0x1p-14f, 60000.0f);
  float e = 0.0f;
  for (uint i = 0; i < 8; ++i) { const float d = wx[i] - a * metal::clamp(metal::rint(wx[i] / a), -8.0f, 7.0f); e += d * d; }
  e = simd_sum(e);
  if (e < least) { least = e; alpha = a; }
}
float rest = 0.0f, coded = 0.0f;
uint word = 0u;
for (uint i = 0; i < 8; ++i) {
  const float c = metal::clamp(metal::rint(wx[i] / alpha), -8.0f, 7.0f), ap = alpha * c, d = wx[i] - ap;
  rest += d * d;
  coded += ap * ap;
  word |= (uint(int(c)) & 15u) << (4u * i);
}
*(device uint*)(w4 + row * 1024u + block * 128u + lane * 4u) = word;
const float a2 = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
rest = metal::sqrt(simd_sum(rest));
coded = metal::sqrt(simd_sum(coded));
const float size = metal::sqrt(simd_sum(8.0f * a2 * a2)), bias = metal::sqrt(simd_sum(b_raw * b_raw));  // eight lanes a bias
if (lane == 0u) {
  alpha4[(tile * 8u + block) * 4u + sub] = half(alpha);
  rb[row * 8u + block] = plane_half_up((rest + (coded + rest) * (0x1p-10f + 0x1p-19f) + size * 0x1p-12f) * (1.0f + 0x1p-9f));
  tg_c[sub * 8u + block] = metal::max(coded, bias) * (1.0f + 0x1p-9f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && sub == 0u)
  cn[tile * 8u + block] = plane_half_up(metal::max(metal::max(tg_c[block], tg_c[8u + block]), metal::max(tg_c[16u + block], tg_c[24u + block])));
""",
header: headerV3, ensureRowContiguous: true)
private static let i4ScanSource = """
const uint tg = threadgroup_position_in_grid.z, row0 = tg * 64u;
constexpr auto desc = matmul2d_descriptor(WD, 64, 256, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<SG>> op;
typedef extents<int32_t, 2048, dynamic_extent> wext;
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> X(const_cast<device int8_t*>(scan_x), dextents<int32_t, 2>(2048, WD));
tensor<device int4b_format, wext, tensor_inline> W(const_cast<device uchar*>(w_i4), wext(N_ROWS));
auto mW0 = W.slice(0, int(row0));
auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(mW0), int>();
constexpr uint CAP = (((uint(WD) + 31u) & ~31u) * 2u) / uint(SG);  // SG SGs x 32 lanes over a padded WD x 64 tile
constexpr uint C = CAP / 4u;
const uint tid = thread_position_in_threadgroup.x;
// Four neighbouring rows of one tile for one window position sit together in a lane. Checked below: if not, the part opens every tile.
float4 accf[C];
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) accf[c] = 0.0f;
for (int b = 0; b < 8; ++b) {
  auto xb = X.slice(b * 256, 0);
  auto wb = W.slice(b * 256, int(row0));
  auto part = op.template get_destination_cooperative_tensor<decltype(xb), decltype(wb), int>();
  op.run(xb, wb, part);
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < uint16_t(C); ++c) {
    if (4 * c + 3 < part.get_capacity() && part.is_valid_element(4 * c)) {
      const auto p = part.get_multidimensional_index(4 * c);
      const uint m = min(uint(p[1]), uint(WD - 1)), tile = tg * 16u + ((uint(p[0]) & 63u) >> 2u);
      const float4 sums = float4(int4(part[4 * c], part[4 * c + 1], part[4 * c + 2], part[4 * c + 3]));
      accf[c] = fma(sums, sx[m * 8u + uint(b)] * float4(((const device half4*)alpha)[tile * 8u + uint(b)]), accf[c]);
    }
  }
}
threadgroup atomic_uint tg_row[WD], tg_bad[1];
if (tid < uint(WD)) atomic_store_explicit(&tg_row[tid], 0u, memory_order_relaxed);
if (tid == 0u) atomic_store_explicit(&tg_bad[0], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
bool placed = (uint(acc.get_capacity()) & 3u) == 0u;
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) {
  if (4 * c + 3 < acc.get_capacity()) {
    const bool own = acc.is_valid_element(4 * c);
    const auto p = acc.get_multidimensional_index(4 * c);
    const uint n = uint(p[0]), m = uint(p[1]), tile = (row0 + n) >> 2u;
    placed = placed && (!own || (n & 3u) == 0u);
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 1; j < 4; ++j) {
      const auto o = acc.get_multidimensional_index(4 * c + j);
      placed = placed && acc.is_valid_element(4 * c + j) == own && (!own || (uint(o[0]) == n + j && uint(o[1]) == m));
    }
    if (own && m < uint(WD) && tile * 4u < uint(LIMIT)) {
      const device float4* mt = (const device float4*)(meta + m * 16u);
      const device float4* et = (const device float4*)(eps + m * 8u);
      const device half4* tc = (const device half4*)(cn + tile * 8u);
      const float norm_t = meta[m * 16u + 8u], coded = dot(float4(tc[0]), et[0]) + dot(float4(tc[1]), et[1]);
      uint most = 0u, likely = 0u;
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < 4u; ++r) {
        const float v = accf[c][r];
        const device half4* rr = (const device half4*)(rb + (tile * 4u + r) * 8u);
        const float err = 0x1p-19f + metal::abs(v) * 0x1p-20f + (dot(float4(rr[0]), mt[0]) + dot(float4(rr[1]), mt[1]) + coded) * (1.0f + 0x1p-18f);
        const bool fine = isfinite(norm_t) && isfinite(v);
        most = metal::max(most, fine ? plane_key(bfloat((v + err) * norm_t)) : 0xffffu);
        likely = metal::max(likely, fine ? plane_key(bfloat(v * norm_t)) : 0u);
      }
      limits[((m >> 3u) * uint(LT) + tile) * 8u + (m & 7u)] = ushort(most);
      atomic_fetch_max_explicit(&tg_row[m], (likely << 16) | (65535u - tile), memory_order_relaxed);
    }
  }
}
for (uint16_t j = uint16_t(CAP); j < acc.get_capacity(); ++j) placed = placed && !acc.is_valid_element(j);
if (!placed) atomic_store_explicit(&tg_bad[0], 1u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
if (atomic_load_explicit(&tg_bad[0], memory_order_relaxed) != 0u) {
  for (uint z = tid; z < uint(WD) * 16u; z += uint(SG) * 32u) {
    const uint t = z >> 4u, tile = tg * 16u + (z & 15u);
    if (tile * 4u < uint(LIMIT)) limits[((t >> 3u) * uint(LT) + tile) * 8u + (t & 7u)] = 0xffffu;
  }
}
if (tid < uint(WD)) {
  const uint t = tid, word = atomic_load_explicit(&tg_row[t], memory_order_relaxed);
  part_best[((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u)] = word != 0u ? word : 65535u - tg * 16u;  // never a tile past the end
}
"""
private static let i4ScanKernel: MLXFast.MLXFastKernel? = readFirst(i4ScanSource, codes: "w_i4", rowBytes: 1024).map {
MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_i4", inputNames: ["scan_x", "meta", "w_i4", "alpha", "rb", "cn", "sx", "eps"],
outputNames: ["limits", "part_best"], source: $0, header: headerPair8NAX, ensureRowContiguous: true)
}
private static let i4ScanUnrolledKernel: MLXFast.MLXFastKernel? = readFirst(
	i4ScanSource.replacingOccurrences(of: "for (int b = 0; b < 8; ++b) {", with: "_Pragma(\"clang loop unroll(full)\")\nfor (int b = 0; b < 8; ++b) {"),
	codes: "w_i4", rowBytes: 1024
).map {
MLXFast.metalKernel(
name: "qwen4_plane_head_scan_wide_i4_unrolled", inputNames: ["scan_x", "meta", "w_i4", "alpha", "rb", "cn", "sx", "eps"],
outputNames: ["limits", "part_best"], source: $0, header: headerPair8NAX, ensureRowContiguous: true)
}
/// The paired rescue, its pairs of positions dealt out over 16 SIMD groups. nil when that text has changed.
private static let i4RescueKernel: MLXFast.MLXFastKernel? = Qwen4ExpWideWindows.edited(widePairRescueBody, [
("  if ((k2_rank++ & (TC == 8 ? 3u : 1u)) != k2_sg) continue;\n", ""),
("  while (mask != 0u) {\n", """
  while (mask != 0u) {
    if ((k2_rank++ & 15u) != k2_sg) {
      mask &= mask - 1u;
      mask &= mask - 1u;
      continue;
    }

"""),
]).map {
MLXFast.metalKernel(
name: "qwen4_plane_rescue_pairs_16", inputNames: ["all_terms", "bounds", "bars", "w", "scales", "biases"],
outputNames: ["states"], source: """
const uint plane = threadgroup_position_in_grid.y;
auto terms = all_terms + plane * 8u * 8u * 288u;
auto limits = bounds + plane * 8u * uint(LT);
auto seeds = bars + plane * 8u;
auto state = states + plane * 41u;

""" + $0, header: headerV3 + widePairRescueHeader + "\n", ensureRowContiguous: true, atomicOutputs: true)
}
/// Packs the four-bit head once; it stays only with the widths that serve from it.
private static func prepareI4(_ wides: [Int: Wide], sources: [MLXArray], probes8: [MLXArray], limit: Int) {
let widths = (Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_INT4_WIDE") ? [24, 32, 104, 128] : [24, 32]).filter { wides[$0] != nil }
guard i4Enabled, !widths.isEmpty, sources.count == 3, Self.tiles % 16 == 0, (limit + 63) / 64 <= Self.tiles / 16 else { return }
let tables: [MLXArray]? = (try? withError { error -> [MLXArray]? in
guard Memory.activeMemory + Self.n * 1024 + (16 << 30)
	< min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)) else { return nil }
let t = i4PackKernel(
sources, grid: (32, 32, Self.tiles), threadGroup: (32, 32, 1),
outputShapes: [[Self.n, 1024], [Self.tiles, 8, 4], [Self.n, 8], [Self.tiles, 8]],
outputDTypes: [.uint8, .float16, .float16, .float16])
try error.check()
try checkedEval(t)
return t.count == 4 ? t : nil
}) ?? nil
guard let tables else { Qwen4ExpWideWindows.report("plane head wide i4", "off: memory or pack"); return }
for rows in widths {
if let wide = wides[rows] { installI4(wide, tables: tables, rows: rows, sources: sources, probes8: probes8, limit: limit) }
}
}
/// Windows for the race alone: every position leans to a head row of its own and has the norm of a decoded row. As many tiles stay open as in
/// decoded windows; the probes above, made for the comparison, keep tens of thousands open at their weakest positions.
private static func i4TimedWindows(rows: Int, sources: [MLXArray], limit: Int, columns: MLXArray? = nil) -> [MLXArray] {
let score: Float = 0.26, norm: Float = 115  // the head row's score for a window row of length one, and that row's length
func unit(_ v: MLXArray) -> MLXArray { v / sqrt(sum(v * v, axis: -1, keepDims: true)) }
return (0 ..< 3).map { g in
let at = MLXArray((0 ..< rows).map { Int32((g * 104_729 + $0 * 7_919 + 13) % limit) })
let row = dequantized(sources[0][at], scales: sources[1][at], biases: sources[2][at], groupSize: 64, bits: 6).asType(.float32)
let share = minimum(score / sqrt(sum(row * row, axis: -1, keepDims: true)), 0.7)
let noise = unit(MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(0x504C_5100 + g))))
let mix = unit(row) * share + noise * sqrt(1 - share * share)
return ((columns.map { unit(mix * $0) } ?? mix) * norm).asType(.bfloat16).reshaped([1, rows, 2048])
}
}
private static func installI4(
	_ wide: Wide, tables: [MLXArray], rows: Int, sources: [MLXArray], probes8: [MLXArray], limit: Int
) {
guard let i8TermsKernel, let i4ScanKernel, let i4RescueKernel else { return }
let label = "plane head wide \(rows) i4"
let pc = (limit + 63) / 64, limTiles = max(Self.tiles, pc * 16), planes = rows / 8
let termsLaunch = i8TermsKernel.prepare(
		template: [("T", DType.bfloat16)], grid: (256, rows, 1), threadGroup: (256, 1, 1),
		outputShapes: [[rows, 8, 288], [rows, 2048], [rows, 16], [rows, 8], [rows, 8]],
		outputDTypes: [.float32, .int8, .float32, .float32, .float32])
	let seedsLaunch = wideSeedsRescueLaunches(rows: rows, limit: limit, pc: pc, limTiles: limTiles, grouped: true).seeds
	let rescueLaunch = i4RescueKernel.prepare(
		template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("LT", limTiles)],
		grid: (32, 16 * planes, (limit + 127) / 128), threadGroup: (32, 16, 1),
		outputShapes: [[planes, 41]], outputDTypes: [.uint32], initValue: 0)
	func makeI4(sg: Int, unrolled: Bool) -> WideI4? {
		guard let k = unrolled ? i4ScanUnrolledKernel : i4ScanKernel else { return nil }
		return WideI4(
			rows: rows, tables: tables, terms: termsLaunch,
			scan: k.prepare(
		template: [("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("LT", limTiles), ("PC", pc), ("SG", sg)],
		grid: (32 * sg, 1, pc), threadGroup: (32 * sg, 1, 1),
		outputShapes: [[planes, limTiles, 8], [planes, pc, 8]], outputDTypes: [.uint16, .uint32]),
	seeds: seedsLaunch, rescue: rescueLaunch, merge: wide.merge)
}
let raceI4 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_INT4_RACE")
let specs: [(sg: Int, unrolled: Bool)] = rows <= 32
? (raceI4 ? [(2, false), (2, true), (4, false), (4, true)] : [(2, false)])
: [(4, false), (4, true), (8, false), (8, true)]
let inputs = i8Windows(probes8, rows: rows), i8 = i8Screen(rows)
let served = { (x: MLXArray) -> [MLXArray] in
let out = i8.map { $0.run(x, sources, seedTokens: nil) }
	?? wide.screen(x, launch: wide.runScan).map { wide.run($0, sources, seedTokens: nil) } ?? []
return out.count == 3 ? [out[0], out[1]] : []
}
var exactI4 = [(tag: String, screen: WideI4)]()
if !inputs.isEmpty {
	for spec in specs {
		guard let cand = makeI4(sg: spec.sg, unrolled: spec.unrolled) else { continue }
		let ok = (try? withError { error -> Bool in
for x in inputs {
guard let a = wide.screen(x, launch: wide.runScan) else { return false }
let want = wide.run(a, sources, seedTokens: nil), got = cand.run(x, sources, seedTokens: nil)
guard want.count == 3, got.count == 2 else { return false }
try error.check()
guard try Qwen4ExpWideWindows.bitEqual([want[0], want[1]], got) else { return false }
}
return true
}) ?? false
if ok { exactI4.append(("sg\(spec.sg)\(spec.unrolled ? "u" : "")", cand)) }
}
}
guard var best = exactI4.first else { Qwen4ExpWideWindows.report(label, "MISMATCH, off"); return }
let timed = i4TimedWindows(rows: rows, sources: sources, limit: limit)
_ = try? checkedEval(timed)
for challenger in exactI4.dropFirst() {
	let beats = (try? withError { error -> Bool in
		let r = try Qwen4ExpKernelChoice.preferAlternative(
			"\(label) \(challenger.tag) vs \(best.tag)", outputs: 2, trials: 12, cutoff: 0.99
		) { alt, i in
			let x = timed[i % timed.count]
			return (alt ? challenger.screen : best.screen).run(x, sources, seedTokens: nil)
		}
		try error.check()
		return r
	}) ?? false
	if beats { best = challenger }
}
let screen = best.screen
let faster = (try? withError { error -> Bool in
try checkedEval(timed)
let r = try Qwen4ExpKernelChoice.preferAlternative(
"\(label)\(best.tag == "sg2" ? "" : " " + best.tag) vs \(i8 != nil ? "i8" : "fp4")", outputs: 2, trials: 12, cutoff: 0.985
) { alt, i in
let x = timed[i % timed.count]
return alt ? screen.run(x, sources, seedTokens: nil) : served(x)
}
try error.check()
return r
}) ?? false
if faster {
i8Lock.withLock { i4Screens[rows] = screen }
i8Drop(rows)
}
Qwen4ExpWideWindows.report("\(label) \(best.tag)", faster ? "bit-exact, used" : "bit-exact, slower, off")
}
}

// MARK: Turned screen of 104 and 128 positions
// `DARKBLOOM_QWEN4_HEAD_TURNED=0`: off. The matrix unit sets the pace of the INT8 screen at these widths, so this one multiplies fewer columns.
// The window is turned into a basis that gathers most of its norm in the first columns (from weights only, as for `Qwen4ExpSplitHead`), and so is
// the head at load. The scan takes 1,536 of the 2,048 turned columns; Cauchy-Schwarz bounds what the last 512 can add, in four blocks. A row whose
// limit reaches the bar of its position goes to a list with its value so far. The second step adds the missing columns to the listed rows, 128 at
// a time, tests the limit after each and scores the tiles that remain with the head's own arithmetic. The bar is the draft's own exact score. A
// position without a draft, or with an unlikely one, has all its rows kept in a table (eight positions at most, the others list theirs); once the
// scan is through, its bar is the exact score of the best tile the scan saw. If the list overflows, the second step takes all columns of all rows.
//
// With x the window row over its norm, m the mean of the head's rows and w' = w - m, what is stored is exact by definition:
//   A   the turned basis: whole numbers times one power of two a row
//   C   the turned head: whole numbers times two factors a row (alpha), for its first 32 columns and for the rest
//   e = w' - alpha C A, measured at load.  xc = the two INT8 codes of x, what they leave out is measured for every row
// so that  w.x = m.x + alpha C (A xc) + e.x + (w' - e).(x - xc).
// A xc is a sum of whole-number products, joined in FP32. The scan codes its first 1,536 values once more (INT8, one factor for 256) and measures
// what that leaves out. `size` is the largest of |alpha C|, |w'| + |e| and the norm of the row's biases, one for each lane. Then
//   |w.x - m.x - alpha C yc| <= |e| + size (|x - xc| + |y - yc|) + sum over the four blocks of |alpha C| |y|.
// The head adds each lane's inputs in bf16 before a bias is applied: measured for every row, charged against `size`. Its own FP32 sums take
// 2^-12 of the terms' sizes, the FP32 steps here less than 2^-12 of `size` (2^-13 for the turn while the basis' norm is below 64, checked at load,
// 2^-17 for the last columns' sums). All stored norms round up.
extension Qwen4ExpPlaneHead {
static let turnedEnabled = i8Enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_TURNED")
/// Places in the list, positions the table takes.
private static let turnedPlaces = 1 << 18, turnedSlots = 8
private struct Turned {
let rows: Int
/// Mean of the head's rows, the basis and its factors, the turned head, its factors, its norms by tile.
let mean, basis, rho, codes, alpha, norms: MLXArray
let terms, turn, lead, scan, bar, refine, merge: MLXFast.MLXFastKernel.Launch
/// Tokens and flags, then the state, in word 40 the number of listed rows (from 2^31: the results lay in an unexpected order); empty when a launch did not return all its outputs.
func run(_ mixed: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray?) -> [MLXArray] {
guard sources.count == 3 else { return [] }
let hint = seedTokens.flatMap { $0.dtype == .int32 && $0.size == rows ? $0.reshaped([rows]) : nil }
let p = terms([mixed, mean, Route.normalizedSeeds(hint, rows: rows)] + sources)  // terms, codes, their factors, norm and what is left out, drafts' scores
guard p.count == 5, let y = turn([p[1], p[2], basis, rho]).first,
case let q = lead([y, p[3], p[4]]), q.count == 3,  // codes, last columns, limits' terms
let open = scan([q[0], q[2], codes, alpha, norms]).first,
case let b = bar([open, p[4], q[2], p[3], p[0]] + sources), b.count == 2,
let state = refine([open, q[2], b[0], b[1], q[0], q[1], codes, alpha, norms, p[0]] + sources).first
else { return [] }
let out = merge([state])
return out.count == 2 ? [out[0], out[1], state] : []
}
}
nonisolated(unsafe) private static var turnedScreens: [Int: Turned] = [:]
private static func turnedScreen(_ width: Int) -> Turned? { i8Lock.withLock { turnedScreens[width] } }
private static let turnedTermsSource = """
const uint t = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
const uint at = block * 256u + lane * 8u;
threadgroup float parts[8], lost[8], mids[8], rest[8], inverse[2];
const device T* v = x + t * 2048u + at;
const device float4* mv = (const device float4*)(mean + at);
device float* p = terms + (t * 8u + block) * 288u;
const float4 va = float4(v[0], v[1], v[2], v[3]), vb = float4(v[4], v[5], v[6], v[7]);
((device float4*)p)[2u * lane] = va;
((device float4*)p)[2u * lane + 1u] = vb;
const float lsum = plane_lane_sum(v);
p[256u + lane] = lsum;
const float off = lsum - ((va.x + va.y + va.z + va.w) + (vb.x + vb.y + vb.z + vb.w));
const float part = simd_sum(dot(va, va) + dot(vb, vb)), gone = simd_sum(off * off), mid = simd_sum(dot(va, mv[0]) + dot(vb, mv[1]));
if (lane == 0u) { parts[block] = part; lost[block] = gone; mids[block] = mid; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && block == 0u) {
  float total = 0.0f, missed = 0.0f, dotted = 0.0f;
  for (uint k = 0; k < 8u; ++k) { total += parts[k]; missed += lost[k]; dotted += mids[k]; }
  const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
  const bool ok = isfinite(norm) && norm < 1.0e15f && total >= 0x1p-60f;
  const float inv = ok ? 1.0f / norm : 0.0f;
  inverse[0] = inv;
  inverse[1] = metal::sqrt(missed) * inv;
  meta[t * 4u] = ok ? norm : INFINITY;
  meta[t * 4u + 1u] = ok ? dotted * inv : 0.0f;
  meta[t * 4u + 3u] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float4 a0 = va * inverse[0], a1 = vb * inverse[0];
const float4 big = metal::max(metal::abs(a0), metal::abs(a1));
const float top = simd_max(metal::max(metal::max(big.x, big.y), metal::max(big.z, big.w)));
const bool some = isfinite(top) && top > 0.0f && inverse[0] > 0.0f;
const float sig = some ? top / 127.0f : 1.0f, fine = sig / 254.0f;
const float4 q0 = some ? metal::clamp(metal::rint(a0 / sig), -127.0f, 127.0f) : float4(0.0f), q1 = some ? metal::clamp(metal::rint(a1 / sig), -127.0f, 127.0f) : float4(0.0f);
const float4 r0 = a0 - sig * q0, r1 = a1 - sig * q1;
const float4 s0 = some ? metal::clamp(metal::rint(r0 / fine), -127.0f, 127.0f) : float4(0.0f), s1 = some ? metal::clamp(metal::rint(r1 / fine), -127.0f, 127.0f) : float4(0.0f);
device char4* first = (device char4*)(codes + t * 2048u + at), * second = (device char4*)(codes + (uint(WD) + t) * 2048u + at);
first[0] = char4(q0); first[1] = char4(q1);
second[0] = char4(s0); second[1] = char4(s1);
const float4 e0 = r0 - fine * s0, e1 = r1 - fine * s1;
const float left = simd_sum(dot(e0, e0) + dot(e1, e1));
if (lane == 0u) { sx[t * 8u + block] = sig; rest[block] = left; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0u && block == 0u) {
  float total = 0.0f;
  for (uint k = 0; k < 8u; ++k) total += rest[k];
  meta[t * 4u + 2u] = (metal::sqrt(total) + inverse[1]) * (1.0f + 0x1p-9f) + 1.0e-7f;
}
threadgroup_barrier(mem_flags::mem_device);
if (block != 0u) return;
const int id = hints[t];
uint key = 0u;
if (id >= 0 && id < LIMIT) {
  const T score = T(plane_exact_row_raw<T>(w, scales, biases, terms, uint(id), t, lane));
  if (plane_finite(score)) key = plane_key(score);
}
if (lane == 0u) bars[t] = key;
"""
/// The products of the window's codes and the basis. A layout other than the expected one writes infinity: the position is then scored whole.
private static let turnedTurnSource = """
const uint row0 = threadgroup_position_in_grid.z * uint(RB);
constexpr auto desc = matmul2d_descriptor(WD, RB, 256, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<SG>> op;
typedef extents<int32_t, 2048, dynamic_extent> wext;
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> X(const_cast<device int8_t*>(codes), dextents<int32_t, 2>(2048, 2 * WD));
tensor<device int8_t, wext, tensor_inline> W(const_cast<device int8_t*>(basis), wext(2048));
auto mX0 = X.slice(0, 0);
auto mW0 = W.slice(0, int(row0));
auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), int>();
constexpr uint CAP = ((uint(WD) + 31u) & ~31u) * uint(RB) / (32u * uint(SG)), C = CAP / 4u;
float4 accf[C];
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) accf[c] = 0.0f;
for (int b = 0; b < 16; ++b) {
  auto xb = X.slice((b >> 1) * 256, (b & 1) * WD);
  auto wb = W.slice((b >> 1) * 256, int(row0));
  auto part = op.template get_destination_cooperative_tensor<decltype(xb), decltype(wb), int>();
  op.run(xb, wb, part);
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < uint16_t(C); ++c) {
    if (4 * c + 3 < part.get_capacity() && part.is_valid_element(4 * c)) {
      const uint m = uint(part.get_multidimensional_index(4 * c)[1]);
      const float s = sx[min(m, uint(WD - 1)) * 8u + uint(b >> 1)] * ((b & 1) == 0 ? 1.0f : 1.0f / 254.0f);
      accf[c] = fma(float4(int4(part[4 * c], part[4 * c + 1], part[4 * c + 2], part[4 * c + 3])), s, accf[c]);
    }
  }
}
const bool placed = (uint(acc.get_capacity()) & 3u) == 0u && uint(acc.get_capacity()) <= CAP;
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) {
  if (4 * c + 3 < acc.get_capacity() && acc.is_valid_element(4 * c)) {
    const auto p = acc.get_multidimensional_index(4 * c);
    const uint n = uint(p[0]), m = uint(p[1]);
    bool here = placed && (n & 3u) == 0u && n < uint(RB);
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 1; j < 4; ++j) {
      const auto o = acc.get_multidimensional_index(4 * c + j);
      here = here && uint(o[0]) == n + j && uint(o[1]) == m;
    }
    if (m < uint(WD)) {
      const uint row = row0 + (n & (uint(RB) - 4u));
      *(device float4*)(y + m * 2048u + row) = here ? accf[c] * *(const device float4*)(rho + row) : float4(INFINITY);
    }
  }
}
"""
/// Codes of the turned window, its last columns, the terms of the limits.
/// `pv`, 24 a position: 0 the codes' factor in the first 32 columns, 1-8 by 256 columns, 9 the bar over the norm without the mean's share, 10 what
/// is kept of the position (0 nothing, 1 its best tile, from 2 a column of the table too), 11 and 16 what `size` is multiplied by in the scan (with
/// what the halves of the last columns leave out) and over all columns, 12-15 the norms of the last columns by 128, 17 one when the row is usable.
private static let turnedLeadSource = """
const uint t = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
threadgroup float left[8], edge[4], good[8], fell[2];
const device float4* r = (const device float4*)(y + t * 2048u + block * 256u + lane * 8u);
device float* pt = pv + t * 24u;
const float4 a0 = r[0], a1 = r[1];
const bool whole = simd_and(all(isfinite(a0)) && all(isfinite(a1)) ? 1u : 0u) != 0u, first = block == 0u && lane < 4u;
const float4 big = metal::max(metal::abs(a0), metal::abs(a1));
const float most = metal::max(metal::max(big.x, big.y), metal::max(big.z, big.w)), ahead = simd_max(first ? most : 0.0f), behind = simd_max(first ? 0.0f : most);
const float top = first ? ahead : behind;
const bool some = whole && top > 0.0f;
const float sig = some ? top / 127.0f : 1.0f;
const float4 q0 = some ? metal::clamp(metal::rint(a0 / sig), -127.0f, 127.0f) : float4(0.0f), q1 = some ? metal::clamp(metal::rint(a1 / sig), -127.0f, 127.0f) : float4(0.0f);
device char4* to = (device char4*)(yc + t * 2048u + block * 256u + lane * 8u);
to[0] = char4(q0); to[1] = char4(q1);
const float4 e0 = a0 - sig * q0, e1 = a1 - sig * q1;
const float gone = simd_sum(dot(e0, e0) + dot(e1, e1));
if (lane == 31u) pt[1u + block] = sig;
if (lane == 0u) { good[block] = whole ? 1.0f : 0.0f; left[block] = gone; if (block == 0u) pt[0] = sig; }
if (block >= 6u) {
  device half4* rest = (device half4*)(yr + t * 512u + (block - 6u) * 256u + lane * 8u);
  const half4 h0 = half4(a0), h1 = half4(a1);
  rest[0] = h0; rest[1] = h1;
  const float4 d0 = a0 - float4(h0), d1 = a1 - float4(h1);
  const float square = dot(a0, a0) + dot(a1, a1), low = simd_sum(lane < 16u ? square : 0.0f), high = simd_sum(lane < 16u ? 0.0f : square), off = simd_sum(dot(d0, d0) + dot(d1, d1));
  if (lane == 0u) { edge[(block - 6u) * 2u] = low; edge[(block - 6u) * 2u + 1u] = high; fell[block - 6u] = off; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (block != 0u) return;
// A row of the head rounds to the bar or above it only when its FP32 score is above the bf16 value before the bar.
// Who needs more than the draft's score: 2 without a likely draft, 1 with a doubtful one. Columns of the table go to the former first.
uint firsts = 0u, seconds = 0u, all2 = 0u, own = 0u;
for (uint k = lane; k < uint(WD); k += 32u) {
  const float norm = meta[k * 4u], before = bars[k] > 0u ? v4_value(bars[k] - 1u) / norm : -INFINITY;
  const uint need = !isfinite(norm) ? 0u : (!(before >= 0.10f) ? 2u : (before < 0.17f ? 1u : 0u));
  all2 += need == 2u ? 1u : 0u;
  if (k < t) { firsts += need == 2u ? 1u : 0u; seconds += need == 1u ? 1u : 0u; }
  if (k == t) own = need;
}
firsts = simd_sum(firsts); seconds = simd_sum(seconds); all2 = simd_sum(all2); own = simd_max(own);
if (lane == 0u) {
  const float norm = meta[t * 4u], mid = meta[t * 4u + 1u];
  bool usable = isfinite(norm) && isfinite(mid);
  float total = fell[0] + fell[1], late = 0.0f;
  for (uint k = 0; k < 8u; ++k) { usable = usable && good[k] != 0.0f; if (k < 6u) total += left[k]; else late += left[k]; }
  for (uint k = 0; k < 4u; ++k) usable = usable && isfinite(edge[k]);
  const uint slot = own == 2u ? firsts : all2 + seconds;
  pt[9] = usable ? turn_bar(bars[t], norm, mid) : INFINITY;
  pt[10] = !usable || own == 0u ? 0.0f : (slot < uint(SLOTS) ? float(2u + slot) : 1.0f);
  pt[11] = usable ? meta[t * 4u + 2u] + metal::sqrt(total) * (1.0f + 0x1p-9f) + 1.0e-7f : 0.0f;
  for (uint k = 0; k < 4u; ++k) pt[12u + k] = usable ? metal::sqrt(edge[k]) * (1.0f + 0x1p-9f) + 1.0e-7f : 0.0f;
  pt[16] = usable ? meta[t * 4u + 2u] + metal::sqrt(total + late) * (1.0f + 0x1p-9f) + 1.0e-7f : 0.0f;
  pt[17] = usable ? 1.0f : 0.0f;
}
"""
/// `open`: places asked for, one when the layout is not the expected one, then from 2 the best tile of the positions that keep one; from 256 two
/// words a place: the row and the position, then its limit without the last columns; behind the places the table, four halves a tile.
private static let turnedKeys = """
// The least a limit must reach for a bar: over the norm, without the mean's share.
inline float turn_bar(uint key, float norm, float mid) {
  if (key == 0u) return -INFINITY;
  const float before = v4_value(key - 1u) / norm;
  return before - metal::abs(before) * 0x1p-21f - metal::abs(mid) * 0x1p-21f - mid;
}
// An estimate as an ordered half, the tile below it.
inline uint turn_word(float v, uint tile) {
  const ushort u = as_type<ushort>(half(v));
  return (uint((u >> 15u) != 0u ? ushort(~u) : ushort(u | 0x8000u)) << 16u) | (65535u - tile);
}

"""
/// The products of 64 head rows and the turned window, for the scan and for the long list. 104 positions go as 96 and 8 in one threadgroup: the
/// matrix unit would form them as 128. Where each result sits is the library's choice: looked up once, the same in every product or `placed` falls.
private static let turnedProductHeader = """
#define TURN_OPS \\
  constexpr int WM = WD == 104 ? 96 : WD, WR = WD - WM, WX = WR > 0 ? WR : 8; \\
  constexpr auto dm = matmul2d_descriptor(WM, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply); \\
  constexpr auto dm0 = matmul2d_descriptor(WM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply); \\
  constexpr auto dm1 = matmul2d_descriptor(WM, 64, 224, false, true, false, matmul2d_descriptor::mode::multiply); \\
  constexpr auto dr = matmul2d_descriptor(WX, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply); \\
  constexpr auto dr0 = matmul2d_descriptor(WX, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply); \\
  constexpr auto dr1 = matmul2d_descriptor(WX, 64, 224, false, true, false, matmul2d_descriptor::mode::multiply); \\
  matmul2d<dm, execution_simdgroups<SG>> om; matmul2d<dm0, execution_simdgroups<SG>> om0; matmul2d<dm1, execution_simdgroups<SG>> om1; \\
  matmul2d<dr, execution_simdgroups<SG>> orr; matmul2d<dr0, execution_simdgroups<SG>> or0; matmul2d<dr1, execution_simdgroups<SG>> or1; \\
  typedef extents<int32_t, 2048, dynamic_extent> wext; \\
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> X(const_cast<device int8_t*>(yc), dextents<int32_t, 2>(2048, WD)); \\
  tensor<device int8_t, wext, tensor_inline> W(const_cast<device int8_t*>(w8), wext(N_ROWS)); \\
  constexpr uint CM = ((uint(WM) + 31u) & ~31u) / (2u * uint(SG)), CR = WR > 0 ? ((uint(WX) + 31u) & ~31u) / (2u * uint(SG)) : 0u, C = CM + CR;
#define TURN_SPOT(OP, COL, ROW, AT, COUNT) { \\
  auto xb = X.slice(COL, ROW); auto wb = W.slice(COL, 0); \\
  auto part = OP.template get_destination_cooperative_tensor<decltype(xb), decltype(wb), int>(); \\
  _Pragma("clang loop unroll(full)") \\
  for (uint16_t c = 0; c < uint16_t(COUNT); ++c) { \\
    spot[(AT) + c] = 0xffffffffu; \\
    if (4 * c + 3 < part.get_capacity() && part.is_valid_element(4 * c)) { \\
      const auto p = part.get_multidimensional_index(4 * c); \\
      spot[(AT) + c] = uint(p[0]) | ((uint(p[1]) + uint(ROW)) << 16u); \\
    } \\
  } }
#define TURN_PLACE(OP, COL, ROW, AT, COUNT) { \\
  auto xb = X.slice(COL, ROW); auto wb = W.slice(COL, 0); \\
  auto part = OP.template get_destination_cooperative_tensor<decltype(xb), decltype(wb), int>(); \\
  placed = placed && uint(part.get_capacity()) == 4u * (COUNT); \\
  _Pragma("clang loop unroll(full)") \\
  for (uint16_t c = 0; c < uint16_t(COUNT); ++c) { \\
    uint at = 0xffffffffu; \\
    if (4 * c + 3 < part.get_capacity() && part.is_valid_element(4 * c)) { \\
      const auto p = part.get_multidimensional_index(4 * c); \\
      at = uint(p[0]) | ((uint(p[1]) + uint(ROW)) << 16u); \\
      placed = placed && (uint(p[0]) & 3u) == 0u && uint(p[0]) < 64u; \\
      _Pragma("clang loop unroll(full)") \\
      for (uint16_t j = 1; j < 4; ++j) { const auto o = part.get_multidimensional_index(4 * c + j); placed = placed && (uint(o[0]) | ((uint(o[1]) + uint(ROW)) << 16u)) == at + j; } \\
    } \\
    placed = placed && spot[(AT) + c] == at; \\
  } }
#define TURN_RUN(OP, COL, ROW, AT, COUNT, FACTOR, SUMS) { \\
  auto xb = X.slice(COL, ROW); auto wb = W.slice(COL, int(row0)); \\
  auto part = OP.template get_destination_cooperative_tensor<decltype(xb), decltype(wb), int>(); \\
  OP.run(xb, wb, part); \\
  _Pragma("clang loop unroll(full)") \\
  for (uint16_t c = 0; c < uint16_t(COUNT); ++c) \\
    if (4 * c + 3 < part.get_capacity() && part.is_valid_element(4 * c)) \\
      SUMS[(AT) + c] = fma(float4(int4(part[4 * c], part[4 * c + 1], part[4 * c + 2], part[4 * c + 3])), pv[min(spot[(AT) + c] >> 16u, uint(WD - 1)) * 24u + (FACTOR)], SUMS[(AT) + c]); }
// As in the INT8 screen, the lanes read each block's codes side by side first. `seat`: the kernel's body names the thread's position, since MLX only
// declares what it finds there.
// The first 32 columns are joined at once in units of the rows' second factor: a second set of sums would cost registers in every other block.
#define TURN_PRODUCTS(BLOCKS) \\
  for (int b = 0; b < (BLOCKS); ++b) { \\
    for (uint i = seat; i < 1024u; i += uint(SG) * 32u) \\
      seen ^= *(const device uint4*)((const device uchar*)w8 + (row0 + i / 16u) * 2048u + uint(b) * 256u + (i % 16u) * 16u); \\
    if (b == 0) { \\
      TURN_RUN(om0, 0, 0, 0u, CM, 0u, accf) \\
      if (WR > 0) TURN_RUN(or0, 0, WM, CM, CR, 0u, accf) \\
      _Pragma("clang loop unroll(full)") \\
      for (uint16_t c = 0; c < uint16_t(C); ++c) { \\
        const device float4* f = (const device float4*)alpha + min((row0 + (spot[c] & 0xffffu)) >> 2u, uint(N_ROWS / 4 - 1)) * 2u; \\
        accf[c] *= f[0] / f[1]; \\
      } \\
      TURN_RUN(om1, 32, 0, 0u, CM, 1u, accf) \\
      if (WR > 0) TURN_RUN(or1, 32, WM, CM, CR, 1u, accf) \\
    } else { \\
      TURN_RUN(om, b * 256, 0, 0u, CM, 1u + uint(b), accf) \\
      if (WR > 0) TURN_RUN(orr, b * 256, WM, CM, CR, 1u + uint(b), accf) \\
    } \\
  }

"""
private static let turnedScanSource = """
TURN_OPS
const uint seat = thread_position_in_threadgroup.x;
const uint row0 = threadgroup_position_in_grid.z * 64u;
float4 accf[C];
uint spot[C], entry[C], hits = 0u;
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) accf[c] = 0.0f;
bool placed = true;
TURN_SPOT(om, 256, 0, 0u, CM)
if (WR > 0) TURN_SPOT(orr, 256, WM, CM, CR)
TURN_PLACE(om, 256, 0, 0u, CM)
TURN_PLACE(om0, 0, 0, 0u, CM)
TURN_PLACE(om1, 32, 0, 0u, CM)
if (WR > 0) { TURN_PLACE(orr, 256, WM, CM, CR) TURN_PLACE(or0, 0, WM, CM, CR) TURN_PLACE(or1, 32, WM, CM, CR) }
uint4 seen = 0u;
TURN_PRODUCTS(6)
placed = placed && !all(seen == uint4(0x9e3779b9u));
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < uint16_t(C); ++c) {
  entry[c] = 0u;
  const uint m = spot[c] >> 16u, tile = (row0 + (spot[c] & 0xffffu)) >> 2u;
  if (m < uint(WD) && tile * 4u < uint(LIMIT)) {
    const device float* pt = pv + m * 24u;
    const device half4* q = (const device half4*)norms + tile * 6u;
    const device float4* f = (const device float4*)alpha + tile * 2u;
    const float4 v = accf[c] * f[1], near = v + float4(q[0]) + float4(q[1]) * pt[11];
    const float4 far = near + float4(q[2]) * pt[12] + float4(q[3]) * pt[13] + float4(q[4]) * pt[14] + float4(q[5]) * pt[15];
    const bool4 real = uint4(tile * 4u) + uint4(0u, 1u, 2u, 3u) < uint4(uint(LIMIT));
    accf[c] = near;
    entry[c] = (tile * 4u) | (m << 18u);
    const uint4 over = select(uint4(0u), uint4(1u, 2u, 4u, 8u), far >= pt[9] && real);
    if (pt[10] == 0.0f) hits |= (over.x | over.y | over.z | over.w) << (4u * c);
    else {
      const uint kept = uint(pt[10]);
      const float4 mine = select(float4(-INFINITY), v, real);
      const uint word = turn_word(metal::max(metal::max(mine.x, mine.y), metal::max(mine.z, mine.w)), tile);
      if (word > atomic_load_explicit(&open[2u + m], memory_order_relaxed)) atomic_fetch_max_explicit(&open[2u + m], word, memory_order_relaxed);
      if (kept >= 2u) {
        const half4 up = half4(v4_up(near.x), v4_up(near.y), v4_up(near.z), v4_up(near.w));
        device atomic_uint* to = open + 256u + 2u * uint(PLACES) + (kept - 2u) * uint(N_ROWS / 2) + tile * 2u;
        atomic_store_explicit(&to[0], as_type<uint>(up.xy), memory_order_relaxed);
        atomic_store_explicit(&to[1], as_type<uint>(up.zw), memory_order_relaxed);
      } else hits |= (over.x | over.y | over.z | over.w) << (4u * c);
    }
  }
}
if (!placed) atomic_store_explicit(&open[1], 1u, memory_order_relaxed);
const uint mine = popcount(hits), asked = simd_sum(mine);
if (asked == 0u) return;
uint at = simd_prefix_exclusive_sum(mine);
at += simd_broadcast_first(thread_index_in_simdgroup == 0u ? atomic_fetch_add_explicit(&open[0], asked, memory_order_relaxed) : 0u);
while (hits != 0u) {
  const uint j = ctz(hits);
  hits &= hits - 1u;
  if (at < uint(PLACES)) {
    atomic_store_explicit(&open[256u + 2u * at], entry[j >> 2u] + (j & 3u), memory_order_relaxed);
    atomic_store_explicit(&open[257u + 2u * at], as_type<uint>(accf[j >> 2u][j & 3u]), memory_order_relaxed);
  }
  ++at;
}
"""
/// The bars after the scan: the draft's score or, where the scan kept a best tile, the best exact score in that tile if it is higher.
private static let turnedBarSource = """
const uint t = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup, word = open[2u + t], tile = 65535u - (word & 65535u);
uint key = bars[t];
if (word != 0u && tile * 4u < uint(LIMIT)) {
  float sums[4] = {};
  plane_exact_tile_1t_raw<T>(w, scales, biases, terms, tile, t, lane, sums);
  for (int r = 0; r < metal::min(4, LIMIT - int(tile) * 4); ++r) {
    const T value = T(simd_sum(sums[r]));
    if (plane_finite(value)) key = metal::max(key, plane_key(value));
  }
}
if (lane == 0u) {
  high[t] = key;
  least[t] = pv[t * 24u + 17u] != 0.0f ? turn_bar(key, meta[t * 4u], meta[t * 4u + 1u]) : INFINITY;
}
"""
/// Listed rows, one a lane, then the table's columns: the last 512 products, and what still reaches the bar is scored by the whole SIMD group.
/// A longer list than there are places: the products over all 2,048 columns instead, 256 rows a group.
private static let turnedRefineSource = """
TURN_OPS
const uint seat = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup, groups = threadgroups_per_grid.x, worker = threadgroup_position_in_grid.x * uint(SG) + simdgroup_index_in_threadgroup, workers = groups * uint(SG);
const uint total = open[0];
const bool lost = open[1] != 0u, over = !lost && total > uint(PLACES);
if (worker == 0u && lane == 0u) atomic_store_explicit(&state[40], total | (lost ? 0x80000000u : 0u), memory_order_relaxed);
uint poor = 0u, kept[SLOTS];
_Pragma("clang loop unroll(full)")
for (uint k = 0; k < uint(SLOTS); ++k) kept[k] = 0u;
for (uint t = lane; t < uint(WD); t += 32u) {
  poor |= pv[t * 24u + 17u] == 0.0f ? 1u : 0u;
  const uint k = uint(pv[t * 24u + 10u]);
  if (k >= 2u) kept[k - 2u] = t + 1u;
}
poor = simd_or(poor);
if (over) {
  uint spot[C];
  bool placed = true;
  TURN_SPOT(om, 256, 0, 0u, CM)
  if (WR > 0) TURN_SPOT(orr, 256, WM, CM, CR)
  TURN_PLACE(om, 256, 0, 0u, CM)
  TURN_PLACE(om0, 0, 0, 0u, CM)
  TURN_PLACE(om1, 32, 0, 0u, CM)
  if (WR > 0) { TURN_PLACE(orr, 256, WM, CM, CR) TURN_PLACE(or0, 0, WM, CM, CR) TURN_PLACE(or1, 32, WM, CM, CR) }
  placed = simd_and(placed ? 1u : 0u) != 0u;
  for (uint piece = 0; piece < 4u; ++piece) {
    const uint row0 = (threadgroup_position_in_grid.x * 4u + piece) * 64u;
    if (row0 >= uint(LIMIT)) break;
    if (!placed) {
      for (uint tile = row0 >> 2u; tile < (row0 >> 2u) + 16u && tile * 4u < uint(LIMIT); ++tile)
        for (uint t = 0; t < uint(WD); ++t) turn_score<T, LIMIT>(state, high, w, scales, biases, terms, tile, t, lane);
    }
    float4 accf[C];
    uint found[C], hits = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < uint16_t(C); ++c) accf[c] = 0.0f;
    uint4 seen = 0u;
    TURN_PRODUCTS(8)
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < uint16_t(C); ++c) {
      const uint m = spot[c] >> 16u, tile = (row0 + (spot[c] & 0xffffu)) >> 2u;
      found[c] = tile | (m << 16u);
      if (m < uint(WD) && tile * 4u < uint(LIMIT)) {
        const device half4* q = (const device half4*)norms + tile * 6u;
        const device float4* f = (const device float4*)alpha + tile * 2u;
        const float4 limit = accf[c] * f[1] + float4(q[0]) + float4(q[1]) * pv[m * 24u + 16u];
        if (any(limit >= least[m]) || all(seen == uint4(0x9e3779b9u))) hits |= 1u << c;
      }
    }
    for (uint who = simd_min(hits != 0u ? lane : 32u); who < 32u; who = simd_min(hits != 0u ? lane : 32u)) {
      const uint one = simd_shuffle(hits != 0u ? found[min(uint(ctz(hits)), C - 1u)] : 0u, ushort(who));
      if (lane == who) hits &= hits - 1u;
      turn_score<T, LIMIT>(state, high, w, scales, biases, terms, one & 0xffffu, one >> 16u, lane);
    }
  }
} else if (!lost) {
  const uint passes = (total + workers * 32u - 1u) / (workers * 32u);
  for (uint pass = 0; pass < passes + uint(SLOTS) * ((uint(LIMIT) + workers * 32u - 1u) / (workers * 32u)); ++pass) {
    uint row = 0u, t = 0u;
    float near = 0.0f;
    bool used;
    if (pass < passes) {
      const uint at = (pass * workers + worker) * 32u + lane;
      used = at < total;
      if (used) { const uint head = open[256u + 2u * at]; row = head & 0x3ffffu; t = head >> 18u; near = as_type<float>(open[257u + 2u * at]); }
    } else {
      const uint k = (pass - passes) % uint(SLOTS), owner = simd_max(kept[k]);
      if (owner == 0u) continue;
      t = owner - 1u;
      row = ((pass - passes) / uint(SLOTS) * workers + worker) * 32u + lane;
      used = row < uint(LIMIT);
      if (used) near = float(as_type<half2>(open[256u + 2u * uint(PLACES) + k * uint(N_ROWS / 2) + (row >> 1u)])[row & 1u]);
    }
    // What the columns not yet seen can add, taken off block by block. Four in five listed rows end after the first.
    const device float* pt = pv + t * 24u;
    const device half* n4 = norms + (row >> 2u) * 24u + (row & 3u);
    float4 rest = 0.0f, sums = 0.0f;
    if (used) rest = float4(float(n4[8]) * pt[12], float(n4[12]) * pt[13], float(n4[16]) * pt[14], float(n4[20]) * pt[15]);
    used = used && near + (rest.x + rest.y + rest.z + rest.w) >= least[t];
    const device char4* c = (const device char4*)(w8 + row * 2048u + 1536u);
    const device half4* q = (const device half4*)(yr + t * 512u);
    const float factor = used ? alpha[(row >> 2u) * 8u + 4u + (row & 3u)] : 0.0f;
    for (uint z = 0; z < 4u && simd_any(used); ++z) {
      if (!used) continue;
      for (uint k = z * 32u; k < z * 32u + 32u; ++k) sums = fma(float4(c[k]), float4(q[k]), sums);
      rest[z] = 0.0f;
      used = near + factor * ((sums.x + sums.y) + (sums.z + sums.w)) + (rest.x + rest.y + rest.z + rest.w) >= least[t];
    }
    uint hits = simd_or(used ? 1u << lane : 0u);
    while (hits != 0u) {
      const uint one = simd_shuffle((row >> 2u) | (t << 16u), ushort(ctz(hits)));
      hits &= ~simd_or((row >> 2u | (t << 16u)) == one ? 1u << lane : 0u);
      turn_score<T, LIMIT>(state, high, w, scales, biases, terms, one & 0xffffu, one >> 16u, lane);
    }
  }
}
if (!lost && poor == 0u) return;
for (uint t = 0; t < uint(WD); ++t) {
  if (!lost && pv[t * 24u + 17u] != 0.0f) continue;
  for (uint tile = worker; tile * 4u < uint(LIMIT); tile += workers) turn_score<T, LIMIT>(state, high, w, scales, biases, terms, tile, t, lane);
}
"""
private static let turnedScoreHeader = """
// One tile at one position with the head's own arithmetic. Rows below the draft's exact score need no entry.
template <typename T, int LIMIT>
inline void turn_score(device atomic_uint* state, const device uint* bars, const device uint* w, const device T* scales, const device T* biases,
                       const device float* terms, uint tile, uint t, uint lane) {
  float sums[4] = {}, none[4] = {};
  plane_compact<T, 1>(w, scales, biases, terms, tile, t, t, lane, sums, none);
  plane_compact_store<T, 8>(state + (t >> 3u) * 41u, bars[t], tile, t & 7u, lane, metal::min(4, LIMIT - int(tile) * 4), sums);
}

"""
private static func turnedKernel(_ name: String, _ inputs: [String], _ outputs: [String], _ source: String, _ header: String, atomic: Bool = false) -> MLXFast.MLXFastKernel {
MLXFast.metalKernel(name: name, inputNames: inputs, outputNames: outputs, source: source, header: header, ensureRowContiguous: true, atomicOutputs: atomic)
}
private static let turnedTermsKernel = turnedKernel(
"qwen4_turned_terms", ["x", "mean", "hints", "w", "scales", "biases"], ["terms", "codes", "sx", "meta", "bars"], turnedTermsSource, headerV3)
private static let turnedTurnKernel = turnedKernel("qwen4_turned_turn", ["codes", "sx", "basis", "rho"], ["y"], turnedTurnSource, headerPair8NAX)
private static let turnedLeadKernel = turnedKernel("qwen4_turned_lead", ["y", "meta", "bars"], ["yc", "yr", "pv"], turnedLeadSource, headerV3 + i8Keys + turnedKeys)
private static let turnedScanKernel = turnedKernel(
"qwen4_turned_scan", ["yc", "pv", "w8", "alpha", "norms"], ["open"], turnedScanSource, headerPair8NAX + i8Keys + turnedKeys + turnedProductHeader, atomic: true)
private static let turnedBarKernel = turnedKernel(
"qwen4_turned_bar", ["open", "bars", "pv", "meta", "terms", "w", "scales", "biases"], ["high", "least"], turnedBarSource, headerV3 + i8Keys + turnedKeys)
private static let turnedRefineKernel = turnedKernel(
"qwen4_turned_refine", ["open", "pv", "high", "least", "yc", "yr", "w8", "alpha", "norms", "terms", "w", "scales", "biases"], ["state"],
turnedRefineSource, headerPair8NAX + widePairRescueHeader + "\n" + i8Keys + turnedKeys + turnedProductHeader + turnedScoreHeader, atomic: true)
/// Mean, basis, its factors, the turned head's codes, their factors and norms, then the share of the last block's norm in each turned column.
/// nil on an error, or where the products below would not be exact.
private static func turnedTables(_ sources: [MLXArray], gram: MLXArray, limit: Int) throws -> [MLXArray]? {
try withError { error -> [MLXArray]? in
let chunk = 8192, eye = MLXArray.eye(2048, dtype: .float32)
let starts = Array(stride(from: 0, to: Self.n, by: chunk))
let scales = sources[1].asType(.float32), biases = sources[2].asType(.float32)
func rows(_ first: Int) -> MLXArray {
let part = first ..< min(first + chunk, Self.n)
return dequantized(sources[0][part], scales: scales[part], biases: biases[part], groupSize: 64, bits: 6)
}
func used(_ first: Int) -> Range<Int> { 0 ..< max(0, min(chunk, limit - first)) }
var total = MLXArray.zeros([2048], dtype: .float32)
for first in starts where !used(first).isEmpty { total = total + rows(first)[used(first)].sum(axis: 0); eval(total) }
let mean = contiguous(total / Float(limit)), meanNorm = sqrt((mean * mean).sum())
var own = MLXArray.zeros([2048, 2048], dtype: .float32)
for first in starts where !used(first).isEmpty {
let w = rows(first)[used(first)] - mean
own = own + matmul(w.transposed(), w)
eval(own)
}
// Mostly the window's directions; a tenth of the head's own takes norm out of its last columns too.
let (values, vectors) = eigh(gram / gram.diagonal().sum() + 0.1 * own / own.diagonal().sum(), stream: .cpu)
let order = MLXArray((0 ..< 2048).map { Int32(2047 - $0) })
let turned = contiguous(take(vectors, order, axis: 1).transposed()), share = contiguous(take(values, order))
let top = abs(turned).max(axis: 1)
eval(turned, share, top)
try error.check()
let factors = top.asArray(Float.self).map { v -> Float in
guard v.isFinite, v > 0 else { return .nan }
var f = Float(sign: .plus, exponent: (v / 127).exponent, significand: 1)
while f * 127 < v { f *= 2 }
return f
}
guard factors.count == 2048, factors.allSatisfy({ $0.isFinite }), let unit = factors.min() else { return nil }
let rho = MLXArray(factors)
let basisCodes = clip(round(turned / rho.reshaped([2048, 1])), min: -127, max: 127), basis = basisCodes * rho.reshaped([2048, 1])
var back = basis.transposed()
for _ in 0 ..< 4 { back = matmul(back, 2 * eye - matmul(basis, back)) }
eval(back, basis)
// Codes times basis: whole numbers of `unit`, each factor of at most eight bits. While every partial sum stays below 2^24 of them FP32 adds without
// rounding. The first rows' products are compared with the processor's.
let column = basis / unit, columns = sqrt((column * column).sum(axis: 0)).max().item(Float.self)
guard sqrt((basis * basis).sum()).item(Float.self) < 63 else { return nil }
var parts = [[MLXArray]](), longest: Float = 0
for first in starts {
let part = first ..< min(first + chunk, Self.n), w = rows(first) - mean
let t = matmul(w, back)
// One factor for a row's first 32 columns, one for the rest. The products of either stay exact; only their factors round.
var codes = [MLXArray](), alphas = [MLXArray](), lost = w, same = MLXArray(true)
for columns in [0 ..< 32, 32 ..< 2048] {
let some = t[0..., columns], peak = abs(some).max(axis: 1, keepDims: true)
let alpha = MLX.where(peak .> 0, peak / 127, MLXArray(Float(1))), c = clip(round(some / alpha), min: -127, max: 127)
let made = matmul(c, basis[columns])
if first == 0 { same = same .&& all(made .== matmul(c, basis[columns], stream: .cpu)) }
lost = lost - alpha * made
codes.append(c)
alphas.append(alpha)
}
let c = concatenated(codes, axis: 1), factors = concatenated(alphas, axis: 1), factor = factors[0..., 1]
func norm(_ v: MLXArray) -> MLXArray { sqrt((v * v).sum(axis: 1)) }
let e = norm(lost), length = norm(c)
let reach = 63 * abs(scales[part]) + abs(biases[part]), terms = 8 * norm(reach)
let whole = concatenated([alphas[0] * codes[0], alphas[1] * codes[1]], axis: 1)
let size = maximum(maximum(norm(whole), norm(w) + e), sqrt(Float(8)) * norm(biases[part])) * (1 + 0x1p-10)
var kept = [(e + terms * 0x1p-12 + meanNorm * 0x1p-16 + size * 0x1p-12), size]
for k in 0 ..< 4 { kept.append(factor * norm(c[0..., (1536 + 128 * k) ..< (1664 + 128 * k)])) }
// Up to the next half and beyond: 2^-9 is four of its roundings.
let norms = (stacked(kept, axis: 1) * (1 + 0x1p-9) + 1.0e-7).asType(.float16)
let out = [c.asType(.int8), contiguous(factors.reshaped([-1, 4, 2]).transposed(0, 2, 1)), contiguous(norms.reshaped([-1, 4, 6]).transposed(0, 2, 1))], most = length.max(), finite = same .&& all(isFinite(norms)) .&& all(isFinite(factors)) .&& all(factors[0..., 1] .>= factors[0..., 0] * 0x1p-20)
eval(out + [most, finite])
try error.check()
guard finite.item(Bool.self) else { return nil }
longest = max(longest, most.item(Float.self))
parts.append(out)
}
guard longest * columns * (1 + 0x1p-9) < 0x1p24 else { return nil }
let tables = [mean, contiguous(basisCodes.asType(.int8)), rho] + (0 ..< 3).map { i in contiguous(concatenated(parts.map { $0[i] })) } + [share, turned]
try checkedEval(tables)
return tables
}
}
/// Windows for the races: each position leans to a head row of its own; the rest has about the norm by turned column that decoded rows have (three
/// quarters of it in the first 256, a quarter in the last 512), so that about as many rows stay open. Drafts: the best rows, none at the last position.
private static func turnedWindows(_ wide: Wide, rows: Int, share: MLXArray, turned: MLXArray, sources: [MLXArray], limit: Int) -> [(x: MLXArray, hint: MLXArray)] {
let score: Float = 0.26, norm: Float = 105
func unit(_ v: MLXArray) -> MLXArray { v / sqrt(sum(v * v, axis: -1, keepDims: true)) }
return (0 ..< 3).compactMap { g -> (x: MLXArray, hint: MLXArray)? in
let at = MLXArray((0 ..< rows).map { Int32((g * 104_729 + $0 * 7_919 + 13) % limit) })
let row = dequantized(sources[0][at], scales: sources[1][at], biases: sources[2][at], groupSize: 64, bits: 6).asType(.float32)
let part = minimum(score / sqrt(sum(row * row, axis: -1, keepDims: true)), 0.7)
let noise = unit(matmul(MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(0x5455_5200 + g))) * maximum(share, 0), turned))
let x = ((unit(row) * part + noise * sqrt(1 - part * part)) * norm).asType(.bfloat16).reshaped([1, rows, 2048])
guard let screened = wide.screen(x, launch: wide.runScan), let best = wide.run(screened, sources, seedTokens: nil).first, best.size == rows else { return nil }
return (x, contiguous(concatenated([best.reshaped([rows])[0 ..< (rows - 1)].asType(.int32), MLXArray([Int32(-1)])], axis: 0)))
}
}
/// Installs the screen at 104 and 128 rows where its tokens and flags equal the FP4 screen's on every probe and it wins a race against the one
/// that serves. It then takes that one's place.
private static func prepareTurned(_ wides: [Int: Wide], sources: [MLXArray], probes8: [MLXArray], limit: Int) {
let widths = [128, 104].filter { wides[$0] != nil }
func off(_ why: String) { Qwen4ExpWideWindows.report("plane head turned", "off: " + why) }
defer { Qwen4ExpSplitHead.lastGram = nil }
guard turnedEnabled else { return off("switched off") }
guard !widths.isEmpty else { return off("no window of 104 or 128 rows") }
guard sources.count == 3, limit <= Self.n, Self.tiles <= 1 << 16 else { return off("another head: \(sources.count) arrays, \(limit) of \(Self.n) rows") }
guard let gram = Qwen4ExpSplitHead.lastGram else { return off("no basis") }
guard Memory.activeMemory + Self.n * 2048 + (16 << 30) < min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)) else {
return off("memory, \(Memory.activeMemory >> 20) MB taken")
}
let begun = DispatchTime.now().uptimeNanoseconds
guard let made = try? turnedTables(sources, gram: gram, limit: limit), made.count == 8 else { return off("the tables failed or their products are not exact") }
Qwen4ExpWideWindows.report("plane head turned", "tables in \((DispatchTime.now().uptimeNanoseconds - begun) / 1_000_000) ms")
for rows in widths { if let wide = wides[rows] { installTurned(wide, made: made, rows: rows, sources: sources, probes8: probes8, limit: limit) } }
}
private static func installTurned(_ wide: Wide, made: [MLXArray], rows: Int, sources: [MLXArray], probes8: [MLXArray], limit: Int) {
let label = "plane head wide \(rows) turned", planes = rows / 8, sg = 8
let screen = Turned(
rows: rows, mean: made[0], basis: made[1], rho: made[2], codes: made[3], alpha: made[4], norms: made[5],
terms: turnedTermsKernel.prepare(
template: [("T", DType.bfloat16), ("WD", rows), ("LIMIT", limit)], grid: (256, rows, 1), threadGroup: (256, 1, 1),
outputShapes: [[rows, 8, 288], [2 * rows, 2048], [rows, 8], [rows, 4], [rows]], outputDTypes: [.float32, .int8, .float32, .float32, .uint32]),
turn: turnedTurnKernel.prepare(
template: [("WD", rows), ("SG", sg), ("RB", 64)], grid: (32 * sg, 1, 32), threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, 2048]], outputDTypes: [.float32]),
lead: turnedLeadKernel.prepare(
template: [("WD", rows), ("SLOTS", turnedSlots)], grid: (256, rows, 1), threadGroup: (256, 1, 1),
outputShapes: [[rows, 2048], [rows, 512], [rows, 24]], outputDTypes: [.int8, .float16, .float32]),
scan: turnedScanKernel.prepare(
template: [("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("SG", sg), ("PLACES", turnedPlaces)],
grid: (32 * sg, 1, (limit + 63) / 64), threadGroup: (32 * sg, 1, 1),
outputShapes: [[256 + 2 * turnedPlaces + turnedSlots * Self.n / 2]], outputDTypes: [.uint32], initValue: 0),
bar: turnedBarKernel.prepare(
template: [("T", DType.bfloat16), ("LIMIT", limit)], grid: (32, rows, 1), threadGroup: (32, 1, 1), outputShapes: [[rows], [rows]], outputDTypes: [.uint32, .float32]),
refine: turnedRefineKernel.prepare(
template: [("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("SG", sg), ("PLACES", turnedPlaces), ("SLOTS", turnedSlots)],
grid: (32 * sg * ((limit + 255) / 256), 1, 1), threadGroup: (32 * sg, 1, 1), outputShapes: [[planes, 41]], outputDTypes: [.uint32], initValue: 0),
merge: wide.merge)
let inputs = i8Windows(probes8, rows: rows), timed = turnedWindows(wide, rows: rows, share: made[6], turned: made[7], sources: sources, limit: limit)
let i8 = i8Screen(rows)
let served = { (x: MLXArray, hint: MLXArray?) -> [MLXArray] in
let out = i8.map { $0.run(x, sources, seedTokens: hint) } ?? wide.screen(x, launch: wide.runScan).map { wide.run($0, sources, seedTokens: hint) } ?? []
return out.count == 3 ? [out[0], out[1]] : []
}
var counts = [UInt32](), refused = "no window to compare"
do {
let exact = try withError { error -> Bool in
refused = "\(inputs.count) probes, \(timed.count) of 3 windows"
guard !inputs.isEmpty, timed.count == 3 else { return false }
try checkedEval(timed.flatMap { [$0.x, $0.hint] })
let odd = MLXArray((0 ..< rows).map { Int32(($0 * 7_919 + 131) % limit) })
var windows: [(x: MLXArray, hint: MLXArray?, name: String)] = inputs.enumerated().map { (x: $1, hint: nil, name: "probe \($0), no drafts") }
for x in inputs.prefix(2) { windows.append((x: x, hint: odd, name: "probe, odd drafts")) }
for v in timed { windows += [(x: v.x, hint: v.hint, name: "window, right drafts"), (x: v.x, hint: odd, name: "window, odd drafts"), (x: v.x, hint: nil, name: "window, no drafts")] }
for (x, hint, name) in windows {
refused = name + ": no FP4 screen"
guard let a = wide.screen(x, launch: wide.runScan) else { return false }
let want = wide.run(a, sources, seedTokens: nil), got = screen.run(x, sources, seedTokens: hint)
try error.check()
refused = name + ": \(want.count) and \(got.count) of 3 results"
guard want.count == 3, got.count == 3 else { return false }
try checkedEval(want + got)
let listed = got[2][0, 40].item(UInt32.self)
counts.append(listed)
for k in 0 ..< 2 {
if try Qwen4ExpWideWindows.bitEqual([want[k]], [got[k]]) { continue }
let a = want[k].reshaped([-1]).asType(.int32).asArray(Int32.self), b = got[k].reshaped([-1]).asType(.int32).asArray(Int32.self)
let off = zip(a, b).enumerated().filter { $0.element.0 != $0.element.1 }.map { $0.offset }
refused = name + ": \(off.count) \(k == 0 ? "tokens" : "flags") differ, first at \(Array(off.prefix(4))), listed \(listed)"
return false
}
}
return !windows.isEmpty
}
guard exact else { Qwen4ExpWideWindows.report(label, "MISMATCH, off: \(refused); listed \(counts)"); return }
} catch {
let what = String(describing: error).prefix(1200)
Qwen4ExpWideWindows.report(label, "off: \(refused); error \(what)")
return
}
let faster = (try? withError { error -> Bool in
let r = try Qwen4ExpKernelChoice.preferAlternative("\(label) vs \(i8 != nil ? "i8" : "fp4")", outputs: 2, trials: 12, cutoff: 0.985) { alt, i in
let v = timed[i % timed.count]
return alt ? Array(screen.run(v.x, sources, seedTokens: v.hint).prefix(2)) : served(v.x, v.hint)
}
try error.check()
return r
}) ?? false
if faster {
var best = screen, bestTag = "sg8"
if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HEAD_TURNED_MULTI_SG") {
for (tag, scanSG, turnSG, refSG) in [("sg4", 4, 4, 4), ("scan4", 4, 8, 8)] {
let alt = Turned(
rows: rows, mean: made[0], basis: made[1], rho: made[2], codes: made[3], alpha: made[4], norms: made[5],
terms: screen.terms,
turn: turnSG == 8 ? screen.turn : turnedTurnKernel.prepare(template: [("WD", rows), ("SG", turnSG), ("RB", 64)], grid: (32 * turnSG, 1, 32), threadGroup: (32 * turnSG, 1, 1), outputShapes: [[rows, 2048]], outputDTypes: [.float32]),
lead: screen.lead,
scan: turnedScanKernel.prepare(template: [("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("SG", scanSG), ("PLACES", turnedPlaces)], grid: (32 * scanSG, 1, (limit + 63) / 64), threadGroup: (32 * scanSG, 1, 1), outputShapes: [[256 + 2 * turnedPlaces + turnedSlots * Self.n / 2]], outputDTypes: [.uint32], initValue: 0),
bar: screen.bar,
refine: refSG == 8 ? screen.refine : turnedRefineKernel.prepare(template: [("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n), ("WD", rows), ("SG", refSG), ("PLACES", turnedPlaces), ("SLOTS", turnedSlots)], grid: (32 * refSG * ((limit + 255) / 256), 1, 1), threadGroup: (32 * refSG, 1, 1), outputShapes: [[planes, 41]], outputDTypes: [.uint32], initValue: 0),
merge: wide.merge)
let ok = (try? withError { error -> Bool in
for v in timed.prefix(2) {
let a = best.run(v.x, sources, seedTokens: v.hint), b = alt.run(v.x, sources, seedTokens: v.hint)
guard a.count == 3, b.count == 3 else { return false }
try error.check()
guard try Qwen4ExpWideWindows.bitEqual([a[0], a[1]], [b[0], b[1]]) else { return false }
}
let w = try Qwen4ExpKernelChoice.preferAlternative("\(label) \(tag) vs \(bestTag)", outputs: 2, trials: 12, cutoff: 0.985) { useAlt, i in
let v = timed[i % timed.count]
return Array((useAlt ? alt : best).run(v.x, sources, seedTokens: v.hint).prefix(2))
}
try error.check(); return w
}) ?? false
if ok { best = alt; bestTag = tag }
}
}
i8Lock.withLock { turnedScreens[rows] = best }
i8Drop(rows)
Qwen4ExpWideWindows.report(label, "bit-exact, serves at \(rows) rows (\(bestTag)), listed \(counts)")
} else {
Qwen4ExpWideWindows.report(label, "bit-exact, slower, off, listed \(counts)")
}
}
}
