// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpQuadExperts {
static var enabled: Bool { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_QUAD_EXPERTS16") }
nonisolated(unsafe) static var served = 0
typealias Launch = MLXFast.MLXFastKernel.Launch
typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
typealias TraceFn = @Sendable ([MLXArray]) -> [MLXArray]
typealias Quad = (MLXArray, MLXArray, MLXArray, MLXArray)
private struct Plan: Sendable {
let stream: StreamOrDevice, rtr: Launch?, rt: Launch?, fr: Launch, tl: Launch, sb: Bool, tr: [ObjectIdentifier: TraceFn]
}
private static let lock = NSLock()
nonisolated(unsafe) private static var plan: Plan?
private static func cur() -> Plan? { guard enabled, let p = lock.withLock({ plan }), p.stream == .default else { return nil }; return p }
static var isServed: Bool { cur() != nil }
private struct Banks {
let g: Packed, u: Packed, l: Packed, d: Packed, ru: Packed, rd: Packed
init?(_ b: Qwen35SparseMoeBlock) {
typealias F = Qwen4ExpMoEDecodeFolds
guard b.numExperts == 256, b.topK == 8, b.normTopkProb,
let g = F.qmvPacking(b.sharedExpert.gateProj, rows: 4), let u = F.qmvPacking(b.sharedExpert.upProj, rows: 4),
let l = F.qmvPacking(b.sharedExpertGate, rows: 4), let d = F.qmvPacking(b.sharedExpert.downProj, rows: 4),
let r = b.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32)),
g.weight.shape == [512, 512], u.weight.shape == [512, 512], l.weight.shape == [1, 512], d.weight.shape == [2048, 128],
(g.groupSize, u.groupSize, l.groupSize, d.groupSize) == (128, 128, 64, 128), [g.bits, u.bits, l.bits, d.bits] == [8, 8, 8, 8],
(r.gateUp.bits, r.gateUp.groupSize, r.down.bits, r.down.groupSize) == (4, 64, 4, 64),
r.gateUp.weight.shape == [256, 1024, 256], r.down.weight.shape == [256, 2048, 64] else { return nil }
(self.g, self.u, self.l, self.d, ru, rd) = (g, u, l, d, r.gateUp, r.down)
}
}
private static let rtrK = MLXFast.metalKernel(name: "qwen4_router_gemv_mt_quad4", inputNames: ["x0", "x1", "x2", "x3", "w"], outputNames: ["y"], source: """
uint lane = thread_index_in_simdgroup, n = threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup;
if (n >= 256u) return;
const device T* mat = w + size_t(n) * 2048u; float res[16] = {}; int bn = int(lane) * 4;
_Pragma("clang loop unroll_count(4)") for (int i = 0; i < 16; ++i) {
metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(mat + bn);
#pragma unroll
for (int r = 0; r < 16; ++r) {
metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)((r < 4 ? x0 : (r < 8 ? x1 : (r < 12 ? x2 : x3))) + size_t(r & 3) * 2048u + bn);
res[r] += wv[0] * float(xv[0]); res[r] += wv[1] * float(xv[1]); res[r] += wv[2] * float(xv[2]); res[r] += wv[3] * float(xv[3]);
}
bn += 128;
}
#pragma unroll
for (int r = 0; r < 16; ++r) {
float a = res[r]; for (ushort s = 16; s >= 1; s >>= 1) a += simd_shuffle_down(a, s);
if (lane == 0u) y[size_t(r) * 256u + n] = static_cast<T>(a);
}
""", ensureRowContiguous: true)
private static func scores(_ rl: Launch?, _ g: Linear, _ xs: [MLXArray]) -> [MLXArray]? {
if let rl, ObjectIdentifier(type(of: g)) == ObjectIdentifier(Linear.self), g.bias == nil, g.weight.dtype == .bfloat16, g.weight.shape == [256, 2048], let y = rl(xs + [g.weight]).first, y.shape == [1, 16, 256] { return (0..<4).map { y[0..., ($0 * 4)..<($0 * 4 + 4), 0...] } }
if let ab = Qwen4ExpRouterGEMV.applyPair(g, xs[0], xs[1]), let cd = Qwen4ExpRouterGEMV.applyPair(g, xs[2], xs[3]) { return [ab.0, ab.1, cd.0, cd.1] }
let o = xs.compactMap { Qwen4ExpRouterGEMV.apply(g, $0) }; return o.count == 4 ? o : nil
}
private static func runF(_ fl: Launch, _ bk: Banks, _ xs: [MLXArray], _ lg: [MLXArray], _ ro: Launch?) -> [MLXArray]? {
var a = xs; for q in [bk.g, bk.u, bk.l, bk.ru] { a += [q.weight, q.scales, q.biases] }
let ls = lg.map { $0.reshaped(4, 256) }
if let ro { let p = ro(ls); guard p.count == 2 else { return nil }; let o = fl(a + [p[0]]); return o.count == 3 ? [o[0], o[1], o[2], p[0], p[1]] : nil }
let o = fl(a + ls); return o.count == 5 ? o : nil
}
private static func runT(_ tl: Launch, _ bk: Banks, _ f: [MLXArray], _ sb: Bool) -> [MLXArray]? {
let r: [MLXArray]
if sb { guard let ds = Qwen4ExpExpertTail.downSB(for: bk.rd) else { return nil }; r = [bk.rd.weight, ds] } else { r = [bk.rd.weight, bk.rd.scales, bk.rd.biases] }
let o = tl([f[0], bk.d.weight, bk.d.scales, bk.d.biases, f[2], f[3]] + r + [f[4], f[1]]); return o.count == 4 ? o : nil
}
private static func exp4(_ p: Plan, _ blk: Qwen35SparseMoeBlock, _ xs: [MLXArray]) -> [MLXArray]? {
guard let bk = Banks(blk), let lg = scores(p.rtr, blk.gate, xs), let f = runF(p.fr, bk, xs, lg, p.rt) else { return nil }
return runT(p.tl, bk, f, p.sb)
}
static func run(_ block: Qwen35SparseMoeBlock, _ a: MLXArray, _ b: MLXArray, _ c: MLXArray, _ d: MLXArray) -> Quad? {
let xs = [a, b, c, d]
guard let p = cur(), Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled, SwitchGLUSortScope.minimumAssignments == nil, !CBv2ForwardShapeObservation.isActive,
xs.allSatisfy({ $0.shape == [1, 4, 2048] && $0.dtype == .bfloat16 }), let o = (p.tr[ObjectIdentifier(block)]?(xs) ?? exp4(p, block, xs)), o.count == 4 else { return nil }
served += 1; return (o[0], o[1], o[2], o[3])
}
private static func refW(_ bk: Banks, _ x: MLXArray, _ sc: MLXArray) -> (f: Qwen4ExpExpertFront.Output, t: MLXArray)? {
let pr = Qwen4ExpExpertFront(gate: bk.g, up: bk.u, gateLogit: bk.l, routed: bk.ru, logits: sc.reshaped(1, 4, 256), adjacent: true)
guard let one = pr.run(pr.method(for: x), x),
let y = Qwen4ExpExpertTail(shared: bk.d, routed: bk.rd, rows: 4).apply(one.swiglu, front: one) ?? Qwen4ExpAffineQMV.tryMoETail(sharedX: one.swiglu, shared: bk.d, routedX: one.routed, indices: one.ids, routed: bk.rd, scores: one.scores, gate: one.gateLogit, rows: 4, topK: 8, rowsAdjacent: true) else { return nil }
return (one, y.reshaped(1, 4, 2048))
}
static func prepare(_ model: Qwen4ExpTextModelInner) {
lock.withLock { plan = nil }; served = 0
func log(_ s: String) { FileHandle.standardError.write(Data("[qwen4-quad-experts16] \(s)\n".utf8)) }
guard enabled else { log("off"); return }
let ls = model.layers
guard Qwen4ExpCopyPrefix.adjacentLayers > 0, Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMV.isEnabled(), !ls.isEmpty else { log("off (ineligible)"); return }
let t0 = DispatchTime.now().uptimeNanoseconds; CBv2DeferredHostFill.resolveBeforeEvaluation()
let probes = ls.count > 3 ? (0..<3).map { ls[$0 * (ls.count - 1) / 2] } : ls
func qs(_ x: MLXArray) -> [MLXArray] { (0..<4).map { contiguous(x[0..., ($0 * 4)..<($0 * 4 + 4), 0...]) } }
typealias EF = Qwen4ExpExpertFront
typealias ET = Qwen4ExpExpertTail
let ok: Plan? = (try? withError { fault -> Plan? in
guard let fF = EF.quadWindowsLaunch(routeFirst: false), let dT = ET.quadWindowsLaunch(interleavedSB: false) else { return nil }
let rC = rtrK.prepare(template: [("T", DType.bfloat16)], grid: (32, 256, 1), threadGroup: (32, 2, 1), outputShapes: [[1, 16, 256]], outputDTypes: [.bfloat16])
var rOK = Qwen4ExpPairExperts.routerEnabled
var spC = EF.quadRouteLaunch().flatMap { r in EF.quadWindowsLaunch(routeFirst: true).map { (r: r, f: $0) } }
var sbC: Launch? = ET.downSBMode.enabled && ls.allSatisfy({ Banks($0.mlp).flatMap { ET.downSB(for: $0.rd) } != nil }) ? ET.quadWindowsLaunch(interleavedSB: true, compactSB: true) : nil
try fault.check()
var ts = [Float](repeating: 0, count: 1024); ts[0] = 0.001; let tie = MLXArray(ts).reshaped(1, 4, 256).asType(.bfloat16)
var sh = [Float](repeating: 0, count: 4096)
for t in 0..<16 { for s in 0..<8 { sh[t * 256 + (s < 4 ? [0, 255, 1, 254][s] : (8 * t + s) & 255)] = 4 + Float((s + 3 * t) % 8) * 0.5 } }
let syn = [Array(repeating: tie, count: 4), qs(MLXArray(sh).reshaped(1, 16, 256).asType(.bfloat16))]
var rc = [(bk: Banks, xs: [MLXArray], lg: [MLXArray])]()
for (i, ly) in probes.enumerated() {
let blk = ly.mlp; guard let bk = Banks(blk) else { return nil }
for (j, f) in [Float(1.0), 4.0, 0.05].enumerated() {
let xs = qs((MLXRandom.normal([1, 16, 2048], key: MLXRandom.key(UInt64(0x5145_1600 + 16 * i + j))) * f).asType(.bfloat16))
let lr = xs.compactMap { Qwen4ExpRouterGEMV.apply(blk.gate, $0) }; guard lr.count == 4 else { return nil }
try checkedEval(xs + lr)
if rOK, !(scores(rC, blk.gate, xs).flatMap { try? EF.matches(lr, $0) } ?? false) { rOK = false }
for lg in ([lr] + (i == 0 && j == 0 ? syn : [])) {
let ws = (0..<4).compactMap { refW(bk, xs[$0], lg[$0]) }
guard ws.count == 4, let jf = runF(fF, bk, xs, lg, nil), let jt = runT(dT, bk, jf, false) else { return nil }
let rf = [concatenated(ws.map(\.f.swiglu), axis: 1), concatenated(ws.map(\.f.gateLogit), axis: 1), concatenated(ws.map(\.f.routed), axis: 0), concatenated(ws.map(\.f.ids), axis: 0), concatenated(ws.map(\.f.scores), axis: 0)]
guard try EF.matches(rf + ws.map(\.t), jf + jt) else { return nil }
if lg[0] === lr[0], let ab = Qwen4ExpPairExperts.experts(blk, xs[0], xs[1]), let cd = Qwen4ExpPairExperts.experts(blk, xs[2], xs[3]) { guard try EF.matches([ab.0, ab.1, cd.0, cd.1], jt) else { return nil } }
if let sp = spC, !(runF(sp.f, bk, xs, lg, sp.r).flatMap { try? EF.matches(jf, $0) } ?? false) { spC = nil }
if let sbT = sbC, !(runT(sbT, bk, jf, true).flatMap { try? EF.matches(jt, $0) } ?? false) { sbC = nil }
}
if j == 0 { rc.append((bk, xs, lr)) }
}
}
guard try EF.quadContractionMatches(fF, routeOnly: nil) else { return nil }
if let sp = spC, (try? EF.quadContractionMatches(sp.f, routeOnly: sp.r)) != true { spC = nil }
func win(_ lbl: String, _ fn: (Bool, (bk: Banks, xs: [MLXArray], lg: [MLXArray])) -> [MLXArray]?) -> Bool { !rc.isEmpty && ((try? Qwen4ExpKernelChoice.preferAlternative(lbl, outputs: 4, timeGraphConstruction: false, trials: 10, cutoff: 0.99) { a, k in fn(a, rc[k % rc.count]) ?? [] }) ?? false) }
var cR: Launch? = nil, cF = fF, cT = dT, cSB = false
if let sp = spC, win("quad16 split-route", { a, c in runF(a ? sp.f : fF, c.bk, c.xs, c.lg, a ? sp.r : nil).flatMap { runT(dT, c.bk, $0, false) } }) { cR = sp.r; cF = sp.f }
if let sbT = sbC, win("quad16 tail sb_c", { a, c in runF(cF, c.bk, c.xs, c.lg, cR).flatMap { runT(a ? sbT : dT, c.bk, $0, a) } }) { cT = sbT; cSB = true }
let base = Plan(stream: .default, rtr: rOK ? rC : nil, rt: cR, fr: cF, tl: cT, sb: cSB, tr: [:])
var tr = [ObjectIdentifier: TraceFn](); tr.reserveCapacity(ls.count)
for ly in ls { let blk = ly.mlp; nonisolated(unsafe) let fn = compile(inputs: [], outputs: []) { [unowned blk] (a: [MLXArray]) -> [MLXArray] in exp4(base, blk, a) ?? [] }; tr[ObjectIdentifier(blk)] = { fn($0) } }
let full = Plan(stream: .default, rtr: base.rtr, rt: cR, fr: cF, tl: cT, sb: cSB, tr: tr); lock.withLock { plan = full }
let pSet = Set(probes.map { ObjectIdentifier($0.mlp) })
for (i, ly) in ls.enumerated() {
let chk = pSet.contains(ObjectIdentifier(ly.mlp))
for j in 0..<2 {
let xs = qs(MLXRandom.normal([1, 16, 2048], key: MLXRandom.key(UInt64(0x5145_7700 + 8 * i + j))).asType(.bfloat16))
guard let g = run(ly.mlp, xs[0], xs[1], xs[2], xs[3]) else { return nil }
if chk {
let ab = ly.pairedExperts.run(ly.mlp, xs[0], xs[1]), cd = ly.pairedExperts.run(ly.mlp, xs[2], xs[3])
guard try EF.matches([ab?.0 ?? ly.mlp(xs[0]), ab?.1 ?? ly.mlp(xs[1]), cd?.0 ?? ly.mlp(xs[2]), cd?.1 ?? ly.mlp(xs[3])], [g.0, g.1, g.2, g.3]) else { return nil }
} else { try checkedEval([g.0, g.1, g.2, g.3]) }
try fault.check()
}
}
return full
}) ?? nil
served = 0; lock.withLock { plan = ok }
let ms = (DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000
log(ok.map { "ok 0-ULP (router=\($0.rtr != nil ? "on" : "pair") splitRoute=\($0.rt != nil ? "on" : "off") tailSB=\($0.sb ? "on" : "off") traces=\($0.tr.count), \(ms) ms)" } ?? "ERR qualification failed (\(ms) ms)")
}
}
