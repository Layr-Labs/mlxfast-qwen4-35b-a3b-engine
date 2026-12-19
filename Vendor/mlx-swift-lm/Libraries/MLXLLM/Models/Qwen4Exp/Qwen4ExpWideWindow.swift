import Foundation
import MLX
import MLXLMCommon
import MLXNN
enum Qwen4ExpWideWindow {
@TaskLocal static var rows = 0
@TaskLocal static var hc4: Qwen4ExpHCWindow.Window?
@TaskLocal static var tile4: Qwen4ExpVerifyTile8.Window?
static let hcChunks = flagOn("DARKBLOOM_QWEN4_WIDE_HC_CHUNKS")
static let layerAsync = flagOn("DARKBLOOM_QWEN4_WIDE_LAYER_ASYNC")
static let raceCutoff: Double = 0.85
static let raceMode: String = {
let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_RACE"]?
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
return (r == "force" || r == "off") ? r! : "race"
}()
static let denseChunkOverride: Int? = {
let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_DENSE_CHUNK"]?
.trimmingCharacters(in: .whitespacesAndNewlines)
guard let r, let v = Int(r), [0, 4, 8, 16].contains(v) else { return nil }
return v
}()
static let wideQ8Mode: String = {
let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_FUSE"]?
.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
return r == "force" ? "force" : (["0", "off", "false"].contains(r ?? "") ? "off" : "race")
}()
private static let stateLock = NSLock()
nonisolated(unsafe) private static var multiTokenShapes = Set<[Int]>()
nonisolated(unsafe) private static var racedOK = Set<Int>()
nonisolated(unsafe) private static var wideQ8Sets = [Int: MLXFast.MLXFastKernel.Launch]()
nonisolated(unsafe) private static var loggedWidths = Set<Int>()
static let multiTokenCandidates = [[2048, 8192]]
static let logServed = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LOG"] == "1"
private static func flagOn(_ k: String) -> Bool {
let r = Qwen4ExpEnvironment.snapshot[k]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
return !["0", "false", "no", "off"].contains(r ?? "")
}
private static func q8Key(_ w: Int, _ k: Int, _ n: Int) -> Int { (w << 32) | (k << 16) | n }
private static func asQ8(_ l: Linear?) -> (QuantizedLinear, MLXArray, Int, Int)? {
guard let q = l as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
q.mode == .affine, q.bits == 8, q.groupSize == 64, q.bias == nil, let b = q.biases, q.scales.dtype == .bfloat16
else { return nil }
return (q, b, q.scales.dim(-1) * 64, q.shape.0)
}
static func denseChunk(_ linear: Linear, rows: Int, plain: Bool) -> Int? {
guard rows >= 16 else { return nil }
guard rows % 4 == 0 else { return rows > 16 ? 16 : nil }
let wider: Int? = rows > 16 ? 16 : nil
guard plain, let (q, _, k, n) = asQ8(linear) else { return wider }
if let f = denseChunkOverride { return f == 0 ? wider : (f < rows ? f : nil) }
let c: Int = (k == 2048 && n == 12_352) || (k == 4096 && n == 2048) ? 8
: (k == 2048 && n == 8192 ? (multiTokenChecked(q) ? 8 : 16) : 16)
return c < rows ? c : nil
}
static func multiTokenChecked(_ linear: Linear) -> Bool {
guard let (_, _, k, n) = asQ8(linear) else { return false }
return stateLock.withLock { multiTokenShapes.contains([k, n]) }
}
static func prepareDense() {
var checked = Set<[Int]>()
defer { stateLock.withLock { multiTokenShapes = checked } }
guard !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
Qwen4ExpAffineQMV.isEnabled() else { return }
var report = [String]()
for s in multiTokenCandidates {
let (k, n) = (s[0], s[1])
let w = (MLXRandom.normal([n, k], key: MLXRandom.key(UInt64(0x5744_454E + k + n))) * 0.02).asType(.bfloat16)
let (qw, qs, qb) = MLX.quantized(w, groupSize: 64, bits: 8)
guard let qb else { continue }
let lin = QuantizedLinear(weight: qw, bias: nil, scales: qs, biases: qb, groupSize: 64, bits: 8)
var ok = true
for (p, sc) in [(1, Float(0.5)), (2, Float(4)), (3, Float(0.01))] where ok {
let x = (MLXRandom.normal([1, 16, k], key: MLXRandom.key(UInt64(0x5744_0000 + 16 * p + k))) * sc).asType(.bfloat16)
let want = concatenated((0 ..< 16).map { Qwen4ExpAffineQMM.apply(lin, x[0..., $0 ..< ($0 + 1), 0...]) }, axis: 1)
let got = chunked(x, rows: 8) { Qwen4ExpAffineQMM.apply(lin, $0, multiToken: true) }
let d = (got.view(dtype: .uint16) .!= want.view(dtype: .uint16)).sum()
CBv2DeferredHostFill.resolveBeforeEvaluation(); eval(d)
ok = got.shape == want.shape && d.item(Int.self) == 0
}
if ok { checked.insert(s) }
report.append("\(k)x\(n) \(ok ? "mt" : "16")")
}
FileHandle.standardError.write(Data("[qwen4-wide-dense] \(report.joined(separator: ", "))\n".utf8))
}
static func chunked(_ x: MLXArray, rows chunk: Int, _ body: (MLXArray) -> MLXArray) -> MLXArray {
let n = x.dim(1), tile = chunk <= 4 ? tile4 : nil
return concatenated(stride(from: 0, to: n, by: chunk).map { s in
$rows.withValue(0) { Qwen4ExpVerifyTile8.$window.withValue(tile) { body(x[0..., s ..< min(s + chunk, n), 0...]) } }
}, axis: 1)
}
private static let wideQ8V3R4Kernel = MLXFast.metalKernel(
name: "qwen4_wide_q8_v3_r4", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
source: """
static_assert(W==32&&K%256==0&&N%4==0&&alignof(packed_uint2)==4,"s");
const uint r0=threadgroup_position_in_grid.y*4u,t0=simdgroup_index_in_threadgroup*4u,lane=thread_index_in_simdgroup,WS=uint(K)/4u,GS=uint(K)/64u;
float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0,a20=0,a21=0,a22=0,a23=0,a30=0,a31=0,a32=0,a33=0;
#pragma clang loop unroll(disable)
for(uint k=0u;k<uint(K);k+=256u){
 const uint col=k+lane*8u,grp=col>>6,wi=col>>2;
 #define Q8_LX(TI,U,V,SM) uint4 pk##TI=*(const device uint4*)(x+size_t(t0+uint(TI))*uint(K)+col); vec<T,4> U=as_type<vec<T,4>>(pk##TI.xy),V=as_type<vec<T,4>>(pk##TI.zw); float SM=0.0f; _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j)SM+=float(U[j]); _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j)SM+=float(V[j]);
 Q8_LX(0,u0,v0,sm0); Q8_LX(1,u1,v1,sm1); Q8_LX(2,u2,v2,sm2); Q8_LX(3,u3,v3,sm3);
 #undef Q8_LX
 #define Q8_DR(R,A0,A1,A2,A3) { uint rr=r0+uint(R),gg=rr*GS+grp; uint2 pw=uint2(*(const device packed_uint2*)(w+rr*WS+wi)); uchar4 lo=as_type<uchar4>(pw.x),hi=as_type<uchar4>(pw.y); float sc=float(scales[gg]),bi=float(biases[gg]); float q0=0,q1=0,q2=0,q3=0; _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j){ float wl=float(lo[j]); q0+=float(u0[j])*wl; q1+=float(u1[j])*wl; q2+=float(u2[j])*wl; q3+=float(u3[j])*wl; } _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j){ float wh=float(hi[j]); q0+=float(v0[j])*wh; q1+=float(v1[j])*wh; q2+=float(v2[j])*wh; q3+=float(v3[j])*wh; } A0+=sc*q0+sm0*bi; A1+=sc*q1+sm1*bi; A2+=sc*q2+sm2*bi; A3+=sc*q3+sm3*bi; }
 Q8_DR(0,a00,a10,a20,a30); Q8_DR(1,a01,a11,a21,a31); Q8_DR(2,a02,a12,a22,a32); Q8_DR(3,a03,a13,a23,a33);
 #undef Q8_DR
}
const float s0=qwen4_lane_sum4_reg(a00,a01,a02,a03,lane),s1=qwen4_lane_sum4_reg(a10,a11,a12,a13,lane);
const float s2=qwen4_lane_sum4_reg(a20,a21,a22,a23,lane),s3=qwen4_lane_sum4_reg(a30,a31,a32,a33,lane);
if(lane<4u){ y[size_t(t0+0u)*uint(N)+r0+lane]=T(s0); y[size_t(t0+1u)*uint(N)+r0+lane]=T(s1); y[size_t(t0+2u)*uint(N)+r0+lane]=T(s2); y[size_t(t0+3u)*uint(N)+r0+lane]=T(s3); }
""", header: Qwen4ExpLaneSums.header, ensureRowContiguous: true)
private static let wideQ8R8Kernel = MLXFast.metalKernel(
name: "qwen4_wide_q8_r8", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
source: """
static_assert(W==32&&K%256==0&&N%8==0&&alignof(packed_uint2)==4,"s");
constexpr int TPG=4;
const uint r0=threadgroup_position_in_grid.y*8u,t0=simdgroup_index_in_threadgroup*4u,lane=thread_index_in_simdgroup,WS=uint(K)/4u,GS=uint(K)/64u;
float acc[4][8]={};
#pragma clang loop unroll(disable)
for(uint k=0u;k<uint(K);k+=256u){
 uint col=k+lane*8u,grp=col>>6,wi=col>>2;vec<T,4> u[4],v[4];float sm[4];
 _Pragma("clang loop unroll(full)") for(int t=0;t<4;++t){
  uint4 pk=*(const device uint4*)(x+size_t(t0+uint(t))*uint(K)+col);
  u[t]=as_type<vec<T,4>>(pk.xy);v[t]=as_type<vec<T,4>>(pk.zw);float s=0.0f;
  for(int j=0;j<4;++j)s+=float(u[t][j]);for(int j=0;j<4;++j)s+=float(v[t][j]);sm[t]=s;
 }
 _Pragma("clang loop unroll(full)") for(int r=0;r<8;++r){
  uint rr=r0+uint(r),gg=rr*GS+grp;uint2 pw=uint2(*(const device packed_uint2*)(w+rr*WS+wi));
  uchar4 lo=as_type<uchar4>(pw.x),hi=as_type<uchar4>(pw.y);float sc=float(scales[gg]),bi=float(biases[gg]);
  _Pragma("clang loop unroll(full)") for(int t=0;t<4;++t){
   float q=0.0f;for(int j=0;j<4;++j)q+=float(u[t][j])*float(lo[j]);for(int j=0;j<4;++j)q+=float(v[t][j])*float(hi[j]);
   acc[t][r]+=sc*q+sm[t]*bi;
  }
 }
}
_Pragma("clang loop unroll(full)") for(int t=0;t<4;++t)_Pragma("clang loop unroll(full)") for(int r=0;r<8;++r){
 float val=simd_sum(acc[t][r]);if(lane==0u)y[size_t(t0+uint(t))*uint(N)+r0+uint(r)]=T(val);
}
""", header: "", ensureRowContiguous: true)
private static let wideQ8V3R2Kernel = MLXFast.metalKernel(
name: "qwen4_wide_q8_v3_r2", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
source: """
static_assert(W==32&&K%256==0&&N%4==0&&alignof(packed_uint2)==4,"s");
const uint r0=threadgroup_position_in_grid.y*4u,t0=threadgroup_position_in_grid.z*16u+simdgroup_index_in_threadgroup*2u,lane=thread_index_in_simdgroup,WS=uint(K)/4u,GS=uint(K)/64u;
float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;
#pragma clang loop unroll(disable)
for(uint k=0u;k<uint(K);k+=256u){
 const uint col=k+lane*8u,grp=col>>6,wi=col>>2;
 #define Q8_LX(TI,U,V,SM) uint4 pk##TI=*(const device uint4*)(x+size_t(t0+uint(TI))*uint(K)+col); vec<T,4> U=as_type<vec<T,4>>(pk##TI.xy),V=as_type<vec<T,4>>(pk##TI.zw); float SM=0.0f; _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j)SM+=float(U[j]); _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j)SM+=float(V[j]);
 Q8_LX(0,u0,v0,sm0); Q8_LX(1,u1,v1,sm1);
 #undef Q8_LX
 #define Q8_DR(R,A0,A1) { uint rr=r0+uint(R),gg=rr*GS+grp; uint2 pw=uint2(*(const device packed_uint2*)(w+rr*WS+wi)); uchar4 lo=as_type<uchar4>(pw.x),hi=as_type<uchar4>(pw.y); float sc=float(scales[gg]),bi=float(biases[gg]); float q0=0,q1=0; _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j){ float wl=float(lo[j]); q0+=float(u0[j])*wl; q1+=float(u1[j])*wl; } _Pragma("clang loop unroll(full)") for(int j=0;j<4;++j){ float wh=float(hi[j]); q0+=float(v0[j])*wh; q1+=float(v1[j])*wh; } A0+=sc*q0+sm0*bi; A1+=sc*q1+sm1*bi; }
 Q8_DR(0,a00,a10); Q8_DR(1,a01,a11); Q8_DR(2,a02,a12); Q8_DR(3,a03,a13);
 #undef Q8_DR
}
const float s0=qwen4_lane_sum4_reg(a00,a01,a02,a03,lane),s1=qwen4_lane_sum4_reg(a10,a11,a12,a13,lane);
if(lane<4u){ y[size_t(t0+0u)*uint(N)+r0+lane]=T(s0); y[size_t(t0+1u)*uint(N)+r0+lane]=T(s1); }
""", header: Qwen4ExpLaneSums.header, ensureRowContiguous: true)
static func applyWideQ8(_ linear: Linear, _ x: MLXArray, plain: Bool) -> MLXArray? {
let w = x.dim(1)
guard plain, w == 32, x.dtype == .bfloat16, let (q, qb, k, n) = asQ8(linear),
let fn = stateLock.withLock({ wideQ8Sets[q8Key(w, k, n)] }) else { return nil }
let out = fn([x, q.weight, q.scales, qb])
return out.count == 1 ? out[0] : nil
}
static func prepareWideQ8(_ layers: [Qwen4ExpDecoderLayer]) {
stateLock.withLock { wideQ8Sets.removeAll() }
guard wideQ8Mode != "off", !CBv2CopiedWide.widths.isEmpty, raceMode != "off",
Device.defaultDevice().deviceType == .gpu else { return }
var byShape = [[Int]: [(QuantizedLinear, MLXArray)]]()
func add(_ l: Linear?) {
guard let (q, b, k, n) = asQ8(l), k % 256 == 0, n % 4 == 0, n >= 128 else { return }
byShape[[k, n], default: []].append((q, b))
}
for l in layers {
if let g = l.linearAttn {
if g.prepareFusedInputProjection(),
let f = Mirror(reflecting: g).children.first(where: { $0.label == "fusedInProj" })?.value as? Linear
{ add(f) } else { add(g.inProjQKV); add(g.inProjZ) }
add(g.outProj)
}
if let a = l.selfAttn { [a.qProj, a.oProj, a.kProj, a.vProj, a.indexer.indexQKProj].forEach(add) }
}
func base(_ q: QuantizedLinear, _ x: MLXArray) -> MLXArray {
let w = x.dim(1)
return $rows.withValue(0) {
guard let c = denseChunk(q, rows: w, plain: true) else { return Qwen4ExpAffineQMM.apply(q, x) }
let mt = c == 8 && multiTokenChecked(q)
return chunked(x, rows: c) { Qwen4ExpAffineQMM.apply(q, $0, multiToken: mt ? true : nil) }
}
}
var kept = [Int: MLXFast.MLXFastKernel.Launch]()
for (shape, all) in byShape.sorted(by: { ($0.key[1], $0.key[0]) > ($1.key[1], $1.key[0]) }) {
let (k, n) = (shape[0], shape[1])
let banks = all.count > 24 ? (0 ..< 24).map { all[$0 * (all.count - 1) / 23] } : all
for w in CBv2CopiedWide.widths where w == 32 {
var cands: [(String, MLXFast.MLXFastKernel.Launch)] = [
("r4", wideQ8V3R4Kernel.prepare(template: [("T", DType.bfloat16), ("W", w), ("K", k), ("N", n)],
grid: (32, 8 * (n / 4), 1), threadGroup: (32, 8, 1), outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])),
("r2", wideQ8V3R2Kernel.prepare(template: [("T", DType.bfloat16), ("W", w), ("K", k), ("N", n)],
grid: (32, 8 * (n / 4), 2), threadGroup: (32, 8, 1), outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])),
]
if n >= 2048 && n % 8 == 0 && banks.count >= 3 {
cands.append(("r8", wideQ8R8Kernel.prepare(template: [("T", DType.bfloat16), ("W", w), ("K", k), ("N", n)],
grid: (32, 8 * (n / 8), 1), threadGroup: (32, 8, 1), outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])))
}
let checks: [(QuantizedLinear, MLXArray, MLXArray, MLXArray)] = (0 ..< min(3, banks.count)).map { i in
let (q, qb) = banks[i]
let x = (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_0000 + w * 97 + k + n + i))) * (i == 1 ? 2.0 : 0.25)).asType(.bfloat16)
let r = base(q, x); eval(x, r); return (q, qb, x, r)
}
var exact = [(String, MLXFast.MLXFastKernel.Launch)]()
for (lbl, fn) in cands {
var ok = true
for (q, qb, x, r) in checks where ok {
let g = fn([x, q.weight, q.scales, qb])
let eq = g.count == 1 ? arrayEqual(g[0].view(dtype: .uint16), r.view(dtype: .uint16)) : MLXArray(false)
eval(eq); ok = eq.item(Bool.self)
}
if ok { exact.append((lbl, fn)) }
}
var bestLabel = "off", bestRatio = 9.9
var bestFn: MLXFast.MLXFastKernel.Launch?
if !exact.isEmpty {
if wideQ8Mode == "force" {
bestLabel = exact[0].0; bestFn = exact[0].1; bestRatio = 0.0
} else {
let xs = (0 ..< 2).map { (MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_4000 + w * 97 + k + n + $0))) * 0.25).asType(.bfloat16) }
eval(xs)
func sweep(_ fn: MLXFast.MLXFastKernel.Launch?) -> Double {
var ns: UInt64 = 0
for (idx, b) in banks.enumerated() {
let x = xs[idx & 1], t0 = DispatchTime.now().uptimeNanoseconds
eval(fn != nil ? fn!([x, b.0.weight, b.0.scales, b.1])[0] : base(b.0, x))
ns += DispatchTime.now().uptimeNanoseconds - t0
}
return Double(ns) / 1e6
}
_ = sweep(nil); for (_, fn) in exact { _ = sweep(fn) }
var bt = 0.0, cts = [Double](repeating: 0.0, count: exact.count)
for it in 0 ..< 2 {
if it % 2 == 0 { bt += sweep(nil); for j in exact.indices { cts[j] += sweep(exact[j].1) } }
else { for j in exact.indices.reversed() { cts[j] += sweep(exact[j].1) }; bt += sweep(nil) }
}
for j in exact.indices {
let r = bt > 0 ? cts[j] / bt : 9.9
if r < bestRatio { bestRatio = r; bestLabel = exact[j].0; bestFn = exact[j].1 }
}
if bestRatio >= 0.985 { bestFn = nil; bestLabel = "off" }
}
}
if let fn = bestFn { kept[q8Key(w, k, n)] = fn }
FileHandle.standardError.write(Data(String(format: "[qwen4-wide-q8] W=%d %dx%d: ratio=%.4f -> %@\n", w, k, n, bestRatio, bestLabel).utf8))
}
}
stateLock.withLock { wideQ8Sets = kept }
}
static func coldRace(
_ model: Qwen4ExpTextModelInner, planeHead: Qwen4ExpPlaneHead, lmHead: Linear?,
validLimit: Int, hcWindow: Qwen4ExpHCWindow, verifyTile8: Qwen4ExpVerifyTile8
) {
stateLock.withLock { racedOK.removeAll() }
guard !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu, raceMode != "off" else { return }
defer { Memory.clearCache() }
let useP8 = planeHead.hasPair8
let eligible = CBv2CopiedWide.widths.filter {
Qwen4ExpGDNDeferred.active(positions: $0)
&& Qwen4ExpPairExperts.wideIsServed(windows: $0 / 4)
&& PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: $0)
&& Qwen4ExpCompiledMoE.isEnabled && Qwen4ExpFusions.isEnabled
&& (!useP8 || planeHead.supportsWide(width: $0, limit: validLimit))
}
if raceMode == "force" {
stateLock.withLock { racedOK = Set(eligible) }
FileHandle.standardError.write(Data("[qwen4-wide-race] force enabled: \(eligible.sorted())\n".utf8))
return
}
guard !eligible.isEmpty, model.layers.count >= 12, let lmHead else { return }
let hc4 = hcWindow.window(rows: 4), t4 = verifyTile8.window(rows: 4), nS = 12
let sample = (0 ..< nS).map { model.layers[$0 * (model.layers.count - 1) / (nS - 1)] }
let headScale = Double(nS) / Double(model.layers.count), nAttn = Double(sample.filter { $0.selfAttn != nil }.count)
let maxW = eligible.max() ?? 32
var iX = [MLXArray](), iH = [MLXArray](), iI = [MLXArray](), iO = [MLXArray](), gS = [(MLXArray, MLXArray)](), ev = [MLXArray]()
for i in 0 ..< nS {
let hc = sample[i].attnHyperConnection.hcCount
let x = (MLXRandom.normal([1, maxW, 2048], key: MLXRandom.key(UInt64(0x5752_0000 + i))) * 0.25).asType(.bfloat16)
let h = (MLXRandom.normal([1, maxW, hc * 2048], key: MLXRandom.key(UInt64(0x5752_8000 + i))) * 0.25).asType(.bfloat16)
let ij = (MLXRandom.normal([1, maxW, hc], key: MLXRandom.key(UInt64(0x5752_9000 + i))) * 0.25).asType(.bfloat16)
let o = (MLXRandom.normal([1, maxW, 4096], key: MLXRandom.key(UInt64(0x5752_A000 + i))) * 0.25).asType(.bfloat16)
iX.append(x); iH.append(h); iI.append(ij); iO.append(o); ev += [x, h, ij, o]
if let g = sample[i].linearAttn {
let c = (MLXRandom.normal([1, 3, g.convDim], key: MLXRandom.key(UInt64(0x5752_5000 + i))) * 0.1).asType(.bfloat16)
let s = (MLXRandom.normal([1, g.numVHeads, 128, 128], key: MLXRandom.key(UInt64(0x5752_6000 + i))) * 0.05).asType(.float32)
gS.append((c, s)); ev += [c, s]
} else { gS.append((MLXArray(0), MLXArray(0))) }
}
let hX = (MLXRandom.normal([1, maxW, 2048], key: MLXRandom.key(0x5752_7000)) * 0.25).asType(.bfloat16)
ev.append(hX); CBv2DeferredHostFill.resolveBeforeEvaluation(); eval(ev)
func runLayer(_ i: Int, width: Int) -> [MLXArray] {
let l = sample[i], x = iX[i][0..., 0 ..< width, 0...], h = iH[i][0..., 0 ..< width, 0...]
let ij = iI[i][0..., 0 ..< width, 0...], o = iO[i][0..., 0 ..< width, 0...]
let ws = (0 ..< width / 4).map { contiguous(x[0..., (4 * $0) ..< (4 * $0 + 4), 0...]) }
var r = [MLXArray]()
$tile4.withValue(t4) { $hc4.withValue(hc4) { $rows.withValue(width > 8 ? width : 0) {
Qwen4ExpHCWindow.$current.withValue(hc4) { Qwen4ExpVerifyTile8.$window.withValue(t4) {
if width > 8 {
r += [l.attnHyperConnection.injectThenProject(branch: x, hyper: h, injection: ij).1,
l.mlpHyperConnection.injectThenProject(branch: x, hyper: h, injection: ij).1]
if let g = l.linearAttn {
let s = gS[i], p = g.projectInputs(x, B: 1, S: width)
r.append(Qwen4ExpAffineQMM.apply(g.outProj, o))
if let w = Qwen4ExpGDNDeferred.wideStep(g, qkv: p.qkv, z: p.z, a: p.a, b: p.b, convState: s.0, ssm: s.1) { r.append(w.step.normed) }
} else if let a = l.selfAttn { r += [Qwen4ExpAffineQMM.apply(a.qProj, x), Qwen4ExpAffineQMM.apply(a.oProj, o)] }
if let out = l.wideExperts.runFlat(l.mlp, x) { r.append(out) }
} else {
let (x0, x1) = (ws[0], ws[1]), (h0, h1) = (h[0..., 0 ..< 4, 0...], h[0..., 4 ..< 8, 0...])
let (i0, i1) = (ij[0..., 0 ..< 4, 0...], ij[0..., 4 ..< 8, 0...]), (o0, o1) = (o[0..., 0 ..< 4, 0...], o[0..., 4 ..< 8, 0...])
let a = Qwen4ExpHCWindow.pairing(hyper: h0, branch: x0, inject: i0) {
(l.attnHyperConnection.injectThenProject(branch: x0, hyper: h0, injection: i0),
l.attnHyperConnection.injectThenProject(branch: x1, hyper: h1, injection: i1)) }
let m = Qwen4ExpHCWindow.pairing(hyper: h0, branch: x0, inject: i0) {
(l.mlpHyperConnection.injectThenProject(branch: x0, hyper: h0, injection: i0),
l.mlpHyperConnection.injectThenProject(branch: x1, hyper: h1, injection: i1)) }
r += [a.0.1, a.1.1, m.0.1, m.1.1]
if let g = l.linearAttn {
let s = gS[i]
if let pi = g.pairedInputs(x0, x1) {
if let ps = Qwen4ExpGDNDeferred.pairStep(g, qkv: pi.both.qkv, z: pi.both.z, a: pi.both.a, b: pi.both.b, convState: s.0, ssm: s.1) { r.append(ps.normed) }
r.append(pi.both.qkv)
} else { r.append(g.projectInputs(x, B: 1, S: 8).qkv) }
r += Qwen4ExpVerifyTile8.pairOutput(g.outProj, o0, o1).map { [$0.0, $0.1] } ?? [Qwen4ExpAffineQMM.apply(g.outProj, o)]
} else if let a = l.selfAttn {
r += a.pairedProjections(x0, x1)?.joined ?? [Qwen4ExpAffineQMM.apply(a.qProj, x)]
let po = a.pairedOutput(o0, o1); r += [po.0, po.1]
}
if let out = l.pairedExperts.run(l.mlp, x0, x1) { r += [out.0, out.1] }
}
} }
} } }
return r
}
func timeWidth(_ w: Int) -> Double {
var lNs: UInt64 = 0
for i in 0 ..< nS {
let r = runLayer(i, width: w), t0 = DispatchTime.now().uptimeNanoseconds
if !r.isEmpty { eval(r) }
lNs += DispatchTime.now().uptimeNanoseconds - t0
}
let hx = hX[0..., 0 ..< w, 0...], t0 = DispatchTime.now().uptimeNanoseconds
if useP8 {
if w > 8, let p = planeHead.pickWide(lmHead, mixed: hx, limit: validLimit) { eval(p.tokens, p.nonFinite) }
else if let p = planeHead.pickPair8(lmHead, a: hx[0..., 0 ..< 4, 0...], b: hx[0..., 4 ..< 8, 0...], limit: validLimit) { eval(p.a.tokens, p.b.tokens) }
} else {
var hr = [MLXArray]()
for c in stride(from: 0, to: w, by: 4) {
if let p = planeHead.pick(lmHead, x: hx[0..., c ..< (c + 4), 0...], limit: validLimit) { hr += [p.tokens, p.nonFinite] }
}
if !hr.isEmpty { eval(hr) }
}
return (Double(lNs) + Double(DispatchTime.now().uptimeNanoseconds - t0) * headScale) / 1e6
}
var sdpaAdd = [Int: Double](), sdpaAdd8 = [Int: Double]()
for w in eligible {
if let (wm, pm) = Qwen4PagedVerifySDPA.benchWidePair8(width: w), nAttn > 0 {
sdpaAdd[w] = (wm / 12.0) * nAttn
sdpaAdd8[w] = (pm / (12.0 * Double(w / 8))) * nAttn
FileHandle.standardError.write(Data(String(format: "[qwen4-sdpa-race] W=%d: %.3f vs %dxp8 %.3f ms\n", w, wm, w / 8, pm).utf8))
}
}
for w in [8] + eligible { _ = timeWidth(w) }
var tot = [Int: Double]()
for it in 0 ..< 2 {
for w in (it % 2 == 0 ? [8] + eligible : eligible + [8]) { tot[w, default: 0] += timeWidth(w) }
}
var passed = Set<Int>()
for w in eligible {
let w8PerTok = ((tot[8] ?? 0) * 0.5 + (sdpaAdd8[w] ?? 0)) / 8.0
let wPerTok = ((tot[w] ?? 0) * 0.5 + (sdpaAdd[w] ?? 0)) / Double(w)
let ratio = w8PerTok > 0 ? wPerTok / w8PerTok : 9.9
let ok = ratio < raceCutoff
if ok { passed.insert(w) }
FileHandle.standardError.write(Data(String(format: "[qwen4-wide-race] W=%d: %.3f vs w8 %.3f ms/tok (ratio=%.3f, cut=%.2f) -> %@\n", w, wPerTok, w8PerTok, ratio, raceCutoff, ok ? "ENABLED" : "REJECTED").utf8))
}
stateLock.withLock { racedOK = passed }
planeHead.resetPair8State()
}
static func serves(width: Int, position: Int, tokenBudget: Int) -> Bool {
guard width == 32, CBv2CopiedWide.widths.contains(width), position >= 0,
stateLock.withLock({ racedOK.contains(width) }),
Qwen4ExpGDNDeferred.active(positions: width),
Qwen4ExpPairExperts.wideIsServed(windows: width / 4),
PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: width),
Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled
else { return false }
return position + width <= tokenBudget
}
static func width(of tokens: MLXArray) -> Int {
guard tokens.ndim == 2, tokens.dim(0) == 1 else { return 0 }
let w = tokens.dim(1)
guard w == 32, CBv2CopiedWide.widths.contains(w) else { return 0 }
if logServed && stateLock.withLock({ loggedWidths.insert(w).inserted }) {
FileHandle.standardError.write(Data("[qwen4-wide] served W=\(w)\n".utf8))
}
return w
}
static func experts(_ layer: Qwen4ExpDecoderLayer, _ x: MLXArray) -> MLXArray? {
guard rows == 32, x.shape == [1, rows, 2048], x.dtype == .bfloat16 else { return nil }
return layer.wideExperts.runFlat(layer.mlp, x)
}
}
extension Qwen4ExpTextModel: CBv2MTPWideVerifyServing {
package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
Qwen4ExpWideWindow.serves(width: width, position: position, tokenBudget: configuration.indexerBudget)
}
}
extension Qwen4ExpModel: CBv2MTPWideVerifyServing {
package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
languageModel.cbv2ServesWideVerify(width: width, position: position)
}
}
