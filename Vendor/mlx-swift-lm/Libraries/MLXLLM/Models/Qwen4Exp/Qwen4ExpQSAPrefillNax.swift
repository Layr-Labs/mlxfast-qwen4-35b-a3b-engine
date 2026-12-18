// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpQSAPrefillNax {
static var enabled: Bool { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_QSA_PREFILL_D256_NAX") }
private static let lock = NSLock()
nonisolated(unsafe) private static var verified = false
private static func okShape(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ so: Int, _ bs: Int, _ hc: Int) -> Bool {
guard [q, k, v].allSatisfy({ $0.ndim == 4 && $0.dtype == .bfloat16 && $0.dim(0) == 1 && $0.dim(3) == 256 }), (q.dim(1), k.dim(1), v.dim(1)) == (16, 2, 2) else { return false }
let l = q.dim(2), kc = k.dim(2), sp = l - so
guard v.dim(2) == kc, so >= 0, so < l, sp > 8, sp <= 512, kc == hc + l, kc <= 512 else { return false }
if bs > 0 && l > bs { let tl = sp % bs; guard bs > 8, bs % 16 == 0, so % 16 == 0, tl == 0 || tl > 8 else { return false } }
return true
}
static func attend(queries q: MLXArray, keys k: MLXArray, values v: MLXArray, scale: Float, startOffset so: Int, blockSize bs: Int, historyCount hc: Int, gate: MLXArray?) -> (output: MLXArray, gated: Bool)? {
guard enabled, lock.withLock({ verified }), okShape(q, k, v, so, bs, hc) else { return nil }
return run(q, k, v, scale, so, bs, hc, gate)
}
private static func run(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ sc: Float, _ so: Int, _ bs: Int, _ hc: Int, _ gate: MLXArray?) -> (output: MLXArray, gated: Bool) {
let l = q.dim(2), sp = l - so, qt = (sp + 15) / 16, prm = MLXArray([Int32(l), Int32(so), Int32(bs), Int32(hc), Int32(bitPattern: sc.bitPattern)])
if let gate, so == 0, gate.ndim == 4, gate.dtype == .bfloat16, gate.shape == [1, l, 16, 256] {
return (gatedK([q, k, v, gate, prm], template: [("T", DType.bfloat16)], grid: (32, 128, qt), threadGroup: (32, 8, 1), outputShapes: [[1, sp, 16, 256]], outputDTypes: [.bfloat16])[0], true)
}
return (ungatedK([q, k, v, prm], template: [("T", DType.bfloat16)], grid: (32, 128, qt), threadGroup: (32, 8, 1), outputShapes: [[1, 16, sp, 256]], outputDTypes: [.bfloat16])[0], false)
}
private static func refB(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ sc: Float, _ bs: Int, _ hc: Int) -> MLXArray {
func sd(_ a: MLXArray, _ b: MLXArray, _ c: MLXArray) -> MLXArray { MLXFast.scaledDotProductAttention(queries: a, keys: b, values: c, scale: sc, mask: .causal) }
let l = q.dim(2); guard bs > 0 && l > bs else { return sd(q, k, v) }
var os = [MLXArray](), o = 0
while o < l { let c = min(bs, l - o), e = hc + o + c; os.append(sd(q[0..., 0..., o..<(o + c), 0...], k[0..., 0..., 0..<e, 0...], v[0..., 0..., 0..<e, 0...])); o += c }
return os.count == 1 ? os[0] : concatenated(os, axis: 2)
}
static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
lock.withLock { verified = false }; PagedLayerCache.qwen4PrefillD256Override = nil
func log(_ s: String) { FileHandle.standardError.write(Data("[qwen4-qsa-prefill-d256-nax] \(s)\n".utf8)) }
guard enabled else { log("off"); return }
guard !layers.isEmpty, Device.defaultDevice().deviceType == .gpu, GPU.gemma4ExpertQMMDiagnostics().naxAvailable, let a = layers.first(where: { $0.selfAttn != nil })?.selfAttn, (a.attentionHeads, a.kvHeads, a.headDim) == (16, 2, 256) else { log("off (ineligible)"); return }
let t0 = DispatchTime.now().uptimeNanoseconds; CBv2DeferredHostFill.resolveBeforeEvaluation(); let sc: Float = 0.0625
var rc: (q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray)?
let ok: Bool = (try? withError { fault -> Bool in
for (i, (l, hc, bs)) in [(512, 0, 128), (256, 0, 128), (128, 128, 128), (77, 0, 128)].enumerated() {
let kL = hc + l
for (ti, m) in [Float(1.0), 6.0].enumerated() {
let ks = MLXRandom.split(key: MLXRandom.key(UInt64(0x5153_A256 + i * 16 + ti)), into: 3)
let qg = (MLXRandom.normal([1, l, 16, 512], key: ks[0]) * m).asType(.bfloat16), qp = qg.split(parts: 2, axis: -1), q = qp[0].transposed(0, 2, 1, 3), g = qp[1]
let k = (MLXRandom.normal([1, 2, kL, 256], key: ks[1]) * m).asType(.bfloat16), vr = MLXRandom.normal([1, kL, 2, 256], key: ks[2]).asType(.bfloat16), v = vr.transposed(0, 2, 1, 3)
try checkedEval([qg, k, vr])
guard okShape(q, k, v, 0, bs, hc) else { return false }
let wu = refB(q, k, v, sc, bs, hc), wg = Qwen35DecodeFusions.sigmoidGate(wu.transposed(0, 2, 1, 3), g), gu = run(q, k, v, sc, 0, bs, hc, nil), gg = run(q, k, v, sc, 0, bs, hc, g)
try fault.check(); guard !gu.gated, gg.gated, gu.output.shape == wu.shape, gg.output.shape == wg.shape else { return false }
let s0 = all(gu.output.view(dtype: .uint16) .== wu.view(dtype: .uint16)), s1 = all(gg.output.view(dtype: .uint16) .== wg.view(dtype: .uint16))
try checkedEval([s0, s1]); try fault.check(); guard s0.item(Bool.self), s1.item(Bool.self) else { return false }
if l == 512 && hc == 0 && ti == 0 { rc = (q, k, v, g) }
}
}
return true
}) ?? false
let ms = { (DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000 }
guard ok else { log("ERR 0-ULP check failed (\(ms()) ms)"); return }
var note = "", adopt = true
if let r = rc, let res = (try? withError { fault -> (won: Bool, ratio: Double) in
let o = try Qwen4ExpPrefillMoEAhead.coldRace(pairs: 8, cutoff: 0.99) { alt in
let y = alt ? run(r.q, r.k, r.v, sc, 0, 128, 0, r.g).output : Qwen35DecodeFusions.sigmoidGate(refB(r.q, r.k, r.v, sc, 128, 0).transposed(0, 2, 1, 3), r.g)
try fault.check(); return [y]
}
try fault.check(); return o
}) { adopt = res.won; note = String(format: " ratio=%.4f(%@)", res.ratio, res.won ? "win" : "kept") }
if adopt {
lock.withLock { verified = true }
PagedLayerCache.qwen4PrefillD256Override = { Self.attend(queries: $0, keys: $1, values: $2, scale: $3, startOffset: $4, blockSize: $5, historyCount: $6, gate: $7) }
}
log("ok 0-ULP\(note) (\(ms()) ms)")
}
private static let hdr = MiMoV26NAXMetalSources.mlxHeader + "\n" + #"""
using namespace metal; using namespace mlx::steel;
struct QSig { template <typename T> T operator()(T x) thread { auto y = 1 / (1 + metal::precise::exp(metal::abs(x))); return (x < 0) ? y : 1 - y; } };
template <typename T, short TR, short TC>
METAL_FUNC void qsa_ld(thread NAXTile<T, TR, TC>& t, const device T* b, int64_t rs, int64_t cs, short vr) {
if (cs == 1) { if (vr >= TR * 16) t.load(b, int(rs)); else t.load_rows(b, int(rs), vr); return; }
short2 sc = BaseNAXFrag::get_coord();
STEEL_PRAGMA_UNROLL for (short fr = 0; fr < TR; ++fr) STEEL_PRAGMA_UNROLL for (short fc = 0; fc < TC; ++fc) {
auto& fg = t.frag_at(fr, fc);
STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; ++i) { short r = fr * 16 + sc.y + i * 8; STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; ++j) fg[i * 4 + j] = (r < vr) ? b[int64_t(r) * rs + int64_t(fc * 16 + sc.x + j) * cs] : T(0); }
}
}
"""# + "\n"
private static func src(_ g: Bool) -> String {
let ep = g ? #"""
NAXTile<T, 1, 2> Gt, Ot;
qsa_ld(Gt, gate + int64_t(qb) * gate_strides[1] + int64_t(hd) * gate_strides[2] + int64_t(dc) * gate_strides[3], gate_strides[1], gate_strides[3], qr);
STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; ++e) Ot.elems()[e] = static_cast<T>(Ot0.elems()[e]) * QSig()(Gt.elems()[e]);
device T* dst = out + int64_t(qb - so) * 4096 + int64_t(hd) * 256 + dc;
if (qr >= 16) Ot.store(dst, 4096); else Ot.store_rows(dst, 4096, qr);
"""# : #"""
NAXTile<T, 1, 2> Ot;
STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; ++e) Ot.elems()[e] = static_cast<T>(Ot0.elems()[e]);
device T* dst = out + (int64_t(hd) * (L - so) + int64_t(qb - so)) * 256 + dc;
if (qr >= 16) Ot.store(dst, 256); else Ot.store_rows(dst, 256, qr);
"""#
return #"""
constexpr int KCAP = 512;
uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
int hd = int(threadgroup_position_in_grid.y), qt = int(threadgroup_position_in_grid.z);
int L = params[0], so = params[1], bs = params[2], hc = params[3], qb = so + qt * 16;
T qsc = static_cast<T>(as_type<float>(uint(params[4])));
short qr = short(min(16, L - qb)); if (qr <= 0) return;
int kl = hc + L; if (bs > 0 && L > bs) { int bo = so + ((qb - so) / bs) * bs; kl = hc + bo + min(bs, L - bo); }
int kvh = hd >> 3;
const device T* qh = queries + int64_t(hd) * queries_strides[1] + int64_t(qb) * queries_strides[2];
const device T* kh = keys + int64_t(kvh) * keys_strides[1], *vh = values + int64_t(kvh) * values_strides[1];
threadgroup T sp[16 * KCAP];
for (int kp = 0; kp < kl; kp += 256) {
int kc = kp + int(sg) * 32;
if (kc < kl) {
short kv = short(min(32, kl - kc)); NAXTile<float, 1, 2> St; St.clear();
STEEL_PRAGMA_NO_UNROLL for (int d = 0; d < 256; d += 32) {
NAXTile<T, 1, 2> Qt; qsa_ld(Qt, qh + int64_t(d) * queries_strides[3], queries_strides[2], queries_strides[3], qr);
STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; ++e) Qt.elems()[e] = qsc * Qt.elems()[e];
NAXTile<T, 2, 2> Kt; qsa_ld(Kt, kh + int64_t(kc) * keys_strides[2] + int64_t(d) * keys_strides[3], keys_strides[2], keys_strides[3], kv);
tile_matmad_nax(St, Qt, metal::bool_constant<false>{}, Kt, metal::bool_constant<true>{});
}
NAXTile<T, 1, 2> Sb; STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; ++e) Sb.elems()[e] = static_cast<T>(St.elems()[e]);
Sb.template store<T, KCAP, 1>(sp + kc);
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
int kp32 = (kl + 31) & ~31, smds = ((kl + 3) / 4 + 31) / 32; T msk = as_type<T>(ushort(0xFF7F));
for (int rs = 0; rs < 2; ++rs) {
int r = int(sg) + rs * 8; threadgroup T* row = sp + r * KCAP;
if (r < int(qr)) {
int qp = hc + qb + r; float mx = -metal::numeric_limits<float>::max();
for (int c = 0; c < smds; ++c) { int bj = c * 128 + int(lane) * 4; for (int i = 0; i < 4; ++i) { int j = bj + i; float ld = (j < kl) ? float(qp >= j ? row[j] : msk) : -metal::numeric_limits<float>::infinity(); mx = (mx < ld) ? ld : mx; } }
mx = simd_max(mx); float ex[4][4], cs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (int c = 0; c < smds; ++c) { int bj = c * 128 + int(lane) * 4; float np = 0.0f; for (int i = 0; i < 4; ++i) { int j = bj + i; float ld = (j < kl) ? float(qp >= j ? row[j] : msk) : -metal::numeric_limits<float>::infinity(); float e = metal::fast::exp(ld - mx); ex[c][i] = e; np += e; } cs[c] = simd_sum(np); }
float inv = 1.0f / simd_sum((int(lane) < smds) ? cs[lane] : 0.0f);
for (int c = 0; c < smds; ++c) { int bj = c * 128 + int(lane) * 4; for (int i = 0; i < 4; ++i) { int j = bj + i; if (j < kl) row[j] = static_cast<T>(ex[c][i] * inv); else if (j < kp32) row[j] = T(0); } }
} else { for (int j = int(lane); j < kp32; j += 32) row[j] = T(0); }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
int dc = int(sg) * 32; NAXTile<float, 1, 2> Ot0; Ot0.clear();
STEEL_PRAGMA_NO_UNROLL for (int k = 0; k < kl; k += 32) {
NAXTile<T, 1, 2> Pt; Pt.template load<T, KCAP, 1>(sp + k);
NAXTile<T, 2, 2> Vt; qsa_ld(Vt, vh + int64_t(k) * values_strides[2] + int64_t(dc) * values_strides[3], values_strides[2], values_strides[3], short(min(32, kl - k)));
tile_matmad_nax(Ot0, Pt, metal::bool_constant<false>{}, Vt, metal::bool_constant<false>{});
}
"""# + "\n" + ep
}
private static let ungatedK = MLXFast.metalKernel(name: "qwen4_qsa_prefill_d256_nax", inputNames: ["queries", "keys", "values", "params"], outputNames: ["out"], source: src(false), header: hdr, ensureRowContiguous: false, mathMode: .safe)
private static let gatedK = MLXFast.metalKernel(name: "qwen4_qsa_prefill_d256_nax_gated", inputNames: ["queries", "keys", "values", "gate", "params"], outputNames: ["out"], source: src(true), header: hdr, ensureRowContiguous: false, mathMode: .safe)
}
