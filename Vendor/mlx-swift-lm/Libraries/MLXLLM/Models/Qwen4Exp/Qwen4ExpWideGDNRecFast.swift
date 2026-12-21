// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// Clean 0-ULP wide GDN recurrence (quadCol H=4/R=1, octoCol H=8/R=1), chunked norm (4/8),
// Preserves tape.dim(2)==3, pendingReplay, 0 B weight RAM.
// Gated by 3-scale uint16/uint32 parity + >72 MiB multi-bank cold races (<0.975).
// Kill: DARKBLOOM_QWEN4_WIDE_GDN_REC_FAST=0, _NORM_CHUNK=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideGDNRecFast {
    private enum Mode { case off, auto, force }
    private static func mode(_ k: String) -> Mode {
        let r = Qwen4ExpEnvironment.snapshot[k]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["0", "false", "no", "off"].contains(r) ? .off : (r == "force" ? .force : .auto)
    }
    private static let recMode = mode("DARKBLOOM_QWEN4_WIDE_GDN_REC_FAST")
    private static let normMode = mode("DARKBLOOM_QWEN4_WIDE_GDN_NORM_CHUNK")
    private typealias Launch = MLXFast.MLXFastKernel.Launch

    private static let recHeader = """
#include <metal_stdlib>
using namespace metal;
template <typename T>
__attribute__((always_inline)) inline uint4 gdn_u4(const device T* p) {
  if ((reinterpret_cast<ulong>(p) & 15ul) == 0ul) return *(const device uint4*)p;
  vec<T, 4> a, b;
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 4; ++i) { a[i] = p[i]; b[i] = p[4 + i]; }
  return uint4(as_type<uint2>(a), as_type<uint2>(b));
}
__attribute__((always_inline)) inline float4 gdn_f4(const device float* p) {
  return (reinterpret_cast<ulong>(p) & 15ul) == 0ul ? *(const device float4*)p : float4(p[0], p[1], p[2], p[3]);
}
__attribute__((always_inline)) inline void gdn_sf4(device float* p, float4 v) {
  if ((reinterpret_cast<ulong>(p) & 15ul) == 0ul) *(device float4*)p = v;
  else { p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
}
__attribute__((always_inline)) inline float gdn_k4(thread float4& st, float4 kv, float g) {
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    st *= g;
    const float s0 = fma(st[0], kv[0], 0.0f);
    const float3 p3 = st.yzw * kv.yzw;
    const float s1 = s0 + p3.x, e1 = (s1 - s0) - p3.x;
    const float c2 = p3.y - e1, s2 = s1 + c2, e2 = (s2 - s1) - c2;
    return s2 + (p3.z - e2);
  }
}
__attribute__((always_inline)) inline float gdn_d4(float4 st, float4 qv) {
  float o = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 4; ++i) o += st[i] * qv[i];
  return o;
}
"""

    private static func colSource(octo: Bool, fold: Bool) -> String {
        let sIn = fold ? "base" : "state_in", sOut = fold ? "o" : "state_final", gb = fold ? "gb" : "tape_gb"
        let ps = octo ? "2u" : "3u", cm = octo ? "3u" : "7u", rSG = octo ? "8u" : "4u"
        let cL = octo ? "32u" : "16u", hc = octo ? "8u" : "4u", pc = octo ? "4u" : "2u"
        let red = octo
            ? "float z=((kv[0]+kv[1])+(kv[2]+kv[3]))+((kv[4]+kv[5])+(kv[6]+kv[7]));z+=simd_shuffle_xor(z,ushort(1));z+=simd_shuffle_xor(z,ushort(2));\n"
            : "float z=(kv[0]+kv[1])+(kv[2]+kv[3]);z+=simd_shuffle_xor(z,ushort(1));z+=simd_shuffle_xor(z,ushort(2));z+=simd_shuffle_xor(z,ushort(4));\n"
        let outSec: String
        if fold {
            outSec = ""
        } else if octo {
            outSec = """
const device T* qp=tp+cur*(3u*HV*D); float ow[8];
_Pragma("clang loop unroll(full)")
for(uint p=0u;p<4u;++p){const uint4 rq=gdn_u4(qp+8u*p);ow[2u*p]=gdn_d4(st[2u*p],float4(as_type<V>(rq.xy)));ow[2u*p+1u]=gdn_d4(st[2u*p+1u],float4(as_type<V>(rq.zw)));}
float oz=((ow[0]+ow[1])+(ow[2]+ow[3]))+((ow[4]+ow[5])+(ow[6]+ow[7]));
oz+=simd_shuffle_xor(oz,ushort(1)); oz+=simd_shuffle_xor(oz,ushort(2));
const ushort b0=as_type<ushort>(static_cast<T>(oz)),b1=simd_shuffle(b0,ushort(hb+4u)),b2=simd_shuffle(b0,ushort(hb+8u)),b3=simd_shuffle(b0,ushort(hb+12u));
if((lane&15u)==0u) *(device ushort4*)(yp+(lane>>2u))=ushort4(b0,b1,b2,b3);
yp+=HV*D;
"""
        } else {
            outSec = """
float oz=(gdn_d4(st[0],float4(as_type<V>(rq0.xy)))+gdn_d4(st[1],float4(as_type<V>(rq0.zw))))+(gdn_d4(st[2],float4(as_type<V>(rq1.xy)))+gdn_d4(st[3],float4(as_type<V>(rq1.zw))));
oz+=simd_shuffle_xor(oz,ushort(1)); oz+=simd_shuffle_xor(oz,ushort(2)); oz+=simd_shuffle_xor(oz,ushort(4));
const ushort b0=as_type<ushort>(static_cast<T>(oz)),b1=simd_shuffle(b0,ushort(8)),b2=simd_shuffle(b0,ushort(16)),b3=simd_shuffle(b0,ushort(24));
if(lane==0u) *(device ushort4*)yp=ushort4(b0,b1,b2,b3);
yp+=HV*D;
"""
        }
        let qPre = (!fold && !octo) ? "const device T* qp=tp+cur*(3u*HV*D); const uint4 rq0=gdn_u4(qp),rq1=gdn_u4(qp+8u);\n" : ""
        let lHead = fold ? "const uint lim=keep_in[0];\nif(lim>0u)" : "constexpr uint lim=uint(S);\n"
        let pCond = fold ? "if(cur+1u<lim)" : "if(S>=64||cur+1u<lim)"
        let pNext = fold ? "cur+1u" : "min(cur+1u,lim-1u)"
        let unroll = (fold || octo) ? "4" : "8"
        let ypD = fold ? "" : "device T* yp=y+hv*D+row0;\n"
        let hbD = (!fold && octo) ? "const ushort hb=ushort(lane&16u);\n" : ""
        return """
constexpr uint HV=32u,D=128u; using V=metal::vec<T,4>;
const uint lane=thread_index_in_simdgroup,hv=threadgroup_position_in_grid.z;
const uint part=lane>>\(ps),cl=lane&\(cm),row0=(threadgroup_position_in_grid.y*uint(G)+simdgroup_index_in_threadgroup)*\(rSG),row=row0+part;
const device float* sp=\(sIn)+(hv*D+row)*D+\(cL)*cl;
float4 st[\(hc)];
_Pragma("clang loop unroll(full)")
for(uint h=0u;h<\(hc);++h) st[h]=gdn_f4(sp+4u*h);
\(lHead){
const device T* tp=tape+hv*D+\(cL)*cl;
const device T* vp=tape+(2u*HV+hv)*D+row;
const device float2* gp=(const device float2*)\(gb)+hv;
\(ypD)\(hbD)float2 ngb=gp[0]; uint4 nk[\(pc)];
_Pragma("clang loop unroll(full)")
for(uint p=0u;p<\(pc);++p) nk[p]=gdn_u4(tp+HV*D+8u*p);
T nv=vp[0];
_Pragma("clang loop unroll_count(\(unroll))")
for(uint cur=0u;cur<lim;++cur){
\(qPre)const float g_v=ngb.x,b_v=ngb.y; const T vh=nv; float kv[\(hc)];
_Pragma("clang loop unroll(full)")
for(uint p=0u;p<\(pc);++p){kv[2u*p]=gdn_k4(st[2u*p],float4(as_type<V>(nk[p].xy)),g_v);kv[2u*p+1u]=gdn_k4(st[2u*p+1u],float4(as_type<V>(nk[p].zw)),g_v);}
\(red)const float dl=(static_cast<float>(vh)-z)*b_v;
_Pragma("clang loop unroll(full)")
for(uint p=0u;p<\(pc);++p){st[2u*p]+=float4(as_type<V>(nk[p].xy))*dl;st[2u*p+1u]+=float4(as_type<V>(nk[p].zw))*dl;}
\(pCond){
  const uint nx=\(pNext);const device T* kp=tp+nx*(3u*HV*D)+HV*D;ngb=gp[nx*HV];
  _Pragma("clang loop unroll(full)")
  for(uint p=0u;p<\(pc);++p) nk[p]=gdn_u4(kp+8u*p);
  nv=vp[nx*(3u*HV*D)];
}
\(outSec)}
}
device float* so=\(sOut)+(hv*D+row)*D+\(cL)*cl;
_Pragma("clang loop unroll(full)")
for(uint h=0u;h<\(hc);++h) gdn_sf4(so+4u*h,st[h]);
"""
    }

    private static let normChunkSource = """
using V=metal::vec<T,4>; constexpr int HV=32,D=128;
const uint lane=thread_index_in_simdgroup,hv=threadgroup_position_in_grid.y*uint(TG_SG)+simdgroup_index_in_threadgroup,base_s=threadgroup_position_in_grid.z*uint(CHUNK);
const V wp=qwen4_gdn_read4(nw+4*lane*nw_strides[0],nw_strides[0]); const float ev=eps[0];
_Pragma("clang loop unroll(full)")
for(uint dt=0u;dt<uint(CHUNK);++dt){
  const uint ns=base_s+dt;
  const V z=qwen4_gdn_read4(zg+ns*zg_strides[1]+hv*zg_strides[2]+4*lane*zg_strides[3],zg_strides[3]);
  float gt[4]; for(int i=0;i<4;++i) gt[i]=Qwen4StepSigmoid()(static_cast<float>(z[i]));
  const V vals=*(const device V*)(yr+(ns*HV+hv)*D+4*lane);
  float tx[4]; float acc=0.0f; for(int i=0;i<4;++i){tx[i]=vals[i];acc+=tx[i]*tx[i];}
  const float im=metal::precise::rsqrt(simd_sum(acc)/D+ev);
  V res; for(int i=0;i<4;++i){const T nm=wp[i]*static_cast<T>(tx[i]*im);res[i]=static_cast<T>(gt[i]*static_cast<float>(nm));}
  *(device V*)(y+(ns*HV+hv)*D+4*lane)=res;
  float s0=0.0f; for(int i=0;i<4;++i) s0+=static_cast<float>(res[i]);
  const uint2 oth=simd_shuffle_down(as_type<uint2>(res),1);
  if((lane&1u)==0u){const float4 v=float4(as_type<V>(oth));y_sums[(ns*HV+hv)*(D/8)+(lane>>1u)]=(((s0+v.x)+v.y)+v.z)+v.w;}
}
"""

    private static let quadColK = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_rec_quadcol", inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: colSource(octo: false, fold: false),
        header: recHeader, ensureRowContiguous: true)
    private static let octoColK = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_rec_octocol", inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: colSource(octo: true, fold: false),
        header: recHeader, ensureRowContiguous: true)
    private static let normChunkK = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_norm_chunk", inputNames: ["yr", "zg", "nw", "eps"],
        outputNames: ["y", "y_sums"], source: normChunkSource,
        header: Qwen4ExpGDNWideSplit.splitHeader, ensureRowContiguous: false)

    private static func raceCold(
        _ label: String, outputs: Int, trials: Int, run: (Bool, Int) throws -> [MLXArray]
    ) -> Bool {
        (try? withError { err -> Bool in
            let ok = try Qwen4ExpKernelChoice.preferAlternative(
                label, outputs: outputs, timeGraphConstruction: false, trials: trials, cutoff: 0.975, run: run)
            try err.check(); return ok
        }) ?? false
    }

    static func prepareWideRecNorm(_ w: Int, gdn: Qwen35GatedDeltaNet, qScale: MLXArray) {
        guard recMode != .off || normMode != .off, w >= 24, w % 8 == 0,
            gdn.numKHeads == 16, gdn.numVHeads == 32, gdn.convDim == 8192
        else { return }
        let inc = Qwen4ExpGDNWideSplit.currentLaunches(w)
        let nw = gdn.norm.weight, eps = ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)
        let qS1 = qScale.reshaped([1]), hv = 32, ch = 8192, end = ch + hv * 128

        struct Case { let prod: [MLXArray]; let z, st, tp, gb, yr, sf, y, ys: MLXArray }
        func mk(seed: Int, qkS: Float, stS: Float) throws -> Case? {
            func rnd(_ sh: [Int], _ k: Int, _ f: Float) -> MLXArray {
                MLXRandom.normal(sh, key: MLXRandom.key(UInt64(0x6F34_0000 + seed * 31 + k))) * f
            }
            let p = rnd([1, w, end + 2 * hv], 1, qkS).asType(.bfloat16)
            let cv = rnd([1, 3, ch], 2, qkS).asType(.bfloat16), st = rnd([1, hv, 128, 128], 3, stS).asType(.float32)
            let qkv = p[0..., 0..., 0 ..< ch], z = p[0..., 0..., ch ..< end].reshaped(1, w, hv, 128)
            let b = p[0..., 0..., end ..< (end + hv)], a = p[0..., 0..., (end + hv) ..< (end + 2 * hv)]
            let prod = [qkv, a, b, cv, gdn.conv1d.weight, gdn.aLog, gdn.dtBias, qS1]
            let rows = inc.produce(prod); guard rows.count == 3 else { return nil }
            let rO = inc.rec([st, rows[1], rows[2]]); guard rO.count == 2 else { return nil }
            let nO = inc.norm([rO[0], z, nw, eps]); guard nO.count == 2 else { return nil }
            try checkedEval([p, cv, st, rows[1], rows[2], rO[0], rO[1], nO[0], nO[1]])
            return Case(prod: prod, z: z, st: st, tp: rows[1], gb: rows[2], yr: rO[0], sf: rO[1], y: nO[0], ys: nO[1])
        }

        do {
            var parity = [Case]()
            for (i, sc) in [(Float(1), Float(0.1)), (4, 1), (0.05, 0)].enumerated() {
                guard let c = try withError({ e -> Case? in let r = try mk(seed: w * 16 + i, qkS: sc.0, stS: sc.1); try e.check(); return r }) else { return }
                parity.append(c)
            }
            var recC = [(n: String, l: Launch)](), normC = [(n: String, l: Launch)]()
            if recMode != .off {
                for (n, k, gy, g) in [("quadCol_g2", quadColK, 32, 2), ("quadCol_g1", quadColK, 32, 1),
                                      ("octoCol_g2", octoColK, 16, 2), ("octoCol_g1", octoColK, 16, 1)] {
                    let cand: Launch? = (try? withError { e -> Launch? in
                        let l = k.prepare(template: [("T", DType.bfloat16), ("S", w), ("G", g)],
                            grid: (32, gy, 32), threadGroup: (32, g, 1),
                            outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32])
                        for c in parity {
                            let got = l([c.st, c.tp, c.gb]); try e.check()
                            let eq = try Qwen4ExpWideWindows.bitEqual([c.yr, c.sf], got); guard eq else { return nil }
                        }
                        return l
                    }) ?? nil
                    if let cand { recC.append((n, cand)) }
                }
            }
            if normMode != .off {
                for (n, ck, tg) in [("norm4_tg4", 4, 4), ("norm8_tg4", 8, 4)] where w % ck == 0 {
                    let cand: Launch? = (try? withError { e -> Launch? in
                        let l = normChunkK.prepare(template: [("T", DType.bfloat16), ("CHUNK", ck), ("TG_SG", tg)],
                            grid: (32, 32, w / ck), threadGroup: (32, tg, 1),
                            outputShapes: [[1, w, 32, 128], [w * 512]], outputDTypes: [.bfloat16, .float32])
                        for c in parity {
                            let got = l([c.yr, c.z, nw, eps]); try e.check()
                            let eq = try Qwen4ExpWideWindows.bitEqual([c.y, c.ys], got); guard eq else { return nil }
                        }
                        return l
                    }) ?? nil
                    if let cand { normC.append((n, cand)) }
                }
            }
            guard !recC.isEmpty || !normC.isEmpty else {
                Qwen4ExpWideWindows.report("wide-gdn-rec-fast rows=\(w)", "no exact candidates, kept"); return
            }
            let perS = w <= 32 ? 5 : 4
            var cold = [Case](); cold.reserveCapacity(3 * perS)
            for b in 0 ..< (3 * perS) {
                guard let c = try withError({ e -> Case? in let r = try mk(seed: 1000 + w * 32 + b, qkS: 1, stS: 0.1); try e.check(); return r }) else { return }
                cold.append(c)
            }

            var bRec = inc.rec, bRecN = "incumbent"
            if recMode == .force, let f = recC.first { bRec = f.l; bRecN = f.n + "(forced)" }
            else {
                for c in recC {
                    let cur = bRec
                    if raceCold("gdn wide rec \(c.n) vs \(bRecN) rows=\(w)", outputs: 2 * perS, trials: 16, run: { alt, s in
                        let fn = alt ? c.l : cur; var o = [MLXArray](); o.reserveCapacity(2 * perS)
                        for j in 0 ..< perS { let b = cold[s * perS + j]; o.append(contentsOf: fn([b.st, b.tp, b.gb])) }
                        return o
                    }) { bRec = c.l; bRecN = c.n }
                }
            }

            var bNorm = inc.norm, bNormN = "incumbent"
            if normMode == .force, let f = normC.first { bNorm = f.l; bNormN = f.n + "(forced)" }
            else {
                for c in normC {
                    let cur = bNorm
                    if raceCold("gdn wide norm \(c.n) vs \(bNormN) rows=\(w)", outputs: 2 * perS, trials: 16, run: { alt, s in
                        let fn = alt ? c.l : cur; var o = [MLXArray](); o.reserveCapacity(2 * perS)
                        for j in 0 ..< perS { let b = cold[s * perS + j]; o.append(contentsOf: fn([b.yr, b.z, nw, eps])) }
                        return o
                    }) { bNorm = c.l; bNormN = c.n }
                }
            }
            guard bRecN != "incumbent" || bNormN != "incumbent" else {
                Qwen4ExpWideWindows.report("wide-gdn-rec-fast rows=\(w)", "incumbent faster (<0.975), kept"); return
            }

            let cRec = bRec, cNorm = bNorm
            let e2e = recMode == .force || normMode == .force || raceCold(
                "gdn wide e2e (\(bRecN)+\(bNormN)) rows=\(w)", outputs: 6 * perS, trials: 14, run: { alt, s in
                    let rF = alt ? cRec : inc.rec, nF = alt ? cNorm : inc.norm
                    var o = [MLXArray](); o.reserveCapacity(6 * perS)
                    for j in 0 ..< perS {
                        let b = cold[s * perS + j]
                        let rows = inc.produce(b.prod); guard rows.count == 3 else { return [] }
                        let st = rF([b.st, rows[1], rows[2]]); guard st.count == 2 else { return [] }
                        let out = nF([st[0], b.z, nw, eps]); guard out.count == 2 else { return [] }
                        o.append(contentsOf: [out[0], rows[0], st[1], rows[1], rows[2], out[1]])
                    }
                    return o
                })
            if e2e {
                Qwen4ExpGDNWideSplit.installRecNorm(w, rec: bRec, norm: bNorm)
                Qwen4ExpWideWindows.report("wide-gdn-rec-fast rows=\(w)", "installed rec=\(bRecN) norm=\(bNormN)")
            } else {
                Qwen4ExpWideWindows.report("wide-gdn-rec-fast rows=\(w)", "e2e declined \(bRecN)+\(bNormN), kept")
            }
        } catch {
            Qwen4ExpWideWindows.report("wide-gdn-rec-fast rows=\(w)", "error, kept")
        }
    }

}
