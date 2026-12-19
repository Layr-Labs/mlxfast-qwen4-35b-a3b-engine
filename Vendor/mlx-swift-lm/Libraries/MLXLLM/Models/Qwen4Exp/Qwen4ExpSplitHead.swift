// Weight-only PCA rotated split-precision head (197.2 MB vs 259.2 MB Pair8 / 274.1 MB V3):
// 0..<1024: fp4_e2m1 (127.1 MB), 1024..<2048: 2-bit {-3,-1,+1,+3} (63.6 MB), r_err (0.5 MB).
// Serves W=1..4, Pair8 (W=8), Wide32 (W=32) from one buffer; qMat fp16 (8.4 MB).
// Env: DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT=0|off|race|force (default race).
import Accelerate
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpSplitHead: @unchecked Sendable {
    static let n = 248_320
    static let tiles = n / 4
    static let mode: String = {
        let r = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT"] ?? "race")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r.isEmpty ? "race" : r
    }()
    static let enabled = !["0", "false", "no", "none", "off"].contains(mode)

    struct Plan {
        let terms, scan, seeds, rescue, merge: MLXFast.MLXFastKernel.Launch
        let rows: Int
    }

    struct Bank {
        let qMat, wHi, wLo, sHi, sLo, bounds, rErr: MLXArray
        let routes: [Int: Plan]
        let pair8, wide32: Plan?
        let limit: Int
    }

    private static func symEig(_ mat: MLXArray) -> (ev: [Float], vecs: [Float])? {
        var a = mat.asArray(Float.self)
        guard a.count == 2048 * 2048 else { return nil }
        var nV = __CLPK_integer(2048), lda = nV, lwork = __CLPK_integer(-1), liwork = __CLPK_integer(-1), info = __CLPK_integer(0)
        var jobz: Int8 = 86, uplo: Int8 = 85, wQ: Float = 0, iwQ = __CLPK_integer(0)
        var ev = [Float](repeating: 0, count: 2048)
        ssyevd_(&jobz, &uplo, &nV, &a, &lda, &ev, &wQ, &lwork, &iwQ, &liwork, &info)
        guard info == 0 else { return nil }
        lwork = max(1, __CLPK_integer(wQ)); liwork = max(1, iwQ)
        var wk = [Float](repeating: 0, count: Int(lwork)), iw = [__CLPK_integer](repeating: 0, count: Int(liwork))
        ssyevd_(&jobz, &uplo, &nV, &a, &lda, &ev, &wk, &lwork, &iw, &liwork, &info)
        guard info == 0 else { return nil }
        return (ev, a)
    }

    static func buildBasis(_ model: Qwen4ExpTextModelInner) -> (q: MLXArray, qErr: Float)? {
        guard let last = model.layers.last,
            let down = last.mlp.switchMLP.downProjection as? QuantizedSwitchLinear,
            let b = down.biases, down.weight.ndim == 3, down.weight.dim(1) == 2048
        else { return nil }
        let experts = down.weight.dim(0)
        var cov = MLXArray.zeros([2048, 2048], dtype: .float32)
        for e0 in stride(from: 0, to: experts, by: 16) {
            let e1 = min(experts, e0 + 16)
            let w = dequantized(down.weight[e0 ..< e1], scales: down.scales[e0 ..< e1], biases: b[e0 ..< e1], groupSize: down.groupSize, bits: down.bits, mode: down.mode).asType(.float32)
            let f = w.transposed(1, 0, 2).reshaped([2048, -1])
            cov = cov + matmul(f, f.T); eval(cov)
        }
        // oQ4e has no final model.norm: apply per-stream hyperConnectionMixer.hcNorm RMS diagonal.
        let hn = model.hyperConnectionMixer.hcNorm.weight.asType(.float32)
        if hn.size == 8192 {
            let dRms = sqrt(mean(square(hn.reshaped([4, 2048])), axis: 0))
            cov = (dRms.reshaped([2048, 1]) * cov) * dRms.reshaped([1, 2048])
        }
        cov = (cov + cov.T) * Float(0.5); eval(cov)
        guard let eig = symEig(cov) else { return nil }
        var qRow = [Float](repeating: 0, count: 2048 * 2048)
        for c in 0 ..< 2048 { let so = (2047 - c) * 2048; for r in 0 ..< 2048 { qRow[r * 2048 + c] = eig.vecs[so + r] } }
        let q16 = MLXArray(qRow, [2048, 2048]).asType(.float16)
        let q16f = q16.asType(.float32)
        var eMat = matmul(q16f, q16f.T) - MLXArray.eye(2048, dtype: .float32)
        eMat = (eMat + eMat.T) * Float(0.5); eval(q16, eMat)
        // Certified spectral norm ||Q_f16 Q_f16^T - I||_2 via symmetric eigenvalues.
        guard let eEig = symEig(eMat), let eLo = eEig.ev.first, let eHi = eEig.ev.last else { return nil }
        let err = max(abs(eLo), abs(eHi)) + 1e-5
        guard err.isFinite, err < 1e-2 else {
            FileHandle.standardError.write(Data("[qwen4-split-head] Q16 ortho failed err=\(err)\n".utf8)); return nil
        }
        return (q16, err)
    }

    static func pack(sources: [MLXArray], qMat: MLXArray, qErr: Float) -> (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray)? {
        guard sources.count == 3 else { return nil }
        // qErr covers ||Q_f16 Q_f16^T - I||_2; +2^-10 bounds f16(x)@Q_f16 rounding (nrm >= 1e-2f in termsKernel).
        let qErrA = MLXArray([(qErr + 0x1p-10) / max(1e-3, 1.0 - qErr)], [1])
        let qF32 = qMat.asType(.float32); eval(qF32)
        let rs = sqrt(sum(square(Float(63) * abs(sources[1].asType(.float32)) + abs(sources[2].asType(.float32))), axis: -1) * Float(64))
        eval(rs)
        var hp: [MLXArray] = [], lp: [MLXArray] = [], shp: [MLXArray] = [], slp: [MLXArray] = [], bp: [MLXArray] = [], rp: [MLXArray] = []
        for r0 in stride(from: 0, to: n, by: 16_384) {
            let r1 = min(n, r0 + 16_384), cnt = r1 - r0
            let wd = dequantized(sources[0][r0 ..< r1], scales: sources[1][r0 ..< r1], biases: sources[2][r0 ..< r1], groupSize: 64, bits: 6, mode: .affine).asType(.float32)
            let out = packKernel([matmul(wd, qF32), rs[r0 ..< r1], qErrA], grid: (32, 8, cnt), threadGroup: (32, 8, 1),
                outputShapes: [[cnt, 512], [cnt, 256], [cnt], [cnt], [cnt, 8], [cnt]], outputDTypes: [.uint8, .uint8, .float32, .float32, .float16, .float16])
            guard out.count == 6 else { return nil }
            eval(out); hp.append(out[0]); lp.append(out[1]); shp.append(out[2]); slp.append(out[3]); bp.append(out[4]); rp.append(out[5])
        }
        let wHi = concatenated(hp, axis: 0), wLo = concatenated(lp, axis: 0)
        let sHi = concatenated(shp, axis: 0), sLo = concatenated(slp, axis: 0)
        let bd = concatenated(bp, axis: 0), re = concatenated(rp, axis: 0)
        eval(wHi, wLo, sHi, sLo, bd, re)
        return (wHi, wLo, sHi, sLo, bd, re)
    }

    static func execTerms(_ p: Plan, _ x: MLXArray, _ qMat: MLXArray) -> [MLXArray] {
        p.terms([x, matmul(x.asType(.float16), qMat)])
    }

    static func runRoute(_ b: Bank, _ p: Plan, _ x: MLXArray, _ src: [MLXArray], seeds: MLXArray?) -> [MLXArray] {
        let pr = execTerms(p, x, b.qMat)
        let sh = Qwen4ExpPlaneHead.normSeeds(seeds, rows: p.rows)
        guard pr.count == 3, src.count == 3,
            case let sc = p.scan([pr[1], pr[2], b.wHi, b.wLo, b.sHi, b.sLo, b.bounds, b.rErr]), sc.count == 2,
            let bar = p.seeds([pr[0], sc[1], sh] + src).first,
            let st = p.rescue([pr[0], sc[0], bar] + src).first
        else { return [] }
        let m = p.merge([st])
        return m.count == 2 ? [m[0], m[1], st] : []
    }

    static func runPair8(_ b: Bank, _ p: Plan, _ a: MLXArray, _ bb: MLXArray, _ src: [MLXArray], seeds: MLXArray?) -> [MLXArray] {
        let x = concatenated([a, bb], axis: 1), out = runRoute(b, p, x, src, seeds: seeds)
        guard out.count == 3 else { return [] }
        return [out[0][0 ..< 4], out[1][0 ..< 4], out[0][4 ..< 8], out[1][4 ..< 8], out[2]]
    }

    static func prepare(
        model: Qwen4ExpTextModelInner, sources: [MLXArray], limit: Int,
        full: @escaping (MLXArray) -> MLXArray,
        planeHead: Qwen4ExpPlaneHead, baseWidths: [Int], hasPair8: Bool,
        wide32Ops: (MLXFast.MLXFastKernel.Launch, MLXFast.MLXFastKernel.Launch, MLXFast.MLXFastKernel.Launch)?
    ) -> Bank? {
        guard enabled, Qwen4ExpHCPrefillNax.available, Device.defaultDevice().deviceType == .gpu else { return nil }
        guard let basis = buildBasis(model), let pk = pack(sources: sources, qMat: basis.q, qErr: basis.qErr) else { return nil }
        let (wHi, wLo, sHi, sLo, bd, re) = pk
        let pc = (limit + 63) / 64, limT = max(tiles, pc * 16)
        func mkPlan(_ rows: Int) -> Plan {
            let wd = rows <= 8 ? 8 : 32, wide = rows == 32 ? 1 : 0
            let scShape = wide == 1 ? [[4, limT, 8], [4, pc, 8]] : [[limT, rows], [pc, rows]]
            let ops = wide == 1 ? wide32Ops! : (Qwen4ExpPlaneHead.seedLaunch(rows: rows, limit: limit, pc: pc), Qwen4ExpPlaneHead.rescueLaunch(rows: rows, limit: limit), Qwen4ExpPlaneHead.mergeLaunch(rows: rows))
            return Plan(
                terms: termsKernel.prepare(template: [("T", DType.bfloat16), ("TC", rows)], grid: (256, wd, 1), threadGroup: (256, 1, 1), outputShapes: [[rows, 8, 288], [wd, 2048], [wd, 16]], outputDTypes: [.float32, .float16, .float32]),
                scan: scanKernel.prepare(template: [("WD", wd), ("TC", rows), ("LIMIT", limit), ("N_ROWS", n), ("LT", limT), ("PC", pc), ("WIDE", wide)], grid: (128, 1, pc), threadGroup: (128, 1, 1), outputShapes: scShape, outputDTypes: [.uint16, .uint32]),
                seeds: ops.0, rescue: ops.1, merge: ops.2, rows: rows)
        }
        let tmp = Bank(qMat: basis.q, wHi: wHi, wLo: wLo, sHi: sHi, sLo: sLo, bounds: bd, rErr: re, routes: [:], pair8: nil, wide32: nil, limit: limit)
        var routes: [Int: Plan] = [:], p8: Plan? = nil, w32: Plan? = nil, log: [String] = []
        let targets = Array(Set(baseWidths + (hasPair8 ? [8] : []) + (wide32Ops != nil ? [32] : []))).sorted()
        for r in targets {
            let pl = mkPlan(r), pr = Qwen4ExpPlaneHead.makeProbes(rows: min(r, 8), limit: limit, sources: sources)
            let pGroups = r == 32 ? min(26, pr.count / 4) : pr.count
            let ok = (try? Qwen4ExpPlaneHead.withCheck { err in
                for i in 0 ..< pGroups {
                    let x = r == 32 ? concatenated(pr[(i * 4) ..< (i * 4 + 4)], axis: 1) : pr[i]
                    let seed: MLXArray? = (i % 6 == 1) ? MLXArray((0 ..< r).map { Int32(($0 * 7_919 + i * 131) % limit) }) : nil
                    let got = runRoute(tmp, pl, x, sources, seeds: seed)
                    guard got.count == 3, let ref = CBv2ParallelArgMax.pick(full(x).reshaped([r, n]), validVocab: limit) else { return false }
                    let ck = [all(got[1] .== ref.nonFinite), all((got[0] .== ref.tokens) .|| (ref.nonFinite .!= 0))]
                    try err.check(); try Qwen4ExpPlaneHead.evalChecked(ck)
                    guard ck.allSatisfy({ $0.item(Bool.self) }) else { return false }
                }
                return pGroups > 0
            }) ?? false
            var won = false
            if ok {
                won = mode == "force" || ((try? Qwen4ExpKernelChoice.preferAlternative("split head w=\(r) vs base", outputs: 2, timeGraphConstruction: false, trials: 12, cutoff: 0.985) { alt, i in
                    let idx = i % min(3, pGroups)
                    let x = r == 32 ? concatenated(pr[(idx * 4) ..< (idx * 4 + 4)], axis: 1) : pr[idx]
                    if alt { let o = runRoute(tmp, pl, x, sources, seeds: nil); return o.count == 3 ? [o[0], o[1]] : [] }
                    return planeHead.baseEval(rows: r, x: x, limit: limit)
                }) ?? false)
            }
            log.append("w\(r)=\(ok ? (won ? "ON" : "lost") : "MISMATCH")")
            if ok && won { if r == 8 { p8 = pl } else if r == 32 { w32 = pl } else { routes[r] = pl } }
        }
        let msg = "[qwen4-split-head] K=1024 197.2MB q16Err=\(String(format: "%.2e", basis.qErr)) [\(log.joined(separator: " "))]\n"
        FileHandle.standardError.write(Data(msg.utf8))
        guard !routes.isEmpty || p8 != nil || w32 != nil else { return nil }
        return Bank(qMat: basis.q, wHi: wHi, wLo: wLo, sHi: sHi, sLo: sLo, bounds: bd, rErr: re, routes: routes, pair8: p8, wide32: w32, limit: limit)
    }

    private static let helpers = """
        #include <metal_stdlib>
        using namespace metal;
        inline uint sp_fp4(float v, thread float& qv) {
          uint s = v < 0.0f ? 8u : 0u, m; float a = metal::abs(v), mv;
          if (a < 0.25f) { m = 0u; mv = 0.0f; } else if (a < 0.75f) { m = 1u; mv = 0.5f; }
          else if (a < 1.25f) { m = 2u; mv = 1.0f; } else if (a < 1.75f) { m = 3u; mv = 1.5f; }
          else if (a < 2.5f) { m = 4u; mv = 2.0f; } else if (a < 3.5f) { m = 5u; mv = 3.0f; }
          else if (a < 5.0f) { m = 6u; mv = 4.0f; } else { m = 7u; mv = 6.0f; }
          qv = s ? -mv : mv; return s | m;
        }
        inline uint sp_q2(float v, thread float& qv) {
          if (v < -2.0f) { qv = -3.0f; return 0u; } if (v < 0.0f) { qv = -1.0f; return 1u; }
          if (v < 2.0f) { qv = 1.0f; return 2u; } qv = 3.0f; return 3u;
        }
        inline float sp_lut2(uint c) { return float(int(c) * 2 - 3); }
        inline half sp_hup(float v) {
          if (!(v > 0.0f)) return half(0.0h);
          if (v >= 65504.0f || !isfinite(v)) return half(INFINITY);
          half h = half(v); return float(h) < v ? as_type<half>(ushort(as_type<ushort>(h) + 1u)) : h;
        }
        inline uint sp_key(bfloat v) {
          ushort b = as_type<ushort>(v);
          if ((b & 0x7fffu) > 0x7f80u) return 0xffffu;
          if ((b & 0x7fffu) == 0u) b = 0u;
          return (b & 0x8000u) ? uint(ushort(~b)) : uint(b ^ 0x8000u);
        }
        """

    private static let packKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_pack", inputNames: ["w_rot", "row_size", "q_err"],
        outputNames: ["w_hi", "w_lo", "s_hi", "s_lo", "bounds", "r_err"],
        source: """
            const uint lane = thread_position_in_threadgroup.x, blk = thread_position_in_threadgroup.y, row = threadgroup_position_in_grid.z;
            const bool hi = blk < 4u;
            threadgroup float tg_m[8], tg_wc[8], tg_cc[8], tg_sc[2], tg_best[2], tg_wn[8];
            const device float* src = w_rot + row * 2048u + blk * 256u + lane * 8u;
            float wx[8], lm = 0.0f, lsq = 0.0f;
            for (uint i = 0; i < 8; ++i) { float v = src[i]; wx[i] = v; lm = metal::max(lm, metal::abs(v)); lsq += v * v; }
            lm = simd_max(lm); lsq = simd_sum(lsq);
            if (lane == 0u) { tg_m[blk] = lm; tg_wn[blk] = lsq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && blk == 0u) {
              tg_m[0] = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
              tg_m[4] = metal::max(metal::max(tg_m[4], tg_m[5]), metal::max(tg_m[6], tg_m[7]));
              tg_sc[0] = tg_m[0] / 6.0f + 1e-12f; tg_best[0] = -1.0f;
              tg_sc[1] = tg_m[4] / 3.0f + 1e-12f; tg_best[1] = -1.0f;
              float ws = 0.0f; for (uint k = 0; k < 8u; ++k) ws += tg_wn[k]; tg_wn[0] = metal::sqrt(ws);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint gi = hi ? 0u : 1u; const float am = tg_m[hi ? 0u : 4u], qd = hi ? 6.0f : 3.0f;
            for (int pass = 0; pass < 11; ++pass) {
              float mult = pass == 8 ? 1.0f : (0.38f + 0.0725f * float(pass));
              float inv = 1.0f / (pass < 9 ? (am * mult / qd + 1e-12f) : tg_sc[gi]), wc = 0.0f, cc = 0.0f;
              for (uint i = 0; i < 8; ++i) { float qv; if (hi) sp_fp4(wx[i] * inv, qv); else sp_q2(wx[i] * inv, qv); wc += wx[i] * qv; cc += qv * qv; }
              wc = simd_sum(wc); cc = simd_sum(cc);
              if (lane == 0u) { tg_wc[blk] = wc; tg_cc[blk] = cc; }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (lane == 0u && blk == 0u) for (uint g = 0; g < 2u; ++g) {
                float swc = 0.0f, scc = 0.0f;
                for (uint k = g * 4u; k < g * 4u + 4u; ++k) { swc += tg_wc[k]; scc += tg_cc[k]; }
                if (scc > 0.0f && swc > 0.0f) { float ao = swc / scc, sc = swc * ao; if (sc > tg_best[g]) { tg_best[g] = sc; tg_sc[g] = ao; } }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float al = tg_sc[gi]; const bool ok = isfinite(al) && al > 0.0f;
            const float inv = ok ? (1.0f / al) : 0.0f;
            float rest = ok ? 0.0f : INFINITY, hsq = 0.0f; uint pk = 0u;
            for (uint i = 0; i < 8; ++i) {
              float qv; uint c = hi ? sp_fp4(wx[i] * inv, qv) : sp_q2(wx[i] * inv, qv);
              pk |= c << ((hi ? 4u : 2u) * i);
              float wap = qv * al, d = metal::abs(wx[i] - wap); rest += d * d; hsq += wap * wap;
            }
            if (hi) ((device uint*)(w_hi + row * 512u + blk * 128u))[lane] = pk;
            else ((device ushort*)(w_lo + row * 256u + (blk - 4u) * 64u))[lane] = ushort(pk);
            if (lane == 0u && blk == 0u) { s_hi[row] = tg_sc[0]; s_lo[row] = tg_sc[1]; }
            rest = simd_sum(rest); hsq = simd_sum(hsq);
            if (lane == 0u) {
              float bd = (metal::sqrt(rest) + metal::sqrt(hsq) * (0x1p-10f + 0x1p-19f)) * (1.0f + 0x1p-9f);
              bounds[row * 8u + blk] = sp_hup(bd);
              if (blk == 0u) r_err[row] = sp_hup((row_size[row] * 0x1p-12f + tg_wn[0] * q_err[0]) * (1.0f + 0x1p-9f));
            }
            """, header: helpers, ensureRowContiguous: true)

    private static let termsKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_terms", inputNames: ["x", "x_rot"], outputNames: ["terms", "scan_x", "meta"],
        source: """
            const uint t = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup, blk = simdgroup_index_in_threadgroup;
            if (t >= uint(TC)) {
              device half4* hx = (device half4*)(scan_x + (t * 8u + blk) * 256u);
              hx[2u * lane] = half4(0.0h); hx[2u * lane + 1u] = half4(0.0h);
              if (blk == 0u && lane < 16u) meta[t * 16u + lane] = 0.0f;
              return;
            }
            threadgroup float parts[8], tg_inv[1];
            const device T* v = x + (t * 8u + blk) * 256u + lane * 8u;
            device float* p = terms + (t * 8u + blk) * 288u;
            ((device float4*)p)[2u * lane] = float4(v[0], v[1], v[2], v[3]);
            ((device float4*)p)[2u * lane + 1u] = float4(v[4], v[5], v[6], v[7]);
            float ls = 0.0f; ls += v[0] + v[1] + v[2] + v[3]; ls += v[4] + v[5] + v[6] + v[7];
            p[256u + lane] = ls;
            const device half4* rs = (const device half4*)(x_rot + (t * 8u + blk) * 256u + lane * 8u);
            const float4 ra = float4(rs[0]), rb = float4(rs[1]);
            const float pt = simd_sum(dot(ra, ra) + dot(rb, rb));
            if (lane == 0u) parts[blk] = pt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && blk == 0u) {
              float tot = parts[0]; for (uint k = 1; k < 8u; ++k) tot += parts[k];
              float nrm = metal::sqrt(tot) * (1.0f + 0x1p-10f);
              bool ok = isfinite(nrm) && nrm >= 1e-2f && nrm < 1e15f;
              float sn = ok ? metal::max(nrm, 1e-15f) : INFINITY;
              float inv = (ok && tot > 0.0f) ? (1.0f / sn) : 0.0f;
              tg_inv[0] = inv;
              for (uint k = 0; k < 8u; ++k) meta[t * 16u + k] = ok ? (metal::sqrt(metal::max(parts[k], 0.0f)) * inv + 1e-5f) : 1.0f;
              meta[t * 16u + 8u] = sn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = tg_inv[0];
            device half4* hx = (device half4*)(scan_x + (t * 8u + blk) * 256u);
            hx[2u * lane] = half4(ra * inv); hx[2u * lane + 1u] = half4(rb * inv);
            """, header: helpers, ensureRowContiguous: true)

    private static let scanKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_scan", inputNames: ["scan_x", "meta", "w_hi", "w_lo", "s_hi", "s_lo", "bounds", "r_err"],
        outputNames: ["limits", "part_best"],
        source: """
            const uint tg = threadgroup_position_in_grid.z, row0 = tg * 64u, tid = thread_position_in_threadgroup.x;
            constexpr int KT = 32;
            constexpr int SH = WD * 16 > 64 * KT / 8 ? WD * 16 : 64 * KT / 8;
            threadgroup float tg_hi[WD * 64];
            threadgroup float4 tg_sh[SH];
            tensor<device half, dextents<int32_t, 2>, tensor_inline> X(const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, WD));
            {
              constexpr auto dh = matmul2d_descriptor(WD, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
              matmul2d<dh, execution_simdgroups<4>> oh;
              tensor<device metal_fp4_e2m1_format, extents<int32_t, 1024, dynamic_extent>, tensor_inline> Wh(const_cast<device uchar*>(w_hi), extents<int32_t, 1024, dynamic_extent>(N_ROWS));
              auto mXh = X.slice(0, 0); auto mWh = Wh.slice(0, int(row0));
              auto ah = oh.template get_destination_cooperative_tensor<decltype(mXh), decltype(mWh), float>();
              oh.run(mXh, mWh, ah);
              tensor<threadgroup float, extents<int32_t, 64, WD>, tensor_inline> Th(tg_hi, extents<int32_t, 64, WD>());
              ah.store(Th);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
              threadgroup half* wh_tg = (threadgroup half*)tg_sh;
              constexpr auto dl = matmul2d_descriptor(WD, 64, KT, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
              matmul2d<dl, execution_simdgroups<4>> ol;
              auto al = ol.template get_destination_cooperative_tensor<decltype(X.slice(1024, 0)), tensor<threadgroup half, extents<int32_t, KT, 64>, tensor_inline>, float>();
              _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < al.get_capacity(); ++i) al[i] = 0.0f;
              for (int kb = 0; kb < 1024; kb += KT) {
                uint r = tid >> 1u, c = tid & 1u, v = ((const device uint*)w_lo)[(row0 + r) * 64u + uint(kb >> 4) + c];
                threadgroup half4* dst = (threadgroup half4*)(wh_tg + r * uint(KT) + c * 16u);
                _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
                  uint s = j * 8u; dst[j] = half4(half(sp_lut2((v >> s) & 3u)), half(sp_lut2((v >> (s + 2u)) & 3u)), half(sp_lut2((v >> (s + 4u)) & 3u)), half(sp_lut2((v >> (s + 6u)) & 3u)));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tensor<threadgroup half, extents<int32_t, KT, 64>, tensor_inline> Wl(wh_tg, extents<int32_t, KT, 64>());
                auto mXl = X.slice(1024 + kb, 0); ol.run(mXl, Wl, al);
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              threadgroup float* tg_lo = (threadgroup float*)tg_sh;
              tensor<threadgroup float, extents<int32_t, 64, WD>, tensor_inline> Tl(tg_lo, extents<int32_t, 64, WD>());
              al.store(Tl);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float* tg_lo = (threadgroup float*)tg_sh;
            for (uint z = tid; z < uint(WD * 64); z += 128u) {
              uint m = z >> 6u, n = z & 63u, pk = 0u;
              if (m < uint(TC) && (row0 + n) < uint(LIMIT)) {
                float rsh = s_hi[row0 + n], rsl = s_lo[row0 + n], vh = tg_hi[z] * rsh + tg_lo[z] * rsl;
                const device float* mt = meta + m * 16u; float nt = mt[8u]; uint kr = 0xffffu, sr = 0u;
                if (isfinite(nt) && isfinite(rsh) && isfinite(rsl) && isfinite(vh)) {
                  const device half4* b4 = (const device half4*)(bounds + (row0 + n) * 8u);
                  const device float4* m4 = (const device float4*)mt;
                  float err = 0x1p-19f + float(r_err[row0 + n]) + dot(float4(b4[0]), m4[0]) + dot(float4(b4[1]), m4[1]);
                  kr = sp_key(bfloat((vh + err) * nt)); sr = sp_key(bfloat(vh * nt));
                }
                pk = (kr << 16) | sr;
              }
              tg_hi[z] = as_type<float>(pk);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint z = tid; z < uint(WD * 16); z += 128u) {
              uint t = z >> 4u, lt = z & 15u, tile = (row0 >> 2u) + lt, bw = 0u;
              if (t < uint(TC)) {
                device ushort* lim = WIDE ? (limits + ((t >> 3u) * uint(LT) + tile) * 8u + (t & 7u)) : (limits + tile * uint(TC) + t);
                if (tile * 4u < uint(LIMIT)) {
                  uint bn = t * 64u + lt * 4u;
                  uint a0 = as_type<uint>(tg_hi[bn]), a1 = as_type<uint>(tg_hi[bn + 1u]), a2 = as_type<uint>(tg_hi[bn + 2u]), a3 = as_type<uint>(tg_hi[bn + 3u]);
                  *lim = ushort(metal::max(metal::max(a0 >> 16, a1 >> 16), metal::max(a2 >> 16, a3 >> 16)));
                  uint sm = metal::max(metal::max(a0 & 0xffffu, a1 & 0xffffu), metal::max(a2 & 0xffffu, a3 & 0xffffu));
                  bw = (sm << 16) | (65535u - tile);
                } else { *lim = 0; }
              }
              bw = metal::max(bw, simd_shuffle_xor(bw, 8)); bw = metal::max(bw, simd_shuffle_xor(bw, 4));
              bw = metal::max(bw, simd_shuffle_xor(bw, 2)); bw = metal::max(bw, simd_shuffle_xor(bw, 1));
              if (t < uint(TC) && lt == 0u) { if (WIDE) part_best[((t >> 3u) * uint(PC) + tg) * 8u + (t & 7u)] = bw; else part_best[tg * uint(TC) + t] = bw; }
            }
            """,
        header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n" + helpers,
        ensureRowContiguous: true)
}
