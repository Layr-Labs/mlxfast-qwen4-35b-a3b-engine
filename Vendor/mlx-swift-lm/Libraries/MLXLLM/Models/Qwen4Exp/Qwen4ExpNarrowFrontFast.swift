// Copyright © 2026 Eigen Labs / Darkbloom.
// Narrow-window (W=2..4) MoE front oneGroup shared-expert reuse:
// reads shared gate+up (2.16 MB/L = 86.5 MB/rnd) 1x instead of Wx, hoists all 16
// shared group-128 scales/biases into registers via simd_shuffle, eliminates
// (W-1)*257 wasted TGs/layer, and preserves exact band-4 routed L2 locality.
// 0-ULP bit-exact on all 5 outputs; >=240 MiB (12L) cold-bank raced.
// Kill: DARKBLOOM_QWEN4_NARROW_FRONT_SHARED=0|force.

import Foundation
import MLX
import MLXLMCommon

extension Qwen4ExpExpertFront {
    enum NarrowSharedFrontMode: Sendable { case off, auto, force }

    static let narrowSharedFrontMode: NarrowSharedFrontMode = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_NARROW_FRONT_SHARED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "off"].contains(r) { return .off }
        return r == "force" ? .force : .auto
    }()

    private static let narrowSharedLock = NSLock()
    nonisolated(unsafe) private static var narrowSharedKeys = Set<Int>()

    private static func narrowSharedKey(rows: Int, prep: ActivationPrep, sb20: Bool) -> Int {
        rows * 8 + (prep == .none ? 0 : (prep == .sums ? 1 : 2)) * 2 + (sb20 ? 1 : 0)
    }

    static func isNarrowSharedSelected(rows: Int, prep: ActivationPrep, sb20: Bool) -> Bool {
        narrowSharedLock.withLock {
            narrowSharedKeys.contains(narrowSharedKey(rows: rows, prep: prep, sb20: sb20))
        }
    }

    private static let narrowSharedFrontBody = """
constexpr int QR = 2;
static_assert(PPT == 2, "narrow shared front requires PPT == 2");
constexpr int BITS_R = 4, GS_R = 64;
constexpr int K_SIZE = 2048, N_SIZE = 512, I_SIZE = 512, TOPK = 8;
constexpr int N_TILES = 256;
const uint n_tile = threadgroup_position_in_grid.z;
const uint sg = 0u;
const uint lane = thread_index_in_simdgroup;
if (int(n_tile) < N_TILES) {
  const int out_row = int(n_tile) * 2;
  const device uint8_t* g8 = (const device uint8_t*)w_g + out_row * 2048 + int(lane) * 8;
  const device uint8_t* u8 = (const device uint8_t*)w_u + out_row * 2048 + int(lane) * 8;
  uint fg[2] = {0u, 0u}, fu[2] = {0u, 0u};
  if (lane < 16u) {
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; ++r) {
      const int q = (out_row + r) * 16 + int(lane);
      fg[r] = as_type<uint>(ushort2(as_type<ushort>(s_g[q]), as_type<ushort>(b_g[q])));
      fu[r] = as_type<uint>(ushort2(as_type<ushort>(s_u[q]), as_type<ushort>(b_u[q])));
    }
  }
  float gate[ROWS][2] = {};
  float up[ROWS][2] = {};
  #pragma clang loop unroll(disable)
  for (int kb = 0; kb < 8; ++kb) {
    const int k = kb * 256;
    const ushort own = ushort(kb * 2 + int(lane >> 4u));
    uint2 gw[2], uw[2];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; ++r) {
      const int o = r * 2048 + k;
      gw[r] = uint2(*(const device packed_uint2*)(g8 + o));
      uw[r] = uint2(*(const device packed_uint2*)(u8 + o));
    }
    half4 glo[2], ghi[2], ulo[2], uhi[2];
    float gsc[2], gbs[2], usc[2], ubs[2];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; ++r) {
      glo[r] = half4(as_type<uchar4>(gw[r].x)); ghi[r] = half4(as_type<uchar4>(gw[r].y));
      ulo[r] = half4(as_type<uchar4>(uw[r].x)); uhi[r] = half4(as_type<uchar4>(uw[r].y));
      const ushort2 gs = as_type<ushort2>(simd_shuffle(fg[r], own));
      const ushort2 us = as_type<ushort2>(simd_shuffle(fu[r], own));
      gsc[r] = float(as_type<T>(gs.x)); gbs[r] = float(as_type<T>(gs.y));
      usc[r] = float(as_type<T>(us.x)); ubs[r] = float(as_type<T>(us.y));
    }
    _Pragma("clang loop unroll(full)")
    for (int tr = 0; tr < ROWS; ++tr) {
      float xv[8];
      const float sum = pair_load_vector8<T>(x + tr * 2048 + int(lane) * 8 + k, xv);
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < 2; ++r) {
        float ag = 0.0f, au = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) { ag += xv[j] * float(glo[r][j]); au += xv[j] * float(ulo[r][j]); }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) { ag += xv[4 + j] * float(ghi[r][j]); au += xv[4 + j] * float(uhi[r][j]); }
        gate[tr][r] += gsc[r] * ag + sum * gbs[r];
        up[tr][r] += usc[r] * au + sum * ubs[r];
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (int tr = 0; tr < ROWS; ++tr) {
    float v4[4] = {gate[tr][0], gate[tr][1], up[tr][0], up[tr][1]};
    const float s4 = qwen4_lane_sum<4>(v4, lane);
    const T g = T(s4);
    const T u = T(simd_shuffle_down(s4, ushort(2)));
    if (lane < 2u) {
      const T sv = Qwen4SharedSigmoid()(g);
      const T v = g * sv;
      y[tr * 512 + out_row + int(lane)] = v * u;
    }
  }
} else if (int(n_tile) == N_TILES) {
  _Pragma("clang loop unroll(full)")
  for (int tr = 0; tr < ROWS; ++tr) {
    float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(x + tr * 2048, w_l, s_l, b_l, 0, lane, logit);
    const float rv = simd_sum(logit[0]);
    if (lane == 0u) yl[tr] = T(rv);
  }
} else {
  const int rt = int(n_tile) - N_TILES - 1;
  const int t = rt / ROWS;
  const uint b_idx = uint(rt % ROWS);
  const device T* x_row = x + int(b_idx) * 2048;
  float gate[2] = {}; float up[2] = {};
  constexpr int BT = BAND * 2;
  const int in_band = t % (BT * TOPK);
  const int k = in_band / BT;
  const int out_row = (t / (BT * TOPK) * BT + in_band % BT) * 2;
  const int slot = int(b_idx) * TOPK + k;
  /*EXPERT*/
  const size_t base = size_t(expert) * size_t(2 * I_SIZE);
  const device uint32_t* we = w_r + base * 256;
  /*ROUTED_SETUP*/
  /*ROUTED_PAIR*/
  float v4[4] = {gate[0], gate[1], up[0], up[1]};
  const float s4 = qwen4_lane_sum<4>(v4, lane);
  const T g = T(s4);
  const T u = T(simd_shuffle_down(s4, ushort(2)));
  if (lane < 2u) {
    const T sv = Qwen4SharedSigmoid()(g);
    const T v = g * sv;
    yr[size_t(slot) * I_SIZE + out_row + int(lane)] = v * u;
  }
}
"""

    private static func makeNarrowSharedKernel(prep: ActivationPrep, sb20: Bool) -> MLXFast.MLXFastKernel? {
        guard Qwen4ExpLaneSums.on("front") else { return nil }
        let s = narrowSharedFrontSpecs()
        let setup: String
        let call: String
        let header: String
        var ins: [String]
        let tag = (prep == .none ? "none" : (prep == .sums ? "sums" : "prepx")) + (sb20 ? "_sb20i" : "")
        if sb20 {
            setup = "const uint lut = mt_r[lane]; const size_t pg0 = base * 4u, pu0 = pg0 + size_t(I_SIZE) * 4u;"
            header = s.sb20Header
            ins = ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r", "pk_r", "mt_r", "logits"]
            switch prep {
            case .none:
                call = "pair_rows_sb20i<T, K_SIZE, 0>(x_row, nullptr, nullptr, we, we + size_t(I_SIZE) * 256, pk_r, mt_r, pg0, pu0, out_row, lane, gate, up, lut);"
            case .sums:
                ins.append("sums")
                call = "pair_rows_sb20i<T, K_SIZE, 1>(x_row, sums + size_t(b_idx) * 128u, nullptr, we, we + size_t(I_SIZE) * 256, pk_r, mt_r, pg0, pu0, out_row, lane, gate, up, lut);"
            case .prepared:
                ins += ["sums", "prep"]
                call = "pair_rows_sb20i<T, K_SIZE, 2>(nullptr, sums + size_t(b_idx) * 128u, prep + size_t(b_idx) * (128u * 16u), we, we + size_t(I_SIZE) * 256, pk_r, mt_r, pg0, pu0, out_row, lane, gate, up, lut);"
            }
        } else {
            setup = "const device T* se = s_r + base * 32; const device T* be = b_r + base * 32;"
            header = s.denseHeader
            ins = ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r", "s_r", "b_r", "logits"]
            switch prep {
            case .none: call = s.stockRouted
            case .sums: ins.append("sums"); call = s.sumsRouted
            case .prepared: ins += ["sums", "prep"]; call = s.prepXRouted
            }
        }
        let src = narrowSharedFrontBody
            .replacingOccurrences(of: "/*EXPERT*/", with: s.route)
            .replacingOccurrences(of: "/*ROUTED_SETUP*/", with: setup)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: call)
        guard !src.contains("/*") else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_moe_front_narrow_shared_\(tag)", inputNames: ins,
            outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
            source: src, header: header, ensureRowContiguous: true)
    }

    private static let narrowSharedKernels: [Int: MLXFast.MLXFastKernel] = {
        var m = [Int: MLXFast.MLXFastKernel]()
        for sb20 in [false, true] {
            for prep in [ActivationPrep.none, .sums, .prepared] {
                if let k = makeNarrowSharedKernel(prep: prep, sb20: sb20) {
                    m[narrowSharedKey(rows: 0, prep: prep, sb20: sb20)] = k
                }
            }
        }
        return m
    }()

    static func narrowSharedKernel(prep: ActivationPrep, sb20: Bool) -> MLXFast.MLXFastKernel? {
        narrowSharedKernels[narrowSharedKey(rows: 0, prep: prep, sb20: sb20)]
    }

    private static func coldFrontRace(
        count: Int, trials: Int = 16, cutoff: Double = 0.985,
        run: (Bool, Int) throws -> [MLXArray]?
    ) throws -> (won: Bool, ratio: Double) {
        func smp(_ alt: Bool) throws -> Double? {
            var outs = [MLXArray](); outs.reserveCapacity(count * 5)
            for i in 0 ..< count {
                guard let r = try run(alt, i), r.count == 5 else { return nil }
                outs.append(contentsOf: r)
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            try checkedEval(outs)
            let dt = DispatchTime.now().uptimeNanoseconds - t0
            return dt == 0 ? nil : Double(dt)
        }
        guard count > 0, try smp(false) != nil, try smp(true) != nil else { return (false, 1.0) }
        var rs = [Double](); rs.reserveCapacity(trials)
        for t in 0 ..< trials {
            let af = t % 2 == 1
            guard let f = try smp(af), let s = try smp(!af) else { return (false, 1.0) }
            rs.append(af ? f / s : s / f)
        }
        let med = rs.sorted()[trials / 2]
        return (med < cutoff, med)
    }

    static func prepareNarrowSharedFront(_ allLayers: [Qwen4ExpDecoderLayer]) {
        narrowSharedLock.withLock { narrowSharedKeys.removeAll() }
        guard narrowSharedFrontMode != .off, lanesEnabled, bandFolded, oneGroup, !oneGroupR4Enabled,
            Qwen4ExpLaneSums.on("front"), allLayers.count >= 3,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMV.isEnabled(),
            Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8) == 2
        else { return }
        typealias Folds = Qwen4ExpMoEDecodeFolds
        let count = min(12, allLayers.count)
        let coldBlocks = (0 ..< count).map {
            allLayers[count > 1 ? $0 * (allLayers.count - 1) / (count - 1) : 0].mlp
        }
        for rows in 2 ... 4 {
            guard Qwen4ExpSmallRows.frontShape(rows: rows) == nil else { continue }
            var cases = [(x: MLXArray, g: Packed, u: Packed, l: Packed, r: Packed, logits: MLXArray)]()
            for (i, blk) in coldBlocks.enumerated() {
                let z = MLXArray.zeros([rows, 8], dtype: .uint32)
                guard blk.numExperts == 256, blk.topK == 8, blk.normTopkProb,
                    let g = Folds.qmvPacking(blk.sharedExpert.gateProj, rows: rows),
                    let u = Folds.qmvPacking(blk.sharedExpert.upProj, rows: rows),
                    let l = Folds.qmvPacking(blk.sharedExpertGate, rows: rows),
                    let banks = blk.switchMLP.qwen4DecodeBanks(z),
                    g.bits == 8, g.groupSize == 128, u.bits == 8, u.groupSize == 128,
                    l.bits == 8, l.groupSize == 64, banks.gateUp.bits == 4, banks.gateUp.groupSize == 64,
                    banks.gateUp.weight.shape == [256, 1024, 256]
                else { continue }
                let x = MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x6E46_0000 + rows * 32 + i))).asType(.bfloat16)
                guard let proj = Qwen4ExpRouterGEMV.apply(blk.gate, x) else { continue }
                let lg = proj.reshaped(rows, 256)
                eval(x, lg)
                cases.append((x, g, u, l, banks.gateUp, lg))
            }
            guard cases.count >= 3 else { continue }
            let c0 = cases[0]
            let activePrep: ActivationPrep
            switch Qwen4ExpExpertFront(
                gate: c0.g, up: c0.u, gateLogit: c0.l, routed: c0.r,
                logits: c0.logits.reshaped(1, rows, 256), adjacent: true
            ).method(for: c0.x) {
            case .foldedLanes: activePrep = .none
            case .foldedLanesSums: activePrep = .sums
            case .foldedLanesPrepX: activePrep = .prepared
            default: continue
            }
            let sb20 = isSingleSB20Selected(rows: rows, prep: activePrep)
                && cases.allSatisfy {
                    Qwen4ExpSB20Interleaved.bank(forWeight: $0.r.weight, scales: $0.r.scales, biases: $0.r.biases) != nil
                }
            guard narrowSharedKernel(prep: activePrep, sb20: sb20) != nil else { continue }
            let key = narrowSharedKey(rows: rows, prep: activePrep, sb20: sb20)
            let label = (activePrep == .none ? "none" : (activePrep == .sums ? "sums" : "prepx")) + (sb20 ? "+sb20i" : "")
            let res: (exact: Bool, won: Bool, ratio: Double) = (try? withError { err in
                let checkIdx = [0, cases.count / 2, cases.count - 1]
                for ci in checkIdx {
                    let c = cases[ci]
                    for sc in [Float(0.03), 1.0, 2.5] {
                        let xs = (c.x * sc).asType(.bfloat16)
                        let ref = runOneGroupLanes(xs, c.g, c.u, c.l, c.r, logits: c.logits, prep: activePrep)
                        narrowSharedLock.withLock { _ = narrowSharedKeys.insert(key) }
                        let got = runOneGroupLanes(xs, c.g, c.u, c.l, c.r, logits: c.logits, prep: activePrep)
                        narrowSharedLock.withLock { _ = narrowSharedKeys.remove(key) }
                        try err.check()
                        guard try matches(ref, got) else { return (false, false, 1.0) }
                    }
                }
                // Tied router logits & identical-expert overlap check.
                var ties = [Float](repeating: -2, count: rows * 256)
                for r in 0 ..< rows { for e in 0 ..< 16 { ties[r * 256 + e * 13] = 1.25 } }
                let tieLg = MLXArray(ties).reshaped(rows, 256).asType(.bfloat16)
                let tieRef = runOneGroupLanes(c0.x, c0.g, c0.u, c0.l, c0.r, logits: tieLg, prep: activePrep)
                narrowSharedLock.withLock { _ = narrowSharedKeys.insert(key) }
                let tieGot = runOneGroupLanes(c0.x, c0.g, c0.u, c0.l, c0.r, logits: tieLg, prep: activePrep)
                narrowSharedLock.withLock { _ = narrowSharedKeys.remove(key) }
                try err.check()
                guard try matches(tieRef, tieGot) else { return (false, false, 1.0) }
                if narrowSharedFrontMode == .force { return (true, true, 0.0) }
                let (won, ratio) = try coldFrontRace(count: cases.count, trials: 16, cutoff: 0.985) { alt, i in
                    if alt { narrowSharedLock.withLock { _ = narrowSharedKeys.insert(key) } }
                    defer { if alt { narrowSharedLock.withLock { _ = narrowSharedKeys.remove(key) } } }
                    let c = cases[i]
                    let out = runOneGroupLanes(c.x, c.g, c.u, c.l, c.r, logits: c.logits, prep: activePrep)
                    try err.check()
                    return out
                }
                try err.check()
                return (true, won, ratio)
            }) ?? (false, false, 1.0)
            if res.exact && res.won {
                narrowSharedLock.withLock { _ = narrowSharedKeys.insert(key) }
            }
            let st = res.exact ? "ratio=\(String(format: "%.4f", res.ratio)) -> \(res.won ? "on" : "kept")" : "MISMATCH"
            FileHandle.standardError.write(Data(
                "[qwen4-narrow-front-shared] rows=\(rows) \(label) banks=\(cases.count) \(st)\n".utf8))
        }
    }
}
