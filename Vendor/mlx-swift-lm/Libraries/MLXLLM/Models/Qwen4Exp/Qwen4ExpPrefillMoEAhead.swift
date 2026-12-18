// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0
//
// Prefill MoE persistent-accumulator look-ahead (`up=3ec`, `down=1ec`) for
// `Qwen4ExpPrefillMoERegFast`: keeps NAX cooperative-tensor accumulators
// (`c0`, `c1`) resident across the K loop, prefetches 4-bit weight tiles
// `kAhead` 64-deep steps early via coalesced `packed_uint4` loads (`if (i < K_it)`
// prologue guard), prefetches activations early before weight unpack (`e`),
// and specializes compile-time `constexpr N, K` (`c`).
// Preserves `REG_FAST`'s exact `matmul2d_descriptor(16, 32, 16, false, true, true,
// multiply_accumulate)` MMA chain and K order -> 0-ULP bit-exact, 0 B spill, 0 B TGP.
// Load-time 0-ULP checked against `REG_FAST` across all 3 routes and raced
// (`trials: 24, cutoff: 0.99`) against the active incumbent before serving.
// Kill: `DARKBLOOM_QWEN4_PFMOE_AHEAD=0` (or `.._AHEAD_UP=0`, `.._AHEAD_DOWN=0`).

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMoEAhead {
    enum Mode: Int, Hashable, Sendable { case base64 = 0, bn128Reg, bn128Deep, bn128TgpX, bn256TgpX }

    struct Spec: Sendable {
        let ahead: Int, early: Bool, mode: Mode, gx: Int
        var name: String {
            let sfx = gx == 64 ? "-gx64" : (gx == 32 ? "-gx32" : "")
            switch mode {
            case .base64: return "\(ahead)\(early ? "e" : "")c\(sfx)"
            case .bn128Reg: return "bn128-reg\(sfx)"
            case .bn128Deep: return "bn128-\(ahead)ec\(sfx)"
            case .bn128TgpX: return "bn128-tgpx\(sfx)"
            case .bn256TgpX: return "bn256-tgpx\(sfx)"
            }
        }
    }

    static let master = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_AHEAD")
    private static let v2Override: String? = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_AHEAD_V2"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return (r == nil || r!.isEmpty) ? nil : r
    }()

    private static func parse(_ key: String, _ fallback: String) -> Spec? {
        guard master else { return nil }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_" + key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var s = (raw == nil || raw!.isEmpty) ? fallback : raw!
        if ["0", "false", "off", "no"].contains(s) { return nil }
        if s.hasSuffix("c") { s.removeLast() }
        let early = s.hasSuffix("e")
        if early { s.removeLast() }
        guard let kAhead = Int(s), (1 ... 3).contains(kAhead) else {
            log("\(key): unsupported spec '\(raw ?? fallback)'")
            return nil
        }
        return Spec(ahead: kAhead, early: early, mode: .base64, gx: 64)
    }

    private static let upBase = parse("PFMOE_AHEAD_UP", "3ec")
    private static let downBase = parse("PFMOE_AHEAD_DOWN", "1ec")

    private static func candidates(gateUp: Bool) -> [Spec] {
        guard let base = gateUp ? upBase : downBase else { return [] }
        if let ov = v2Override {
            if ["0", "false", "off", "no"].contains(ov) { return [base] }
            if ov == "bn128_reg" { return [Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 64)] }
            if ov == "bn128_deep" {
                return [Spec(ahead: gateUp ? 3 : 2, early: true, mode: .bn128Deep, gx: 64)]
            }
            if ov == "bn128_tgpx" || ov == "force" {
                return [Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 64)]
            }
        }
        return [
            base,
            Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 64),
            Spec(ahead: gateUp ? 3 : 2, early: true, mode: .bn128Deep, gx: 64),
            Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 64),
            Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 8),
            Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 8),
        ]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var served: (up: Spec?, down: Spec?) = (nil, nil)
    nonisolated(unsafe) private static var passing: (up: [Bool], down: [Bool]) = ([], [])

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-ahead] \(message)\n".utf8))
    }

    static func disable() {
        lock.withLock { served = (nil, nil) }
    }

    static func begin() {
        let uc = candidates(gateUp: true).count
        let dc = candidates(gateUp: false).count
        lock.withLock {
            served = (nil, nil)
            passing = ([Bool](repeating: true, count: uc), [Bool](repeating: true, count: dc))
        }
    }

    /// 0-ULP bit comparison against `want` (`REG_FAST` / register kernel) on one route & bank.
    static func compare(
        _ want: MLXArray, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        bank: Qwen4ExpSparseMoePrefill.Bank, gateUp: Bool
    ) {
        let specs = candidates(gateUp: gateUp)
        guard !specs.isEmpty else { return }
        for (idx, spec) in specs.enumerated() {
            let active = lock.withLock { gateUp ? passing.up[idx] : passing.down[idx] }
            guard active else { continue }
            let same = (try? withError { fault -> Bool in
                let got = run(
                    spec, x: x, sorted: sorted, rowMap: rowMap, weight: bank.weight,
                    scales: bank.scales, biases: bank.biases, gateUp: gateUp)
                try fault.check()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(want, got)
                return want.shape == got.shape && Qwen4ExpPrefillMoE.sameBits(want, got)
            }) ?? false
            if !same {
                lock.withLock {
                    if gateUp { passing.up[idx] = false } else { passing.down[idx] = false }
                }
            }
        }
    }

    struct RaceProbe {
        let gateUp: Bool
        let x: MLXArray
        let sorted: Qwen4ExpPrefillMoE.Sorted
        let rowMap: MLXArray?
        let sorted64: Qwen4ExpPrefillMoE.Sorted?
        let rowMap64: MLXArray?
        let bank: Qwen4ExpSparseMoePrefill.Bank
    }

    static func coldRace(
        pairs: Int = 12, cutoff: Double = 0.985, run: (Bool) throws -> [MLXArray]
    ) throws -> (won: Bool, ratio: Double) {
        for alt in [false, true] {
            let o = try run(alt); guard !o.isEmpty else { return (false, 1.0) }; try checkedEval(o)
        }
        var rs = [Double](); rs.reserveCapacity(pairs)
        for t in 0 ..< pairs {
            let af = t % 2 == 1
            func smp(_ alt: Bool) throws -> Double? {
                let o = try run(alt); guard !o.isEmpty else { return nil }
                let t0 = DispatchTime.now().uptimeNanoseconds; try checkedEval(o)
                let dt = DispatchTime.now().uptimeNanoseconds - t0; return dt == 0 ? nil : Double(dt)
            }
            guard let a = try smp(af), let b = try smp(!af) else { return (false, 1.0) }
            rs.append(af ? a / b : b / a)
        }
        let r = rs.sorted()[pairs / 2]; return (r < cutoff, r)
    }

    private static func evalIncumbent(_ p: RaceProbe) -> MLXArray {
        if let y = Qwen4ExpPromptExpertForms.launch(
            x: p.x, sorted: p.sorted, rowMap: p.rowMap,
            weight: p.bank.weight, scales: p.bank.scales, biases: p.bank.biases, gateUp: p.gateUp)
        { return y }
        return Qwen4ExpPrefillMoERegFast.launch(
            x: p.x, sorted: p.sorted, rowMap: p.rowMap,
            weight: p.bank.weight, scales: p.bank.scales, biases: p.bank.biases,
            swiGLU: p.gateUp, tileMajor: false)
    }

    /// Cold-race every 0-ULP-verified candidate across random + skewed full-512 routes
    /// (`570 MB` up / `286 MB` down >> M5 Max SLC, `pairs: 12, cutoff: 0.985`).
    static func finish(_ ok: Bool, probes: [RaceProbe]) {
        guard ok else { lock.withLock { served = (nil, nil) }; return }
        let forcedV2 = v2Override != nil && !["0", "false", "off", "no"].contains(v2Override!)
        var chosenUp: Spec?, chosenDown: Spec?
        for gateUp in [true, false] {
            var ps = [RaceProbe]()
            for p in probes where p.gateUp == gateUp { ps.append(p) }
            let specs = candidates(gateUp: gateUp)
            let flags = lock.withLock { gateUp ? passing.up : passing.down }
            guard !ps.isEmpty, !specs.isEmpty else { continue }
            var best: Spec?, bestName = "incumbent", notes = [String]()
            for (idx, spec) in specs.enumerated() {
                guard idx < flags.count && flags[idx] else { notes.append("\(spec.name)=bad"); continue }
                if forcedV2 { best = spec; bestName = spec.name; notes.append("\(spec.name)=forced"); break }
                let res = try? withError { fault -> (won: Bool, ratio: Double) in
                    let r = try coldRace(pairs: 12, cutoff: 0.985) { alt in
                        var outs = [MLXArray](); outs.reserveCapacity(ps.count)
                        for p in ps {
                            if let sp = alt ? spec : best {
                                outs.append(run(
                                    sp, x: p.x, sorted: p.sorted, rowMap: p.rowMap,
                                    weight: p.bank.weight, scales: p.bank.scales,
                                    biases: p.bank.biases, gateUp: gateUp))
                            } else { outs.append(evalIncumbent(p)) }
                        }
                        try fault.check(); return outs
                    }
                    try fault.check(); return r
                }
                if let res {
                    notes.append(String(format: "%@=%.4f", spec.name, res.ratio))
                    if res.won { best = spec; bestName = spec.name }
                }
            }
            if gateUp { chosenUp = best } else { chosenDown = best }
            log("\(gateUp ? "up" : "down") (\(ps.count) cold): winner=\(bestName) [\(notes.joined(separator: ", "))]")
        }
        lock.withLock { served = (chosenUp, chosenDown) }
    }

    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray? {
        guard let spec = lock.withLock({ gateUp ? served.up : served.down }) else { return nil }
        return run(
            spec, x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
            biases: biases, gateUp: gateUp)
    }

    private static func run(
        _ spec: Spec, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let gx = spec.gx
        let inputs = [
            x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount,
            rowMap ?? sorted.ids,
        ]
        let outShape = [[sorted.ids.size, 1, gateUp ? n / 2 : n]]
        if spec.mode == .base64 {
            let groups = (sorted.maxTiles + gx - 1) / gx * (n / 64)
            return kernel(
                inputs,
                template: [
                    ("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                    ("N_C", n), ("K_C", k), ("AHEAD", spec.ahead), ("EARLY", spec.early), ("GX", gx),
                ],
                grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
                outputShapes: outShape, outputDTypes: [x.dtype])[0]
        }
        let groups = (sorted.maxTiles + gx - 1) / gx * (n / 128)
        let kObj = spec.mode == .bn128TgpX ? tgpXKernel : (spec.mode == .bn128Reg ? bn128RegKernel : bn128DeepKernel)
        var tmpl: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
            ("N_C", n), ("K_C", k), ("GX", gx),
        ]
        if spec.mode == .bn128Deep { tmpl.append(("AHEAD", spec.ahead)) }
        return kObj(
            inputs, template: tmpl,
            grid: (gx * 32, groups * 4, 1), threadGroup: (32, 4, 1),
            outputShapes: outShape, outputDTypes: [x.dtype])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_ahead_nax",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"],
        source: source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let bn128RegKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_ahead_bn128_reg",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"],
        source: "const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn128_reg<T, ROW_MAP, EPI, N_C, K_C, GX>(x, w, scales, biases, tiles, tc, row_map, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let bn128DeepKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_ahead_bn128_deep",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"],
        source: "const uint32_t tc = tile_count[0]; qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 128, AHEAD, true, GX>(x, w, scales, biases, tiles, tc, row_map, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let tgpXKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_ahead_bn128_tgpx",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"],
        source: "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn128_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX>(x, w, scales, biases, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let source = """
const uint32_t tc = tile_count[0];
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, EARLY, GX>(
  x, w, scales, biases, tiles, tc, row_map, y,
  threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

    private static let header = #"""
using namespace metal;
using namespace mlx::steel;
namespace qwen4_ahead {
STEEL_CONST int kBK = 64, kGS = 64;
STEEL_CONST short kSM = 32, kSN = 32, kTM = 2;

METAL_FUNC ushort4 transpose_packs(uint2 raw, uint lane) {
  const bool high = (lane & 8u) != 0, odd = (lane & 1u) != 0;
  const uint other = simd_shuffle_xor(high ? raw.x : raw.y, ushort(8));
  const ushort2 lo = as_type<ushort2>(high ? other : raw.x);
  const ushort2 hi = as_type<ushort2>(high ? raw.y : other);
  const ushort2 send = odd ? ushort2(lo.x, hi.x) : ushort2(lo.y, hi.y);
  const ushort2 recv = as_type<ushort2>(simd_shuffle_xor(as_type<uint>(send), ushort(1)));
  return odd ? ushort4(recv.x, lo.y, recv.y, hi.y) : ushort4(lo.x, recv.x, hi.x, recv.y);
}
struct Qwen4NAXSigmoid {
  template <typename T> T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
struct Qwen4NAXMultiply { template <typename T> T operator()(T x, T y) thread { return x * y; } };

template <typename T> struct WeightSlot { uint4 r0, r1; uint sb; };

template <typename T, bool EPI, int N_C, int K_C, int BN, bool PANEL = false>
struct AheadLoader {
  const device uint32_t* src;
  uint threadLane;
  const device T* scales;
  const device T* biases;
  METAL_FUNC AheadLoader(
      const device uint32_t* w, const device T* sc, const device T* bi,
      const uint expert, const int col_block, const uint lid, const uint lane = 0) thread {
    if constexpr (PANEL) {
      // 32 output rows x 64 K. Each lane already owns its four NAX fragments.
      const uint group = expert * uint(N_C / 32) + uint(col_block * (BN / 32)) + (lid >> 5);
      threadLane = lane;
      src = w + size_t(group) * size_t(K_C / kGS) * 288u;
      scales = nullptr;
      biases = nullptr;
      return;
    }
    const int row = int(lid);
    const int r = EPI
        ? ((row / 16) & 1) * (N_C / 2) + col_block * (BN / 2) + ((row / 16) >> 1) * 16 + (row & 15)
        : col_block * BN + row;
    const size_t wr = size_t(expert) * size_t(N_C) + size_t(r);
    threadLane = lane;
    src = w + wr * size_t(K_C / 8);
    scales = sc + wr * size_t(K_C / kGS);
    biases = bi + wr * size_t(K_C / kGS);
  }
  METAL_FUNC void fetch(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + size_t(kb) * 288u;
      dst.sb = panel[threadLane];
      dst.r0 = uint4(*(const device packed_uint4*)(panel + 32 + 4 * threadLane));
      dst.r1 = uint4(*(const device packed_uint4*)(panel + 160 + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]); dst.r1 = uint4(p[1]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_lo(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + size_t(kb) * 288u;
      dst.sb = panel[threadLane];
      dst.r0 = uint4(*(const device packed_uint4*)(panel + 32 + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_hi(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + size_t(kb) * 288u;
      dst.r1 = uint4(*(const device packed_uint4*)(panel + 160 + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r1 = uint4(p[1]);
  }
};

template <typename T, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, short kF, bool BYTES = false, bool PANEL = false>
METAL_FUNC void ahead_loop(
    const device T* x, const thread uint (*x_off)[2],
    const thread AheadLoader<T, EPI, N_C, K_C, BN, PANEL>& loader,
    device T* y, const int row_start, const int rows, const int col_block,
    const uint sgid, const uint lane) {
  constexpr int K_it = K_C / kBK;
  constexpr bool kSplitFetch = (AHEAD > 1);
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) {
    c0[e] = 0.0f;
    if constexpr (kF > 1) c1[e] = 0.0f;
  }

  WeightSlot<T> q[AHEAD];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < AHEAD; i++) {
    if (i < K_it) loader.fetch(q[i], i);
  }

  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {
    const uint4 cur0 = q[0].r0, cur1 = q[0].r1;
    const uint cur_sb = q[0].sb;
    STEEL_PRAGMA_UNROLL for (short s = 0; s < AHEAD - 1; s++) q[s] = q[s + 1];
    if constexpr (!kSplitFetch) {
      if (kb + AHEAD < K_it) loader.fetch(q[AHEAD - 1], kb + AHEAD);
    }
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
      sh_sb[r] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    }
    auto run_half = [&](uint4 w4, int k_base) {
      STEEL_PRAGMA_NO_UNROLL for (short sub = 0; sub < 2; sub++) {
        const int k = k_base + int(sub) * 16;
        vec<T, 4> a00, a01, a10, a11;
        if constexpr (EARLY) {
          a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
          a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
          if constexpr (kF > 1) {
            a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
            a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
          }
        }
        if constexpr (PANEL && BYTES) {
          STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
            const ushort2 u = as_type<ushort2>(sh_sb[r]);
            const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
            const uint code = (w4[r] >> (4 * sub)) & 0x0f0f0f0fu;
            const half4 qv = half4(as_type<uchar4>(code));
            STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
              ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(sr * float(qv[j]) + br);
            }
          }
        } else {
          const uint2 words = sub == 0 ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w);
          const ushort4 packs = PANEL ? as_type<ushort4>(words) : transpose_packs(words, lane);
          STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
            const ushort2 u = as_type<ushort2>(sh_sb[r]);
            const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
            STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
              const uint qv = (uint(packs[r]) >> (4 * j)) & 0xfu;
              ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(sr * float(qv) + br);
            }
          }
        }
        if constexpr (!EARLY) {
          a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
          a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
        }
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
        op.run(ct_a, ct_b, c0);
        if constexpr (kF > 1) {
          if constexpr (!EARLY) {
            a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
            a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
          }
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
          op.run(ct_a, ct_b, c1);
        }
      }
    };
    run_half(cur0, kb * kBK);
    if constexpr (kSplitFetch) {
      if (kb + AHEAD < K_it) loader.fetch_lo(q[AHEAD - 1], kb + AHEAD);
    }
    run_half(cur1, kb * kBK + 32);
    if constexpr (kSplitFetch) {
      if (kb + AHEAD < K_it) loader.fetch_hi(q[AHEAD - 1], kb + AHEAD);
    }
  }

  if constexpr (EPI) {
    constexpr int NO = N_C / 2;
    NAXTile<T, kF, 1> act;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      const T g = static_cast<T>(c0[e]), u = static_cast<T>(c0[8 + e]);
      act.frag_at(0, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
    }
    if constexpr (kF > 1) {
      STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
        const T g = static_cast<T>(c1[e]), u = static_cast<T>(c1[8 + e]);
        act.frag_at(1, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
    }
    device T* yb = y + size_t(row_start) * size_t(NO) + col_block * (BN / 2) + 16 * sgid;
    if (rows >= kF * 16) act.store(yb, NO); else act.store_safe(yb, NO, short2(16, short(rows)));
  } else {
    NAXTile<float, kF, 2> D;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      D.frag_at(0, 0)[e] = c0[e]; D.frag_at(0, 1)[e] = c0[8 + e];
      if constexpr (kF > 1) { D.frag_at(1, 0)[e] = c1[e]; D.frag_at(1, 1)[e] = c1[8 + e]; }
    }
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * BN + kSN * sgid;
    if (rows >= kF * 16) D.store(yb, N_C); else D.store_safe(yb, N_C, short2(kSN, short(rows)));
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, int GX, bool PANEL = false, bool BYTES = false>
METAL_FUNC void run_tile(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / BN;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int sub = int(tg.z) * int(kSM);
  const int row_start = int(desc.x) + sub;
  const int rows = min(int(kSM), int(desc.z) - sub);
  if (rows <= 0) return;
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  AheadLoader<T, EPI, N_C, K_C, BN, PANEL> loader(w, scales, biases, desc.y, col_block, sgid * 32 + uint(sc.y + 2 * sc.x), lane);
  uint x_off[kTM][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      uint off = 0;
      if (i < m_frags) {
        const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
        off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x);
      }
      x_off[i][h] = off;
    }
  }
  if (m_frags <= 1) {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 1, BYTES, PANEL>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
  } else {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 2, BYTES, PANEL>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
  }
}
}

"""#

    private static let bn128Header = #"""
namespace qwen4_ahead {
template <typename T, typename CT>
METAL_FUNC void st_epi16(thread const CT& cf, device T* yb, int NO, short2 sc, int roff, int rows) {
  STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    const int rr = roff + int(sc.y) + int(h) * 8;
    if (rr < rows) {
      vec<T, 4> o;
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
        const T g = T(cf[h * 4 + j]), u = T(cf[8 + h * 4 + j]);
        o[j] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
      *(device vec<T, 4>*)(yb + size_t(rr) * size_t(NO) + sc.x) = o;
    }
  }
}
template <typename T, typename CT>
METAL_FUNC void st_lin16(thread const CT& cf, device T* yb, int NC, short2 sc, int roff, int rows) {
  STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    const int rr = roff + int(sc.y) + int(h) * 8;
    if (rr < rows) {
      vec<T, 4> o0, o1;
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) { o0[j] = T(cf[h * 4 + j]); o1[j] = T(cf[8 + h * 4 + j]); }
      *(device vec<T, 4>*)(yb + size_t(rr) * size_t(NC) + sc.x) = o0;
      *(device vec<T, 4>*)(yb + size_t(rr) * size_t(NC) + 16 + sc.x) = o1;
    }
  }
}
template <typename T, bool EPI, int N_C, int K_C, short kF, bool PANEL = false, bool BYTES = false>
METAL_FUNC void bn128_reg_loop(
    const device T* x, const thread uint (*x_off)[2],
    const device uint32_t* wsrc, const device T* sc_src, const device T* bi_src,
    device T* y, int row_start, int rows, int col_block, uint sgid, uint lane, short2 sc) {
  constexpr int K_it = K_C / kBK;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; if constexpr (kF > 1) c1[e] = 0.0f; }
  uint4 r0, r1;
  uint sb;
  if constexpr (PANEL) {
    sb = wsrc[lane];
    r0 = uint4(*(const device packed_uint4*)(wsrc + 32 + 4 * lane));
    r1 = uint4(*(const device packed_uint4*)(wsrc + 160 + 4 * lane));
  } else {
    const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
    r0 = uint4(wp0[0]); r1 = uint4(wp0[1]);
    sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  }
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) sh_sb[r] = simd_shuffle(sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int k = kb * kBK + int(s4) * 16;
      const vec<T, 4> a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k), a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
      const uint4 w4 = (s4 < 2) ? r0 : r1;
      const uint2 w2 = (s4 & 1) ? uint2(w4.z, w4.w) : uint2(w4.x, w4.y);
      if (s4 == 1 && kb + 1 < K_it) {
        if constexpr (PANEL) {
          const device uint* p = wsrc + size_t(kb + 1) * 288u;
          sb = p[lane];
          r0 = uint4(*(const device packed_uint4*)(p + 32 + 4 * lane));
        } else {
          const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
          r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
        }
      } else if (s4 == 3 && kb + 1 < K_it) {
        if constexpr (PANEL) r1 = uint4(*(const device packed_uint4*)(wsrc + size_t(kb + 1) * 288u + 160 + 4 * lane));
        else r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]);
      }
      if constexpr (PANEL && BYTES) {
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[r]); const float sr = float(v[0]), br = float(v[1]);
          const uint code = (w4[r] >> (4 * (s4 & 1))) & 0x0f0f0f0fu;
          const half4 qv = half4(as_type<uchar4>(code));
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = T(sr * float(qv[j]) + br);
        }
      } else {
        const ushort4 packs = PANEL ? as_type<ushort4>(w2) : transpose_packs(w2, lane);
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[r]); const float sr = float(v[0]), br = float(v[1]);
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = T(sr * float((uint(packs[r]) >> (4 * j)) & 0xfu) + br);
        }
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      if constexpr (kF > 1) {
        const vec<T, 4> a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k), a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
        op.run(ct_a, ct_b, c0);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c1);
      } else { op.run(ct_a, ct_b, c0); }
    }
  }
  if constexpr (EPI) {
    device T* yb = y + size_t(row_start) * size_t(N_C / 2) + col_block * 64 + 16 * sgid;
    st_epi16(c0, yb, N_C / 2, sc, 0, rows); if constexpr (kF > 1) st_epi16(c1, yb, N_C / 2, sc, 16, rows);
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * 128 + kSN * sgid;
    st_lin16(c0, yb, N_C, sc, 0, rows); if constexpr (kF > 1) st_lin16(c1, yb, N_C, sc, 16, rows);
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX, bool PANEL = false, bool BYTES = false>
METAL_FUNC void run_bn128_reg(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / 128;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int sub = int(tg.z) * int(kSM);
  const int row_start = int(desc.x) + sub;
  const int rows = min(int(kSM), int(desc.z) - sub);
  if (rows <= 0) return;
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  uint x_off[kTM][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < kTM; i++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    uint off = 0;
    if (i < m_frags) { const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1); off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x); }
    x_off[i][h] = off;
  }
  const device uint32_t* wsrc;
  const device T* sc_src = nullptr, *bi_src = nullptr;
  if constexpr (PANEL) {
    const uint group = desc.y * uint(N_C / 32) + uint(col_block * 4) + sgid;
    wsrc = w + size_t(group) * size_t(K_C / kGS) * 288u;
  } else {
    const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
    const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 64 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 128 + row;
    const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
    wsrc = w + wr * size_t(K_C / 8);
    sc_src = scales + wr * size_t(K_C / kGS);
    bi_src = biases + wr * size_t(K_C / kGS);
  }
  if (m_frags <= 1) bn128_reg_loop<T, EPI, N_C, K_C, 1, PANEL, BYTES>(x, x_off, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, sc);
  else bn128_reg_loop<T, EPI, N_C, K_C, 2, PANEL, BYTES>(x, x_off, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, sc);
}

template <typename T, bool EPI, int N_C, int K_C, short kF, bool PANEL = false, bool BYTES = false>
METAL_FUNC void bn128_tgpx_loop(
    const device T* x_ld, bool ld_act, threadgroup T* Xs,
    const device uint32_t* wsrc, const device T* sc_src, const device T* bi_src,
    device T* y, int row_start, int rows, int col_block, uint sgid, uint lane, uint tid, short2 sc) {
  constexpr int K_it = K_C / kBK, kLDX = 72, kS = 32 * kLDX;
  const int ld_r = int(tid >> 2), ld_c = int(tid & 3u) * 16;
  uint4 r0, r1;
  uint sb;
  if constexpr (PANEL) {
    sb = wsrc[lane];
    r0 = uint4(*(const device packed_uint4*)(wsrc + 32 + 4 * lane));
    r1 = uint4(*(const device packed_uint4*)(wsrc + 160 + 4 * lane));
  } else {
    const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
    r0 = uint4(wp0[0]); r1 = uint4(wp0[1]);
    sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; if constexpr (kF > 1) c1[e] = 0.0f; }
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) sh_sb[rr] = simd_shuffle(sb, ushort((lane & ~9u) | uint((rr & 1) + (rr >> 1) * 8)));
    const threadgroup T* xs_cur = Xs + (kb & 1) * kS;
    if (kb + 1 < K_it && ld_act) {
      const device uint4* xp = (const device uint4*)(x_ld + (kb + 1) * kBK);
      threadgroup uint4* xd = (threadgroup uint4*)(Xs + ((kb + 1) & 1) * kS + ld_r * kLDX + ld_c);
      xd[0] = xp[0]; xd[1] = xp[1];
    }
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int kc = int(s4) * 16 + int(sc.x);
      const vec<T, 4> a00 = *(const threadgroup vec<T, 4>*)(xs_cur + int(sc.y) * kLDX + kc);
      const vec<T, 4> a01 = *(const threadgroup vec<T, 4>*)(xs_cur + (int(sc.y) + 8) * kLDX + kc);
      const uint4 w4 = (s4 < 2) ? r0 : r1;
      const uint2 w2 = (s4 & 1) ? uint2(w4.z, w4.w) : uint2(w4.x, w4.y);
      if (s4 == 1 && kb + 1 < K_it) {
        if constexpr (PANEL) {
          const device uint* p = wsrc + size_t(kb + 1) * 288u;
          sb = p[lane];
          r0 = uint4(*(const device packed_uint4*)(p + 32 + 4 * lane));
        } else {
          const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
          r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
        }
      } else if (s4 == 3 && kb + 1 < K_it) {
        if constexpr (PANEL) r1 = uint4(*(const device packed_uint4*)(wsrc + size_t(kb + 1) * 288u + 160 + 4 * lane));
        else r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]);
      }
      if constexpr (PANEL && BYTES) {
        STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
          const uint code = (w4[rr] >> (4 * (s4 & 1))) & 0x0f0f0f0fu;
          const half4 qv = half4(as_type<uchar4>(code));
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(rr / 2) * 8 + (rr & 1) * 4 + j] = T(srf * float(qv[j]) + brf);
        }
      } else {
        const ushort4 packs = PANEL ? as_type<ushort4>(w2) : transpose_packs(w2, lane);
        STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(rr / 2) * 8 + (rr & 1) * 4 + j] = T(srf * float((uint(packs[rr]) >> (4 * j)) & 0xfu) + brf);
        }
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      op.run(ct_a, ct_b, c0);
      if constexpr (kF > 1) {
        const vec<T, 4> a10 = *(const threadgroup vec<T, 4>*)(xs_cur + (16 + int(sc.y)) * kLDX + kc);
        const vec<T, 4> a11 = *(const threadgroup vec<T, 4>*)(xs_cur + (24 + int(sc.y)) * kLDX + kc);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c1);
      }
    }
    if (kb + 1 < K_it) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (EPI) {
    device T* yb = y + size_t(row_start) * size_t(N_C / 2) + col_block * 64 + 16 * sgid;
    st_epi16(c0, yb, N_C / 2, sc, 0, rows); if constexpr (kF > 1) st_epi16(c1, yb, N_C / 2, sc, 16, rows);
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * 128 + kSN * sgid;
    st_lin16(c0, yb, N_C, sc, 0, rows); if constexpr (kF > 1) st_lin16(c1, yb, N_C, sc, 16, rows);
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX, bool PANEL = false, bool BYTES = false>
METAL_FUNC void run_bn128_tgpx(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, threadgroup T* Xs, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / 128, kLDX = 72;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int sub = int(tg.z) * int(kSM);
  const int row_start = int(desc.x) + sub;
  const int rows = min(int(kSM), int(desc.z) - sub);
  if (rows <= 0) return;
  const uint tid = sgid * 32u + lane;
  const int ld_r = int(tid >> 2), ld_c = int(tid & 3u) * 16;
  const bool two_frags = rows > 16, ld_act = two_frags || ld_r < 16;
  const int sr = row_start + min(ld_r, rows - 1);
  const device T* x_ld = x + size_t(ROW_MAP ? row_map[sr] : uint(sr)) * size_t(K_C) + ld_c;
  if (ld_act) {
    const device uint4* xp = (const device uint4*)x_ld;
    threadgroup uint4* xd = (threadgroup uint4*)(Xs + ld_r * kLDX + ld_c);
    xd[0] = xp[0]; xd[1] = xp[1];
  }
  const short2 sc = BaseNAXFrag::get_coord();
  const device uint32_t* wsrc;
  const device T* sc_src = nullptr, *bi_src = nullptr;
  if constexpr (PANEL) {
    const uint group = desc.y * uint(N_C / 32) + uint(col_block * 4) + sgid;
    wsrc = w + size_t(group) * size_t(K_C / kGS) * 288u;
  } else {
    const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
    const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 64 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 128 + row;
    const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
    wsrc = w + wr * size_t(K_C / 8);
    sc_src = scales + wr * size_t(K_C / kGS);
    bi_src = biases + wr * size_t(K_C / kGS);
  }
  if (two_frags) bn128_tgpx_loop<T, EPI, N_C, K_C, 2, PANEL, BYTES>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc);
  else bn128_tgpx_loop<T, EPI, N_C, K_C, 1, PANEL, BYTES>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc);
}
}

"""#

    /// `BN=256` (`8` SGs/TG, 1 coalesced `uint4` x-load/thread, `9,216 B` TGP)
    /// with compile-time `kF=1` vs `kF=2` specialization and `PANEL`/`BYTES` support.
    private static let bn256Header = #"""
namespace qwen4_ahead {
template <typename T, bool EPI, int N_C, int K_C, short kF, bool PANEL = false, bool BYTES = false>
METAL_FUNC void bn256_tgpx_loop(
    const device T* x_ld, bool ld_act, threadgroup T* Xs,
    const device uint32_t* wsrc, const device T* sc_src, const device T* bi_src,
    device T* y, int row_start, int rows, int col_block, uint sgid, uint lane, uint tid, short2 sc) {
  constexpr int K_it = K_C / kBK, kLDX = 72, kS = 32 * kLDX;
  const int ld_r = int(tid >> 3), ld_c = int(tid & 7u) * 8;
  uint4 r0, r1;
  uint sb;
  if constexpr (PANEL) {
    sb = wsrc[lane];
    r0 = uint4(*(const device packed_uint4*)(wsrc + 32 + 4 * lane));
    r1 = uint4(*(const device packed_uint4*)(wsrc + 160 + 4 * lane));
  } else {
    const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
    r0 = uint4(wp0[0]); r1 = uint4(wp0[1]);
    sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; if constexpr (kF > 1) c1[e] = 0.0f; }
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) sh_sb[rr] = simd_shuffle(sb, ushort((lane & ~9u) | uint((rr & 1) + (rr >> 1) * 8)));
    const threadgroup T* xs_cur = Xs + (kb & 1) * kS;
    if (kb + 1 < K_it && ld_act) {
      *(threadgroup uint4*)(Xs + ((kb + 1) & 1) * kS + ld_r * kLDX + ld_c) = *(const device uint4*)(x_ld + (kb + 1) * kBK);
    }
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int kc = int(s4) * 16 + int(sc.x);
      const vec<T, 4> a00 = *(const threadgroup vec<T, 4>*)(xs_cur + int(sc.y) * kLDX + kc);
      const vec<T, 4> a01 = *(const threadgroup vec<T, 4>*)(xs_cur + (int(sc.y) + 8) * kLDX + kc);
      const uint4 w4 = (s4 < 2) ? r0 : r1;
      const uint2 w2 = (s4 & 1) ? uint2(w4.z, w4.w) : uint2(w4.x, w4.y);
      if (s4 == 1 && kb + 1 < K_it) {
        if constexpr (PANEL) {
          const device uint* p = wsrc + size_t(kb + 1) * 288u;
          sb = p[lane];
          r0 = uint4(*(const device packed_uint4*)(p + 32 + 4 * lane));
        } else {
          const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
          r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
        }
      } else if (s4 == 3 && kb + 1 < K_it) {
        if constexpr (PANEL) r1 = uint4(*(const device packed_uint4*)(wsrc + size_t(kb + 1) * 288u + 160 + 4 * lane));
        else r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]);
      }
      if constexpr (PANEL && BYTES) {
        STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
          const uint code = (w4[rr] >> (4 * (s4 & 1))) & 0x0f0f0f0fu;
          const half4 qv = half4(as_type<uchar4>(code));
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(rr / 2) * 8 + (rr & 1) * 4 + j] = T(srf * float(qv[j]) + brf);
        }
      } else {
        const ushort4 packs = PANEL ? as_type<ushort4>(w2) : transpose_packs(w2, lane);
        STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(rr / 2) * 8 + (rr & 1) * 4 + j] = T(srf * float((uint(packs[rr]) >> (4 * j)) & 0xfu) + brf);
        }
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      op.run(ct_a, ct_b, c0);
      if constexpr (kF > 1) {
        const vec<T, 4> a10 = *(const threadgroup vec<T, 4>*)(xs_cur + (16 + int(sc.y)) * kLDX + kc);
        const vec<T, 4> a11 = *(const threadgroup vec<T, 4>*)(xs_cur + (24 + int(sc.y)) * kLDX + kc);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c1);
      }
    }
    if (kb + 1 < K_it) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (EPI) {
    device T* yb = y + size_t(row_start) * size_t(N_C / 2) + col_block * 128 + 16 * sgid;
    st_epi16(c0, yb, N_C / 2, sc, 0, rows); if constexpr (kF > 1) st_epi16(c1, yb, N_C / 2, sc, 16, rows);
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * 256 + kSN * sgid;
    st_lin16(c0, yb, N_C, sc, 0, rows); if constexpr (kF > 1) st_lin16(c1, yb, N_C, sc, 16, rows);
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX, bool PANEL = false, bool BYTES = false>
METAL_FUNC void run_bn256_tgpx(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, threadgroup T* Xs, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / 256, kLDX = 72;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int sub = int(tg.z) * int(kSM);
  const int row_start = int(desc.x) + sub;
  const int rows = min(int(kSM), int(desc.z) - sub);
  if (rows <= 0) return;
  const uint tid = sgid * 32u + lane;
  const int ld_r = int(tid >> 3), ld_c = int(tid & 7u) * 8;
  const bool two_frags = rows > 16, ld_act = two_frags || ld_r < 16;
  const int sr = row_start + min(ld_r, rows - 1);
  const device T* x_ld = x + size_t(ROW_MAP ? row_map[sr] : uint(sr)) * size_t(K_C) + ld_c;
  if (ld_act) *(threadgroup uint4*)(Xs + ld_r * kLDX + ld_c) = *(const device uint4*)x_ld;
  const short2 sc = BaseNAXFrag::get_coord();
  const device uint32_t* wsrc;
  const device T* sc_src = nullptr, *bi_src = nullptr;
  if constexpr (PANEL) {
    const uint group = desc.y * uint(N_C / 32) + uint(col_block * 8) + sgid;
    wsrc = w + size_t(group) * size_t(K_C / kGS) * 288u;
  } else {
    const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
    const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 128 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 256 + row;
    const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
    wsrc = w + wr * size_t(K_C / 8);
    sc_src = scales + wr * size_t(K_C / kGS);
    bi_src = biases + wr * size_t(K_C / kGS);
  }
  if (two_frags) bn256_tgpx_loop<T, EPI, N_C, K_C, 2, PANEL, BYTES>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc);
  else bn256_tgpx_loop<T, EPI, N_C, K_C, 1, PANEL, BYTES>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc);
}
}

"""#
}

// Load-time 1,152-byte expert panels across ALL prompt-pass MoE kernel families
// (`bn64`, `bn128_reg`, `bn128_deep`, `bn128_tgpx`, `bn256_tgpx`) and both BM=32
// (`REG_FAST`) and BM=64 (`PrefillMoENax`, via 32-row z-slices) dispatch paths.
// Adapted from akki-rock05's `b3674e6f`/`8de5e66c` panel packing + independent
// scalar bit-check and GordoAR's `4e1bdbf1` BN=256 panel kernel, extended to all
// prompt-pass MoE families and verified 0-ULP bit-exact at load.
// Kill switches:
// - `DARKBLOOM_QWEN4_PFMOE_PANELS=0|race|force|bn64|bn128_reg|bn128_deep|bn128_tgpx|bn256_tgpx`
// - `DARKBLOOM_QWEN4_PFMOE_PANELS_DOWN=0`
// - `DARKBLOOM_QWEN4_PFMOE_PANELS_DOWN_CUTOFF=0.99`
// - `DARKBLOOM_QWEN4_PFMOE_PANELS_BM64=0`
extension Qwen4ExpPrefillMoEAhead {
    private static let packKernel = MLXFast.metalKernel(
        name: "qwen4_pack_prompt_panels",
        inputNames: ["w", "scales", "biases"], outputNames: ["panels"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint g = threadgroup_position_in_grid.y;
            const uint e = threadgroup_position_in_grid.z;
            const uint stripe = g / (K_C / 64);
            const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
            qwen4_ahead::AheadLoader<T, EPI, N_C, K_C, 64> loader(
                w, scales, biases, e, stripe / 2, (stripe & 1) * 32 + uint(sc.y + 2 * sc.x), lane);
            qwen4_ahead::WeightSlot<T> slot;
            loader.fetch(slot, g % (K_C / 64));
            device uint* dst = panels + (size_t(e) * size_t((N_C / 32) * (K_C / 64)) + size_t(g)) * 288u;
            dst[lane] = slot.sb;
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h) {
                const uint4 v = h == 0 ? slot.r0 : slot.r1;
                const ushort4 lo = qwen4_ahead::transpose_packs(v.xy, lane);
                const ushort4 hi = qwen4_ahead::transpose_packs(v.zw, lane);
                uint4 out = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
                if constexpr (BYTES) {
                    out = uint4(0);
                    for (uint j = 0; j < 4; ++j) {
                        out |= (((uint4(lo) >> (4u * j)) & 15u)
                             | (((uint4(hi) >> (4u * j)) & 15u) << 4u)) << (8u * j);
                    }
                }
                *(device packed_uint4*)(dst + 32 + h * 128 + lane * 4) = packed_uint4(out);
            }
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    // Independent scalar address check over every group of every expert,
    // including experts never selected by the load-time probe routes.
    private static let checkKernel = MLXFast.metalKernel(
        name: "qwen4_check_prompt_panels",
        inputNames: ["w", "scales", "biases", "panels"], outputNames: ["bad"],
        source: """
            const uint l = thread_index_in_simdgroup;
            const uint g = threadgroup_position_in_grid.y;
            const uint e = threadgroup_position_in_grid.z;
            const uint stripe = g / (K_C / 64);
            const uint kb = g % (K_C / 64);
            const size_t index = size_t(e) * size_t((N_C / 32) * (K_C / 64)) + size_t(g);
            const device uint* p = panels + index * 288u;
            const uint col = (l & 1u) + ((l >> 2) & 2u);
            const uint base = e * N_C + stripe * (EPI ? 16u : 32u)
                              + ((l >> 1) & 3u) + ((l >> 2) & 4u);
            bool mismatch = false;
            for (uint r = 0; r < 4; ++r) {
                const uint row = base + (r & 1u) * 8u + (r >> 1) * (EPI ? N_C / 2 : 16);
                const uint group = row * (K_C / 64) + kb;
                const uint owner = (l & ~9u) + (r & 1u) + (r >> 1) * 8u;
                if (col == 0) {
                    const uint sb = uint(as_type<ushort>(scales[group]))
                                  | (uint(as_type<ushort>(biases[group])) << 16);
                    mismatch |= p[owner] != sb;
                }
                for (uint i = 0; i < 4; ++i) {
                    const uint word = w[size_t(group) * 8u + 2u * i + col / 2u];
                    const uint start = 32u + (i / 2u) * 128u + 4u * l;
                    const ushort want = ushort(word >> (16u * (col & 1u)));
                    if constexpr (BYTES) {
                        const uint got = p[start + r] >> (4u * (i & 1u));
                        for (uint j = 0; j < 4; ++j) {
                            mismatch |= ((got >> (8u * j)) & 15u) != ((uint(want) >> (4u * j)) & 15u);
                        }
                    } else {
                        const uint got = p[start + 2u * (i & 1u) + r / 2u];
                        mismatch |= want != ushort(got >> (16u * (r & 1u)));
                    }
                }
            }
            const bool anyBad = simd_any(mismatch);
            if (l == 0u) bad[index] = uint(anyBad);
            """, ensureRowContiguous: true)

    private static let panelBN64Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_bn64_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelBN128DeepKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_bn128_deep_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 128, AHEAD, true, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelBN128RegKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_bn128_reg_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_bn128_reg<T, ROW_MAP, EPI, N_C, K_C, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelBN128TgpXKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_bn128_tgpx_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            threadgroup T Xs[2 * 32 * 72];
            qwen4_ahead::run_bn128_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y, Xs,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelBN256TgpXKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_bn256_tgpx_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            threadgroup T Xs[2 * 32 * 72];
            qwen4_ahead::run_bn256_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y, Xs,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + bn256Header,
        ensureRowContiguous: true, mathMode: .safe)

    typealias Bank = Qwen4ExpSparseMoePrefill.Bank

    struct PanelConfig: Hashable, Sendable {
        let mode: Mode
        let ahead: Int
        let gx: Int

        var label: String {
            switch mode {
            case .base64: return "bn64-a\(ahead)-gx\(gx)"
            case .bn128Reg: return "bn128-reg-gx\(gx)"
            case .bn128Deep: return "bn128-a\(ahead)-gx\(gx)"
            case .bn128TgpX: return "bn128-tgpx-gx\(gx)"
            case .bn256TgpX: return "bn256-tgpx-gx\(gx)"
            }
        }
    }

    struct Panel {
        let bank: Bank
        let data: MLXArray
        let gateUp: Bool
        let config: PanelConfig
        let bytePairs: Bool
        let bm64Verified: Bool

        var label: String { "\(config.label)-b\(bytePairs ? 1 : 0)" }

        func serves(_ sorted: Qwen4ExpPrefillMoE.Sorted) -> Bool {
            sorted.tileRows == 32 || (bm64Verified && sorted.tileRows == 64)
        }

        func project(_ x: MLXArray, _ sorted: Qwen4ExpPrefillMoE.Sorted, _ rowMap: MLXArray?)
            -> MLXArray
        {
            let n = bank.weight.dim(1), k = bank.weight.dim(2) * 8
            let gx = config.gx
            let zSlices = sorted.tileRows == 64 ? 2 : 1
            let outShape = [[sorted.ids.size, 1, gateUp ? n / 2 : n]]
            let inputs = [x.reshaped([-1, k]), data, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids]
            var tmpl: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                ("N_C", n), ("K_C", k), ("GX", gx), ("BYTES", bytePairs),
            ]
            let kernelObj: MLXFast.MLXFastKernel
            let bn: Int
            switch config.mode {
            case .base64:
                tmpl.append(("AHEAD", config.ahead))
                kernelObj = panelBN64Kernel
                bn = 64
            case .bn128Deep:
                tmpl.append(("AHEAD", config.ahead))
                kernelObj = panelBN128DeepKernel
                bn = 128
            case .bn128Reg:
                kernelObj = panelBN128RegKernel
                bn = 128
            case .bn128TgpX:
                kernelObj = panelBN128TgpXKernel
                bn = 128
            case .bn256TgpX:
                kernelObj = panelBN256TgpXKernel
                bn = 256
            }
            let sgs = bn / 32
            let groups = (sorted.maxTiles + gx - 1) / gx * (n / bn)
            return kernelObj(
                inputs, template: tmpl,
                grid: (gx * 32, groups * sgs, zSlices), threadGroup: (32, sgs, 1),
                outputShapes: outShape, outputDTypes: [.bfloat16])[0]
        }

        func matches(_ other: Bank) -> Bool {
            bank.weight === other.weight && bank.scales === other.scales && bank.biases === other.biases
        }

        func withBM64(_ verified: Bool) -> Panel {
            Panel(
                bank: bank, data: data, gateUp: gateUp, config: config,
                bytePairs: bytePairs, bm64Verified: verified)
        }
    }

    final class Panels {
        var up: Panel?
        var down: Panel?
    }

    private static let panelsMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_PANELS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(r) { return "off" }
        return r
    }()

    private static let panelsDownEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_PANELS_DOWN")
    private static let panelsBM64Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_PANELS_BM64")

    /// `DARKBLOOM_QWEN4_PFMOE_PANELS_DOWN_CUTOFF` (0.9 to 1; default 0.99): down bank race cutoff.
    private static let downCutoff: Double = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_PANELS_DOWN_CUTOFF"]
        return raw.flatMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            .flatMap { (0.9 ... 1).contains($0) ? $0 : nil } ?? 0.99
    }()

    private static func panelConfigs(gateUp: Bool) -> [PanelConfig] {
        switch panelsMode {
        case "bn64":
            return [PanelConfig(mode: .base64, ahead: gateUp ? 2 : 1, gx: 64)]
        case "bn128_reg":
            return [PanelConfig(mode: .bn128Reg, ahead: 1, gx: 64)]
        case "bn128_deep":
            return [PanelConfig(mode: .bn128Deep, ahead: gateUp ? 2 : 1, gx: 64)]
        case "bn128_tgpx":
            return [PanelConfig(mode: .bn128TgpX, ahead: 1, gx: 64)]
        case "bn256_tgpx", "bn256":
            return [PanelConfig(mode: .bn256TgpX, ahead: 1, gx: 32)]
        default:
            var out: [PanelConfig] = [
                PanelConfig(mode: .base64, ahead: 1, gx: 64),
                PanelConfig(mode: .base64, ahead: 2, gx: 64),
                PanelConfig(mode: .bn128Reg, ahead: 1, gx: 64),
                PanelConfig(mode: .bn128Reg, ahead: 1, gx: 8),
                PanelConfig(mode: .bn128Deep, ahead: gateUp ? 2 : 1, gx: 64),
                PanelConfig(mode: .bn128TgpX, ahead: 1, gx: 64),
                PanelConfig(mode: .bn128TgpX, ahead: 1, gx: 8),
                PanelConfig(mode: .bn256TgpX, ahead: 1, gx: 32),
                PanelConfig(mode: .bn256TgpX, ahead: 1, gx: 8),
            ]
            if gateUp {
                out.insert(PanelConfig(mode: .base64, ahead: 3, gx: 32), at: 2)
            }
            return out
        }
    }

    private static func pack(_ bank: Bank, gateUp: Bool, bytePairs: Bool) throws -> MLXArray? {
        let n = bank.weight.dim(1), k = bank.weight.dim(2) * 8
        guard bank.weight.ndim == 3, bank.weight.dim(0) == 256,
            bank.scales.dtype == .bfloat16, bank.biases.dtype == .bfloat16,
            (gateUp && n == 1024 && k == 2048) || (!gateUp && n == 2048 && k == 512)
        else { return nil }
        let groups = (n / 32) * (k / 64)
        let src = [bank.weight, bank.scales, bank.biases]
        let template: [(String, any KernelTemplateArg)] = [
            ("EPI", gateUp), ("N_C", n), ("K_C", k), ("BYTES", bytePairs),
        ]
        let packed = packKernel(
            src, template: template + [("T", DType.bfloat16)],
            grid: (32, groups, 256), threadGroup: (32, 1, 1),
            outputShapes: [[256, groups, 288]], outputDTypes: [.uint32])
        guard packed.count == 1 else { return nil }
        let check = checkKernel(
            src + packed, template: template,
            grid: (32, groups, 256), threadGroup: (32, 1, 1),
            outputShapes: [[256, groups]], outputDTypes: [.uint32])
        guard check.count == 1 else { return nil }
        let errors = check[0].sum()
        try checkedEval(errors)
        return errors.item(UInt32.self) == 0 ? packed[0] : nil
    }

    private static func choosePanel(_ probes: [RaceProbe], gateUp: Bool) throws -> Panel? {
        guard probes.count == 3, let bank = probes.first?.bank else { return nil }
        // Race head-to-head against the actual served non-panel incumbent (including
        // `Qwen4ExpPrefillMoEAhead`'s winning `bn128_tgpx` / `bn128_reg` / `base64`).
        func original(_ p: RaceProbe) -> MLXArray {
            Qwen4ExpPrefillMoERegFast.launch(
                x: p.x, sorted: p.sorted, rowMap: p.rowMap, weight: p.bank.weight,
                scales: p.bank.scales, biases: p.bank.biases, swiGLU: gateUp)
        }
        let reference = probes.map(original)
        try checkedEval(reference)
        let timed = probes.filter { $0.sorted.ids.size == 512 * 8 }
        guard timed.count == 2 else { return nil }
        let forced = panelsMode != "race"
        let reps = gateUp ? 1 : 3

        func exactBM32(_ candidate: Panel) throws -> Bool {
            for (p, want) in zip(probes, reference) {
                let got = candidate.project(p.x, p.sorted, p.rowMap)
                try checkedEval(got)
                if !Qwen4ExpPrefillMoE.sameBits(want, got) { return false }
            }
            return true
        }

        func exactBM64(_ candidate: Panel) throws -> Bool {
            guard panelsBM64Enabled else { return false }
            for (p, want) in zip(probes, reference) {
                guard let s64 = p.sorted64 else { return false }
                let got = candidate.project(p.x, s64, p.rowMap64)
                try checkedEval(got)
                if !Qwen4ExpPrefillMoE.sameBits(want, got) { return false }
            }
            return true
        }

        var best: Panel?
        var phaseARanks = [(config: PanelConfig, ratio: Double)]()
        let configs = panelConfigs(gateUp: gateUp)

        // Phase A (`bytePairs = false`): race all prompt-pass MoE kernel families.
        if let data = try pack(bank, gateUp: gateUp, bytePairs: false) {
            for cfg in configs {
                let candidate = Panel(
                    bank: bank, data: data, gateUp: gateUp, config: cfg,
                    bytePairs: false, bm64Verified: false)
                guard try exactBM32(candidate) else {
                    log("panels \(candidate.label) gateUp=\(gateUp) mismatch")
                    continue
                }
                if forced {
                    let bm64 = try exactBM64(candidate)
                    log("panels \(candidate.label) gateUp=\(gateUp) forced bm64=\(bm64)")
                    return candidate.withBM64(bm64)
                }
                let cutoff = gateUp ? (best == nil ? 0.97 : 0.985) : downCutoff
                let res = try coldRace(cutoff: cutoff) { alt in
                    (0 ..< reps).flatMap { _ in
                        timed.map { p in
                            (alt ? candidate : best)?.project(p.x, p.sorted, p.rowMap) ?? original(p)
                        }
                    }
                }
                log(String(
                    format: "panels %@ gateUp=%@ vs %@ ratio=%.4f",
                    candidate.label, "\(gateUp)", best?.label ?? "incumbent", res.ratio))
                phaseARanks.append((cfg, res.ratio))
                if res.won { best = candidate }
            }
        }

        // Phase B (`bytePairs = true`): test the strongest tile architectures with
        // byte-paired nibble unpacking (`half4(uchar4)`) to capture any extra gain
        // without doubling compile/race time across every architecture.
        var byteConfigs = [PanelConfig]()
        if let bestCfg = best?.config { byteConfigs.append(bestCfg) }
        for item in phaseARanks.sorted(by: { $0.ratio < $1.ratio }) {
            if !byteConfigs.contains(item.config) {
                byteConfigs.append(item.config)
                if byteConfigs.count >= 2 { break }
            }
        }
        if !byteConfigs.isEmpty, let data = try pack(bank, gateUp: gateUp, bytePairs: true) {
            for cfg in byteConfigs {
                let candidate = Panel(
                    bank: bank, data: data, gateUp: gateUp, config: cfg,
                    bytePairs: true, bm64Verified: false)
                guard try exactBM32(candidate) else {
                    log("panels \(candidate.label) gateUp=\(gateUp) mismatch")
                    continue
                }
                let cutoff = gateUp ? (best == nil ? 0.97 : 0.985) : downCutoff
                let res = try coldRace(cutoff: cutoff) { alt in
                    (0 ..< reps).flatMap { _ in
                        timed.map { p in
                            (alt ? candidate : best)?.project(p.x, p.sorted, p.rowMap) ?? original(p)
                        }
                    }
                }
                log(String(
                    format: "panels %@ gateUp=%@ vs %@ ratio=%.4f",
                    candidate.label, "\(gateUp)", best?.label ?? "incumbent", res.ratio))
                if res.won { best = candidate }
            }
        }

        guard let winner = best else { return nil }
        let bm64 = try exactBM64(winner)
        log("panels winner=\(winner.label) gateUp=\(gateUp) bm64=\(bm64)")
        return winner.withBM64(bm64)
    }

    static func preparePanels(_ layers: [Qwen4ExpDecoderLayer], probes: [RaceProbe]) {
        for layer in layers {
            layer.promptPanels.up = nil
            layer.promptPanels.down = nil
        }
        guard master, panelsMode != "off",
            Qwen4ExpPrefillMoERegFast.enabled, !Qwen4ExpPackedScales.promptEnabled,
            !layers.isEmpty, Device.defaultDevice().deviceType == .gpu
        else { return }
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        let cap = min(ram, Memory.memoryLimit)
        var installedBytes = 0
        for gateUp in [true, false] where gateUp || panelsDownEnabled {
            // Per-bank budget: up = 12.08 GiB, down = 6.04 GiB (40 layers, 256 experts).
            // Cap total panels at 20% of RAM with >= 16 GiB headroom.
            let bankBytes = layers.count * 256 * (gateUp ? 2 : 1) * 2048 * 512 / 64 * 36
            guard installedBytes + bankBytes <= ram / 5,
                Memory.activeMemory + bankBytes + (16 << 30) <= cap
            else { continue }
            guard let winner = try? withError({
                try choosePanel(probes.filter { $0.gateUp == gateUp }, gateUp: gateUp)
            }) else { continue }
            var installed = 0
            for layer in layers {
                guard let banks = Qwen4ExpSparseMoePrefill.expertBanks(layer.mlp.switchMLP)
                else { continue }
                let bank = gateUp ? banks.gateUp : banks.down
                let panel: Panel
                if winner.matches(bank) {
                    panel = winner
                } else {
                    guard let data = try? withError({
                        try pack(bank, gateUp: gateUp, bytePairs: winner.bytePairs)
                    }) else { break }
                    panel = Panel(
                        bank: bank, data: data, gateUp: gateUp, config: winner.config,
                        bytePairs: winner.bytePairs, bm64Verified: winner.bm64Verified)
                }
                if gateUp { layer.promptPanels.up = panel } else { layer.promptPanels.down = panel }
                installed += 1
            }
            if installed == layers.count {
                installedBytes += bankBytes
                log("panels \(winner.label) gateUp=\(gateUp) bm64=\(winner.bm64Verified) installed=\(installed)")
            } else {
                for layer in layers {
                    if gateUp { layer.promptPanels.up = nil } else { layer.promptPanels.down = nil }
                }
                log("panels \(winner.label) gateUp=\(gateUp) incomplete (\(installed)/\(layers.count)): cleared")
            }
        }
    }
}
