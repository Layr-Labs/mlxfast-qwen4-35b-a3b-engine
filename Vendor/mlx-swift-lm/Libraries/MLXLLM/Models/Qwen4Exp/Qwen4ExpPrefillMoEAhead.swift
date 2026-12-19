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
    enum Mode: Int, Sendable { case base64 = 0, bn128Reg, bn128Deep, bn128TgpX }

    struct Spec: Sendable {
        let ahead: Int, early: Bool, mode: Mode, gx: Int
        var name: String {
            let sfx = gx == 64 ? "-gx64" : ""
            switch mode {
            case .base64: return "\(ahead)\(early ? "e" : "")c\(sfx)"
            case .bn128Reg: return "bn128-reg\(sfx)"
            case .bn128Deep: return "bn128-\(ahead)ec\(sfx)"
            case .bn128TgpX: return "bn128-tgpx\(sfx)"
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
      const uint expert, const int col_block, const uint lid, const uint lane) thread {
    if constexpr (PANEL) {
      // 32 output rows x 64 K. The lane already owns its four NAX fragments.
      const uint group = (expert * N_C + col_block * BN + (lid & ~31u)) / 32u;
      threadLane = lane;
      src = w + group * (K_C / kGS) * 288u;
      return;
    }
    const int row = int(lid);
    const int r = EPI
        ? ((row / 16) & 1) * (N_C / 2) + col_block * (BN / 2) + ((row / 16) >> 1) * 16 + (row & 15)
        : col_block * BN + row;
    const size_t wr = size_t(expert) * size_t(N_C) + size_t(r);
    src = w + wr * size_t(K_C / 8);
    scales = sc + wr * size_t(K_C / kGS);
    biases = bi + wr * size_t(K_C / kGS);
  }
  METAL_FUNC void fetch(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + kb * 288;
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
      const device uint* panel = src + kb * 288;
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
      const device uint* panel = src + kb * 288;
      dst.r1 = uint4(*(const device packed_uint4*)(panel + 160 + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r1 = uint4(p[1]);
  }
};

template <typename T, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, short kF, bool BYTES, bool PANEL>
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
        const uint2 words = sub == 0 ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w);
        const ushort4 packs = PANEL ? as_type<ushort4>(words) : transpose_packs(words, lane);
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          const ushort2 u = as_type<ushort2>(sh_sb[r]);
          const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
          if constexpr (BYTES) {
            // The next K fragment occupies the high nibbles of the same bytes.
            // Every integer 0...15 converts exactly through half. The affine
            // operation still runs in float, with the original BF16 cast.
            const uint code = (w4[r] >> (4 * sub)) & 0x0f0f0f0fu;
            const half4 qv = half4(as_type<uchar4>(code));
            STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
              ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(sr * float(qv[j]) + br);
            }
          } else {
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
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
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
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 1, BYTES>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
  } else {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 2, BYTES>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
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
template <typename T, bool EPI, int N_C, int K_C, short kF>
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
  const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
  uint4 r0 = uint4(wp0[0]), r1 = uint4(wp0[1]);
  uint sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) sh_sb[r] = simd_shuffle(sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int k = kb * kBK + int(s4) * 16;
      const vec<T, 4> a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k), a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
      const uint2 w2 = (s4 == 0) ? uint2(r0.x, r0.y) : (s4 == 1) ? uint2(r0.z, r0.w) : (s4 == 2) ? uint2(r1.x, r1.y) : uint2(r1.z, r1.w);
      if (s4 == 1 && kb + 1 < K_it) {
        const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
        r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
      } else if (s4 == 3 && kb + 1 < K_it) { r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]); }
      const ushort4 packs = transpose_packs(w2, lane);
      STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
        const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[r]); const float sr = float(v[0]), br = float(v[1]);
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = T(sr * float((uint(packs[r]) >> (4 * j)) & 0xfu) + br);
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

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX>
METAL_FUNC void run_bn128_reg(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / 128;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
  const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 64 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 128 + row;
  const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
  uint x_off[kTM][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < kTM; i++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    uint off = 0;
    if (i < m_frags) { const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1); off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x); }
    x_off[i][h] = off;
  }
  const device uint32_t* wsrc = w + wr * size_t(K_C / 8);
  const device T* sc_src = scales + wr * size_t(K_C / kGS), *bi_src = biases + wr * size_t(K_C / kGS);
  if (m_frags <= 1) bn128_reg_loop<T, EPI, N_C, K_C, 1>(x, x_off, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, sc);
  else bn128_reg_loop<T, EPI, N_C, K_C, 2>(x, x_off, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, sc);
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX>
METAL_FUNC void run_bn128_tgpx(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, threadgroup T* Xs, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / 128, K_it = K_C / kBK, kLDX = 72, kS = 32 * kLDX;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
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
  const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
  const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 64 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 128 + row;
  const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
  const device uint32_t* wsrc = w + wr * size_t(K_C / 8);
  const device T* sc_src = scales + wr * size_t(K_C / kGS), *bi_src = biases + wr * size_t(K_C / kGS);
  const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
  uint4 r0 = uint4(wp0[0]), r1 = uint4(wp0[1]);
  uint sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; c1[e] = 0.0f; }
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
      const uint2 w2 = (s4 == 0) ? uint2(r0.x, r0.y) : (s4 == 1) ? uint2(r0.z, r0.w) : (s4 == 2) ? uint2(r1.x, r1.y) : uint2(r1.z, r1.w);
      if (s4 == 1 && kb + 1 < K_it) {
        const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
        r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
      } else if (s4 == 3 && kb + 1 < K_it) { r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]); }
      const ushort4 packs = transpose_packs(w2, lane);
      STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
        const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(rr / 2) * 8 + (rr & 1) * 4 + j] = T(srf * float((uint(packs[rr]) >> (4 * j)) & 0xfu) + brf);
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      op.run(ct_a, ct_b, c0);
      if (two_frags) {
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
    st_epi16(c0, yb, N_C / 2, sc, 0, rows); if (two_frags) st_epi16(c1, yb, N_C / 2, sc, 16, rows);
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * 128 + kSN * sgid;
    st_lin16(c0, yb, N_C, sc, 0, rows); if (two_frags) st_lin16(c1, yb, N_C, sc, 16, rows);
  }
}
}

"""#
}

// Keep a second, lossless layout only for prompt projections that win on this GPU.
// Each SIMD group reads 1,152 contiguous bytes per K step. The four 16-deep
// fragments are already in the order transpose_packs would have produced.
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
            device uint* dst = panels + (e * (N_C / 32) * (K_C / 64) + g) * 288u;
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

    // Independent scalar address calculation. Check every group of every
    // expert, including those never selected by the load-time probe routes.
    private static let checkKernel = MLXFast.metalKernel(
        name: "qwen4_check_prompt_panels",
        inputNames: ["w", "scales", "biases", "panels"], outputNames: ["bad"],
        source: """
            const uint l = thread_index_in_simdgroup;
            const uint g = threadgroup_position_in_grid.y;
            const uint e = threadgroup_position_in_grid.z;
            const uint stripe = g / (K_C / 64);
            const uint kb = g % (K_C / 64);
            const uint index = e * (N_C / 32) * (K_C / 64) + g;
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
                    const uint word = w[group * 8u + 2u * i + col / 2u];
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

    // Two adjacent 32-row panels per SIMD group: each activation fragment feeds
    // both, halving activation loads per weight byte. Each accumulator sees the
    // same MMA chain in the same K order as the one-panel kernel.
    static let pairHeader = #"""
namespace qwen4_ahead {
template <typename T, bool EPI, int N_C, short kF, typename CT>
METAL_FUNC void panel_store(thread const CT& c0, thread const CT& c1, device T* y, int row_start, int rows, int stripe) {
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
    device T* yb = y + size_t(row_start) * size_t(NO) + stripe * 16;
    if (rows >= kF * 16) act.store(yb, NO); else act.store_safe(yb, NO, short2(16, short(rows)));
  } else {
    NAXTile<float, kF, 2> D;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      D.frag_at(0, 0)[e] = c0[e]; D.frag_at(0, 1)[e] = c0[8 + e];
      if constexpr (kF > 1) { D.frag_at(1, 0)[e] = c1[e]; D.frag_at(1, 1)[e] = c1[8 + e]; }
    }
    device T* yb = y + size_t(row_start) * size_t(N_C) + stripe * kSN;
    if (rows >= kF * 16) D.store(yb, N_C); else D.store_safe(yb, N_C, short2(kSN, short(rows)));
  }
}
template <typename T, bool BYTES, typename CB>
METAL_FUNC void panel_fill(thread CB& ct_b, uint4 w4, uint4 sh_sb, short sub) {
  const uint2 words = sub == 0 ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w);
  const ushort4 packs = as_type<ushort4>(words);
  STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
    const ushort2 u = as_type<ushort2>(sh_sb[r]);
    const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
    if constexpr (BYTES) {
      const uint code = (w4[r] >> (4 * sub)) & 0x0f0f0f0fu;
      const half4 qv = half4(as_type<uchar4>(code));
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(sr * float(qv[j]) + br);
    } else {
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
        const uint qv = (uint(packs[r]) >> (4 * j)) & 0xfu;
        ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(sr * float(qv) + br);
      }
    }
  }
}
template <typename T, bool EPI, int N_C, int K_C, int AHEAD, short kF, bool BYTES>
METAL_FUNC void panel2_loop(
    const device T* x, const thread uint (*x_off)[2], const device uint* src,
    device T* y, const int row_start, const int rows, const int stripe, const uint lane) {
  constexpr int K_it = K_C / kBK, kStride = K_it * 288;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a0)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c00 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c01 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c10 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c11 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) {
    c00[e] = 0.0f; c10[e] = 0.0f;
    if constexpr (kF > 1) { c01[e] = 0.0f; c11[e] = 0.0f; }
  }
  WeightSlot<T> q[AHEAD][2];
  auto fetch = [&](thread WeightSlot<T>& d, int j, int kb) {
    const device uint* p = src + j * kStride + kb * 288;
    d.sb = p[lane];
    d.r0 = uint4(*(const device packed_uint4*)(p + 32 + 4 * lane));
    d.r1 = uint4(*(const device packed_uint4*)(p + 160 + 4 * lane));
  };
  STEEL_PRAGMA_UNROLL for (short i = 0; i < AHEAD; i++) {
    if (i < K_it) { fetch(q[i][0], 0, i); fetch(q[i][1], 1, i); }
  }
  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {
    const WeightSlot<T> p0 = q[0][0], p1 = q[0][1];
    STEEL_PRAGMA_UNROLL for (short s = 0; s < AHEAD - 1; s++) { q[s][0] = q[s + 1][0]; q[s][1] = q[s + 1][1]; }
    if (kb + AHEAD < K_it) { fetch(q[AHEAD - 1][0], 0, kb + AHEAD); fetch(q[AHEAD - 1][1], 1, kb + AHEAD); }
    uint4 sh0, sh1;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
      const ushort src_lane = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
      sh0[r] = simd_shuffle(p0.sb, src_lane);
      sh1[r] = simd_shuffle(p1.sb, src_lane);
    }
    STEEL_PRAGMA_NO_UNROLL for (short h = 0; h < 2; h++) {
      const uint4 w0 = h == 0 ? p0.r0 : p0.r1, w1 = h == 0 ? p1.r0 : p1.r1;
      STEEL_PRAGMA_NO_UNROLL for (short sub = 0; sub < 2; sub++) {
        const int k = kb * kBK + int(h) * 32 + int(sub) * 16;
        const vec<T, 4> a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
        const vec<T, 4> a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a0[c] = a00[c]; ct_a0[4 + c] = a01[c]; }
        if constexpr (kF > 1) {
          const vec<T, 4> a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
          const vec<T, 4> a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a1[c] = a10[c]; ct_a1[4 + c] = a11[c]; }
        }
        panel_fill<T, BYTES>(ct_b, w0, sh0, sub);
        op.run(ct_a0, ct_b, c00);
        if constexpr (kF > 1) op.run(ct_a1, ct_b, c01);
        panel_fill<T, BYTES>(ct_b, w1, sh1, sub);
        op.run(ct_a0, ct_b, c10);
        if constexpr (kF > 1) op.run(ct_a1, ct_b, c11);
      }
    }
  }
  panel_store<T, EPI, N_C, kF>(c00, c01, y, row_start, rows, stripe);
  panel_store<T, EPI, N_C, kF>(c10, c11, y, row_start, rows, stripe + 1);
}
template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int SG, int AHEAD, int GX, bool BYTES>
METAL_FUNC void run_panel2(
    const device T* x, const device uint32_t* w, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane) {
  constexpr int BN = SG * 64, col_blocks = N_C / BN;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  const int stripe = col_block * (BN / 32) + int(sgid) * 2;
  const device uint* src = w + (size_t(desc.y) * size_t(N_C / 32) + size_t(stripe)) * size_t(K_C / kBK) * 288u;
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
  if (m_frags <= 1) panel2_loop<T, EPI, N_C, K_C, AHEAD, 1, BYTES>(x, x_off, src, y, row_start, rows, stripe, lane);
  else panel2_loop<T, EPI, N_C, K_C, AHEAD, 2, BYTES>(x, x_off, src, y, row_start, rows, stripe, lane);
}
}
"""#

    private static let panel2Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels2_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_panel2<T, ROW_MAP, EPI, N_C, K_C, SG, AHEAD, GX, BYTES>(
                x, panels, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + pairHeader,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, BN, AHEAD, true, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    typealias Bank = Qwen4ExpSparseMoePrefill.Bank

    struct Panel {
        let bank: Bank
        let data: MLXArray
        let gateUp: Bool
        let ahead: Int
        let bytePairs: Bool
        // SIMD groups per threadgroup, two panels per SIMD group, tiles per grid row.
        var sgs = 2, pair = false, gx = 32

        var name: String { "bytes=\(bytePairs) ahead=\(ahead) sgs=\(sgs) pair=\(pair) gx=\(gx)" }

        func with(data: MLXArray, bank: Bank) -> Panel {
            Panel(bank: bank, data: data, gateUp: gateUp, ahead: ahead, bytePairs: bytePairs, sgs: sgs, pair: pair, gx: gx)
        }

        func project(_ x: MLXArray, _ sorted: Qwen4ExpPrefillMoE.Sorted, _ rowMap: MLXArray?)
            -> MLXArray
        {
            let n = bank.weight.dim(1), k = bank.weight.dim(2) * 8
            let bn = sgs * (pair ? 64 : 32)
            let groups = (sorted.maxTiles + gx - 1) / gx * (n / bn)
            var template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                ("N_C", n), ("K_C", k), ("AHEAD", ahead), ("GX", gx), ("BYTES", bytePairs),
            ]
            template.append(pair ? ("SG", sgs) : ("BN", bn))
            return (pair ? panel2Kernel : panelKernel)(
                [x.reshaped([-1, k]), data, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids],
                template: template,
                grid: (gx * 32, groups * sgs, 1), threadGroup: (32, sgs, 1),
                outputShapes: [[sorted.ids.size, 1, gateUp ? n / 2 : n]], outputDTypes: [.bfloat16])[0]
        }

        func matches(_ other: Bank) -> Bool {
            bank.weight === other.weight && bank.scales === other.scales && bank.biases === other.biases
        }
    }

    // Owned by the decoder layer. No process-wide table retaining model weights.
    final class Panels {
        var up: Panel?
        var down: Panel?
    }

    private static func pack(_ bank: Bank, gateUp: Bool, bytePairs: Bool) throws -> MLXArray? {
        let n = gateUp ? 1024 : 2048, k = gateUp ? 2048 : 512
        guard bank.bits == 4, bank.groupSize == 64, bank.weight.dtype == .uint32,
            bank.weight.shape == [256, n, k / 8], bank.scales.dtype == .bfloat16,
            bank.biases.dtype == .bfloat16, bank.scales.shape == [256, n, k / 64],
            bank.biases.shape == bank.scales.shape
        else { return nil }
        let groups = n / 32 * (k / 64)
        let template: [(String, any KernelTemplateArg)] = [
            ("EPI", gateUp), ("N_C", n), ("K_C", k), ("BYTES", bytePairs),
        ]
        let src = [bank.weight, bank.scales, bank.biases]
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
}

extension Qwen4ExpPrefillMoEAhead {
    private static func choosePanel(_ probes: [RaceProbe], gateUp: Bool) throws -> Panel? {
        guard probes.count == 3, let bank = probes.first?.bank else { return nil }
        func original(_ p: RaceProbe) -> MLXArray {
            Qwen4ExpPrefillMoERegFast.launch(
                x: p.x, sorted: p.sorted, rowMap: p.rowMap, weight: p.bank.weight,
                scales: p.bank.scales, biases: p.bank.biases, swiGLU: gateUp)
        }
        let reference = probes.map(original)
        try checkedEval(reference)
        let timed = probes.filter { $0.sorted.ids.size == 512 * 8 }
        guard timed.count == 2 else { return nil }
        var best: Panel?
        var packed = [Bool: MLXArray]()
        func consider(_ candidate: Panel) throws {
            for (p, want) in zip(probes, reference) {
                let got = candidate.project(p.x, p.sorted, p.rowMap)
                try checkedEval(got)
                if !Qwen4ExpPrefillMoE.sameBits(want, got) {
                    log("panels \(candidate.name) gateUp=\(gateUp) mismatch")
                    return
                }
            }
            let result = try coldRace(cutoff: best == nil ? 0.97 : 0.985) { alt in
                timed.map { p in
                    if let panel = alt ? candidate : best {
                        return panel.project(p.x, p.sorted, p.rowMap)
                    }
                    return original(p)
                }
            }
            log("panels \(candidate.name) gateUp=\(gateUp) vs \(best?.name ?? "original") ratio=\(result.ratio)")
            if result.won { best = candidate }
        }
        for bytePairs in [false, true] {
            guard let data = try pack(bank, gateUp: gateUp, bytePairs: bytePairs) else { continue }
            packed[bytePairs] = data
            // Shorter load latency can make the extra buffered K steps counterproductive.
            for ahead in [1, 2, 3] {
                try consider(Panel(bank: bank, data: data, gateUp: gateUp, ahead: ahead, bytePairs: bytePairs))
            }
        }
        // Wider threadgroups share each activation fragment across more SIMD groups;
        // paired panels reuse it in registers. Tile order changes cache reuse.
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_PANELS2") else { return best }
        let bytePairs = best?.bytePairs ?? true
        guard let data = packed[bytePairs] else { return best }
        let ahead = best?.ahead ?? 2
        func shape(_ sgs: Int, _ pair: Bool, _ a: Int) -> Panel {
            Panel(bank: bank, data: data, gateUp: gateUp, ahead: a, bytePairs: bytePairs, sgs: sgs, pair: pair)
        }
        var tried = Set<String>()
        for candidate in [
            shape(4, false, ahead), shape(8, false, ahead), shape(2, true, min(ahead, 2)),
            shape(2, true, 1), shape(4, true, 1),
        ] where tried.insert(candidate.name).inserted {
            do { try consider(candidate) } catch { log("panels \(candidate.name) failed: \(error)") }
        }
        if let winner = best {
            for gx in [1, 8] {
                var candidate = winner
                candidate.gx = gx
                do { try consider(candidate) } catch { log("panels \(candidate.name) failed: \(error)") }
            }
        }
        return best
    }

    static func preparePanels(_ layers: [Qwen4ExpDecoderLayer], probes: [RaceProbe]) {
        for layer in layers {
            layer.promptPanels.up = nil
            layer.promptPanels.down = nil
        }
        guard master, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_PANELS"),
            Qwen4ExpPrefillMoERegFast.enabled, !Qwen4ExpPackedScales.promptEnabled,
            !layers.isEmpty, Device.defaultDevice().deviceType == .gpu
        else { return }
        // At most one fifth of physical RAM for the layout. Leave another
        // 16 GiB free for other kernels, KV, temporary buffers and the system.
        let bytes = layers.count * 256 * 3 * 2048 * 512 / 64 * 36
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        guard bytes <= ram / 5,
            Memory.activeMemory + bytes + (16 << 30) <= min(ram, Memory.memoryLimit)
        else { return }
        for gateUp in [true, false] {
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
                    panel = winner.with(data: data, bank: bank)
                }
                if gateUp { layer.promptPanels.up = panel } else { layer.promptPanels.down = panel }
                installed += 1
            }
            log("panels \(winner.name) gateUp=\(gateUp) installed=\(installed)")
        }
    }
}
