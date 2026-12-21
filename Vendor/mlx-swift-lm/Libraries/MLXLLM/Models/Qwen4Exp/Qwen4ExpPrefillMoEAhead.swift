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
    enum Mode: Int, Sendable { case base64 = 0, bn128Reg, bn128Deep, bn128TgpX, bn256TgpX }

    struct Spec: Sendable {
        let ahead: Int, early: Bool, mode: Mode, gx: Int
        var name: String {
            let sfx = gx == 64 ? "-gx64" : ""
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
            if ov == "bn256_tgpx" {
                return [Spec(ahead: 1, early: true, mode: .bn256TgpX, gx: 64)]
            }
        }
        return [
            base,
            Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 64),
            Spec(ahead: gateUp ? 3 : 2, early: true, mode: .bn128Deep, gx: 64),
            Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 64),
            Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 8),
            Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 8),
            Spec(ahead: 1, early: true, mode: .bn256TgpX, gx: 64),
            Spec(ahead: 1, early: true, mode: .bn256TgpX, gx: 8),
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
        var promptLike = false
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
        if spec.mode == .bn256TgpX {
            let groups = (sorted.maxTiles + gx - 1) / gx * (n / 256)
            return tgpX256Kernel(
                inputs,
                template: [
                    ("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                    ("N_C", n), ("K_C", k), ("GX", gx),
                ],
                grid: (gx * 32, groups * 8, 1), threadGroup: (32, 8, 1),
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

    private static let tgpX256Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_ahead_bn256_tgpx",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"],
        source: "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn256_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX>(x, w, scales, biases, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + bn256Header,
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

template <bool HAS_ESC>
METAL_FUNC uint2 panel_sb20i_bits(uint p, uint nb, uint lut, const device uint* m) {
  const uint lh = simd_shuffle(lut, ushort(((p >> 15u) << 4u) | (nb & 15u)));
  if constexpr (HAS_ESC) {
    if (nb == 15u) { const uint r = m[32u + p]; return uint2(r >> 16u, r & 0xFFFFu); }
  }
  const uint sg = (p >> 14u) & 1u;
  return uint2((sg << 15u) | (lh & 0xFFFFu) | (p & 0x7Fu), ((sg ^ 1u) << 15u) | (lh >> 16u) | ((p >> 7u) & 0x7Fu));
}
METAL_FUNC uint decode_sb20_lane(uint sb_raw, uint lane, uint lut, const device uint* m) {
  const uint pkt = (lane >> 3) * 5u;
  const uint pw = simd_shuffle(sb_raw, ushort(pkt + ((lane & 7u) >> 1)));
  const uint nw = simd_shuffle(sb_raw, ushort(pkt + 4u));
  const uint2 v = panel_sb20i_bits<true>(
      (lane & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw >> (4u * (lane & 7u))) & 15u, lut, m);
  return v.x | (v.y << 16u);
}

template <typename T, bool EPI, int N_C, int K_C, int BN, bool PANEL = false, bool SB20 = false>
struct AheadLoader {
  const device uint32_t* src;
  uint threadLane;
  const device T* scales;
  const device T* biases;
  METAL_FUNC AheadLoader(
      const device uint32_t* w, const device T* sc, const device T* bi,
      const uint expert, const int col_block, const uint lid, const uint lane = 0) thread {
    if constexpr (PANEL) {
      const uint group = (expert * N_C + col_block * BN + (lid & ~31u)) / 32u;
      threadLane = lane;
      src = w + group * (K_C / kGS) * (SB20 ? 276u : 288u);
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
      const device uint* panel = src + kb * (SB20 ? 276 : 288);
      dst.sb = SB20 ? ((threadLane < 20u) ? panel[threadLane] : 0u) : panel[threadLane];
      dst.r0 = uint4(*(const device uint4*)(panel + (SB20 ? 20 : 32) + 4 * threadLane));
      dst.r1 = uint4(*(const device uint4*)(panel + (SB20 ? 148 : 160) + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]); dst.r1 = uint4(p[1]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_lo(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + kb * (SB20 ? 276 : 288);
      dst.sb = SB20 ? ((threadLane < 20u) ? panel[threadLane] : 0u) : panel[threadLane];
      dst.r0 = uint4(*(const device uint4*)(panel + (SB20 ? 20 : 32) + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_hi(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + kb * (SB20 ? 276 : 288);
      dst.r1 = uint4(*(const device uint4*)(panel + (SB20 ? 148 : 160) + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r1 = uint4(p[1]);
  }
};

template <typename T, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, short kF, bool BYTES = false, bool PANEL = false, bool SB20 = false>
METAL_FUNC void ahead_loop(
    const device T* x, const thread uint (*x_off)[2],
    const thread AheadLoader<T, EPI, N_C, K_C, BN, PANEL, SB20>& loader,
    device T* y, const int row_start, const int rows, const int col_block,
    const uint sgid, const uint lane, const device uint* meta = nullptr) {
  const uint lut = SB20 ? meta[lane] : 0u;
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
  auto c2 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c3 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) {
    c0[e] = 0.0f;
    if constexpr (kF > 1) c1[e] = 0.0f;
    if constexpr (kF > 2) c2[e] = 0.0f;
    if constexpr (kF > 3) c3[e] = 0.0f;
  }

  WeightSlot<T> q[AHEAD];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < AHEAD; i++) {
    if (i < K_it) loader.fetch(q[i], i);
  }

  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {
    const uint4 cur0 = q[0].r0, cur1 = q[0].r1;
    const uint cur_sb = SB20 ? decode_sb20_lane(q[0].sb, lane, lut, meta) : q[0].sb;
    STEEL_PRAGMA_UNROLL for (short s = 0; s < AHEAD - 1; s++) q[s] = q[s + 1];
    if constexpr (!kSplitFetch) {
      if (kb + AHEAD < K_it) loader.fetch(q[AHEAD - 1], kb + AHEAD);
    }
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
      sh_sb[r] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    }
    auto run_sub = [&](uint4 w4, int k_base, short sub) {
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
      if constexpr (BYTES) {
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          const ushort2 u = as_type<ushort2>(sh_sb[r]);
          const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
          const uint code = (w4[r] >> (4 * sub)) & 0x0f0f0f0fu;
          const half2 ev = as_type<half2>((code & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const half2 od = as_type<half2>(((code >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const int bo = (r / 2) * 8 + (r & 1) * 4;
          ct_b[bo + 0] = static_cast<T>(sr * float(ev.x) + br);
          ct_b[bo + 1] = static_cast<T>(sr * float(od.x) + br);
          ct_b[bo + 2] = static_cast<T>(sr * float(ev.y) + br);
          ct_b[bo + 3] = static_cast<T>(sr * float(od.y) + br);
        }
      } else {
        const uint2 pk = as_type<uint2>(packs);
        STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
          const ushort2 u0 = as_type<ushort2>(sh_sb[2 * p]), u1 = as_type<ushort2>(sh_sb[2 * p + 1]);
          const float s0 = float(as_type<T>(u0.x)), b0 = float(as_type<T>(u0.y));
          const float s1 = float(as_type<T>(u1.x)), b1 = float(as_type<T>(u1.y));
          const uint wp = pk[p];
          const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          ct_b[p * 8 + 0] = static_cast<T>(s0 * float(n0.x) + b0);
          ct_b[p * 8 + 1] = static_cast<T>(s0 * float(n1.x) + b0);
          ct_b[p * 8 + 2] = static_cast<T>(s0 * float(n2.x) + b0);
          ct_b[p * 8 + 3] = static_cast<T>(s0 * float(n3.x) + b0);
          ct_b[p * 8 + 4] = static_cast<T>(s1 * float(n0.y) + b1);
          ct_b[p * 8 + 5] = static_cast<T>(s1 * float(n1.y) + b1);
          ct_b[p * 8 + 6] = static_cast<T>(s1 * float(n2.y) + b1);
          ct_b[p * 8 + 7] = static_cast<T>(s1 * float(n3.y) + b1);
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
      // Rows 33 to 64 of the same expert reuse the weights in ct_b.
      if constexpr (kF > 2) {
        a00 = *(const device vec<T, 4>*)(x + x_off[2][0] + k);
        a01 = *(const device vec<T, 4>*)(x + x_off[2][1] + k);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
        op.run(ct_a, ct_b, c2);
      }
      if constexpr (kF > 3) {
        a10 = *(const device vec<T, 4>*)(x + x_off[3][0] + k);
        a11 = *(const device vec<T, 4>*)(x + x_off[3][1] + k);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c3);
      }
    };
    auto run_half = [&](uint4 w4, int k_base) {
      run_sub(w4, k_base, 0);
      run_sub(w4, k_base, 1);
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
    if constexpr (kF > 2) {
      STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
        const T g = static_cast<T>(c2[e]), u = static_cast<T>(c2[8 + e]);
        act.frag_at(2, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
    }
    if constexpr (kF > 3) {
      STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
        const T g = static_cast<T>(c3[e]), u = static_cast<T>(c3[8 + e]);
        act.frag_at(3, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
    }
    device T* yb = y + size_t(row_start) * size_t(NO) + col_block * (BN / 2) + 16 * sgid;
    if (rows >= kF * 16) act.store(yb, NO); else act.store_safe(yb, NO, short2(16, short(rows)));
  } else {
    NAXTile<float, kF, 2> D;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      D.frag_at(0, 0)[e] = c0[e]; D.frag_at(0, 1)[e] = c0[8 + e];
      if constexpr (kF > 1) { D.frag_at(1, 0)[e] = c1[e]; D.frag_at(1, 1)[e] = c1[8 + e]; }
      if constexpr (kF > 2) { D.frag_at(2, 0)[e] = c2[e]; D.frag_at(2, 1)[e] = c2[8 + e]; }
      if constexpr (kF > 3) { D.frag_at(3, 0)[e] = c3[e]; D.frag_at(3, 1)[e] = c3[8 + e]; }
    }
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * BN + kSN * sgid;
    if (rows >= kF * 16) D.store(yb, N_C); else D.store_safe(yb, N_C, short2(kSN, short(rows)));
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, int GX, bool PANEL = false, bool BYTES = false, bool SB20 = false, bool MERGE = false>
METAL_FUNC void run_tile(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane,
    const device uint* meta = nullptr) {
  constexpr int col_blocks = N_C / BN;
  // Round-robin the four quarters of a long panel strip. The expert
  // descriptor, offsets within it, and the K order are unchanged.
  constexpr bool interleave = PANEL && GX >= 64 && GX % 4 == 0;
  const uint it = interleave ? (tg.x & 3u) * uint(GX / 4) + (tg.x >> 2u) : tg.x;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(it);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  constexpr short kRF = MERGE ? 4 : kTM;
  const device uint4* descs = (const device uint4*)tiles;
  const uint4 desc = descs[tile];
  const int row_start = int(desc.x);
  int rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  if constexpr (MERGE) {
    // An expert's tiles are consecutive and only the last can be short. Its
    // even tiles take the next one's rows too; its odd tiles are then done.
    int before = 0;
    while (before < tile && descs[tile - 1 - before].y == desc.y) before++;
    if (before & 1) return;
    if (tile + 1 < int(tc) && descs[tile + 1].y == desc.y) {
      rows += min(int(kSM), int(descs[tile + 1].z));
    }
  }
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  AheadLoader<T, EPI, N_C, K_C, BN, PANEL, SB20> loader(w, scales, biases, desc.y, col_block, sgid * 32 + uint(sc.y + 2 * sc.x), lane);
  uint x_off[kRF][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < kRF; i++) {
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      uint off = 0;
      if (i < m_frags) {
        const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
        off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x);
      }
      x_off[i][h] = off;
    }
  }
  if constexpr (MERGE) {
    if (m_frags == 3) {
      ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 3, BYTES, PANEL, SB20>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
      return;
    }
    if (m_frags == 4) {
      ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 4, BYTES, PANEL, SB20>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
      return;
    }
  }
  if (m_frags <= 1) {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 1, BYTES, PANEL, SB20>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
  } else {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 2, BYTES, PANEL, SB20>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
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
      const uint2 pk = as_type<uint2>(packs);
      STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
        const vec<T, 2> v0 = as_type<vec<T, 2>>(sh_sb[2 * p]), v1 = as_type<vec<T, 2>>(sh_sb[2 * p + 1]);
        const float s0 = float(v0[0]), b0 = float(v0[1]), s1 = float(v1[0]), b1 = float(v1[1]);
        const uint wp = pk[p];
        const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        ct_b[p * 8 + 0] = T(s0 * float(n0.x) + b0); ct_b[p * 8 + 1] = T(s0 * float(n1.x) + b0);
        ct_b[p * 8 + 2] = T(s0 * float(n2.x) + b0); ct_b[p * 8 + 3] = T(s0 * float(n3.x) + b0);
        ct_b[p * 8 + 4] = T(s1 * float(n0.y) + b1); ct_b[p * 8 + 5] = T(s1 * float(n1.y) + b1);
        ct_b[p * 8 + 6] = T(s1 * float(n2.y) + b1); ct_b[p * 8 + 7] = T(s1 * float(n3.y) + b1);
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
      const uint2 pk = as_type<uint2>(packs);
      STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
        const vec<T, 2> v0 = as_type<vec<T, 2>>(sh_sb[2 * p]), v1 = as_type<vec<T, 2>>(sh_sb[2 * p + 1]);
        const float s0 = float(v0[0]), b0 = float(v0[1]), s1 = float(v1[0]), b1 = float(v1[1]);
        const uint wp = pk[p];
        const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        ct_b[p * 8 + 0] = T(s0 * float(n0.x) + b0); ct_b[p * 8 + 1] = T(s0 * float(n1.x) + b0);
        ct_b[p * 8 + 2] = T(s0 * float(n2.x) + b0); ct_b[p * 8 + 3] = T(s0 * float(n3.x) + b0);
        ct_b[p * 8 + 4] = T(s1 * float(n0.y) + b1); ct_b[p * 8 + 5] = T(s1 * float(n1.y) + b1);
        ct_b[p * 8 + 6] = T(s1 * float(n2.y) + b1); ct_b[p * 8 + 7] = T(s1 * float(n3.y) + b1);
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

    /// `BN=256` (`8` SGs/TG, 1 coalesced `uint4` x-load/thread, `9,216 B` TGP, `2 TGs/core`)
    /// with compile-time `kF=1` vs `kF=2` specialization (`104 GPR, 0 B spill` on `g17s`).
    private static let bn256Header = #"""
namespace qwen4_ahead {
template <typename T, bool EPI, int N_C, int K_C, short kF, bool PANEL = false, bool BYTES = false, bool SB20 = false>
METAL_FUNC void bn256_tgpx_loop(
    const device T* x_ld, bool ld_act, threadgroup T* Xs,
    const device uint32_t* wsrc, const device T* sc_src, const device T* bi_src,
    device T* y, int row_start, int rows, int col_block, uint sgid, uint lane, uint tid, short2 sc,
    const device uint* meta = nullptr) {
  constexpr int K_it = K_C / kBK, kLDX = 72, kS = 32 * kLDX;
  const int ld_r = int(tid >> 3), ld_c = int(tid & 7u) * 8;
  const uint lut = SB20 ? meta[lane] : 0u;
  uint4 r0, r1;
  uint sb;
  if constexpr (PANEL) {
    sb = SB20 ? ((lane < 20u) ? wsrc[lane] : 0u) : wsrc[lane];
    r0 = uint4(*(const device uint4*)(wsrc + (SB20 ? 20 : 32) + 4 * lane));
    r1 = uint4(*(const device uint4*)(wsrc + (SB20 ? 148 : 160) + 4 * lane));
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
    const uint cur_sb = SB20 ? decode_sb20_lane(sb, lane, lut, meta) : sb;
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) sh_sb[rr] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((rr & 1) + (rr >> 1) * 8)));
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
          const device uint* p = wsrc + (kb + 1) * (SB20 ? 276 : 288);
          sb = SB20 ? ((lane < 20u) ? p[lane] : 0u) : p[lane];
          r0 = uint4(*(const device uint4*)(p + (SB20 ? 20 : 32) + 4 * lane));
        } else {
          const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
          r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
        }
      } else if (s4 == 3 && kb + 1 < K_it) {
        if constexpr (PANEL) r1 = uint4(*(const device uint4*)(wsrc + (kb + 1) * (SB20 ? 276 : 288) + (SB20 ? 148 : 160) + 4 * lane));
        else r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]);
      }
      const ushort4 packs = PANEL ? as_type<ushort4>(w2) : transpose_packs(w2, lane);
      if constexpr (BYTES) {
        STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
          const uint code = (w4[rr] >> (4 * (s4 & 1))) & 0x0f0f0f0fu;
          const half2 ev = as_type<half2>((code & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const half2 od = as_type<half2>(((code >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const int bo = (rr / 2) * 8 + (rr & 1) * 4;
          ct_b[bo + 0] = T(srf * float(ev.x) + brf); ct_b[bo + 1] = T(srf * float(od.x) + brf);
          ct_b[bo + 2] = T(srf * float(ev.y) + brf); ct_b[bo + 3] = T(srf * float(od.y) + brf);
        }
      } else {
        const uint2 pk = as_type<uint2>(packs);
        STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
          const vec<T, 2> v0 = as_type<vec<T, 2>>(sh_sb[2 * p]), v1 = as_type<vec<T, 2>>(sh_sb[2 * p + 1]);
          const float s0 = float(v0[0]), b0 = float(v0[1]), s1 = float(v1[0]), b1 = float(v1[1]);
          const uint wp = pk[p];
          const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          ct_b[p * 8 + 0] = T(s0 * float(n0.x) + b0); ct_b[p * 8 + 1] = T(s0 * float(n1.x) + b0);
          ct_b[p * 8 + 2] = T(s0 * float(n2.x) + b0); ct_b[p * 8 + 3] = T(s0 * float(n3.x) + b0);
          ct_b[p * 8 + 4] = T(s1 * float(n0.y) + b1); ct_b[p * 8 + 5] = T(s1 * float(n1.y) + b1);
          ct_b[p * 8 + 6] = T(s1 * float(n2.y) + b1); ct_b[p * 8 + 7] = T(s1 * float(n3.y) + b1);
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

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX, bool PANEL = false, bool BYTES = false, bool SB20 = false>
METAL_FUNC void run_bn256_tgpx(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, threadgroup T* Xs, uint3 tg, uint sgid, uint lane,
    const device uint* meta = nullptr) {
  constexpr int col_blocks = N_C / 256, kLDX = 72;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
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
    const uint group = (desc.y * uint(N_C) + uint(col_block * 256) + sgid * 32u) / 32u;
    wsrc = w + size_t(group) * size_t(K_C / kGS) * (SB20 ? 276u : 288u);
  } else {
    const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
    const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 128 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 256 + row;
    const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
    wsrc = w + wr * size_t(K_C / 8);
    sc_src = scales + wr * size_t(K_C / kGS);
    bi_src = biases + wr * size_t(K_C / kGS);
  }
  if (two_frags) bn256_tgpx_loop<T, EPI, N_C, K_C, 2, PANEL, BYTES, SB20>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc, meta);
  else bn256_tgpx_loop<T, EPI, N_C, K_C, 1, PANEL, BYTES, SB20>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc, meta);
}
}

"""#
}

// Lossless 1,152 B coalesced prompt panels (32 rows x 64 K per SG, pre-transposed).
// Shared by BN=64 (`b3674e6f`) and BN=256 (`tgpx`, 4x fewer x reads).
// Kill/override: `DARKBLOOM_QWEN4_PFMOE_PANELS=0|race|force|bn256`.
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
                    if (BYTES) {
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
            if (l == 0u) bad[index] = uint(simd_any(mismatch));
            """, ensureRowContiguous: true)

    private static let sb20FindHeader = """
inline bool panel_sb20i_find(uint sv, uint cv, const threadgroup uint* tl, thread uint& p, thread uint& nb) {
  if (((sv ^ cv) & 0x8000u) == 0u) return false;
  const uint t = ((cv & 0x7F80u) << 16u) | (sv & 0x7F80u);
  for (uint s = 0u; s < 31u; ++s) if ((s & 15u) != 15u && tl[s] == t) {
    p = ((s >> 4u) << 15u) | (((sv >> 15u) & 1u) << 14u) | ((cv & 0x7Fu) << 7u) | (sv & 0x7Fu); nb = s & 15u; return true;
  }
  return false;
}
"""

    private static let flagSB20Kernel = MLXFast.metalKernel(
        name: "qwen4_flag_prompt_panels_sb20",
        inputNames: ["w", "scales", "biases", "lut"], outputNames: ["cnt"],
        source: """
            threadgroup uint tl[32];
            const uint lane = thread_index_in_simdgroup, g = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
            tl[lane] = lut[lane]; simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint stripe = g / (K_C / 64);
            const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
            qwen4_ahead::AheadLoader<T, EPI, N_C, K_C, 64> loader(
                w, scales, biases, e, stripe / 2, (stripe & 1) * 32 + uint(sc.y + 2 * sc.x), lane);
            const uint kb = g % (K_C / 64);
            const uint sv = uint(as_type<ushort>(loader.scales[kb])), cv = uint(as_type<ushort>(loader.biases[kb]));
            uint p = 0u, nb = 0u;
            const uint miss = panel_sb20i_find(sv, cv, tl, p, nb) ? 0u : 1u;
            const uint sum = simd_sum(miss);
            if (lane == 0u) cnt[e * (N_C / 32) * (K_C / 64) + g] = int(sum);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n" + sb20FindHeader,
        ensureRowContiguous: true, mathMode: .safe)

    private static let packSB20Kernel = MLXFast.metalKernel(
        name: "qwen4_pack_prompt_panels_sb20",
        inputNames: ["w", "scales", "biases", "lut", "eb"], outputNames: ["panels", "meta"],
        source: """
            threadgroup uint tl[32], tp[32], tnb[32];
            const uint lane = thread_index_in_simdgroup, g = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
            tl[lane] = lut[lane]; simdgroup_barrier(mem_flags::mem_threadgroup);
            if (e == 0u && g == 0u) meta[lane] = tl[lane];
            const uint stripe = g / (K_C / 64), index = e * (N_C / 32) * (K_C / 64) + g;
            const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
            qwen4_ahead::AheadLoader<T, EPI, N_C, K_C, 64> loader(
                w, scales, biases, e, stripe / 2, (stripe & 1) * 32 + uint(sc.y + 2 * sc.x), lane);
            qwen4_ahead::WeightSlot<T> slot;
            loader.fetch(slot, g % (K_C / 64));
            const uint sv = slot.sb & 0xFFFFu, cv = slot.sb >> 16u;
            uint p = 0u, nb = 0u;
            const bool ok = panel_sb20i_find(sv, cv, tl, p, nb);
            const uint miss = ok ? 0u : 1u, ep = eb[index] + simd_prefix_exclusive_sum(miss);
            if (!ok) { meta[32u + ep] = (sv << 16u) | cv; p = ep; nb = 15u; }
            tp[lane] = p; tnb[lane] = nb;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device uint* dst = panels + index * 276u;
            if (lane < 20u) {
                const uint pkt = lane / 5u, off = lane % 5u;
                if (off < 4u) {
                    dst[lane] = (tp[pkt * 8u + off * 2u] & 0xFFFFu) | (tp[pkt * 8u + off * 2u + 1u] << 16u);
                } else {
                    uint nw = 0u;
                    for (uint j = 0u; j < 8u; ++j) nw |= (tnb[pkt * 8u + j] & 15u) << (4u * j);
                    dst[lane] = nw;
                }
            }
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
                *(device uint4*)(dst + 20 + h * 128 + lane * 4) = out;
            }
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n" + sb20FindHeader,
        ensureRowContiguous: true, mathMode: .safe)

    private static let checkSB20Kernel = MLXFast.metalKernel(
        name: "qwen4_check_prompt_panels_sb20",
        inputNames: ["w", "scales", "biases", "panels", "meta"], outputNames: ["bad"],
        source: """
            const uint l = thread_index_in_simdgroup, g = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
            const uint stripe = g / (K_C / 64), kb = g % (K_C / 64), index = e * (N_C / 32) * (K_C / 64) + g;
            const device uint* p = panels + index * 276u;
            const uint lut = meta[l];
            const uint sb_dec = qwen4_ahead::decode_sb20_lane((l < 20u) ? p[l] : 0u, l, lut, meta);
            const uint col = (l & 1u) + ((l >> 2) & 2u);
            const uint base = e * N_C + stripe * (EPI ? 16u : 32u) + ((l >> 1) & 3u) + ((l >> 2) & 4u);
            bool mismatch = false;
            for (uint r = 0; r < 4; ++r) {
                const uint row = base + (r & 1u) * 8u + (r >> 1) * (EPI ? N_C / 2 : 16);
                const uint group = row * (K_C / 64) + kb;
                const uint owner = (l & ~9u) + (r & 1u) + (r >> 1) * 8u;
                const uint got_sb = simd_shuffle(sb_dec, ushort(owner));
                if (col == 0) {
                    const uint sb = uint(as_type<ushort>(scales[group])) | (uint(as_type<ushort>(biases[group])) << 16);
                    mismatch |= got_sb != sb;
                }
                for (uint i = 0; i < 4; ++i) {
                    const uint word = w[group * 8u + 2u * i + col / 2u];
                    const uint start = 20u + (i / 2u) * 128u + 4u * l;
                    const ushort want = ushort(word >> (16u * (col & 1u)));
                    if (BYTES) {
                        const uint got = p[start + r] >> (4u * (i & 1u));
                        for (uint j = 0; j < 4; ++j) mismatch |= ((got >> (8u * j)) & 15u) != ((uint(want) >> (4u * j)) & 15u);
                    } else {
                        const uint got = p[start + 2u * (i & 1u) + r / 2u];
                        mismatch |= want != ushort(got >> (16u * (r & 1u)));
                    }
                }
            }
            const uint any_bad = uint(simd_any(mismatch));
            if (l == 0u) bad[index] = any_bad;
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelSB20Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_sb20_nax",
        inputNames: ["x", "panels", "meta", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, true>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, meta);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panel256SB20Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_bn256_sb20_nax",
        inputNames: ["x", "panels", "meta", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            threadgroup T Xs[2 * 32 * 72];
            qwen4_ahead::run_bn256_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX, true, BYTES, true>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y, Xs,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, meta);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + bn256Header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    // Unroll two 64-column blocks together and issue a load in
    // both halves. Clamp the last (unused) prefetch within its panel.
    private static let pairedKHeader = header.replacingOccurrences(
        of: "STEEL_PRAGMA_NO_UNROLL\n  for (int kb =",
        with: "_Pragma(\"clang loop unroll_count(2)\")\n  for (int kb ="
    ).replacingOccurrences(
        of: "if (kb + AHEAD < K_it) loader.fetch(q[AHEAD - 1], kb + AHEAD);",
        with: "loader.fetch(q[AHEAD - 1], min(kb + AHEAD, K_it - 1));")
    private static let pairedKEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_PAIRED_K")

    private static let pairedKKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_paired_k",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + pairedKHeader,
        ensureRowContiguous: true, mathMode: .safe)

    /// `panelKernel` with an expert's tiles taken two at a time: up to 64 rows
    /// for one walk over its weights. Same products, same K order, same bits.
    private static let panelMergedKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_merged_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, false, true>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panel256Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_bn256_nax",
        inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
        source: """
            threadgroup T Xs[2 * 32 * 72];
            qwen4_ahead::run_bn256_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX, true, BYTES>(
                x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y, Xs,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + bn256Header,
        ensureRowContiguous: true, mathMode: .safe)

    /// 1-TG LPT work-item builder for `panelWideM4Kernel` (`NSG=4, BM=128`) and
    /// `panelWideM8Kernel` (`NSG=8, BM=256`): merges each expert's tiles and emits
    /// hot-first compact descriptors `(row_start, expert, rows, (mode << 16) | stripe0)`.
    private static let buildWorkKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_build_work",
        inputNames: ["tiles", "tile_count"], outputNames: ["work", "work_count"],
        source: #"""
            constexpr uint E = 256u;
            threadgroup uint exp_start[E];
            threadgroup uint exp_end[E];
            threadgroup uint sg_tot[8];
            const uint lid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tc = tile_count[0];
            const device uint4* descs = (const device uint4*)tiles;

            exp_start[lid] = 0xFFFFFFFFu;
            exp_end[lid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = lid; i < tc; i += 256u) {
              const uint4 d = descs[i];
              const uint e = d.y;
              if (e < E && d.z > 0u) {
                if (i == 0u || descs[i - 1u].y != e) exp_start[e] = d.x;
                if (i + 1u == tc || descs[i + 1u].y != e) exp_end[e] = d.x + d.z;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint r0 = exp_start[lid];
            const uint rows = (r0 != 0xFFFFFFFFu && exp_end[lid] > r0) ? (exp_end[lid] - r0) : 0u;
            uint mode = 4u;
            uint chunks = 0u;
            uint cblocks = 0u;
            uint stride = 1u;
            if (rows > 0u) {
              if (NSG == 8) {
                if (rows > 128u) { mode = 3u; chunks = (rows + 255u) >> 8u; cblocks = uint(N_C) / 32u; stride = 1u; }
                else if (rows > 64u) { mode = 2u; chunks = 1u; cblocks = uint(N_C) / 64u; stride = 2u; }
                else if (rows > 32u) { mode = 1u; chunks = 1u; cblocks = uint(N_C) / 128u; stride = 4u; }
                else { mode = 0u; chunks = 1u; cblocks = uint(N_C) / 256u; stride = 8u; }
              } else {
                if (rows > 64u) { mode = 2u; chunks = (rows + 127u) >> 7u; cblocks = uint(N_C) / 32u; stride = 1u; }
                else if (rows > 32u) { mode = 1u; chunks = 1u; cblocks = uint(N_C) / 64u; stride = 2u; }
                else { mode = 0u; chunks = 1u; cblocks = uint(N_C) / 128u; stride = 4u; }
              }
            }
            const uint my_items = chunks * cblocks;

            uint base_offset = 0u;
            uint my_pos = 0u;
            constexpr int kTopMode = (NSG == 8) ? 3 : 2;
            for (int m = kTopMode; m >= 0; --m) {
              const uint v = (mode == uint(m)) ? my_items : 0u;
              const uint lp = simd_prefix_exclusive_sum(v);
              if (lane == 31u) sg_tot[sg] = lp + v;
              threadgroup_barrier(mem_flags::mem_threadgroup);
              uint sg_off = 0u;
              for (uint s = 0u; s < sg; ++s) sg_off += sg_tot[s];
              uint bucket_tot = sg_off;
              for (uint s = sg; s < 8u; ++s) bucket_tot += sg_tot[s];
              if (mode == uint(m)) my_pos = base_offset + sg_off + lp;
              base_offset += bucket_tot;
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lid == 0u) work_count[0] = min(base_offset, uint(MAX_WORK));
            if (my_items > 0u) {
              device uint4* dst = (device uint4*)work;
              const uint chunk_max = (NSG == 8) ? 256u : 128u;
              uint pos = my_pos;
              for (uint cb = 0u; cb < cblocks; ++cb) {
                const uint stripe = cb * stride;
                const uint packed = (mode << 16u) | stripe;
                for (uint ch = 0u; ch < chunks; ++ch) {
                  const uint cr0 = r0 + ch * chunk_max;
                  const uint crows = min(chunk_max, r0 + rows - cr0);
                  if (pos < uint(MAX_WORK)) {
                    dst[pos] = uint4(cr0, lid, crows, packed);
                  }
                  pos++;
                }
              }
            }
            """#,
        ensureRowContiguous: true)

    private static let wideMHeader = #"""
namespace qwen4_ahead {
template <typename T, bool BYTES>
METAL_FUNC void unpack_half_to_tgp(
    uint w_lo, uint w_hi, uint sb0, uint sb1, short sub,
    threadgroup uint* dst, uint lane) {
  const ushort2 u0 = as_type<ushort2>(sb0), u1 = as_type<ushort2>(sb1);
  const float s0 = float(as_type<T>(u0.x)), b0 = float(as_type<T>(u0.y));
  const float s1 = float(as_type<T>(u1.x)), b1 = float(as_type<T>(u1.y));
  T v[8];
  if constexpr (BYTES) {
    const uint c0 = (w_lo >> (4 * sub)) & 0x0f0f0f0fu;
    const half2 ev0 = as_type<half2>((c0 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
    const half2 od0 = as_type<half2>(((c0 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
    v[0] = static_cast<T>(s0 * float(ev0.x) + b0);
    v[1] = static_cast<T>(s0 * float(od0.x) + b0);
    v[2] = static_cast<T>(s0 * float(ev0.y) + b0);
    v[3] = static_cast<T>(s0 * float(od0.y) + b0);
    const uint c1 = (w_hi >> (4 * sub)) & 0x0f0f0f0fu;
    const half2 ev1 = as_type<half2>((c1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
    const half2 od1 = as_type<half2>(((c1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
    v[4] = static_cast<T>(s1 * float(ev1.x) + b1);
    v[5] = static_cast<T>(s1 * float(od1.x) + b1);
    v[6] = static_cast<T>(s1 * float(ev1.y) + b1);
    v[7] = static_cast<T>(s1 * float(od1.y) + b1);
  } else {
    const uint wp = w_lo;
    const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    v[0] = static_cast<T>(s0 * float(n0.x) + b0);
    v[1] = static_cast<T>(s0 * float(n1.x) + b0);
    v[2] = static_cast<T>(s0 * float(n2.x) + b0);
    v[3] = static_cast<T>(s0 * float(n3.x) + b0);
    v[4] = static_cast<T>(s1 * float(n0.y) + b1);
    v[5] = static_cast<T>(s1 * float(n1.y) + b1);
    v[6] = static_cast<T>(s1 * float(n2.y) + b1);
    v[7] = static_cast<T>(s1 * float(n3.y) + b1);
  }
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 4; e++) {
    dst[uint(e) * 32u + lane] = as_type<uint>(ushort2(as_type<ushort>(v[2 * e]), as_type<ushort>(v[2 * e + 1])));
  }
}

template <typename T>
METAL_FUNC void unpack_byte_word_to_tgp(
    uint w_val, uint sb_r, short sub, threadgroup uint* dst, uint lane) {
  const ushort2 u = as_type<ushort2>(sb_r);
  const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
  const uint code = (w_val >> (4 * sub)) & 0x0f0f0f0fu;
  const half2 ev = as_type<half2>((code & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
  const half2 od = as_type<half2>(((code >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
  const T v0 = static_cast<T>(sr * float(ev.x) + br);
  const T v1 = static_cast<T>(sr * float(od.x) + br);
  const T v2 = static_cast<T>(sr * float(ev.y) + br);
  const T v3 = static_cast<T>(sr * float(od.y) + br);
  dst[lane] = as_type<uint>(ushort2(as_type<ushort>(v0), as_type<ushort>(v1)));
  dst[32u + lane] = as_type<uint>(ushort2(as_type<ushort>(v2), as_type<ushort>(v3)));
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int WM, bool DB, bool BYTES>
METAL_FUNC void tgp_shared_loop(
    const device T* x, const device uint32_t* panels,
    const device uint32_t* row_map, device T* y,
    threadgroup uint* ws_base,
    const uint expert, const uint stripe, const int sg_row_start, const int sg_rows,
    const uint r_id, const uint lane) {
  constexpr int K_it = K_C / kBK;
  const short2 sc = BaseNAXFrag::get_coord();
  const bool active = sg_rows > 0;
  const bool two_frags = sg_rows > 16;
  uint x_off[2][2] = {{0u, 0u}, {0u, 0u}};
  if (active) {
    STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
      if (i == 0 || two_frags) {
        STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
          const int sr = sg_row_start + min(int(i * 16 + sc.y + h * 8), sg_rows - 1);
          x_off[i][h] = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x);
        }
      }
    }
  }
  const uint group = expert * uint(N_C / 32) + stripe;
  const device uint* wsrc = panels + size_t(group) * size_t(K_it) * 288u;
  uint p_sb = 0u;
  uint4 p_w4 = uint4(0u);
  auto fetch_kb = [&](int kb) {
    const device uint* p = wsrc + size_t(kb) * 288u;
    p_sb = p[lane];
    if constexpr (WM == 2) {
      p_w4 = *(const device uint4*)(p + (r_id == 0u ? 32u : 160u) + 4u * lane);
    } else if constexpr (WM == 4) {
      const uint base_off = (r_id < 2u ? 32u : 160u) + 4u * lane;
      // Both BYTES=true (hp = r_id&1 -> r0.xy/zw or r1.xy/zw) and BYTES=false (sub = r_id&1)
      // read exactly 1 uint2 per lane (1.0x packed weight words, zero duplicate reads).
      const uint2 w2 = *(const device uint2*)(p + base_off + (r_id & 1u) * 2u);
      p_w4 = uint4(w2.x, w2.y, 0u, 0u);
    } else {
      if constexpr (BYTES) {
        const uint h = r_id >> 2u;
        const uint r = r_id & 3u;
        const uint base_off = (h == 0u ? 32u : 160u) + 4u * lane;
        p_w4 = uint4(p[base_off + r], 0u, 0u, 0u);
      } else {
        const uint s = r_id >> 1u;
        const uint hp = r_id & 1u;
        const uint base_off = (s < 2u ? 32u : 160u) + 4u * lane;
        p_w4 = uint4(p[base_off + (s & 1u) * 2u + hp], 0u, 0u, 0u);
      }
    }
  };
  auto store_ws = [&](threadgroup uint* ws_buf) {
    if constexpr (WM == 2) {
      uint4 sh_sb;
      STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
        sh_sb[r] = simd_shuffle(p_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
      }
      const uint s0 = r_id * 2u;
      STEEL_PRAGMA_UNROLL for (short sub = 0; sub < 2; sub++) {
        const uint sl = s0 + uint(sub);
        if constexpr (BYTES) {
          unpack_half_to_tgp<T, true>(p_w4.x, p_w4.y, sh_sb[0], sh_sb[1], sub, ws_buf + sl * 256u, lane);
          unpack_half_to_tgp<T, true>(p_w4.z, p_w4.w, sh_sb[2], sh_sb[3], sub, ws_buf + sl * 256u + 128u, lane);
        } else {
          const uint w_p0 = (sub == 0) ? p_w4.x : p_w4.z;
          const uint w_p1 = (sub == 0) ? p_w4.y : p_w4.w;
          unpack_half_to_tgp<T, false>(w_p0, 0u, sh_sb[0], sh_sb[1], 0, ws_buf + sl * 256u, lane);
          unpack_half_to_tgp<T, false>(w_p1, 0u, sh_sb[2], sh_sb[3], 0, ws_buf + sl * 256u + 128u, lane);
        }
      }
    } else if constexpr (WM == 4) {
      if constexpr (BYTES) {
        const uint h = r_id >> 1u;
        const uint hp = r_id & 1u;
        const uint sb0 = simd_shuffle(p_sb, ushort((lane & ~9u) | (hp * 8u)));
        const uint sb1 = simd_shuffle(p_sb, ushort((lane & ~9u) | (1u + hp * 8u)));
        const uint s0 = h * 2u;
        unpack_half_to_tgp<T, true>(p_w4.x, p_w4.y, sb0, sb1, 0, ws_buf + s0 * 256u + hp * 128u, lane);
        unpack_half_to_tgp<T, true>(p_w4.x, p_w4.y, sb0, sb1, 1, ws_buf + (s0 + 1u) * 256u + hp * 128u, lane);
      } else {
        uint4 sh_sb;
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          sh_sb[r] = simd_shuffle(p_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
        }
        unpack_half_to_tgp<T, false>(p_w4.x, 0u, sh_sb[0], sh_sb[1], 0, ws_buf + r_id * 256u, lane);
        unpack_half_to_tgp<T, false>(p_w4.y, 0u, sh_sb[2], sh_sb[3], 0, ws_buf + r_id * 256u + 128u, lane);
      }
    } else {
      if constexpr (BYTES) {
        const uint h = r_id >> 2u;
        const uint r = r_id & 3u;
        const uint sb_r = simd_shuffle(p_sb, ushort((lane & ~9u) | ((r & 1u) + (r >> 1u) * 8u)));
        const uint s0 = h * 2u;
        const uint word_off = r * 64u;
        unpack_byte_word_to_tgp<T>(p_w4.x, sb_r, 0, ws_buf + s0 * 256u + word_off, lane);
        unpack_byte_word_to_tgp<T>(p_w4.x, sb_r, 1, ws_buf + (s0 + 1u) * 256u + word_off, lane);
      } else {
        const uint s = r_id >> 1u;
        const uint hp = r_id & 1u;
        const uint sb0 = simd_shuffle(p_sb, ushort((lane & ~9u) | (hp * 8u)));
        const uint sb1 = simd_shuffle(p_sb, ushort((lane & ~9u) | (1u + hp * 8u)));
        unpack_half_to_tgp<T, false>(p_w4.x, 0u, sb0, sb1, 0, ws_buf + s * 256u + hp * 128u, lane);
      }
    }
  };

  constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; c1[e] = 0.0f; }

  fetch_kb(0);
  if constexpr (DB) store_ws(ws_base);
  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {
    if constexpr (!DB) store_ws(ws_base);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool more = kb + 1 < K_it;
    if (more) fetch_kb(kb + 1);
    if (active) {
      const threadgroup uint* ws_cur = ws_base + (DB ? uint(kb & 1) * 1024u : 0u);
      STEEL_PRAGMA_UNROLL for (short s = 0; s < 4; s++) {
        const int k = kb * kBK + int(s) * 16;
        const vec<T, 4> a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
        const vec<T, 4> a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
        vec<T, 4> a10, a11;
        if (two_frags) {
          a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
          a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
        }
        const threadgroup uint* ws_s = ws_cur + uint(s) * 256u;
        STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
          const ushort2 u = as_type<ushort2>(ws_s[uint(e) * 32u + lane]);
          ct_b[2 * e + 0] = as_type<T>(u.x);
          ct_b[2 * e + 1] = as_type<T>(u.y);
        }
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
        op.run(ct_a, ct_b, c0);
        if (two_frags) {
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
          op.run(ct_a, ct_b, c1);
        }
      }
    }
    if (more) {
      if constexpr (DB) store_ws(ws_base + uint((kb + 1) & 1) * 1024u);
      else threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (active) {
    if constexpr (EPI) {
      device T* yb = y + size_t(sg_row_start) * size_t(N_C / 2) + stripe * 16u;
      st_epi16(c0, yb, N_C / 2, sc, 0, sg_rows);
      if (two_frags) st_epi16(c1, yb, N_C / 2, sc, 16, sg_rows);
    } else {
      device T* yb = y + size_t(sg_row_start) * size_t(N_C) + stripe * 32u;
      st_lin16(c0, yb, N_C, sc, 0, sg_rows);
      if (two_frags) st_lin16(c1, yb, N_C, sc, 16, sg_rows);
    }
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int NSG, int AHEAD, bool BYTES>
METAL_FUNC void run_wide_m(
    const device T* x, const device uint32_t* panels,
    const device uint32_t* work, const uint32_t wc,
    const device uint32_t* row_map, device T* y,
    threadgroup uint* Ws, uint3 tg, uint sgid, uint lane) {
  const uint wid = tg.y;
  if (wid >= wc) return;
  const uint4 item = ((const device uint4*)work)[wid];
  const int row_start = int(item.x);
  const uint expert = item.y;
  const int rows = int(item.z);
  if (rows <= 0) return;
  const uint mode = item.w >> 16u;
  const uint stripe0 = item.w & 0xFFFFu;
  if (mode == 0u) {
    const uint my_stripe = stripe0 + sgid;
    const short m_frags = short((rows + 15) / 16);
    const short2 sc = BaseNAXFrag::get_coord();
    AheadLoader<T, EPI, N_C, K_C, 32, true, false> loader(panels, nullptr, nullptr, expert, int(my_stripe), 0u, lane);
    uint x_off[2][2];
    STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
      STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
        uint off = 0u;
        if (i < m_frags) {
          const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
          off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x);
        }
        x_off[i][h] = off;
      }
    }
    if (m_frags <= 1) {
      ahead_loop<T, EPI, N_C, K_C, 32, AHEAD, true, 1, BYTES, true, false>(
          x, x_off, loader, y, row_start, rows, int(my_stripe), 0u, lane);
    } else {
      ahead_loop<T, EPI, N_C, K_C, 32, AHEAD, true, 2, BYTES, true, false>(
          x, x_off, loader, y, row_start, rows, int(my_stripe), 0u, lane);
    }
    return;
  }
  if (mode == 1u) {
    const uint col_local = sgid >> 1u;
    const uint r_id = sgid & 1u;
    tgp_shared_loop<T, ROW_MAP, EPI, N_C, K_C, 2, false, BYTES>(
        x, panels, row_map, y, Ws + col_local * 1024u, expert, stripe0 + col_local,
        row_start + int(r_id) * 32, min(32, rows - int(r_id) * 32), r_id, lane);
    return;
  }
  if (mode == 2u) {
    const uint col_local = sgid >> 2u;
    const uint r_id = sgid & 3u;
    tgp_shared_loop<T, ROW_MAP, EPI, N_C, K_C, 4, true, BYTES>(
        x, panels, row_map, y, Ws + col_local * 2048u, expert, stripe0 + col_local,
        row_start + int(r_id) * 32, min(32, rows - int(r_id) * 32), r_id, lane);
    return;
  }
  if constexpr (NSG == 8) {
    tgp_shared_loop<T, ROW_MAP, EPI, N_C, K_C, 8, true, BYTES>(
        x, panels, row_map, y, Ws, expert, stripe0,
        row_start + int(sgid) * 32, min(32, rows - int(sgid) * 32), sgid, lane);
  }
}
}
"""#

    private static let panelWideM4Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_widem4_nax",
        inputNames: ["x", "panels", "work", "work_count", "row_map"], outputNames: ["y"],
        source: """
            threadgroup uint Ws[2048];
            qwen4_ahead::run_wide_m<T, ROW_MAP, EPI, N_C, K_C, 4, AHEAD, BYTES>(
                x, panels, work, work_count[0], row_map, y, Ws,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + wideMHeader,
        ensureRowContiguous: true, mathMode: .safe)

    private static let panelWideM8Kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_panels_widem8_nax",
        inputNames: ["x", "panels", "work", "work_count", "row_map"], outputNames: ["y"],
        source: """
            threadgroup uint Ws[4096];
            qwen4_ahead::run_wide_m<T, ROW_MAP, EPI, N_C, K_C, 8, AHEAD, BYTES>(
                x, panels, work, work_count[0], row_map, y, Ws,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + wideMHeader,
        ensureRowContiguous: true, mathMode: .safe)

    typealias Bank = Qwen4ExpSparseMoePrefill.Bank

    struct Panel {
        let bank: Bank
        let data: MLXArray
        let meta: MLXArray?
        let gateUp: Bool
        let ahead: Int
        let bytePairs: Bool
        let bn256: Bool
        let gx: Int
        var pairedK = false
        var merged = false
        var wideMNSG = 0

        var sb20: Bool { meta != nil }
        var label: String {
            if wideMNSG > 0 {
                return "widem\(wideMNSG)-a\(ahead)-b\(bytePairs ? 1 : 0)"
            }
            let s = sb20 ? "-s20" : (pairedK ? "-k2" : "")
            return bn256
                ? "bn256-gx\(gx)-b\(bytePairs ? 1 : 0)\(s)"
                : "bn64-gx\(gx)-a\(ahead)-b\(bytePairs ? 1 : 0)\(s)\(merged ? "-m64" : "")"
        }

        func project(_ x: MLXArray, _ sorted: Qwen4ExpPrefillMoE.Sorted, _ rowMap: MLXArray?)
            -> MLXArray
        {
            let n = bank.weight.dim(1), k = bank.weight.dim(2) * 8
            let outShape = [[sorted.ids.size, 1, gateUp ? n / 2 : n]]
            if (wideMNSG == 4 || wideMNSG == 8), n % (32 * wideMNSG) == 0 {
                let nRows = sorted.ids.size
                let maxUnits = min(256, nRows) + nRows / 16
                let maxWork = maxUnits * (n / (32 * wideMNSG))
                let built = buildWorkKernel(
                    [sorted.tiles, sorted.tileCount],
                    template: [("N_C", n), ("NSG", wideMNSG), ("MAX_WORK", maxWork)],
                    grid: (256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[maxWork * 4], [1]], outputDTypes: [.uint32, .uint32])
                let kObj = wideMNSG == 8 ? panelWideM8Kernel : panelWideM4Kernel
                return kObj(
                    [x.reshaped([-1, k]), data, built[0], built[1], rowMap ?? sorted.ids],
                    template: [
                        ("T", DType.bfloat16), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                        ("N_C", n), ("K_C", k), ("AHEAD", ahead), ("BYTES", bytePairs),
                    ],
                    grid: (32, maxWork * wideMNSG, 1), threadGroup: (32, wideMNSG, 1),
                    outputShapes: outShape, outputDTypes: [.bfloat16])[0]
            }
            let inputs = meta.map {
                [x.reshaped([-1, k]), data, $0, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids]
            } ?? [x.reshaped([-1, k]), data, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids]
            if bn256 {
                let groups = (sorted.maxTiles + gx - 1) / gx * (n / 256)
                return (sb20 ? panel256SB20Kernel : panel256Kernel)(
                    inputs,
                    template: [
                        ("T", DType.bfloat16), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                        ("N_C", n), ("K_C", k), ("GX", gx), ("BYTES", bytePairs),
                    ],
                    grid: (gx * 32, groups * 8, 1), threadGroup: (32, 8, 1),
                    outputShapes: outShape, outputDTypes: [.bfloat16])[0]
            }
            let groups = (sorted.maxTiles + gx - 1) / gx * (n / 64)
            let kernel = sb20 ? panelSB20Kernel : (merged ? panelMergedKernel : (pairedK ? pairedKKernel : panelKernel))
            return kernel(
                inputs,
                template: [
                    ("T", DType.bfloat16), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                    ("N_C", n), ("K_C", k), ("AHEAD", ahead), ("GX", gx), ("BYTES", bytePairs),
                ],
                grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
                outputShapes: outShape, outputDTypes: [.bfloat16])[0]
        }

        func matches(_ other: Bank) -> Bool {
            bank.weight === other.weight && bank.scales === other.scales && bank.biases === other.biases
        }
    }

    final class Panels {
        var up: Panel?
        var down: Panel?
    }

    // The panel layout is unchanged. Walk a larger cohort of expert
    // tiles before stepping to the next set of 64 output columns.
    private static func panelWidth(gateUp: Bool) -> Int {
        let key = gateUp ? "DARKBLOOM_QWEN4_PANEL_GRID_UP" : "DARKBLOOM_QWEN4_PANEL_GRID_DOWN"
        if let raw = Qwen4ExpEnvironment.snapshot[key], let value = Int(raw),
            (1 ... 384).contains(value)
        { return value }
        return 384
    }

    private static let panelsMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_PANELS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "force"
        if ["0", "false", "off", "no"].contains(r) { return "off" }
        return ["bn256", "force", "sb20", "race"].contains(r) ? r : "force"
    }()

    private static let panelUpGX: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_PANEL_UP_GX"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let v = Int(raw), [8, 16, 32].contains(v) else { return 8 }
        return v
    }()

    private static let panelTournament = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_PANEL_TOURNAMENT")
    /// Two 32-row tiles of one expert in one launch when that wins its load race.
    private static let mergeTiles = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_PANEL_MERGE")
    /// Adaptive multi-SG TGP-shared wide-M panels (`NSG=4 BM=128`, `NSG=8 BM=256`,
    /// `kF <= 2` zero-spill, LPT hot-first scheduling). Kill: `DARKBLOOM_QWEN4_PFMOE_WIDE_M=0`.
    private static let wideMEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_WIDE_M")

    private static func buildSB20Lut(_ scales: MLXArray, _ biases: MLXArray) throws -> MLXArray {
        let st = max(1, scales.size / 65536)
        let sS = scales.view(dtype: .uint16).reshaped(-1)[.stride(by: st)]
        let sC = biases.view(dtype: .uint16).reshaped(-1)[.stride(by: st)]
        try checkedEval([sS, sC])
        let ss = sS.asArray(UInt16.self), cs = sC.asArray(UInt16.self)
        var h = [UInt32: Int](), lh = [UInt32](repeating: 0xFFFF_FFFF, count: 32)
        for i in 0 ..< ss.count {
            let sv = UInt32(ss[i]), cv = UInt32(cs[i])
            if ((sv ^ cv) & 0x8000) != 0 { h[((cv & 0x7F80) << 16) | (sv & 0x7F80), default: 0] += 1 }
        }
        for sl in 0 ..< 31 where (sl & 15) != 15 && !h.isEmpty {
            var bk: UInt32 = 0, bv = -1
            for (k, v) in h where v > bv || (v == bv && k < bk) { bk = k; bv = v }
            lh[sl] = bk; h.removeValue(forKey: bk)
        }
        return MLXArray(lh)
    }

    private static func packSB20(_ bank: Bank, gateUp: Bool, bytePairs: Bool) throws -> (MLXArray, MLXArray)? {
        let n = gateUp ? 1024 : 2048, k = gateUp ? 2048 : 512
        guard bank.bits == 4, bank.groupSize == 64, bank.weight.dtype == .uint32,
            bank.weight.shape == [256, n, k / 8], bank.scales.dtype == .bfloat16,
            bank.biases.dtype == .bfloat16, bank.scales.shape == [256, n, k / 64],
            bank.biases.shape == bank.scales.shape
        else { return nil }
        let groups = n / 32 * (k / 64), src = [bank.weight, bank.scales, bank.biases]
        let lut = try buildSB20Lut(bank.scales, bank.biases)
        let template: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("EPI", gateUp), ("N_C", n), ("K_C", k),
        ]
        guard let cnt = flagSB20Kernel(
            src + [lut], template: template, grid: (32, groups, 256), threadGroup: (32, 1, 1),
            outputShapes: [[256, groups]], outputDTypes: [.int32]).first
        else { return nil }
        let tot = cnt.sum(), eb = cumsum(cnt.reshaped([-1]), axis: 0, inclusive: false).asType(.uint32)
        try checkedEval([tot, eb])
        let nE = tot.item(Int.self)
        guard nE >= 0, nE <= 65536 else { return nil }
        let packed = packSB20Kernel(
            src + [lut, eb], template: template + [("BYTES", bytePairs)],
            grid: (32, groups, 256), threadGroup: (32, 1, 1),
            outputShapes: [[256, groups, 276], [32 + max(1, nE)]], outputDTypes: [.uint32, .uint32])
        guard packed.count == 2 else { return nil }
        let check = checkSB20Kernel(
            src + packed, template: template + [("BYTES", bytePairs)],
            grid: (32, groups, 256), threadGroup: (32, 1, 1),
            outputShapes: [[256, groups]], outputDTypes: [.uint32])
        guard check.count == 1 else { return nil }
        let errors = check[0].sum()
        try checkedEval(packed + [errors])
        return errors.item(UInt32.self) == 0 ? (packed[0], packed[1]) : nil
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

    private static func choosePanel(_ probes: [RaceProbe], gateUp: Bool) throws -> Panel? {
        guard probes.count == 4, let bank = probes.first?.bank else { return nil }
        func original(_ p: RaceProbe) -> MLXArray { evalIncumbent(p) }
        let reference = probes.map(original)
        try checkedEval(reference)
        let timed = probes.filter { $0.sorted.ids.size == 512 * 8 && !$0.promptLike }
        let promptLike = probes.filter(\.promptLike)
        guard timed.count == 2, promptLike.count == 1 else { return nil }
        let formats: [Bool] = panelsMode == "sb20" ? [true] : (panelsMode == "race" ? [false, true] : [false])
        var best: Panel?
        for sb20 in formats {
            for bytePairs in [false, true] {
                let packedPair: (MLXArray, MLXArray?)?
                if sb20 {
                    packedPair = try packSB20(bank, gateUp: gateUp, bytePairs: bytePairs).map { ($0.0, $0.1) }
                } else {
                    packedPair = try pack(bank, gateUp: gateUp, bytePairs: bytePairs).map { ($0, nil) }
                }
                guard let (data, meta) = packedPair else { continue }
                var cands = [Panel]()
                if panelsMode == "bn256" || panelsMode == "sb20" {
                    cands.append(Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: 1, bytePairs: bytePairs, bn256: true, gx: 32))
                } else {
                    for ahead in [1, 2, 3] {
                        cands.append(Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: ahead, bytePairs: bytePairs, bn256: false, gx: panelWidth(gateUp: gateUp)))
                    }
                    for gx in [8, 32] {
                        cands.append(Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: 1, bytePairs: bytePairs, bn256: true, gx: gx))
                    }
                }
                for candidate in cands {
                    var exact = true
                    for (p, want) in zip(probes, reference) {
                        let got = candidate.project(p.x, p.sorted, p.rowMap)
                        try checkedEval(got)
                        if !Qwen4ExpPrefillMoE.sameBits(want, got) { exact = false; break }
                    }
                    guard exact else {
                        log("panels \(candidate.label) gateUp=\(gateUp) mismatch")
                        continue
                    }
                    if panelsMode == "force" || panelsMode == "bn256" || panelsMode == "sb20" {
                        if panelsMode == "force", panelTournament, !candidate.bn256 {
                            var winner = candidate
                            func checkExact(_ p: Panel) throws -> Bool {
                                for (pr, want) in zip(probes, reference) {
                                    let got = p.project(pr.x, pr.sorted, pr.rowMap)
                                    try checkedEval(got)
                                    if !Qwen4ExpPrefillMoE.sameBits(want, got) { return false }
                                }
                                return true
                            }
                            for gx in [1, 2, 4, 8, 16] where gx != winner.gx {
                                let alt = Panel(
                                    bank: bank, data: data, meta: meta, gateUp: gateUp,
                                    ahead: winner.ahead, bytePairs: bytePairs, bn256: false, gx: gx)
                                if try checkExact(alt) {
                                    let r = try coldRace(cutoff: 0.99) { useAlt in
                                        let p = useAlt ? alt : winner
                                        return timed.map { p.project($0.x, $0.sorted, $0.rowMap) }
                                    }
                                    log(String(
                                        format: "panels %@ gx=%d vs gx=%d gateUp=%@ ratio=%.4f",
                                        alt.label, alt.gx, winner.gx, "\(gateUp)", r.ratio))
                                    if r.won { winner = alt }
                                }
                            }
                            for ahead in [2] where ahead != winner.ahead {
                                let alt = Panel(
                                    bank: bank, data: data, meta: meta, gateUp: gateUp,
                                    ahead: ahead, bytePairs: bytePairs, bn256: false, gx: winner.gx)
                                if try checkExact(alt) {
                                    let r = try coldRace(cutoff: 0.99) { useAlt in
                                        let p = useAlt ? alt : winner
                                        return timed.map { p.project($0.x, $0.sorted, $0.rowMap) }
                                    }
                                    log(String(
                                        format: "panels %@ gx=%d vs %@ gateUp=%@ ratio=%.4f",
                                        alt.label, alt.gx, winner.label, "\(gateUp)", r.ratio))
                                    if r.won { winner = alt }
                                }
                            }
                            if !winner.bytePairs,
                                let bpData = try pack(bank, gateUp: gateUp, bytePairs: true)
                            {
                                let alt = Panel(
                                    bank: bank, data: bpData, meta: nil, gateUp: gateUp,
                                    ahead: winner.ahead, bytePairs: true, bn256: false,
                                    gx: winner.gx)
                                if try checkExact(alt) {
                                    let r = try coldRace(cutoff: 0.99) { useAlt in
                                        let p = useAlt ? alt : winner
                                        return timed.map { p.project($0.x, $0.sorted, $0.rowMap) }
                                    }
                                    log(String(
                                        format: "panels %@ gx=%d vs %@ gateUp=%@ ratio=%.4f",
                                        alt.label, alt.gx, winner.label, "\(gateUp)", r.ratio))
                                    if r.won { winner = alt }
                                }
                            }
                            if pairedKEnabled && !winner.sb20 && !winner.bytePairs {
                                let alt = Panel(
                                    bank: bank, data: winner.data, meta: nil, gateUp: gateUp,
                                    ahead: 1, bytePairs: false, bn256: false, gx: winner.gx, pairedK: true)
                                if try checkExact(alt) {
                                    let r = try coldRace(pairs: 18, cutoff: 0.99) { useAlt in
                                        let p = useAlt ? alt : winner
                                        return timed.map { p.project($0.x, $0.sorted, $0.rowMap) }
                                    }
                                    log(String(
                                        format: "panels %@ vs %@ gateUp=%@ ratio=%.4f",
                                        alt.label, winner.label, "\(gateUp)", r.ratio))
                                    if r.won { winner = alt }
                                }
                            }
                            // A merged tile holds four accumulators. Fewer weight
                            // slots read ahead leave registers for them.
                            for ahead in (mergeTiles && !winner.sb20 ? [1, 2, 3] : []) {
                                let alt = Panel(
                                    bank: bank, data: winner.data, meta: nil, gateUp: gateUp,
                                    ahead: ahead, bytePairs: winner.bytePairs, bn256: false,
                                    gx: winner.gx, merged: true)
                                guard try checkExact(alt) else {
                                    log("panels \(alt.label) gateUp=\(gateUp) mismatch")
                                    continue
                                }
                                // Raced on the route shaped like a prompt's: the
                                // others hold few experts past 32 rows.
                                let r = try coldRace(pairs: 16, cutoff: 0.99) { useAlt in
                                    let p = useAlt ? alt : winner
                                    return promptLike.map { p.project($0.x, $0.sorted, $0.rowMap) }
                                }
                                log(String(
                                    format: "panels %@ vs %@ gateUp=%@ ratio=%.4f",
                                    alt.label, winner.label, "\(gateUp)", r.ratio))
                                if r.won { winner = alt }
                            }
                            if wideMEnabled && !winner.sb20 {
                                // Build a second independent Zipf 1/r^1.5 prompt probe (~226 active experts)
                                // inside an isolated block so the Zipf cold race streams >210 MiB down /
                                // >420 MiB up per trial (>> 48 MiB SLC) across both steep and moderate Zipf.
                                var zipfProbes = promptLike
                                var extraCheck: [(RaceProbe, MLXArray)] = []
                                let extraOpt: (RaceProbe, MLXArray)? = (try? withError { zFault -> (RaceProbe, MLXArray)? in
                                    var st: UInt64 = 0x9E37_79B9_7F4A_7C15
                                    func nxt() -> UInt64 {
                                        st = st &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                                        return st >> 33
                                    }
                                    var edges = [UInt64](), totalW: UInt64 = 0
                                    for rank in 1 ... 256 {
                                        let dr = Double(rank)
                                        let w = UInt64(Double(1 << 24) / (dr * dr.squareRoot()))
                                        totalW += max(1, w)
                                        edges.append(totalW)
                                    }
                                    var ids = [UInt32]()
                                    ids.reserveCapacity(512 * 8)
                                    for _ in 0 ..< 512 {
                                        var chosen = [UInt32]()
                                        while chosen.count < 8 {
                                            let draw = nxt() % totalW
                                            let rank = edges.firstIndex { draw < $0 } ?? 0
                                            let e = UInt32((rank * 179 + 13) % 256)
                                            if !chosen.contains(e) { chosen.append(e) }
                                        }
                                        ids += chosen
                                    }
                                    let flat = MLXArray(ids)
                                    guard let s32 = Qwen4ExpPrefillMoE.sort(
                                        flat: flat, tileRows: 32,
                                        reference: {
                                            let order = argSort(flat)
                                            return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                                        })
                                    else { return nil }
                                    let xShape = gateUp ? [512, 2048] : [512 * 8, 512]
                                    let xZ = (MLXRandom.normal(xShape, key: MLXRandom.key(gateUp ? 9811 : 9812)) * Float(1.5))
                                        .asType(.bfloat16)
                                    let rp = RaceProbe(
                                        gateUp: gateUp, x: xZ, sorted: s32,
                                        rowMap: gateUp ? s32.rowMap : nil, bank: bank, promptLike: true)
                                    let refZ = original(rp)
                                    try zFault.check()
                                    try checkedEval(xZ, refZ)
                                    return (rp, refZ)
                                }) ?? nil
                                if let extra = extraOpt {
                                    zipfProbes.append(extra.0)
                                    extraCheck.append(extra)
                                }
                                let aheadChoices = winner.ahead >= 2 ? [1, 2] : [1]
                                let nCol = bank.weight.dim(1)
                                for nsg in [4, 8] where nCol % (32 * nsg) == 0 {
                                    for ah in aheadChoices {
                                        let alt = Panel(
                                            bank: bank, data: winner.data, meta: nil, gateUp: gateUp,
                                            ahead: ah, bytePairs: winner.bytePairs, bn256: false,
                                            gx: winner.gx, wideMNSG: nsg)
                                        // Strictly error-isolated trial: any Metal compile/eval throw
                                        // preserves the existing `winner` for all 40 layers.
                                        let outcome: (Bool, String) = (try? withError { wFault -> (Bool, String) in
                                            for (pr, want) in zip(probes, reference) {
                                                let got = alt.project(pr.x, pr.sorted, pr.rowMap)
                                                try wFault.check()
                                                try checkedEval(got)
                                                if !Qwen4ExpPrefillMoE.sameBits(want, got) {
                                                    return (false, "mismatch")
                                                }
                                            }
                                            for (pr, want) in extraCheck {
                                                let got = alt.project(pr.x, pr.sorted, pr.rowMap)
                                                try wFault.check()
                                                try checkedEval(got)
                                                if !Qwen4ExpPrefillMoE.sameBits(want, got) {
                                                    return (false, "mismatch(zipf15)")
                                                }
                                            }
                                            let rP = try coldRace(pairs: 14, cutoff: 0.985) { useAlt in
                                                let p = useAlt ? alt : winner
                                                return zipfProbes.map { p.project($0.x, $0.sorted, $0.rowMap) }
                                            }
                                            try wFault.check()
                                            var wonBoth = false
                                            var timedRatio = 1.0
                                            if rP.won {
                                                let rT = try coldRace(pairs: 10, cutoff: 1.005) { useAlt in
                                                    let p = useAlt ? alt : winner
                                                    return timed.map { p.project($0.x, $0.sorted, $0.rowMap) }
                                                }
                                                try wFault.check()
                                                timedRatio = rT.ratio
                                                wonBoth = rT.won
                                            }
                                            let note = "prompt(\(zipfProbes.count))="
                                                + String(format: "%.4f", rP.ratio)
                                                + (rP.won ? " timed=" + String(format: "%.4f", timedRatio) : "")
                                                + (wonBoth ? " selected" : " kept")
                                            return (wonBoth, note)
                                        }) ?? (false, "error, kept")
                                        log("panels \(alt.label) vs \(winner.label) gateUp=\(gateUp) \(outcome.1)")
                                        if outcome.0 { winner = alt }
                                    }
                                }
                            }
                            log("panels \(winner.label) gx=\(winner.gx) gateUp=\(gateUp) forced")
                            return winner
                        }
                        if panelsMode == "force", gateUp, !candidate.bn256, candidate.gx != panelUpGX {
                            let alt = Panel(
                                bank: bank, data: data, meta: meta, gateUp: gateUp,
                                ahead: candidate.ahead, bytePairs: bytePairs, bn256: false, gx: panelUpGX)
                            var altExact = true
                            for (p, want) in zip(probes, reference) {
                                let got = alt.project(p.x, p.sorted, p.rowMap)
                                try checkedEval(got)
                                if !Qwen4ExpPrefillMoE.sameBits(want, got) { altExact = false; break }
                            }
                            if altExact {
                                let r = try coldRace(cutoff: 0.99) { useAlt in
                                    timed.map { p in (useAlt ? alt : candidate).project(p.x, p.sorted, p.rowMap) }
                                }
                                log(String(format: "panels %@ gx=%d vs gx=%d ratio=%.4f", alt.label, alt.gx, candidate.gx, r.ratio))
                                if r.won { return alt }
                            }
                        }
                        log("panels \(candidate.label) gateUp=\(gateUp) forced")
                        return candidate
                    }
                    let result = try coldRace(cutoff: best == nil ? 0.97 : 0.985) { alt in
                        timed.map { p in (alt ? candidate : best)?.project(p.x, p.sorted, p.rowMap) ?? original(p) }
                    }
                    log(String(format: "panels %@ gateUp=%@ vs %@ ratio=%.4f", candidate.label, "\(gateUp)", best?.label ?? "incumbent", result.ratio))
                    if result.won { best = candidate }
                }
            }
        }
        return best
    }

    static func preparePanels(_ layers: [Qwen4ExpDecoderLayer], probes: [RaceProbe]) {
        for layer in layers { layer.promptPanels.up = nil; layer.promptPanels.down = nil }
        guard master, panelsMode != "off",
            Qwen4ExpPrefillMoERegFast.enabled, !Qwen4ExpPackedScales.promptEnabled,
            !layers.isEmpty, Device.defaultDevice().deviceType == .gpu
        else { return }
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
                guard let banks = Qwen4ExpSparseMoePrefill.expertBanks(layer.mlp.switchMLP) else { continue }
                let bank = gateUp ? banks.gateUp : banks.down
                let panel: Panel
                if winner.matches(bank) {
                    panel = winner
                } else if winner.sb20 {
                    guard let (data, meta) = try? withError({ try packSB20(bank, gateUp: gateUp, bytePairs: winner.bytePairs) }) else { break }
                    panel = Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: winner.ahead, bytePairs: winner.bytePairs, bn256: winner.bn256, gx: winner.gx)
                } else {
                    guard let data = try? withError({ try pack(bank, gateUp: gateUp, bytePairs: winner.bytePairs) }) else { break }
                    panel = Panel(bank: bank, data: data, meta: nil, gateUp: gateUp, ahead: winner.ahead, bytePairs: winner.bytePairs, bn256: winner.bn256, gx: winner.gx, pairedK: winner.pairedK, merged: winner.merged, wideMNSG: winner.wideMNSG)
                }
                if gateUp { layer.promptPanels.up = panel } else { layer.promptPanels.down = panel }
                installed += 1
            }
            log("panels \(winner.label) gateUp=\(gateUp) installed=\(installed)")
        }
    }
}
