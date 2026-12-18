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
    enum Mode: Int, Sendable { case base64 = 0, bn128Reg, bn128Deep, bn128TgpX, bn128RegSB20, bn128TgpXSB20, bn256TgpX, bn256TgpXSB20 }

    struct Spec: Sendable {
        let ahead: Int, early: Bool, mode: Mode, gx: Int
        var isSB20: Bool { mode == .bn128RegSB20 || mode == .bn128TgpXSB20 || mode == .bn256TgpXSB20 }
        var is256: Bool { mode == .bn256TgpX || mode == .bn256TgpXSB20 }
        var name: String {
            let sfx = gx == 64 ? "-gx64" : ""
            switch mode {
            case .base64: return "\(ahead)\(early ? "e" : "")c\(sfx)"
            case .bn128Reg: return "bn128-reg\(sfx)"
            case .bn128Deep: return "bn128-\(ahead)ec\(sfx)"
            case .bn128TgpX: return "bn128-tgpx\(sfx)"
            case .bn128RegSB20: return "bn128-reg-sb20\(sfx)"
            case .bn128TgpXSB20: return "bn128-tgpx-sb20\(sfx)"
            case .bn256TgpX: return "bn256-tgpx\(sfx)"
            case .bn256TgpXSB20: return "bn256-tgpx-sb20\(sfx)"
            }
        }
    }

    static let master = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_AHEAD")
    static let sb20Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_AHEAD_SB20")
    /// `DARKBLOOM_QWEN4_PFMOE_BN256=0|race|force` (default `race`, 8-layer cold-DRAM, `cutoff=0.985`).
    private static let bn256Mode = Qwen4ExpGDNHalfOut.triMode("DARKBLOOM_QWEN4_PFMOE_BN256")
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
            if ov == "bn128_reg" { return [.init(ahead: 1, early: true, mode: .bn128Reg, gx: 64)] }
            if ov == "bn128_deep" { return [.init(ahead: gateUp ? 3 : 2, early: true, mode: .bn128Deep, gx: 64)] }
            if ov == "bn128_tgpx" || ov == "force" { return [.init(ahead: 1, early: true, mode: .bn128TgpX, gx: 64)] }
            if ov == "bn128_reg_sb20" { return [.init(ahead: 1, early: true, mode: .bn128RegSB20, gx: 64)] }
            if ov == "bn128_tgpx_sb20" { return [.init(ahead: 1, early: true, mode: .bn128TgpXSB20, gx: 64)] }
            if ov == "bn256_tgpx" { return [.init(ahead: 1, early: true, mode: .bn256TgpX, gx: 64)] }
            if ov == "bn256_tgpx_sb20" { return [.init(ahead: 1, early: true, mode: .bn256TgpXSB20, gx: 64)] }
        }
        if bn256Mode == "force" {
            var forced: [Spec] = [.init(ahead: 1, early: true, mode: .bn256TgpX, gx: 64)]
            if sb20Enabled { forced.append(.init(ahead: 1, early: true, mode: .bn256TgpXSB20, gx: 64)) }
            return forced
        }
        var out: [Spec] = [
            base,
            .init(ahead: 1, early: true, mode: .bn128Reg, gx: 64),
            .init(ahead: 1, early: true, mode: .bn128TgpX, gx: 64),
            .init(ahead: gateUp ? 3 : 2, early: true, mode: .bn128Deep, gx: 64),
        ]
        if sb20Enabled {
            out.append(.init(ahead: 1, early: true, mode: .bn128RegSB20, gx: 64))
            out.append(.init(ahead: 1, early: true, mode: .bn128TgpXSB20, gx: 64))
        }
        if bn256Mode == "race" {
            out.append(.init(ahead: 1, early: true, mode: .bn256TgpX, gx: 64))
            if sb20Enabled { out.append(.init(ahead: 1, early: true, mode: .bn256TgpXSB20, gx: 64)) }
        }
        return out
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var served: (up: Spec?, upFB: Spec?, down: Spec?, downFB: Spec?) = (nil, nil, nil, nil)
    static var sb20Active: (up: Bool, down: Bool) {
        lock.withLock { (served.up?.isSB20 == true, served.down?.isSB20 == true) }
    }
    static var passingSB20: (up: Bool, down: Bool) {
        let uSpecs = candidates(gateUp: true), dSpecs = candidates(gateUp: false)
        return lock.withLock {
            var u = false, d = false
            for (i, sp) in uSpecs.enumerated() where sp.isSB20 && i < passing.up.count && passing.up[i] { u = true }
            for (i, sp) in dSpecs.enumerated() where sp.isSB20 && i < passing.down.count && passing.down[i] { d = true }
            return (u, d)
        }
    }
    static func clearSB20(up: Bool, down: Bool) {
        lock.withLock {
            if up, served.up?.isSB20 == true { served.up = served.upFB }
            if down, served.down?.isSB20 == true { served.down = served.downFB }
        }
    }
    nonisolated(unsafe) private static var passing: (up: [Bool], down: [Bool]) = ([], [])
    private static var forcedV2: Bool { v2Override != nil && !["0", "false", "off", "no"].contains(v2Override!) }
    private static var forcedBN256: Bool { v2Override == nil && bn256Mode == "force" }

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-ahead] \(message)\n".utf8))
    }

    static func disable() {
        lock.withLock { served = (nil, nil, nil, nil) }
    }

    static func begin() {
        let uc = candidates(gateUp: true).count
        let dc = candidates(gateUp: false).count
        lock.withLock {
            served = (nil, nil, nil, nil)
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
                guard let got = run(
                    spec, x: x, sorted: sorted, rowMap: rowMap, weight: bank.weight,
                    scales: bank.scales, biases: bank.biases, gateUp: gateUp, allowPack: true)
                else { return false }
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

    /// Cold-race every 0-ULP-verified candidate across spread cold MoE layers
    /// (`1.07-2.14 GB >> 48 MB` M5 Max SLC, `cutoff: 0.985`).
    static func finish(_ ok: Bool, probes: [RaceProbe]) {
        guard ok else { lock.withLock { served = (nil, nil, nil, nil) }; return }
        var chosenUp: Spec?, fbUp: Spec?, chosenDown: Spec?, fbDown: Spec?
        for gateUp in [true, false] {
            var ps = [RaceProbe]()
            for p in probes where p.gateUp == gateUp { ps.append(p) }
            let specs = candidates(gateUp: gateUp)
            let flags = lock.withLock { gateUp ? passing.up : passing.down }
            guard !ps.isEmpty, !specs.isEmpty else { continue }
            let racePairs = ps.count >= 6 ? 8 : 12
            var best: Spec?, bestBF16: Spec?, bestName = "incumbent", notes = [String]()
            for (idx, spec) in specs.enumerated() {
                guard idx < flags.count && flags[idx] else { notes.append("\(spec.name)=bad"); continue }
                if forcedV2 { best = spec; bestName = spec.name; notes.append("\(spec.name)=forced"); break }
                if forcedBN256 {
                    best = spec; bestName = spec.name; notes.append("\(spec.name)=forced")
                    if !spec.isSB20 { bestBF16 = spec }
                    continue
                }
                let res = try? withError { fault -> (won: Bool, ratio: Double) in
                    let r = try coldRace(pairs: racePairs, cutoff: 0.985) { alt in
                        var outs = [MLXArray](); outs.reserveCapacity(ps.count)
                        for p in ps {
                            if let sp = alt ? spec : best {
                                guard let y = run(
                                    sp, x: p.x, sorted: p.sorted, rowMap: p.rowMap,
                                    weight: p.bank.weight, scales: p.bank.scales,
                                    biases: p.bank.biases, gateUp: gateUp, allowPack: false)
                                else { return [] }
                                outs.append(y)
                            } else { outs.append(evalIncumbent(p)) }
                        }
                        try fault.check(); return outs
                    }
                    try fault.check(); return r
                }
                if let res {
                    notes.append(String(format: "%@=%.4f", spec.name, res.ratio))
                    if res.won {
                        best = spec; bestName = spec.name
                        if !spec.isSB20 { bestBF16 = spec }
                    }
                }
            }
            if gateUp { chosenUp = best; fbUp = bestBF16 } else { chosenDown = best; fbDown = bestBF16 }
            log("\(gateUp ? "up" : "down") (\(ps.count) cold): winner=\(bestName) [\(notes.joined(separator: ", "))]")
        }
        lock.withLock { served = (chosenUp, fbUp, chosenDown, fbDown) }
    }

    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray? {
        let pick = lock.withLock { gateUp ? (served.up, served.upFB) : (served.down, served.downFB) }
        guard let spec = pick.0 else { return nil }
        if let y = run(
            spec, x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
            biases: biases, gateUp: gateUp, allowPack: forcedV2 || forcedBN256)
        { return y }
        guard let fb = pick.1 else { return nil }
        return run(
            fb, x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
            biases: biases, gateUp: gateUp, allowPack: false)
    }

    private static func sb20Bank(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, allowPack: Bool
    ) -> (pkts: MLXArray, meta: MLXArray)? {
        if let hit = Qwen4ExpSB20Interleaved.bank(forWeight: weight, scales: scales, biases: biases) {
            return hit
        }
        guard allowPack, Qwen4ExpSB20Interleaved.packBank(weight: weight, scales: scales, biases: biases) else {
            return nil
        }
        return Qwen4ExpSB20Interleaved.bank(forWeight: weight, scales: scales, biases: biases)
    }

    private static func run(
        _ spec: Spec, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool, allowPack: Bool
    ) -> MLXArray? {
        let n = weight.dim(1), k = weight.dim(2) * 8, gx = spec.gx
        let outShape = [[sorted.ids.size, 1, gateUp ? n / 2 : n]]
        var p2 = scales, p3 = biases
        if spec.isSB20 {
            guard let sb = sb20Bank(weight: weight, scales: scales, biases: biases, allowPack: allowPack) else { return nil }
            p2 = sb.pkts; p3 = sb.meta
        }
        let inputs = [x.reshaped([-1, k]), weight, p2, p3, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids]
        let is64 = spec.mode == .base64, is256 = spec.is256
        let bn = is64 ? 64 : (is256 ? 256 : 128), sgs = is64 ? 2 : (is256 ? 8 : 4)
        if is256 && n % 256 != 0 { return nil }
        let groups = (sorted.maxTiles + gx - 1) / gx * (n / bn)
        var tmpl: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp), ("N_C", n), ("K_C", k), ("GX", gx),
        ]
        if is64 || spec.mode == .bn128Deep { tmpl.append(("AHEAD", spec.ahead)) }
        if is64 { tmpl.append(("EARLY", spec.early)) }
        let kObj: MLXFast.MLXFastKernel
        switch spec.mode {
        case .base64: kObj = kernel
        case .bn128Reg: kObj = bn128RegKernel
        case .bn128Deep: kObj = bn128DeepKernel
        case .bn128TgpX: kObj = tgpXKernel
        case .bn128RegSB20: kObj = bn128RegSB20Kernel
        case .bn128TgpXSB20: kObj = tgpXSB20Kernel
        case .bn256TgpX: kObj = bn256TgpXKernel
        case .bn256TgpXSB20: kObj = bn256TgpXSB20Kernel
        }
        return kObj(inputs, template: tmpl, grid: (gx * 32, groups * sgs, 1), threadGroup: (32, sgs, 1),
            outputShapes: outShape, outputDTypes: [x.dtype])[0]
    }

    private static let regNames = ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"]
    private static let sbNames = ["x", "w", "pkts", "meta", "tiles", "tile_count", "row_map"]
    private static let baseHdr = MiMoV26NAXMetalSources.mlxHeader + "\n" + header
    private static let bn128FullHeader: String = {
        var h = baseHdr; h += Qwen4ExpSB20Interleaved.decodeHeader; h += bn128Header; h += "\n"; return h
    }()
    private static func makeK(_ name: String, _ names: [String], _ src: String, _ hdr: String) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(name: name, inputNames: names, outputNames: ["y"], source: src, header: hdr, ensureRowContiguous: true, mathMode: .safe)
    }
    private static let kernel = makeK("qwen4_pfmoe_ahead_nax", regNames, source, baseHdr)
    private static let bn128RegKernel = makeK("qwen4_pfmoe_ahead_bn128_reg", regNames,
        "const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn128_reg<T, ROW_MAP, EPI, N_C, K_C, GX, false>(x, w, scales, biases, tiles, tc, row_map, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);", bn128FullHeader)
    private static let bn128DeepKernel = makeK("qwen4_pfmoe_ahead_bn128_deep", regNames,
        "const uint32_t tc = tile_count[0]; qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 128, AHEAD, true, GX>(x, w, scales, biases, tiles, tc, row_map, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);", baseHdr)
    private static let tgpXKernel = makeK("qwen4_pfmoe_ahead_bn128_tgpx", regNames,
        "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn_tgpx<T, ROW_MAP, EPI, N_C, K_C, 128, GX, false>(x, w, scales, biases, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);", bn128FullHeader)
    private static let bn128RegSB20Kernel = makeK("qwen4_pfmoe_ahead_bn128_reg_sb20", sbNames,
        "const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn128_reg<T, ROW_MAP, EPI, N_C, K_C, GX, true>(x, w, pkts, meta, tiles, tc, row_map, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);", bn128FullHeader)
    private static let tgpXSB20Kernel = makeK("qwen4_pfmoe_ahead_bn128_tgpx_sb20", sbNames,
        "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn_tgpx<T, ROW_MAP, EPI, N_C, K_C, 128, GX, true>(x, w, pkts, meta, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);", bn128FullHeader)
    private static let bn256TgpXKernel = makeK("qwen4_pfmoe_ahead_bn256_tgpx", regNames,
        "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn_tgpx<T, ROW_MAP, EPI, N_C, K_C, 256, GX, false>(x, w, scales, biases, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);", bn128FullHeader)
    private static let bn256TgpXSB20Kernel = makeK("qwen4_pfmoe_ahead_bn256_tgpx_sb20", sbNames,
        "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn_tgpx<T, ROW_MAP, EPI, N_C, K_C, 256, GX, true>(x, w, pkts, meta, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);", bn128FullHeader)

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

template <typename T, bool EPI, int N_C, int K_C, int BN>
struct AheadLoader {
  const device uint32_t* src;
  const device T* scales;
  const device T* biases;
  METAL_FUNC AheadLoader(
      const device uint32_t* w, const device T* sc, const device T* bi,
      const uint expert, const int col_block, const uint lid) thread {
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
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]); dst.r1 = uint4(p[1]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_lo(thread WeightSlot<T>& dst, const int kb) const thread {
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_hi(thread WeightSlot<T>& dst, const int kb) const thread {
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r1 = uint4(p[1]);
  }
};

template <typename T, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, short kF>
METAL_FUNC void ahead_loop(
    const device T* x, const thread uint (*x_off)[2],
    const thread AheadLoader<T, EPI, N_C, K_C, BN>& loader,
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
        const ushort4 packs = transpose_packs(sub == 0 ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w), lane);
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          const ushort2 u = as_type<ushort2>(sh_sb[r]);
          const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
            const uint qv = (uint(packs[r]) >> (4 * j)) & 0xfu;
            ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(sr * float(qv) + br);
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

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, int GX>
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
  AheadLoader<T, EPI, N_C, K_C, BN> loader(w, scales, biases, desc.y, col_block, sgid * 32 + uint(sc.y + 2 * sc.x));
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
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 1>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
  } else {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 2>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
  }
}
}

"""#

    private static let bn128Header = #"""
namespace qwen4_ahead {
template <typename T> struct BF16Fac {
  const device T* sc; const device T* bi;
  METAL_FUNC uint load(int kb) const thread {
    return as_type<uint>(ushort2(as_type<ushort>(sc[kb]), as_type<ushort>(bi[kb])));
  }
};
struct SB20Fac {
  const device uint32_t* pkts; const device uint32_t* meta; uint lut;
  METAL_FUNC uint load(int kb) const thread {
    const device uint32_t* pp = pkts + size_t(kb >> 3) * 5u;
    const uint g8 = uint(kb & 7), pw = pp[g8 >> 1], nw = pp[4];
    const uint2 v = sb20i_bits((g8 & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw >> (4u * g8)) & 15u, lut, meta);
    return v.x | (v.y << 16u);
  }
};

struct SB20Fac1 {
  const device uint32_t* pkts; const device uint32_t* meta; uint lut; uint nw;
  METAL_FUNC uint load(int kb) const thread {
    const uint g8 = uint(kb & 7), pw = pkts[g8 >> 1];
    const uint2 v = sb20i_bits((g8 & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw >> (4u * g8)) & 15u, lut, meta);
    return v.x | (v.y << 16u);
  }
};

template <typename T, bool EPI, int N_C, int BN, int GX, short kF>
METAL_FUNC void st_bn(
    thread NAXTile<float, kF, 2>& D, const device uint32_t* tiles, device T* y, uint3 tg, uint sgid) {
  constexpr int col_blocks = N_C / BN;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x), col_block = int(tg.y % uint(col_blocks));
  const uint4 td = *((const device uint4*)tiles + tile);
  const int row_start = int(td.x), rows = min(int(kSM), int(td.z));
  if constexpr (EPI) {
    constexpr int NO = N_C / 2;
    NAXTile<T, kF, 1> act;
    STEEL_PRAGMA_UNROLL for (short i = 0; i < kF; i++) STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      const T g = T(D.frag_at(i, 0)[e]), u = T(D.frag_at(i, 1)[e]);
      act.frag_at(i, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
    }
    device T* yb = y + size_t(row_start) * size_t(NO) + col_block * (BN / 2) + 16 * sgid;
    if (rows >= kF * 16) act.store(yb, NO); else act.store_safe(yb, NO, short2(16, short(rows)));
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * BN + kSN * sgid;
    if (rows >= kF * 16) D.store(yb, N_C); else D.store_safe(yb, N_C, short2(kSN, short(rows)));
  }
}

template <typename T, bool EPI, int N_C, int K_C, int GX, short kF, typename Fac>
METAL_FUNC void bn128_reg_loop(
    const device T* x, const thread uint (*x_off)[2], const device uint32_t* wsrc,
    const thread Fac& fac, const device uint32_t* tiles, device T* y, uint3 tg, uint sgid, uint lane) {
  constexpr int K_it = K_C / kBK;
  NAXTile<float, kF, 2> D; D.clear();
  const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
  uint4 r0 = uint4(wp0[0]), r1 = uint4(wp0[1]);
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    const uint cur_sb = fac.load(kb);
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) sh_sb[r] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int k = kb * kBK + int(s4) * 16;
      NAXTile<T, 1, 1> Acur[kF];
      STEEL_PRAGMA_UNROLL for (short i = 0; i < kF; i++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
        const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + x_off[i][h] + k);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) Acur[i].frag_at(0, 0)[h * 4 + c] = a0[c];
      }
      const uint2 w2 = (s4 == 0) ? uint2(r0.x, r0.y) : (s4 == 1) ? uint2(r0.z, r0.w) : (s4 == 2) ? uint2(r1.x, r1.y) : uint2(r1.z, r1.w);
      if (s4 == 1 && kb + 1 < K_it) { r0 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[0]); }
      else if (s4 == 3 && kb + 1 < K_it) { r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]); }
      NAXTile<T, 2, 1> Btile;
      const ushort4 packs = transpose_packs(w2, lane);
      STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
        const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[r]); const float sr = float(v[0]), br = float(v[1]);
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) Btile.frag_at(r / 2, 0)[(r & 1) * 4 + j] = T(sr * float((uint(packs[r]) >> (4 * j)) & 0xfu) + br);
      }
      STEEL_PRAGMA_UNROLL for (short i = 0; i < kF; i++) {
        BaseNAXFrag::mma(D.frag_at(i, 0), D.frag_at(i, 1), Acur[i].frag_at(0, 0),
            metal::bool_constant<false>{}, Btile.frag_at(0, 0), Btile.frag_at(1, 0), metal::bool_constant<true>{});
      }
    }
  }
  st_bn<T, EPI, N_C, 128, GX, kF>(D, tiles, y, tg, sgid);
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX, bool SB20, typename P2, typename P3>
METAL_FUNC void run_bn128_reg(
    const device T* x, const device uint32_t* w, const device P2* p2, const device P3* p3,
    const device uint32_t* tiles, const uint32_t tc, const device uint32_t* row_map,
    device T* y, uint3 tg, uint sgid, uint lane) {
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
  if constexpr (SB20) {
    SB20Fac fac{p2 + wr * size_t((K_C / kGS) / 8) * 5u, p3, p3[lane]};
    if (m_frags <= 1) bn128_reg_loop<T, EPI, N_C, K_C, GX, 1>(x, x_off, wsrc, fac, tiles, y, tg, sgid, lane);
    else bn128_reg_loop<T, EPI, N_C, K_C, GX, 2>(x, x_off, wsrc, fac, tiles, y, tg, sgid, lane);
  } else {
    BF16Fac<T> fac{p2 + wr * size_t(K_C / kGS), p3 + wr * size_t(K_C / kGS)};
    if (m_frags <= 1) bn128_reg_loop<T, EPI, N_C, K_C, GX, 1>(x, x_off, wsrc, fac, tiles, y, tg, sgid, lane);
    else bn128_reg_loop<T, EPI, N_C, K_C, GX, 2>(x, x_off, wsrc, fac, tiles, y, tg, sgid, lane);
  }
}

template <typename T, bool EPI, int N_C, int K_C, int BN, int GX, short kF, typename Fac>
METAL_FUNC void bn_tgpx_loop(
    const device T* x_ld, const device uint32_t* wsrc, const thread Fac& fac,
    const device uint32_t* tiles, device T* y, threadgroup T* xs_ld, threadgroup T* xs_rd,
    bool ld_act, uint3 tg, uint sgid, uint lane) {
  constexpr int K_it = K_C / kBK, kLDX = 72, kS = 32 * kLDX;
  const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
  uint4 r0 = uint4(wp0[0]), r1 = uint4(wp0[1]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  NAXTile<float, kF, 2> D; D.clear();
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    const uint cur_sb = fac.load(kb);
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) sh_sb[rr] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((rr & 1) + (rr >> 1) * 8)));
    const threadgroup T* xs_cur = xs_rd + (kb & 1) * kS;
    if (kb + 1 < K_it && (kF > 1 || ld_act)) {
      const device uint4* xp = (const device uint4*)(x_ld + (kb + 1) * kBK);
      threadgroup uint4* xd = (threadgroup uint4*)(xs_ld + ((kb + 1) & 1) * kS);
      xd[0] = xp[0];
      if constexpr (BN == 128) xd[1] = xp[1];
    }
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int kc = int(s4) * 16;
      const uint2 w2 = (s4 == 0) ? uint2(r0.x, r0.y) : (s4 == 1) ? uint2(r0.z, r0.w) : (s4 == 2) ? uint2(r1.x, r1.y) : uint2(r1.z, r1.w);
      if (s4 == 1 && kb + 1 < K_it) { r0 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[0]); }
      else if (s4 == 3 && kb + 1 < K_it) { r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]); }
      NAXTile<T, 2, 1> Btile;
      const ushort4 packs = transpose_packs(w2, lane);
      STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
        const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) Btile.frag_at(rr / 2, 0)[(rr & 1) * 4 + j] = T(srf * float((uint(packs[rr]) >> (4 * j)) & 0xfu) + brf);
      }
      NAXTile<T, 1, 1> A0;
      STEEL_PRAGMA_UNROLL for (short i = 0; i < kF; i++) {
        const vec<T, 4> a00 = *(const threadgroup vec<T, 4>*)(xs_cur + i * 16 * kLDX + kc);
        const vec<T, 4> a01 = *(const threadgroup vec<T, 4>*)(xs_cur + (i * 16 + 8) * kLDX + kc);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { A0.frag_at(0, 0)[c] = a00[c]; A0.frag_at(0, 0)[4 + c] = a01[c]; }
        BaseNAXFrag::mma(D.frag_at(i, 0), D.frag_at(i, 1), A0.frag_at(0, 0),
            metal::bool_constant<false>{}, Btile.frag_at(0, 0), Btile.frag_at(1, 0), metal::bool_constant<true>{});
      }
    }
    if (kb + 1 < K_it) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  st_bn<T, EPI, N_C, BN, GX, kF>(D, tiles, y, tg, sgid);
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int BN, int GX, bool SB20, typename P2, typename P3>
METAL_FUNC void run_bn_tgpx(
    const device T* x, const device uint32_t* w, const device P2* p2, const device P3* p3,
    const device uint32_t* tiles, const uint32_t tc, const device uint32_t* row_map,
    device T* y, threadgroup T* Xs, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / BN, kLDX = 72;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  const uint tid = sgid * 32u + lane;
  const int ld_r = (BN == 256) ? int(tid >> 3) : int(tid >> 2);
  const int ld_c = (BN == 256) ? int(tid & 7u) * 8 : int(tid & 3u) * 16;
  const bool two_frags = rows > 16, ld_act = two_frags || ld_r < 16;
  const int sr = row_start + min(ld_r, rows - 1);
  threadgroup T* xs_ld = Xs + ld_r * kLDX + ld_c;
  const device T* x_ld = x + size_t(ROW_MAP ? row_map[sr] : uint(sr)) * size_t(K_C) + ld_c;
  if (ld_act) {
    const device uint4* xp = (const device uint4*)x_ld;
    threadgroup uint4* xd = (threadgroup uint4*)xs_ld;
    xd[0] = xp[0];
    if constexpr (BN == 128) xd[1] = xp[1];
  }
  const short2 sc = BaseNAXFrag::get_coord();
  threadgroup T* xs_rd = Xs + int(sc.y) * kLDX + int(sc.x);
  const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
  const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * (BN / 2) + ((row / 16) >> 1) * 16 + (row & 15) : col_block * BN + row;
  const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
  const device uint32_t* wsrc = w + wr * size_t(K_C / 8);
  if constexpr (SB20) {
    const device uint32_t* pk = p2 + wr * size_t((K_C / kGS) / 8) * 5u;
    if constexpr (BN == 256 && K_C == 512) {
      SB20Fac1 fac{pk, p3, p3[lane], pk[4]};
      if (!two_frags) bn_tgpx_loop<T, EPI, N_C, K_C, BN, GX, 1>(x_ld, wsrc, fac, tiles, y, xs_ld, xs_rd, ld_act, tg, sgid, lane);
      else bn_tgpx_loop<T, EPI, N_C, K_C, BN, GX, 2>(x_ld, wsrc, fac, tiles, y, xs_ld, xs_rd, true, tg, sgid, lane);
    } else {
      SB20Fac fac{pk, p3, p3[lane]};
      if (!two_frags) bn_tgpx_loop<T, EPI, N_C, K_C, BN, GX, 1>(x_ld, wsrc, fac, tiles, y, xs_ld, xs_rd, ld_act, tg, sgid, lane);
      else bn_tgpx_loop<T, EPI, N_C, K_C, BN, GX, 2>(x_ld, wsrc, fac, tiles, y, xs_ld, xs_rd, true, tg, sgid, lane);
    }
  } else {
    BF16Fac<T> fac{p2 + wr * size_t(K_C / kGS), p3 + wr * size_t(K_C / kGS)};
    if (!two_frags) bn_tgpx_loop<T, EPI, N_C, K_C, BN, GX, 1>(x_ld, wsrc, fac, tiles, y, xs_ld, xs_rd, ld_act, tg, sgid, lane);
    else bn_tgpx_loop<T, EPI, N_C, K_C, BN, GX, 2>(x_ld, wsrc, fac, tiles, y, xs_ld, xs_rd, true, tg, sgid, lane);
  }
}
}

"""#
}
