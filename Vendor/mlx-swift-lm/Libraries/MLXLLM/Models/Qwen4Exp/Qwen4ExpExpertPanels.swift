// Copyright © 2026 Eigen Labs.
//
// Unified single-stream cache-line routed expert panels across ALL decode widths
// (`W=2..4` Pair 1, `W=8` Pair 2, `W=32` Pair 3) using one single packed copy:
// - Exact branchless 16-bit inline affine factor codec (`SB16`: `s == bf16(b * (-1/n))`,
//   `n in [7..22]`, `-5.56%` Cold DRAM SoL vs dense, 0-ULP proven across all 1,044,480
//   `(bf16, n)` pairs, `0` escapes on natural BF16 affine weights) with 64-slice escape
//   table (`SB16_ESC`) and automatic per-bank `SB32` fallback.
// - Front `gate_up` (`W=8` paired + `W=32` wide grouped): collapses 6 disjoint streams
//   (`w_g, w_u +512KiB, s_g, s_u, b_g, b_u`) and 24 loads/row into 1 contiguous stream
//   and 5 vector loads/row (`2,176 B` = 17x128B CL for SB16; `2,304 B` for SB32).
// - Tail `down_proj` (`W=2..4` single + `W=8` paired + `W=32` wide): collapses 2 streams
//   and 8 loads/tile into 1 contiguous stream and 3 vector loads/tile (`1,088 B` SB16;
//   `1,152 B` SB32), plus `W=8` and `W=32` Grouped `TGP-Dedup` tails reusing `pairedDedupRoute`
//   (`64 -> ~38` routed, `8 -> 1` shared) and `wideRoute` (`256 -> ~110` routed, `32 -> 1`
//   shared in `2,304 B` TGP).
//
// Bit-checked 0-ULP and cold-DRAM raced across distinct layers at load before packing
// all 40 layers (only on hosts with >= 64 GiB RAM unless forced).
// Kill switches: `DARKBLOOM_QWEN4_MOE_PANEL=0|off|sb16|sb32|force`,
// `DARKBLOOM_QWEN4_MOE_PANEL_FORCE=1`, `DARKBLOOM_QWEN4_MOE_PANEL_TAIL_DEDUP=0|1|force`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpExpertPanels {
    enum Policy { case off, auto, sb16Only, sb32Only }
    static let policy: Policy = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_PANEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return .off }
        if raw == "sb16" { return .sb16Only }
        if raw == "sb32" { return .sb32Only }
        return .auto
    }()
    static let forceSelect: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_PANEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return raw == "force"
    }()
    static let forceRAM: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_PANEL_FORCE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return forceSelect || ["1", "true", "yes", "on"].contains(raw)
    }()
    static let tailDedupMode: String = {
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_PANEL_TAIL_DEDUP"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }()
    static var tailDedupEnabled: Bool { !["0", "false", "off", "no"].contains(tailDedupMode) }

    /// Full 40-layer unified panels use ~17 GiB; only enable on >=64 GiB hosts
    /// (e.g. M5 Max 128 GB) unless explicitly forced for small unit tests.
    static let eligibleHost: Bool = {
        guard policy != .off else { return false }
        if forceRAM { return true }
        return ProcessInfo.processInfo.physicalMemory >= (64 as UInt64) * 1024 * 1024 * 1024
    }()

    enum Format: Int, CaseIterable {
        case sb16NoEsc = 0
        case sb16Esc = 1
        case sb32 = 2
        var label: String { ["sb16", "sb16e", "sb32"][rawValue] }
    }

    final class PanelBank: @unchecked Sendable {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let format: Format
        let panel: MLXArray
        let escTable: MLXArray
        let eLo: MLXArray
        let escapes: Int

        init(
            weight: MLXArray, scales: MLXArray, biases: MLXArray,
            format: Format, panel: MLXArray, escTable: MLXArray, eLo: MLXArray, escapes: Int
        ) {
            self.weight = weight; self.scales = scales; self.biases = biases
            self.format = format; self.panel = panel
            self.escTable = escTable; self.eLo = eLo; self.escapes = escapes
        }
    }

    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    typealias Launch = MLXFast.MLXFastKernel.Launch

    private static let lock = NSLock()
    nonisolated(unsafe) private static var gateUpBanks = [ObjectIdentifier: PanelBank]()
    nonisolated(unsafe) private static var downBanks = [ObjectIdentifier: PanelBank]()
    nonisolated(unsafe) private static var dummyEsc: MLXArray = {
        let a = MLXArray.zeros([1], dtype: .uint32); eval(a); return a
    }()
    nonisolated(unsafe) private static var zeroELo: MLXArray = {
        let a = MLXArray([Int32(0)]); eval(a); return a
    }()

    static func gateUpPanel(for bank: Packed) -> PanelBank? {
        guard eligibleHost else { return nil }
        let hit = lock.withLock { gateUpBanks[ObjectIdentifier(bank.weight)] }
        guard let hit, hit.weight === bank.weight, hit.scales === bank.scales,
            hit.biases === bank.biases
        else { return nil }
        return hit
    }

    static func downPanel(for bank: Packed) -> PanelBank? {
        guard eligibleHost else { return nil }
        let hit = lock.withLock { downBanks[ObjectIdentifier(bank.weight)] }
        guard let hit, hit.weight === bank.weight, hit.scales === bank.scales,
            hit.biases === bank.biases
        else { return nil }
        return hit
    }

    static func releaseGateUp() { lock.withLock { gateUpBanks.removeAll() } }
    static func releaseDown() { lock.withLock { downBanks.removeAll() } }

    // MARK: - Load-time packing (per-bank SB16 exact -> 64-slice SB16_ESC -> SB32 fallback)

    private static func optimalELo(biases: MLXArray) throws -> Int32 {
        let total = biases.size
        let blocks = min(256, max(1, (total + 1023) / 1024))
        guard let hist = expHistKernel(
            [biases.reshaped([total])],
            template: [("N_ELEMS", total)],
            grid: (blocks * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[256]], outputDTypes: [.uint32], initValue: 0
        ).first else { return 115 }
        try checkedEval(hist)
        let counts = hist.asArray(UInt32.self)
        var bestLo = 1
        var cur: UInt64 = 0
        for e in 1 ... 15 { cur += UInt64(counts[e]) }
        var bestSum = cur
        for lo in 2 ... 240 {
            cur -= UInt64(counts[lo - 1])
            cur += UInt64(counts[lo + 14])
            if cur > bestSum { bestSum = cur; bestLo = lo }
        }
        return Int32(bestLo)
    }

    private static func packOne(bank: Packed, gateUp: Bool) -> PanelBank? {
        guard bank.bits == 4, bank.groupSize == 64, bank.weight.dtype == .uint32,
            bank.scales.dtype == .bfloat16, bank.biases.dtype == .bfloat16
        else { return nil }
        let E = bank.weight.dim(0)
        if gateUp {
            guard bank.weight.shape == [E, 1024, 256], bank.scales.shape == [E, 1024, 32],
                bank.biases.shape == [E, 1024, 32]
            else { return nil }
        } else {
            guard bank.weight.shape == [E, 2048, 64], bank.scales.shape == [E, 2048, 8],
                bank.biases.shape == [E, 2048, 8]
            else { return nil }
        }
        return try? withError { err -> PanelBank? in
            if policy != .sb32Only {
                let eLoVal = try optimalELo(biases: bank.biases)
                let eLoArr = MLXArray([eLoVal])
                eval(eLoArr)
                let out: [MLXArray]
                if gateUp {
                    out = packGateUpSB16Kernel(
                        [bank.weight, bank.scales, bank.biases, eLoArr],
                        grid: (32, 512, E), threadGroup: (32, 1, 1),
                        outputShapes: [[E, 512, 544], [64 * 4096], [65]],
                        outputDTypes: [.uint32, .uint32, .uint32], initValue: 0)
                } else {
                    out = packDownSB16Kernel(
                        [bank.weight, bank.scales, bank.biases, eLoArr],
                        grid: (32, 512, E), threadGroup: (32, 1, 1),
                        outputShapes: [[E, 512, 272], [64 * 4096], [65]],
                        outputDTypes: [.uint32, .uint32, .uint32], initValue: 0)
                }
                if out.count == 3 {
                    try err.check()
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(out)
                    let stats = out[2].asArray(UInt32.self)
                    var escCnt = 0
                    for s in 0 ..< 64 { escCnt += Int(stats[s]) }
                    let overflow = Int(stats[64])
                    if overflow == 0 {
                        let fmt: Format = escCnt == 0 ? .sb16NoEsc : .sb16Esc
                        return PanelBank(
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            format: fmt, panel: out[0],
                            escTable: escCnt == 0 ? dummyEsc : out[1],
                            eLo: eLoArr, escapes: escCnt)
                    }
                }
                if policy == .sb16Only { return nil }
            }
            let p32: MLXArray?
            if gateUp {
                p32 = packGateUpSB32Kernel(
                    [bank.weight, bank.scales, bank.biases],
                    grid: (32, 512, E), threadGroup: (32, 1, 1),
                    outputShapes: [[E, 512, 576]], outputDTypes: [.uint32]).first
            } else {
                p32 = packDownSB32Kernel(
                    [bank.weight, bank.scales, bank.biases],
                    grid: (32, 512, E), threadGroup: (32, 1, 1),
                    outputShapes: [[E, 512, 288]], outputDTypes: [.uint32]).first
            }
            guard let panel = p32 else { return nil }
            try err.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(panel)
            return PanelBank(
                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                format: .sb32, panel: panel, escTable: dummyEsc, eLo: zeroELo, escapes: 0)
        }
    }

    @discardableResult
    static func packBlocks(_ blocks: [Qwen35SparseMoeBlock], gateUp: Bool) -> Bool {
        guard eligibleHost, Device.defaultDevice().deviceType == .gpu else { return false }
        var ok = true
        var fmtCounts = [Format: Int]()
        for blk in blocks {
            guard let banks = blk.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32))
            else { ok = false; break }
            let target = gateUp ? banks.gateUp : banks.down
            if gateUp ? gateUpPanel(for: target) != nil : downPanel(for: target) != nil { continue }
            guard let built = packOne(bank: target, gateUp: gateUp) else { ok = false; break }
            fmtCounts[built.format, default: 0] += 1
            lock.withLock {
                if gateUp { gateUpBanks[ObjectIdentifier(target.weight)] = built }
                else { downBanks[ObjectIdentifier(target.weight)] = built }
            }
        }
        if !fmtCounts.isEmpty {
            let desc = Format.allCases.compactMap { f in fmtCounts[f].map { "\(f.label)=\($0)" } }
                .joined(separator: ",")
            FileHandle.standardError.write(
                Data("[qwen4-moe-panel] packed \(gateUp ? "gate_up" : "down") (\(desc))\n".utf8))
        }
        return ok
    }

    // MARK: - Prepared Launches (3 formats: SB16_NOESC, SB16_ESC, SB32)

    struct FormatLaunches: Sendable {
        let sb16NoEsc: Launch
        let sb16Esc: Launch
        let sb32: Launch
        func launch(for fmt: Format) -> Launch {
            switch fmt {
            case .sb16NoEsc: return sb16NoEsc
            case .sb16Esc: return sb16Esc
            case .sb32: return sb32
            }
        }
    }

    static func pairedFrontLaunches() -> FormatLaunches {
        func prep(_ mode: Int) -> Launch {
            pairedFrontPanelKernel.prepare(
                template: [("T", DType.bfloat16), ("SB_MODE", mode)],
                grid: (32, 4, 129 + 64 * 128), threadGroup: (32, 4, 1),
                outputShapes: [[1, 8, 512], [1, 8, 1], [64, 512]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        }
        return FormatLaunches(sb16NoEsc: prep(0), sb16Esc: prep(1), sb32: prep(2))
    }

    static func pairedTailBalanced4Launches() -> FormatLaunches {
        func prep(_ mode: Int) -> Launch {
            pairedTailBalanced4PanelKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4), ("SB_MODE", mode)],
                grid: (32, 10 * 8, 512), threadGroup: (32, 10, 1),
                outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        }
        return FormatLaunches(sb16NoEsc: prep(0), sb16Esc: prep(1), sb32: prep(2))
    }

    static func pairedTailTGPDedupLaunches() -> FormatLaunches {
        func prep(_ mode: Int) -> Launch {
            pairedTailTGPDedupPanelKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4), ("SB_MODE", mode)],
                grid: (32, 10, 512), threadGroup: (32, 10, 1),
                outputShapes: [[1, 4, 2048], [1, 4, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        }
        return FormatLaunches(sb16NoEsc: prep(0), sb16Esc: prep(1), sb32: prep(2))
    }

    static func wideRouteLaunch() -> Launch {
        wideRouteKernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: [[32, 8], [32, 8], [256], [256], [1]],
            outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32])
    }

    static func wideFrontLaunches() -> FormatLaunches {
        func prep(_ mode: Int) -> Launch {
            wideFrontPanelKernel.prepare(
                template: [("T", DType.bfloat16), ("SB_MODE", mode)],
                grid: (32, 4, 4 * 129 + 256 * 128), threadGroup: (32, 4, 1),
                outputShapes: [[1, 32, 512], [1, 32, 1], [256, 512]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        }
        return FormatLaunches(sb16NoEsc: prep(0), sb16Esc: prep(1), sb32: prep(2))
    }

    /// Serves BOTH single-window (`rows = 2..4`, Pair 1) AND wide (`rows = 32`, Pair 3) balanced4 tail.
    static func flatTailBalanced4Launches(rows: Int) -> FormatLaunches {
        func prep(_ mode: Int) -> Launch {
            flatTailBalanced4PanelKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4), ("SB_MODE", mode)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]],
                outputDTypes: [.bfloat16])
        }
        return FormatLaunches(sb16NoEsc: prep(0), sb16Esc: prep(1), sb32: prep(2))
    }

    /// `W=32` Grouped `TGP-Dedup` tail reusing `(jobs, slots, job_count)` from `wideRoute`.
    /// Cuts `down_proj` reads `256 -> ~110` and `shared.down` reads `32 -> 1` in `2,304 B` TGP.
    static func wideTailTGPDedupLaunches() -> FormatLaunches {
        func prep(_ mode: Int) -> Launch {
            wideTailTGPDedupPanelKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4), ("SB_MODE", mode)],
                grid: (32, 10, 512), threadGroup: (32, 10, 1),
                outputShapes: [[32, 2048]],
                outputDTypes: [.bfloat16])
        }
        return FormatLaunches(sb16NoEsc: prep(0), sb16Esc: prep(1), sb32: prep(2))
    }

    // MARK: - Metal Headers & Kernels

    static let sb16Header = """
        constant float kQwen4SB16Rcp[16] = {
            -1.0f/7.0f,  -1.0f/8.0f,  -1.0f/9.0f,  -1.0f/10.0f,
            -1.0f/11.0f, -1.0f/12.0f, -1.0f/13.0f, -1.0f/14.0f,
            -1.0f/15.0f, -1.0f/16.0f, -1.0f/17.0f, -1.0f/18.0f,
            -1.0f/19.0f, -1.0f/20.0f, -1.0f/21.0f, -1.0f/22.0f
        };

        template <bool HAS_ESC, typename EscPtr>
        inline uint qwen4_sb16_decode(ushort code, int eLo, uint eid, EscPtr esc_table) {
          const uint ec = (uint(code) >> 11) & 15u;
          if (HAS_ESC && ec == 15u) {
            const uint idx = ((uint(code) >> 15) << 11) | (uint(code) & 0x7FFu);
            return esc_table[((eid >> 2) << 12) | idx];
          }
          const uint b_bits = (uint(code) & 0x8000u) | ((uint(eLo) + ec) << 7) | ((uint(code) >> 4) & 0x7Fu);
          const bfloat bf = as_type<bfloat>(ushort(b_bits));
          const bfloat sf = bfloat(float(bf) * kQwen4SB16Rcp[code & 15u]);
          return uint(as_type<ushort>(sf)) | (b_bits << 16);
        }

        inline ushort qwen4_sb16_encode(
            ushort s_bits, ushort b_bits, int eLo, uint eid,
            device uint* esc_table, device atomic_uint* stats)
        {
          const uint b_exp = (uint(b_bits) >> 7) & 0xFFu;
          const int ec = int(b_exp) - eLo;
          if (ec >= 0 && ec <= 14) {
            const float bf = float(as_type<bfloat>(b_bits));
            const float sf = float(as_type<bfloat>(s_bits));
            if (isfinite(bf) && isfinite(sf) && sf != 0.0f) {
              const int n = int(metal::rint(-bf / sf));
              if (n >= 7 && n <= 22) {
                const ushort rec = as_type<ushort>(bfloat(bf * kQwen4SB16Rcp[n - 7]));
                if (rec == s_bits) {
                  return ushort((uint(b_bits) & 0x8000u) | (uint(ec) << 11) | ((uint(b_bits) & 0x7Fu) << 4) | uint(n - 7));
                }
              }
            }
          }
          const uint slice = eid >> 2;
          const uint idx = atomic_fetch_add_explicit(&stats[slice], 1u, memory_order_relaxed);
          if (idx < 4096u) {
            esc_table[(slice << 12) | idx] = uint(s_bits) | (uint(b_bits) << 16);
            return ushort(((idx >> 11) << 15) | (15u << 11) | (idx & 0x7FFu));
          }
          atomic_fetch_add_explicit(&stats[64], 1u, memory_order_relaxed);
          return 0u;
        }
        """

    private static let expHistKernel = MLXFast.metalKernel(
        name: "qwen4_moe_panel_exp_hist",
        inputNames: ["biases"],
        outputNames: ["hist"],
        source: """
            threadgroup atomic_uint local_h[256];
            const uint tid = thread_position_in_threadgroup.x;
            atomic_store_explicit(&local_h[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint stride = threads_per_grid.x;
            const device ushort* bp = (const device ushort*)biases;
            for (uint i = thread_position_in_grid.x; i < uint(N_ELEMS); i += stride) {
              const uint e = (uint(bp[i]) >> 7) & 0xFFu;
              atomic_fetch_add_explicit(&local_h[e], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c = atomic_load_explicit(&local_h[tid], memory_order_relaxed);
            if (c > 0u) atomic_fetch_add_explicit(((device atomic_uint*)hist) + tid, c, memory_order_relaxed);
            """,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let packGateUpSB16Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_pack_gateup_sb16",
        inputNames: ["w", "scales", "biases", "eLo_arr"],
        outputNames: ["panel", "esc_table", "stats"],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            const uint r = threadgroup_position_in_grid.y;
            const uint e = threadgroup_position_in_grid.z;
            const int eLo = eLo_arr[0];
            const size_t gRow = size_t(e) * 1024u + r;
            const size_t uRow = gRow + 512u;
            const device ushort* sp = (const device ushort*)scales;
            const device ushort* bp = (const device ushort*)biases;
            const ushort gs = sp[gRow * 32u + lane], gb = bp[gRow * 32u + lane];
            const ushort us = sp[uRow * 32u + lane], ub = bp[uRow * 32u + lane];
            const ushort gc = qwen4_sb16_encode(gs, gb, eLo, e, esc_table, (device atomic_uint*)stats);
            const ushort uc = qwen4_sb16_encode(us, ub, eLo, e, esc_table, (device atomic_uint*)stats);
            device uint* dst = panel + (size_t(e) * 512u + r) * 544u;
            dst[lane] = uint(gc) | (uint(uc) << 16);
            const device uint* gw = w + gRow * 256u + lane * 2u;
            const device uint* uw = w + uRow * 256u + lane * 2u;
            _Pragma("unroll")
            for (uint ks = 0u; ks < 4u; ++ks) {
              const uint2 g2 = uint2(*(const device packed_uint2*)(gw + ks * 64u));
              const uint2 u2 = uint2(*(const device packed_uint2*)(uw + ks * 64u));
              *(device packed_uint4*)(dst + 32u + ks * 128u + lane * 4u) = packed_uint4(g2.x, g2.y, u2.x, u2.y);
            }
            """,
        header: "using namespace metal;\n" + sb16Header + "\n",
        ensureRowContiguous: true)

    private static let packGateUpSB32Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_pack_gateup_sb32",
        inputNames: ["w", "scales", "biases"],
        outputNames: ["panel"],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            const uint r = threadgroup_position_in_grid.y;
            const uint e = threadgroup_position_in_grid.z;
            const size_t gRow = size_t(e) * 1024u + r;
            const size_t uRow = gRow + 512u;
            const device ushort* sp = (const device ushort*)scales;
            const device ushort* bp = (const device ushort*)biases;
            device uint* dst = panel + (size_t(e) * 512u + r) * 576u;
            const uint gsb = uint(sp[gRow * 32u + lane]) | (uint(bp[gRow * 32u + lane]) << 16);
            const uint usb = uint(sp[uRow * 32u + lane]) | (uint(bp[uRow * 32u + lane]) << 16);
            *(device packed_uint2*)(dst + lane * 2u) = packed_uint2(gsb, usb);
            const device uint* gw = w + gRow * 256u + lane * 2u;
            const device uint* uw = w + uRow * 256u + lane * 2u;
            _Pragma("unroll")
            for (uint ks = 0u; ks < 4u; ++ks) {
              const uint2 g2 = uint2(*(const device packed_uint2*)(gw + ks * 64u));
              const uint2 u2 = uint2(*(const device packed_uint2*)(uw + ks * 64u));
              *(device packed_uint4*)(dst + 64u + ks * 128u + lane * 4u) = packed_uint4(g2.x, g2.y, u2.x, u2.y);
            }
            """,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let packDownSB16Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_pack_down_sb16",
        inputNames: ["w", "scales", "biases", "eLo_arr"],
        outputNames: ["panel", "esc_table", "stats"],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            const uint tile = threadgroup_position_in_grid.y;
            const uint e = threadgroup_position_in_grid.z;
            const int eLo = eLo_arr[0];
            const size_t baseRow = size_t(e) * 2048u + size_t(tile) * 4u;
            const device ushort* sp = (const device ushort*)scales;
            const device ushort* bp = (const device ushort*)biases;
            const uint sr = lane >> 3, sg = lane & 7u;
            const size_t q = (baseRow + sr) * 8u + sg;
            const ushort code = qwen4_sb16_encode(sp[q], bp[q], eLo, e, esc_table, (device atomic_uint*)stats);
            device uint* dst = panel + (size_t(e) * 512u + tile) * 272u;
            ((device ushort*)dst)[lane] = code;
            const uint2 w0 = uint2(*(const device packed_uint2*)(w + (baseRow + 0u) * 64u + lane * 2u));
            const uint2 w1 = uint2(*(const device packed_uint2*)(w + (baseRow + 1u) * 64u + lane * 2u));
            const uint2 w2 = uint2(*(const device packed_uint2*)(w + (baseRow + 2u) * 64u + lane * 2u));
            const uint2 w3 = uint2(*(const device packed_uint2*)(w + (baseRow + 3u) * 64u + lane * 2u));
            *(device packed_uint4*)(dst + 16u + lane * 4u) = packed_uint4(w0.x, w0.y, w1.x, w1.y);
            *(device packed_uint4*)(dst + 144u + lane * 4u) = packed_uint4(w2.x, w2.y, w3.x, w3.y);
            """,
        header: "using namespace metal;\n" + sb16Header + "\n",
        ensureRowContiguous: true)

    private static let packDownSB32Kernel = MLXFast.metalKernel(
        name: "qwen4_moe_pack_down_sb32",
        inputNames: ["w", "scales", "biases"],
        outputNames: ["panel"],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            const uint tile = threadgroup_position_in_grid.y;
            const uint e = threadgroup_position_in_grid.z;
            const size_t baseRow = size_t(e) * 2048u + size_t(tile) * 4u;
            const device ushort* sp = (const device ushort*)scales;
            const device ushort* bp = (const device ushort*)biases;
            const uint sr = lane >> 3, sg = lane & 7u;
            const size_t q = (baseRow + sr) * 8u + sg;
            device uint* dst = panel + (size_t(e) * 512u + tile) * 288u;
            dst[lane] = uint(sp[q]) | (uint(bp[q]) << 16);
            const uint2 w0 = uint2(*(const device packed_uint2*)(w + (baseRow + 0u) * 64u + lane * 2u));
            const uint2 w1 = uint2(*(const device packed_uint2*)(w + (baseRow + 1u) * 64u + lane * 2u));
            const uint2 w2 = uint2(*(const device packed_uint2*)(w + (baseRow + 2u) * 64u + lane * 2u));
            const uint2 w3 = uint2(*(const device packed_uint2*)(w + (baseRow + 3u) * 64u + lane * 2u));
            *(device packed_uint4*)(dst + 32u + lane * 4u) = packed_uint4(w0.x, w0.y, w1.x, w1.y);
            *(device packed_uint4*)(dst + 160u + lane * 4u) = packed_uint4(w2.x, w2.y, w3.x, w3.y);
            """,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let sharedEightSource = """
        if (tile < 128u) {
          const uint out_row = tile * 4u + sg;
          const device uint8_t* g8 = (const device uint8_t*)w_g + size_t(out_row) * 2048u + size_t(lane) * 8u;
          const device uint8_t* u8 = (const device uint8_t*)w_u + size_t(out_row) * 2048u + size_t(lane) * 8u;
          const int gi = int(out_row) * 16 + int(lane >> 4);
          float gate[8] = {}; float up[8] = {};
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 256) {
            const int q = gi + (k >> 7);
            const uint2 gw = uint2(*(const device packed_uint2*)(g8 + k));
            const uint2 uw = uint2(*(const device packed_uint2*)(u8 + k));
            const half4 glo = half4(as_type<uchar4>(gw.x)), ghi = half4(as_type<uchar4>(gw.y));
            const half4 ulo = half4(as_type<uchar4>(uw.x)), uhi = half4(as_type<uchar4>(uw.y));
            const float gs = float(s_g[q]), gb = float(b_g[q]), us = float(s_u[q]), ub = float(b_u[q]);
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
              step_shared8_1row<T>(
                  (t < 4 ? x : x2) + size_t(t & 3) * 2048u + size_t(k) + size_t(lane) * 8u,
                  glo, ghi, ulo, uhi, gs, gb, us, ub, gate[t], up[t]);
            }
          }
          float flat[16] = {};
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < 8; ++t) { flat[t] = gate[t]; flat[8 + t] = up[t]; }
          const float s = qwen4_lane_sum<16>(flat, lane);
          const float uv_f = simd_shuffle_down(s, ushort(8));
          if (lane < 8u) {
            const T gv = T(s), uv = T(uv_f);
            y[size_t(lane) * 512u + out_row] = (gv * Qwen4SharedSigmoid()(gv)) * uv;
          }
        } else {
          if (sg != 0u) { return; }
          float acc[8] = {};
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 128) {
            const uint word = w_l[(k >> 2) + int(lane)];
            const int q = (k >> 6) + int(lane >> 4);
            const float sc = float(s_l[q]), bs = float(b_l[q]);
            const half4 w4 = half4(as_type<uchar4>(word));
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
              const device T* xp = (t < 4 ? x : x2) + size_t(t & 3) * 2048u + size_t(k) + size_t(lane) * 4u;
              const float4 vx = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)xp)));
              float sum = 0.0f; sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
              float accum = 0.0f;
              accum += vx[0] * float(w4[0]); accum += vx[1] * float(w4[1]);
              accum += vx[2] * float(w4[2]); accum += vx[3] * float(w4[3]);
              acc[t] += sc * accum + sum * bs;
            }
          }
          const float val = qwen4_lane_sum<8>(acc, lane);
          if (lane < 8u) { yl[lane] = T(val); }
        }
        """

    private static let wideRouteKernel = MLXFast.metalKernel(
        name: "qwen4_wide_group_routes_panel",
        inputNames: ["logits"],
        outputNames: ["ids_out", "scores_out", "jobs", "slots", "job_count"],
        source: """
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint tid = sg * 32u + lane;
            threadgroup uint tg_ids[256], bases[8];
            threadgroup atomic_uint masks[256];
            threadgroup uchar ranks[256 * 32];
            atomic_store_explicit(&masks[tid], 0u, memory_order_relaxed);
            #pragma clang loop unroll(disable)
            for (uint b_idx = sg; b_idx < 32u; b_idx += 8u) {
              \(Qwen4ExpExpertFront.dedupRouteSoftmax(inExpr: "logits + b_idx * 256u"))
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint expert = tg_ids[tid], tok = tid >> 3;
            ranks[expert * 32u + tok] = uchar(tid & 7u);
            atomic_fetch_or_explicit(&masks[expert], 1u << tok, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint mask = atomic_load_explicit(&masks[tid], memory_order_relaxed);
            const uint packets = (popcount(mask) + 3u) >> 2;
            const uint offset = simd_prefix_exclusive_sum(packets);
            if (lane == 31u) bases[sg] = offset + packets;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
              const uint size = lane < 8u ? bases[lane] : 0u;
              const uint start = simd_prefix_exclusive_sum(size);
              if (lane < 8u) bases[lane] = start;
              if (lane == 8u) job_count[0] = start;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint dst = bases[sg] + offset;
            while (mask != 0u) {
              uint packed_slots = 0u, cnt = 0u;
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < 4u; ++j) {
                if (mask != 0u) {
                  const uint t = ctz(mask);
                  const uint slot = t * 8u + uint(ranks[tid * 32u + t]);
                  packed_slots |= slot << (8u * j);
                  mask &= mask - 1u;
                  cnt++;
                }
              }
              jobs[dst] = (tid << 8) | cnt;
              slots[dst++] = packed_slots;
            }
            """,
        header: "using namespace metal;\n", ensureRowContiguous: true)

    // MARK: - Paired W=8 Front (1-stream SB16/SB32 gate_up panel)

    private static let pairedFrontPanelKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_paired_dedup_panel",
        inputNames: [
            "x", "x2",
            "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "panel", "esc_table", "eLo_arr",
            "u_info", "u_ranks", "u_count",
        ],
        outputNames: ["y", "yl", "yr"],
        source: """
            const uint tile = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (tile < 129u) {
              \(sharedEightSource)
              return;
            }
            const uint t_idx = tile - 129u, u = t_idx >> 7;
            if (u >= u_count[0]) { return; }
            const uint out_row = (t_idx & 127u) * 4u + sg;
            const uint info = u_info[u], eid = info & 0xFFu;
            uint rem = (info >> 8u) & 0xFFu;
            const uint ranks = u_ranks[u];
            constexpr uint ROW_STRIDE = (SB_MODE == 2) ? 576u : 544u;
            constexpr uint W_OFF = (SB_MODE == 2) ? 64u : 32u;
            const device uint* row_p = panel + (size_t(eid) * 512u + out_row) * ROW_STRIDE;
            uint my_gsb, my_usb;
            if (SB_MODE == 2) {
              const uint2 sb = uint2(*(const device packed_uint2*)(row_p + lane * 2u));
              my_gsb = sb.x; my_usb = sb.y;
            } else {
              const int eLo = eLo_arr[0];
              const uint code = row_p[lane];
              my_gsb = qwen4_sb16_decode<SB_MODE == 1>(ushort(code & 0xFFFFu), eLo, eid, esc_table);
              my_usb = qwen4_sb16_decode<SB_MODE == 1>(ushort(code >> 16), eLo, eid, esc_table);
            }
            const device uint* wp = row_p + W_OFF + lane * 4u;
            while (rem != 0u) {
              uint pack_t = 0u, cnt = 0u;
              _Pragma("clang loop unroll(full)")
              for (uint i = 0; i < 4u; ++i) {
                if (rem != 0u) { pack_t |= (ctz(rem) << (i * 4u)); rem &= rem - 1u; cnt += 1u; }
              }
              float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
              #pragma clang loop unroll(disable)
              for (int ks = 0; ks < 4; ++ks) {
                const uint4 w4 = uint4(*(const device packed_uint4*)(wp + ks * 128));
                const uint2 gw = uint2(w4.x, w4.y), uw = uint2(w4.z, w4.w);
                const ushort grp = ushort(ks * 8 + int(lane >> 2));
                const uint gsb = simd_shuffle(my_gsb, grp);
                const uint usb = simd_shuffle(my_usb, grp);
                const T gs = as_type<T>(ushort(gsb & 0xFFFFu)), gb = as_type<T>(ushort(gsb >> 16));
                const T us = as_type<T>(ushort(usb & 0xFFFFu)), ub = as_type<T>(ushort(usb >> 16));
                const size_t xl = size_t(ks) * 512u + size_t(lane) * 16u;
                const uint t0 = pack_t & 7u;
                step_routed4_1row<T>((t0 < 4u ? x : x2) + size_t(t0 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g0, u0);
                if (cnt > 1u) { const uint t1 = (pack_t >> 4u) & 7u; step_routed4_1row<T>((t1 < 4u ? x : x2) + size_t(t1 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g1, u1); }
                if (cnt > 2u) { const uint t2 = (pack_t >> 8u) & 7u; step_routed4_1row<T>((t2 < 4u ? x : x2) + size_t(t2 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g2, u2); }
                if (cnt > 3u) { const uint t3 = (pack_t >> 12u) & 7u; step_routed4_1row<T>((t3 < 4u ? x : x2) + size_t(t3 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g3, u3); }
              }
              float flat[8] = {g0, g1, g2, g3, u0, u1, u2, u3};
              const float s8 = qwen4_lane_sum<8>(flat, lane);
              const float u8v = simd_shuffle_down(s8, ushort(4));
              if (lane < cnt) {
                const uint ti = (pack_t >> (lane * 4u)) & 7u;
                const uint slot = ti * 8u + ((ranks >> (4u * ti)) & 0xFu);
                const T gv = T(s8), uv = T(u8v);
                yr[size_t(slot) * 512u + out_row] = (gv * Qwen4SharedSigmoid()(gv)) * uv;
              }
            }
            """,
        header: Qwen4ExpExpertFront.dedupFrontHeader + "\n" + sb16Header + "\n",
        ensureRowContiguous: true)

    // MARK: - Wide W=32 Grouped Front (1-stream SB16/SB32 gate_up panel)

    private static let wideFrontPanelKernel = MLXFast.metalKernel(
        name: "qwen4_wide_group_front_panel",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "panel", "esc_table", "eLo_arr",
            "jobs", "slots", "job_count",
        ],
        outputNames: ["y", "yl", "yr"],
        source: """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            if (z < 4u * 129u) {
              const uint tile = z >> 2, first = (z & 3u) * 8u;
              const device T* x2 = x + (first + 4u) * 2048u;
              x += first * 2048u;
              y += first * 512u;
              yl += first;
              \(sharedEightSource)
              return;
            }
            const uint idx = z - 4u * 129u, job = idx >> 7;
            if (job >= job_count[0]) return;
            const uint info = jobs[job], eid = info >> 8, cnt = info & 255u, packed_slots = slots[job];
            const uint row = (idx & 127u) * 4u + sg;
            constexpr uint ROW_STRIDE = (SB_MODE == 2) ? 576u : 544u;
            constexpr uint W_OFF = (SB_MODE == 2) ? 64u : 32u;
            const device uint* row_p = panel + (size_t(eid) * 512u + row) * ROW_STRIDE;
            uint my_gsb, my_usb;
            if (SB_MODE == 2) {
              const uint2 sb = uint2(*(const device packed_uint2*)(row_p + lane * 2u));
              my_gsb = sb.x; my_usb = sb.y;
            } else {
              const int eLo = eLo_arr[0];
              const uint code = row_p[lane];
              my_gsb = qwen4_sb16_decode<SB_MODE == 1>(ushort(code & 0xFFFFu), eLo, eid, esc_table);
              my_usb = qwen4_sb16_decode<SB_MODE == 1>(ushort(code >> 16), eLo, eid, esc_table);
            }
            const device uint* wp = row_p + W_OFF + lane * 4u;
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int ks = 0; ks < 4; ++ks) {
              const uint4 w4 = uint4(*(const device packed_uint4*)(wp + ks * 128));
              const uint2 gw = uint2(w4.x, w4.y), uw = uint2(w4.z, w4.w);
              const ushort grp = ushort(ks * 8 + int(lane >> 2));
              const uint gsb = simd_shuffle(my_gsb, grp);
              const uint usb = simd_shuffle(my_usb, grp);
              const T gs = as_type<T>(ushort(gsb & 0xFFFFu)), gb = as_type<T>(ushort(gsb >> 16));
              const T us = as_type<T>(ushort(usb & 0xFFFFu)), ub = as_type<T>(ushort(usb >> 16));
              const size_t xl = size_t(ks) * 512u + size_t(lane) * 16u;
              const uint t0 = (packed_slots >> 3u) & 31u;
              step_routed4_1row<T>(x + size_t(t0) * 2048u + xl, gw, uw, gs, gb, us, ub, g0, u0);
              if (cnt > 1u) { const uint t1 = (packed_slots >> 11u) & 31u; step_routed4_1row<T>(x + size_t(t1) * 2048u + xl, gw, uw, gs, gb, us, ub, g1, u1); }
              if (cnt > 2u) { const uint t2 = (packed_slots >> 19u) & 31u; step_routed4_1row<T>(x + size_t(t2) * 2048u + xl, gw, uw, gs, gb, us, ub, g2, u2); }
              if (cnt > 3u) { const uint t3 = (packed_slots >> 27u) & 31u; step_routed4_1row<T>(x + size_t(t3) * 2048u + xl, gw, uw, gs, gb, us, ub, g3, u3); }
            }
            float flat[8] = {g0, g1, g2, g3, u0, u1, u2, u3};
            const float sum = qwen4_lane_sum<8>(flat, lane);
            const float up_sum = simd_shuffle_down(sum, ushort(4));
            if (lane < cnt) {
              const uint slot = (packed_slots >> (lane * 8u)) & 255u;
              const T gv = T(sum), uv = T(up_sum);
              yr[size_t(slot) * 512u + row] = (gv * Qwen4SharedSigmoid()(gv)) * uv;
            }
            """,
        header: Qwen4ExpExpertFront.dedupFrontHeader + "\n" + sb16Header + "\n",
        ensureRowContiguous: true)

    // MARK: - Tail Helpers & Kernels (W=2..4, W=8, W=32)

    private static let tailPanelHelper = """
        template <typename T, int SB_MODE, typename EscPtr>
        inline void tail_panel_load_4row(
            const device uint* panel, uint eid, uint tile, int eLo, EscPtr esc_table,
            uint lane, thread uint2 (&w)[4], thread uint (&sb)[4])
        {
          constexpr uint TILE_STRIDE = (SB_MODE == 2) ? 288u : 272u;
          constexpr uint W_OFF = (SB_MODE == 2) ? 32u : 16u;
          const device uint* tp = panel + (size_t(eid) * 512u + tile) * TILE_STRIDE;
          uint my_sb;
          if (SB_MODE == 2) {
            my_sb = tp[lane];
          } else {
            my_sb = qwen4_sb16_decode<SB_MODE == 1>(((const device ushort*)tp)[lane], eLo, eid, esc_table);
          }
          const uint4 w01 = uint4(*(const device packed_uint4*)(tp + W_OFF + lane * 4u));
          const uint4 w23 = uint4(*(const device packed_uint4*)(tp + W_OFF + 128u + lane * 4u));
          w[0] = uint2(w01.x, w01.y); w[1] = uint2(w01.z, w01.w);
          w[2] = uint2(w23.x, w23.y); w[3] = uint2(w23.z, w23.w);
          const uint grp = lane >> 2;
          sb[0] = simd_shuffle(my_sb, ushort(grp));
          sb[1] = simd_shuffle(my_sb, ushort(8u + grp));
          sb[2] = simd_shuffle(my_sb, ushort(16u + grp));
          sb[3] = simd_shuffle(my_sb, ushort(24u + grp));
        }

        template <typename T, int SB_MODE, typename EscPtr>
        inline T tail_panel_down_4row(
            const device T* x, const device uint* panel, uint eid, uint tile,
            int eLo, EscPtr esc_table, uint lane)
        {
          uint2 w[4]; uint sb[4];
          tail_panel_load_4row<T, SB_MODE>(panel, eid, tile, eLo, esc_table, lane, w, sb);
          float xv[16];
          const float sum = \(Qwen4ExpExpertTail.tailVecEnabled ? "tail_load_vector" : "dedup_qmv_load_vector")<T, 16, 4>(x + lane * 16u, xv);
          float acc[4];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) acc[r] = tail_sb4_dot<T>(w[r], sb[r], xv, sum);
          return T(qwen4_lane_sum<4>(acc, lane));
        }
        """

    private static let tailPanelHeader =
        Qwen4ExpExpertTail.downLaneSBHeader + "\n" + sb16Header + "\n" + tailPanelHelper + "\n"

    private static let sharedDownDotExpr = Qwen4ExpExpertTail.tailVecEnabled
        ? "acc[r] += tail_qdot8(w0[r], xv0, float(s0[r]), float(b0[r]), sum0); acc[r] += tail_qdot8(w1[r], xv1, float(s1[r]), float(b1[r]), sum1);"
        : "acc[r] += dedup_qmv_qdot_bytes<8, 8>((const thread uint8_t*)&w0[r], xv0, float(s0[r]), float(b0[r]), sum0); acc[r] += dedup_qmv_qdot_bytes<8, 8>((const thread uint8_t*)&w1[r], xv1, float(s1[r]), float(b1[r]), sum1);"

    private static let loadVecFn = Qwen4ExpExpertTail.tailVecEnabled
        ? "tail_load_vector" : "dedup_qmv_load_vector"

    // Paired W=8 balanced4 tail (2 output windows y, y2)
    private static let pairedTailBalanced4PanelKernel = MLXFast.metalKernel(
        name: "qwen4_tail_paired_balanced4_panel",
        inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "panel", "esc_table", "eLo_arr", "scores", "gate"],
        outputNames: ["y", "y2"],
        source: """
            const uint t = threadgroup_position_in_grid.y;
            const uint tile = threadgroup_position_in_grid.z;
            const uint n = tile * R;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup T products[8 * R];
            T value;
            if (sg < 8) {
              const uint slot = t * 8 + sg;
              const int eLo = (SB_MODE == 2) ? 0 : eLo_arr[0];
              value = tail_panel_down_4row<T, SB_MODE>(
                  xr + slot * 512, panel, idx[slot], tile, eLo, esc_table, lane);
              if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
            } else {
              value = tail_down_lane<T, 8, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= 8 && lane < 2) {
              const uint channel = 2 * (sg - 8) + lane;
              T acc = T(0.0f);
              #pragma unroll
              for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
              const T s = DedupSharedSigmoid()(gate[t]);
              const T weighted = s * value;
              (t < 4 ? y : y2)[(t & 3) * N + n + channel] = acc + weighted;
            }
            """,
        header: tailPanelHeader, ensureRowContiguous: true)

    // Flat balanced4 tail for BOTH single-window (W=2..4) AND wide (W=32)
    private static let flatTailBalanced4PanelKernel = MLXFast.metalKernel(
        name: "qwen4_tail_flat_balanced4_panel",
        inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "panel", "esc_table", "eLo_arr", "scores", "gate"],
        outputNames: ["y"],
        source: """
            const uint t = threadgroup_position_in_grid.y;
            const uint tile = threadgroup_position_in_grid.z;
            const uint n = tile * R;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup T products[8 * R];
            T value;
            if (sg < 8) {
              const uint slot = t * 8 + sg;
              const int eLo = (SB_MODE == 2) ? 0 : eLo_arr[0];
              value = tail_panel_down_4row<T, SB_MODE>(
                  xr + slot * 512, panel, idx[slot], tile, eLo, esc_table, lane);
              if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
            } else {
              value = tail_down_lane<T, 8, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= 8 && lane < 2) {
              const uint channel = 2 * (sg - 8) + lane;
              T acc = T(0.0f);
              #pragma unroll
              for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
              const T s = DedupSharedSigmoid()(gate[t]);
              const T weighted = s * value;
              y[t * N + n + channel] = acc + weighted;
            }
            """,
        header: tailPanelHeader, ensureRowContiguous: true)

    // Paired W=8 TGP-Dedup tail (576 B TGP, 64 -> ~38 routed, 8 -> 1 shared)
    private static let pairedTailTGPDedupPanelKernel = MLXFast.metalKernel(
        name: "qwen4_tail_paired_tgpdedup_panel",
        inputNames: [
            "xs", "w_s", "s_s", "b_s", "xr", "panel", "esc_table", "eLo_arr",
            "u_info", "u_ranks", "u_count", "scores", "gate",
        ],
        outputNames: ["y", "y2"],
        source: """
            const uint tile = threadgroup_position_in_grid.z;
            const uint n = tile * 4u;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup T slot_val[64 * 4];
            threadgroup T shared_val[8 * 4];
            if (sg < 8u) {
              const uint uc = u_count[0];
              const int eLo = (SB_MODE == 2) ? 0 : eLo_arr[0];
              for (uint u = sg; u < uc; u += 8u) {
                const uint info = u_info[u];
                const uint eid = info & 0xFFu;
                uint rem = (info >> 8u) & 0xFFu;
                const uint ranks = u_ranks[u];
                uint2 w[4]; uint sb[4];
                tail_panel_load_4row<T, SB_MODE>(panel, eid, tile, eLo, esc_table, lane, w, sb);
                while (rem != 0u) {
                  const uint ti = ctz(rem);
                  rem &= rem - 1u;
                  const uint rnk = (ranks >> (4u * ti)) & 0xFu;
                  const uint slot = ti * 8u + rnk;
                  float xv[16];
                  const float sum = \(loadVecFn)<T, 16, 4>(
                      xr + size_t(slot) * 512u + size_t(lane) * 16u, xv);
                  float acc[4];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 4; ++r) acc[r] = tail_sb4_dot<T>(w[r], sb[r], xv, sum);
                  const T v = T(qwen4_lane_sum<4>(acc, lane));
                  if (lane < 4u) slot_val[slot * 4u + lane] = T(float(v) * float(scores[slot]));
                }
              }
            } else {
              const uint r_base = n + 2u * (sg - 8u);
              uint2 w0[2], w1[2]; T s0[2], b0[2], s1[2], b1[2];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 2u; ++r) {
                const uint p0 = (r_base + r) * 128u + lane * 2u;
                const uint g0 = (r_base + r) * 4u + (lane >> 4);
                w0[r] = uint2(*(const device packed_uint2*)(w_s + p0));
                s0[r] = s_s[g0]; b0[r] = b_s[g0];
                w1[r] = uint2(*(const device packed_uint2*)(w_s + p0 + 64u));
                s1[r] = s_s[g0 + 2u]; b1[r] = b_s[g0 + 2u];
              }
              #pragma clang loop unroll(disable)
              for (uint t = 0u; t < 8u; ++t) {
                float xv0[8], xv1[8];
                const device T* xp = xs + size_t(t) * 512u;
                const float sum0 = \(loadVecFn)<T, 8, 8>(xp + lane * 8u, xv0);
                const float sum1 = \(loadVecFn)<T, 8, 8>(xp + 256u + lane * 8u, xv1);
                float acc[2] = {0.0f, 0.0f};
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < 2u; ++r) { \(sharedDownDotExpr) }
                const T v = T(qwen4_lane_sum<2>(acc, lane));
                if (lane < 2u) shared_val[t * 4u + 2u * (sg - 8u) + lane] = v;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 8u && lane < 4u) {
              const uint t = sg;
              T acc = T(0.0f);
              #pragma unroll
              for (uint k = 0u; k < 8u; ++k) acc = T(float(acc) + float(slot_val[(t * 8u + k) * 4u + lane]));
              const T s = DedupSharedSigmoid()(gate[t]);
              const T weighted = s * shared_val[t * 4u + lane];
              (t < 4u ? y : y2)[(t & 3u) * N + n + lane] = acc + weighted;
            }
            """,
        header: tailPanelHeader, ensureRowContiguous: true)

    // Wide W=32 Grouped TGP-Dedup tail (2,304 B TGP, 256 -> ~110 routed, 32 -> 1 shared)
    private static let wideTailTGPDedupPanelKernel = MLXFast.metalKernel(
        name: "qwen4_tail_wide_tgpdedup_panel",
        inputNames: [
            "xs", "w_s", "s_s", "b_s", "xr", "panel", "esc_table", "eLo_arr",
            "jobs", "slots", "job_count", "scores", "gate",
        ],
        outputNames: ["y"],
        source: """
            const uint tile = threadgroup_position_in_grid.z;
            const uint n = tile * 4u;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup T slot_val[256 * 4];
            threadgroup T shared_val[32 * 4];
            if (sg < 8u) {
              const uint jc = job_count[0];
              const int eLo = (SB_MODE == 2) ? 0 : eLo_arr[0];
              for (uint j = sg; j < jc; j += 8u) {
                const uint info = jobs[j];
                const uint eid = info >> 8;
                const uint cnt = info & 255u;
                const uint packed_slots = slots[j];
                uint2 w[4]; uint sb[4];
                tail_panel_load_4row<T, SB_MODE>(panel, eid, tile, eLo, esc_table, lane, w, sb);
                for (uint i = 0u; i < cnt; ++i) {
                  const uint slot = (packed_slots >> (8u * i)) & 255u;
                  float xv[16];
                  const float sum = \(loadVecFn)<T, 16, 4>(
                      xr + size_t(slot) * 512u + size_t(lane) * 16u, xv);
                  float acc[4];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < 4; ++r) acc[r] = tail_sb4_dot<T>(w[r], sb[r], xv, sum);
                  const T v = T(qwen4_lane_sum<4>(acc, lane));
                  if (lane < 4u) slot_val[slot * 4u + lane] = T(float(v) * float(scores[slot]));
                }
              }
            } else {
              const uint r_base = n + 2u * (sg - 8u);
              uint2 w0[2], w1[2]; T s0[2], b0[2], s1[2], b1[2];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 2u; ++r) {
                const uint p0 = (r_base + r) * 128u + lane * 2u;
                const uint g0 = (r_base + r) * 4u + (lane >> 4);
                w0[r] = uint2(*(const device packed_uint2*)(w_s + p0));
                s0[r] = s_s[g0]; b0[r] = b_s[g0];
                w1[r] = uint2(*(const device packed_uint2*)(w_s + p0 + 64u));
                s1[r] = s_s[g0 + 2u]; b1[r] = b_s[g0 + 2u];
              }
              #pragma clang loop unroll(disable)
              for (uint t = 0u; t < 32u; ++t) {
                float xv0[8], xv1[8];
                const device T* xp = xs + size_t(t) * 512u;
                const float sum0 = \(loadVecFn)<T, 8, 8>(xp + lane * 8u, xv0);
                const float sum1 = \(loadVecFn)<T, 8, 8>(xp + 256u + lane * 8u, xv1);
                float acc[2] = {0.0f, 0.0f};
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < 2u; ++r) { \(sharedDownDotExpr) }
                const T v = T(qwen4_lane_sum<2>(acc, lane));
                if (lane < 2u) shared_val[t * 4u + 2u * (sg - 8u) + lane] = v;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 8u && lane < 4u) {
              #pragma clang loop unroll(disable)
              for (uint pass = 0u; pass < 4u; ++pass) {
                const uint t = pass * 8u + sg;
                T acc = T(0.0f);
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) acc = T(float(acc) + float(slot_val[(t * 8u + k) * 4u + lane]));
                const T s = DedupSharedSigmoid()(gate[t]);
                const T weighted = s * shared_val[t * 4u + lane];
                y[t * N + n + lane] = acc + weighted;
              }
            }
            """,
        header: tailPanelHeader, ensureRowContiguous: true)
}
