// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// REG_FAST: the prompt expert GEMMs of windows the record serves with its
/// register kernel (`Qwen4ExpPrefillMoENax`, 4,096-row windows by the pins)
/// run that kernel's text with two changes: 32-row tiles (two accumulator
/// fragments a SIMD group instead of four, so more SIMD groups stay resident;
/// the route sort cuts experts past 32 rows into more tiles) and the next K
/// step's weight words, scale and bias loaded while this step computes. Each
/// output element keeps the same MMA chain over the same fragments in the same
/// K order, so the bits are the register kernel's. M5 Max bench, 512 tokens:
/// gate/up 795 -> 740 us, down 408 -> 387 us.
/// Load check: bit comparison against the record's register kernel on the
/// first MoE layer's banks (random, skewed and run-length boundary routes,
/// tiles split at 32 rows), then the usual first-use checks against the stock
/// graph (kinds `pfmoe-regfast ...`). Switch: `DARKBLOOM_QWEN4_PFMOE_REG_FAST`
/// (default on) -> `enabled`, read per window; preparation runs whatever it says.
enum Qwen4ExpPrefillMoERegFast {
    static let envFlag = "DARKBLOOM_QWEN4_PFMOE_REG_FAST"
    /// Read per window; a lab process may flip it after load.
    nonisolated(unsafe) static var enabled = Qwen4ExpPrefillMoE.flag(envFlag)
    /// Preparation only (nil: `enabled`).
    @TaskLocal static var prepareOverride: Bool?
    nonisolated(unsafe) private static var verified = false
    /// Tile-major launch order (the kernel's GX = 0 mapping): neighbouring
    /// threadgroups take neighbouring column blocks of one tile instead of the
    /// same column block of 32 tiles. Same threadgroups, same bits. M5 Max
    /// bench, gate/up at 512 tokens: 735 -> 710 us (random route), 728 -> 721
    /// (skewed). Read per window; checked at load whatever it says.
    /// `DARKBLOOM_QWEN4_PFMOE_REG_FAST_TILE_MAJOR`.
    nonisolated(unsafe) static var tileMajor = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_REG_FAST_TILE_MAJOR")
    nonisolated(unsafe) private static var tileMajorVerified = false
    static let tileRows = 32
    /// `DARKBLOOM_QWEN4_PFMOE_SPLIT_ROWS` (default on), read at first use.
    private static let splitRows = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_SPLIT_ROWS")

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-reg-fast] \(message)\n".utf8))
    }

    static func disable(_ reason: String) {
        verified = false
        log("off: \(reason)")
    }

    nonisolated(unsafe) static var gateUpEarlyXSelected = false
    nonisolated(unsafe) static var wideTokensSelected = false
    nonisolated(unsafe) static var vec4Selected = false
    nonisolated(unsafe) static var gateUpGridX = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_GRID8") ? 8 : 32
    nonisolated(unsafe) static var downGridX = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_GRID8") ? 8 : 32
    private static let gateUpEarlyXEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_REG_FAST_GATEUP_EX")
    private static let wideTokensEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_REG_FAST_1024")
    private static let vec4Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_VEC4_LOAD")
    private static let gridRaceEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_GRID_RACE")

    /// Whether a window of `tokens` tokens takes the fast kernel.
    static func applies(tokens: Int) -> Bool {
        guard prepareOverride ?? enabled, verified, Qwen4ExpPrefillMoENax.gemmEnabled else {
            return false
        }
        let schedule = Qwen4ExpPrefillMoENax.schedule(tokens: tokens)
        if schedule.tileRows == 64 && schedule.depthK == 128
            && Qwen4ExpPrefillMoENax.registersServe(rows: tokens * 8)
        {
            return true
        }
        return wideTokensEnabled && wideTokensSelected && tokens <= 2048
    }

    /// Launches walk eight tiles per column block, ahead of the tile-major
    /// order; off, the tile-major order serves (or 32 tiles without it).
    /// `DARKBLOOM_QWEN4_PFMOE_GRID8` (default on), read at first use.
    private static let gridX = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_GRID8") ? 8 : 32
    /// `DARKBLOOM_QWEN4_PFMOE_EARLY_X` (default on), read at first use.
    private static let earlyX = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_EARLY_X")

    private static let kernel = makeKernel(earlyX: false)
    /// The down projection's kernel: both halves of a step's activations are
    /// loaded before its weights are unpacked. nil: use `kernel`.
    private static let downKernel = splitRows && earlyX ? makeKernel(earlyX: true) : nil
    private static let vec4Kernel = makeKernel(earlyX: false, vec4: true)
    private static let vec4DownKernel = splitRows && earlyX ? makeKernel(earlyX: true, vec4: true) : nil

    // The record's register kernel text with kBM 32 and the weight prefetch.
    private static func makeKernel(earlyX: Bool, vec4: Bool = false) -> MLXFast.MLXFastKernel? {
        var header = Qwen4ExpPrefillMoENax.tileHeader(
            "qwen4_gqmm", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
        var edits: [(String, String)] = []
        if vec4 {
            edits.append((
                """
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < kWords; i++) {
                      raw[i] = p[i];
                    }
                """,
                """
                    static_assert(kWords == 8, "vec4 fetch expects 8 words");
                    if ((reinterpret_cast<ulong>(p) & 15ul) == 0ul) {
                      *(thread uint4*)(raw) = *(const device uint4*)(p);
                      *(thread uint4*)(raw + 4) = *(const device uint4*)(p + 4);
                    } else {
                      STEEL_PRAGMA_UNROLL
                      for (short i = 0; i < kWords; i++) {
                        raw[i] = p[i];
                      }
                    }
                """
            ))
        }
        edits += [
            (
                "    loader.fetch(kb);\n    float4 scale, bias;",
                """
                    // Step kb's weights were loaded during step kb - 1.
                    uint32_t cur[kWords];
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < kWords; i++) cur[i] = loader.raw[i];
                    const float cur_s = loader.s, cur_b = loader.b;
                    if (kb + 1 < K_it) loader.fetch(kb + 1);
                    float4 scale, bias;
                """
            ),
            (
                "scale[r] = simd_shuffle(loader.s, src);",
                "scale[r] = simd_shuffle(cur_s, src);"
            ),
            ("bias[r] = simd_shuffle(loader.b, src);", "bias[r] = simd_shuffle(cur_b, src);"),
            (
                "transpose_packs(uint2(loader.raw[p], loader.raw[p + 1]), lane);",
                "transpose_packs(uint2(cur[p], cur[p + 1]), lane);"
            ),
            (
                "  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);",
                "  loader.fetch(0);\n  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);"
            ),
        ]
        for (old, new) in edits {
            guard header.components(separatedBy: old).count == 2 else {
                log("kernel text changed, pattern not found once: off")
                return nil
            }
            header = header.replacingOccurrences(of: old, with: new)
        }
        // Optional third change: a tile's 16-row fragment count picks one of
        // two K loops up front instead of being tested inside every step. The
        // same MMA chain runs; a text mismatch keeps the kernel above.
        if splitRows {
            let split = [
                (
                    "auto k_step = [&](const threadgroup T* wb, const int kb) {",
                    """
                    auto k_step = [&](const threadgroup T* wb, const int kb, auto frags) {
                        constexpr short kF = decltype(frags)::value;
                    """
                ),
                (
                    "for (short i = 0; i < kTM; i++) {\n        if (i < m_frags) {",
                    "for (short i = 0; i < kF; i++) {\n        if (kF > 1 || i < m_frags) {"
                ),
                (
                    "  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);",
                    """
                      if (m_frags <= 1) {
                        for (int kb = 0; kb < K_it; kb++) {
                          k_step(Ws, kb, metal::integral_constant<short, 1>{});
                        }
                      } else for (int kb = 0; kb < K_it; kb++) {
                        k_step(Ws, kb, metal::integral_constant<short, kTM>{});
                    """
                ),
            ]
            if split.allSatisfy({ header.components(separatedBy: $0.0).count == 2 }) {
                for (old, new) in split {
                    header = header.replacingOccurrences(of: old, with: new)
                }
            } else {
                log("split: kernel text changed, pattern not found once: off")
                if earlyX { return nil }
            }
            if earlyX {
                let a = "          NAXTile<T, 1, 2> Atile;"
                let b = "          STEEL_PRAGMA_UNROLL\n          for (short kk = 0; kk < 2; kk++) {\n            BaseNAXFrag::mma("
                let c = "    float4 scale, bias;\n"
                guard [a, b, c].allSatisfy({ header.components(separatedBy: $0).count == 2 }),
                    let from = header.range(of: a), let to = header.range(of: b),
                    from.lowerBound < to.lowerBound
                else {
                    log("early activations: kernel text changed: off")
                    return nil
                }
                header.replaceSubrange(
                    from.lowerBound ..< to.lowerBound,
                    with: "          thread NAXTile<T, 1, 2>& Atile = Aall[kk1 / kSK][i];\n")
                header = header.replacingOccurrences(of: c, with: earlyLoads + c)
            }
        }
        return Qwen4ExpPrefillMoENax.build(
            name: "qwen4_pfmoe_nax_affine4_bm32_bk64_reg_pf" + (vec4 ? "_v4" : "") + (earlyX ? "_ex" : ""),
            source: Qwen4ExpPrefillMoENax.source, header: header)
    }

    private static let earlyLoads = """
            NAXTile<T, 1, 2> Aall[kBK / kSK][kF];
            STEEL_PRAGMA_UNROLL
            for (short q = 0; q < kBK / kSK; q++) {
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < kF; i++) {
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < 2; h++) {
                  const device T* xp = x + x_off[i][h] + kb * kBK + q * kSK;
                  const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                  const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
                  STEEL_PRAGMA_UNROLL
                  for (short c = 0; c < 4; c++) {
                    Aall[q][i].frag_at(0, 0)[h * 4 + c] = a0[c];
                    Aall[q][i].frag_at(0, 1)[h * 4 + c] = a1[c];
                  }
                }
              }
            }

        """

    static func supports(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, swiGLU: Bool
    ) -> Bool {
        guard kernel != nil, sorted.tileRows == tileRows, weight.ndim == 3,
            weight.dim(0) == 256, x.dtype == .bfloat16, x.size <= Int(UInt32.max),
            Qwen4ExpNAXGateUp.supports(
                x: x, ids: sorted.ids, rowMap: rowMap, weight: weight, scales: scales,
                biases: biases)
        else { return false }
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        return (swiGLU && rowMap != nil && n == 1024 && k == 2048)
            || (!swiGLU && rowMap == nil && n == 2048 && k == 512)
    }

    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, swiGLU: Bool,
        tileMajor major: Bool? = nil, earlyXOverride: Bool? = nil,
        vec4Override: Bool? = nil, gridXOverride: Int? = nil
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let gx: Int
        if let gridXOverride {
            gx = gridXOverride == 0 && tileMajorVerified ? 0 : (gridXOverride == 0 ? gridX : gridXOverride)
        } else if let major {
            gx = major ? 0 : gridX
        } else {
            gx = swiGLU ? gateUpGridX : downGridX
        }
        let grid =
            gx == 0
            ? (n / 64 * 32, sorted.maxTiles * 2, 1)
            : (gx * 32, ((sorted.maxTiles + gx - 1) / gx) * (n / 64) * 2, 1)
        let useEarlyX = earlyXOverride ?? (swiGLU ? (gateUpEarlyXEnabled && gateUpEarlyXSelected) : true)
        let useVec4 = vec4Override ?? (vec4Enabled && vec4Selected)
        let project: MLXFast.MLXFastKernel
        if useVec4 {
            project = (useEarlyX ? vec4DownKernel : nil) ?? vec4Kernel ?? (useEarlyX ? downKernel : nil) ?? kernel!
        } else {
            project = (useEarlyX ? downKernel : nil) ?? kernel!
        }
        return project(
            [
                x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount,
                MLXArray([Int32(n), Int32(k)]), rowMap ?? sorted.ids,
            ],
            template: [
                ("T", x.dtype), ("DB", false), ("ROW_MAP", rowMap != nil), ("EPI", swiGLU),
                ("GX", gx),
            ],
            grid: grid,
            threadGroup: (32, 2, 1),
            outputShapes: [[sorted.ids.size, 1, swiGLU ? n / 2 : n]], outputDTypes: [x.dtype])[0]
    }

    /// One expert projection of a window on 32-row tiles, checked on first use
    /// against `fallback`.
    static func project(
        _ kind: String, _ input: MLXArray, owned: Qwen4ExpPrefillMoE.Sorted?,
        rowMap: MLXArray?, bank: Qwen4ExpSparseMoePrefill.Bank, swiGLU: Bool, experts: Int,
        fallback: () -> MLXArray
    ) -> MLXArray {
        guard let owned,
            supports(
                x: input, sorted: owned, rowMap: rowMap, weight: bank.weight,
                scales: bank.scales, biases: bank.biases, swiGLU: swiGLU)
        else { return fallback() }
        return Qwen4ExpNAXGateUp.checked(
            "pfmoe-regfast \(kind) bm32", rows: owned.ids.size, experts: experts,
            kernel: {
                launch(
                    x: input, sorted: owned, rowMap: rowMap, weight: bank.weight,
                    scales: bank.scales, biases: bank.biases, swiGLU: swiGLU)
            },
            stock: fallback)
    }

    /// The load-time bit check against the record's register kernel; true when
    /// the fast kernel may serve.
    static func prepare(block: Qwen35SparseMoeBlock) -> Bool {
        verified = false
        guard kernel != nil, Qwen4ExpPrefillMoENax.gemmEnabled,
            let banks = Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP)
        else {
            log("off: kernel, owned GEMMs or 4-bit banks unavailable")
            return false
        }
        let start = DispatchTime.now().uptimeNanoseconds
        var state: UInt64 = 0x2F6B_1D3A_94C7_5E01
        func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 33
        }
        func bf16(_ shape: [Int]) -> MLXArray {
            let n = shape.reduce(1, *)
            let values: [Float] = (0 ..< n).map { _ in Float(Int(next() % 2001) - 1000) / 500 }
            return MLXArray(values).reshaped(shape).asType(.bfloat16)
        }
        // Eight distinct experts a token; `hot` of them from experts 0 ..< 8.
        func route(_ tokens: Int, hot: Bool) -> [UInt32] {
            var ids = [UInt32]()
            for _ in 0 ..< tokens {
                var chosen = [UInt32]()
                let hotCount = hot ? Int(next() % 5) : 0
                while chosen.count < 8 {
                    let e =
                        chosen.count < hotCount
                        ? UInt32(next() % 8) : UInt32(8 + next() % 248)
                    if !chosen.contains(e) { chosen.append(e) }
                }
                ids += chosen
            }
            return ids
        }
        // Expert run lengths 1, 15, 16, 17, 31, 32, 33, 63, 64, 65 over 128 tokens.
        func boundaryRoute() -> [UInt32] {
            var rows = [[UInt32]](repeating: [], count: 128)
            var nextExpert: UInt32 = 0
            for (len, from) in [
                (1, 0), (15, 0), (16, 0), (17, 0), (31, 0), (32, 0), (33, 0), (63, 33), (64, 33),
                (65, 33),
            ] {
                for t in from ..< from + len { rows[t].append(nextExpert) }
                nextExpert += 1
            }
            var filler: UInt32 = 32
            for t in 0 ..< 128 {
                while rows[t].count < 8 {
                    if !rows[t].contains(filler) { rows[t].append(filler) }
                    filler = filler >= 255 ? 32 : filler + 1
                }
            }
            return rows.flatMap { $0 }
        }
        let routes: [(String, Int, [UInt32])] = [
            ("random", 512, route(512, hot: false)), ("skewed", 512, route(512, hot: true)),
            ("boundary", 128, boundaryRoute()),
        ]
        var lines = [String]()
        var tileMajorOK = true
        let ok: Bool =
            (try? withError { error -> Bool in
                for (name, tokens, ids) in routes {
                    let flat = MLXArray(ids)
                    func reference() -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray) {
                        let order = argSort(flat)
                        return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                    }
                    guard
                        let s64 = Qwen4ExpPrefillMoE.sort(
                            flat: flat, tileRows: 64, reference: reference),
                        let s32 = Qwen4ExpPrefillMoE.sort(
                            flat: flat, tileRows: tileRows, reference: reference)
                    else {
                        lines.append("\(name): route sort unavailable")
                        return false
                    }
                    let xGateUp = bf16([tokens, 2048])
                    let xDown = bf16([tokens * 8, 512])
                    for gateUp in [true, false] {
                        let bank = gateUp ? banks.gateUp : banks.down
                        let x = gateUp ? xGateUp : xDown
                        guard
                            supports(
                                x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                                swiGLU: gateUp)
                        else {
                            lines.append("\(name) \(gateUp ? "gateup" : "down"): unsupported")
                            return false
                        }
                        let want = Qwen4ExpPrefillMoENax.launchRegisters(
                            x: x, sorted: s64, rowMap: gateUp ? s64.rowMap : nil,
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            swiGLU: gateUp)
                        let got = launch(
                            x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            swiGLU: gateUp, tileMajor: false)
                        let byTile = launch(
                            x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            swiGLU: gateUp, tileMajor: true)
                        try error.check()
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        try checkedEval(want, got, byTile, s64.ids, s32.ids)
                        let same =
                            Qwen4ExpPrefillMoE.sameBits(s64.ids, s32.ids)
                            && Qwen4ExpPrefillMoE.sameBits(want, got)
                        if !Qwen4ExpPrefillMoE.sameBits(want, byTile) {
                            tileMajorOK = false
                            lines.append("\(name) \(gateUp ? "gateup" : "down") tile-major: DIFFERENT")
                        }
                        lines.append(
                            "\(name) \(gateUp ? "gateup" : "down") \(got.shape): "
                                + (same ? "same" : "DIFFERENT"))
                        if !same { return false }
                    }
                }
                return true
            }) ?? false
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        verified = ok
        tileMajorVerified = ok && tileMajorOK
        var gateUpExWon = false
        var wide1024Won = false
        if ok, gateUpEarlyXEnabled, downKernel != nil {
            gateUpExWon = (try? withError { fault -> Bool in
                let flat = MLXArray(route(512, hot: false))
                func reference() -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray) {
                    let order = argSort(flat)
                    return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                }
                guard let s32 = Qwen4ExpPrefillMoE.sort(flat: flat, tileRows: tileRows, reference: reference)
                else { return false }
                let probes = (0 ..< 3).map { _ in bf16([512, 2048]) }
                for x in probes {
                    let ref = launch(
                        x: x, sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        earlyXOverride: false)
                    let cand = launch(
                        x: x, sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        earlyXOverride: true)
                    try fault.check()
                    try checkedEval(ref, cand)
                    guard Qwen4ExpPrefillMoE.sameBits(ref, cand) else { return false }
                }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "pfmoe regfast gateup earlyx", outputs: 1
                ) { alt, i in
                    [launch(
                        x: probes[i], sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        earlyXOverride: alt)]
                }
            }) ?? false
        }
        gateUpEarlyXSelected = gateUpExWon
        var vec4Won = false
        if ok, vec4Enabled, vec4Kernel != nil {
            vec4Won = (try? withError { fault -> Bool in
                let flat = MLXArray(route(512, hot: false))
                func reference() -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray) {
                    let order = argSort(flat)
                    return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                }
                guard let s32 = Qwen4ExpPrefillMoE.sort(flat: flat, tileRows: tileRows, reference: reference)
                else { return false }
                let probesG = (0 ..< 3).map { _ in bf16([512, 2048]) }
                let probesD = (0 ..< 3).map { _ in bf16([4096, 512]) }
                for (xg, xd) in zip(probesG, probesD) {
                    let refG = launch(
                        x: xg, sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        vec4Override: false)
                    let candG = launch(
                        x: xg, sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        vec4Override: true)
                    let refD = launch(
                        x: xd, sorted: s32, rowMap: nil, weight: banks.down.weight,
                        scales: banks.down.scales, biases: banks.down.biases, swiGLU: false,
                        vec4Override: false)
                    let candD = launch(
                        x: xd, sorted: s32, rowMap: nil, weight: banks.down.weight,
                        scales: banks.down.scales, biases: banks.down.biases, swiGLU: false,
                        vec4Override: true)
                    try fault.check()
                    try checkedEval(refG, candG, refD, candD)
                    guard Qwen4ExpPrefillMoE.sameBits(refG, candG),
                        Qwen4ExpPrefillMoE.sameBits(refD, candD)
                    else { return false }
                }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "pfmoe regfast vec4 loader", outputs: 2
                ) { alt, i in
                    let g = launch(
                        x: probesG[i], sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        vec4Override: alt)
                    let d = launch(
                        x: probesD[i], sorted: s32, rowMap: nil, weight: banks.down.weight,
                        scales: banks.down.scales, biases: banks.down.biases, swiGLU: false,
                        vec4Override: alt)
                    return [g, d]
                }
            }) ?? false
        }
        vec4Selected = vec4Won
        let defaultGX = tileMajor && tileMajorVerified && gridX == 32 ? 0 : gridX
        var bestGateUpGX = defaultGX
        var bestDownGX = defaultGX
        if ok, gridRaceEnabled {
            _ = try? withError { fault in
                let flat = MLXArray(route(512, hot: false))
                func reference() -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray) {
                    let order = argSort(flat)
                    return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                }
                guard let s32 = Qwen4ExpPrefillMoE.sort(flat: flat, tileRows: tileRows, reference: reference)
                else { return }
                let probesG = (0 ..< 3).map { _ in bf16([512, 2048]) }
                let probesD = (0 ..< 3).map { _ in bf16([4096, 512]) }
                let gridCandidates = (tileMajorVerified ? [0] : []) + [4, 16, 32]
                for (isGateUp, probes) in [(true, probesG), (false, probesD)] {
                    let bank = isGateUp ? banks.gateUp : banks.down
                    let rowMap = isGateUp ? s32.rowMap : nil
                    let currentBest = { isGateUp ? bestGateUpGX : bestDownGX }
                    for gx in gridCandidates where gx != currentBest() {
                        let ref = launch(
                            x: probes[0], sorted: s32, rowMap: rowMap, weight: bank.weight,
                            scales: bank.scales, biases: bank.biases, swiGLU: isGateUp,
                            gridXOverride: currentBest())
                        let cand = launch(
                            x: probes[0], sorted: s32, rowMap: rowMap, weight: bank.weight,
                            scales: bank.scales, biases: bank.biases, swiGLU: isGateUp,
                            gridXOverride: gx)
                        try fault.check()
                        try checkedEval(ref, cand)
                        guard Qwen4ExpPrefillMoE.sameBits(ref, cand) else { continue }
                        let beats = (try? Qwen4ExpKernelChoice.preferAlternative(
                            "pfmoe regfast \(isGateUp ? "gateup" : "down") gx=\(gx) vs \(currentBest())",
                            outputs: 1
                        ) { alt, i in
                            [launch(
                                x: probes[i], sorted: s32, rowMap: rowMap, weight: bank.weight,
                                scales: bank.scales, biases: bank.biases, swiGLU: isGateUp,
                                gridXOverride: alt ? gx : currentBest())]
                        }) ?? false
                        if beats {
                            if isGateUp { bestGateUpGX = gx } else { bestDownGX = gx }
                        }
                    }
                }
            }
        }
        gateUpGridX = bestGateUpGX
        downGridX = bestDownGX
        if ok, wideTokensEnabled {
            wide1024Won = (try? withError { fault -> Bool in
                let flat = MLXArray(route(1024, hot: false))
                func reference() -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray) {
                    let order = argSort(flat)
                    return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                }
                guard let s64 = Qwen4ExpPrefillMoE.sort(flat: flat, tileRows: 64, reference: reference),
                    let s32 = Qwen4ExpPrefillMoE.sort(flat: flat, tileRows: tileRows, reference: reference)
                else { return false }
                let probes = (0 ..< 3).map { _ in bf16([1024, 2048]) }
                for x in probes {
                    let refG = Qwen4ExpPrefillMoENax.launch(
                        x: x, sorted: s64, rowMap: s64.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        schedule: Qwen4ExpPrefillMoENax.standard)
                    let refD = Qwen4ExpPrefillMoENax.launch(
                        x: refG, sorted: s64, rowMap: nil, weight: banks.down.weight,
                        scales: banks.down.scales, biases: banks.down.biases, swiGLU: false,
                        schedule: Qwen4ExpPrefillMoENax.standard)
                    let candG = launch(
                        x: x, sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true)
                    let candD = launch(
                        x: candG, sorted: s32, rowMap: nil, weight: banks.down.weight,
                        scales: banks.down.scales, biases: banks.down.biases, swiGLU: false)
                    try fault.check()
                    try checkedEval(refG, refD, candG, candD)
                    guard Qwen4ExpPrefillMoE.sameBits(refG, candG),
                        Qwen4ExpPrefillMoE.sameBits(refD, candD)
                    else { return false }
                }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "pfmoe regfast tokens=1024 vs bm64 staged", outputs: 2
                ) { alt, i in
                    let x = probes[i]
                    if alt {
                        let g = launch(
                            x: x, sorted: s32, rowMap: s32.rowMap, weight: banks.gateUp.weight,
                            scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true)
                        let d = launch(
                            x: g, sorted: s32, rowMap: nil, weight: banks.down.weight,
                            scales: banks.down.scales, biases: banks.down.biases, swiGLU: false)
                        return [g, d]
                    }
                    let g = Qwen4ExpPrefillMoENax.launch(
                        x: x, sorted: s64, rowMap: s64.rowMap, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases, swiGLU: true,
                        schedule: Qwen4ExpPrefillMoENax.standard)
                    let d = Qwen4ExpPrefillMoENax.launch(
                        x: g, sorted: s64, rowMap: nil, weight: banks.down.weight,
                        scales: banks.down.scales, biases: banks.down.biases, swiGLU: false,
                        schedule: Qwen4ExpPrefillMoENax.standard)
                    return [g, d]
                }
            }) ?? false
        }
        wideTokensSelected = wide1024Won
        log(
            "load-time check against the register kernel: \(ok ? "ok" : "failed, off"); "
                + "tile-major \(tileMajorVerified ? "same" : "off") (switch \(tileMajor ? "on" : "off")); "
                + "gateup-ex \(gateUpExWon ? "on" : "off"); vec4 \(vec4Won ? "on" : "off"); "
                + "gx=(g:\(bestGateUpGX),d:\(bestDownGX)); tokens1024 \(wide1024Won ? "on" : "off"); "
                + lines.joined(separator: "; ") + String(format: "; %.0f ms", ms)
                + "; switch \(enabled ? "on" : "off")")
        return ok
    }
}
