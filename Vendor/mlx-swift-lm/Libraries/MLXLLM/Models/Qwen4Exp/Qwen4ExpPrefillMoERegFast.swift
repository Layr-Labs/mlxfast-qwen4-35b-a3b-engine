// Copyright © 2026 Eigen Labs.

import Cmlx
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
    // On akki-rock05's b93e8265 BM32 schedule, try reading the packed
    // halfwords in fragment order. No repacked weights or request state.
    // nil means REG_FAST is unverified. A set contains the winning bank
    // roles (true for fused gate/up) for regular windows only.
    private static let allowDirect = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_DIRECT_CODES")
    private static let choiceLock = NSLock()
    nonisolated(unsafe) private static var directBanks: Set<Bool>?
    static let tileRows = 32

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-reg-fast] \(message)\n".utf8))
    }

    static func disable(_ reason: String) {
        choiceLock.withLock { directBanks = nil }
        log("off: \(reason)")
    }

    /// Whether a window of `tokens` tokens takes the fast kernel.
    static func applies(tokens: Int) -> Bool {
        guard prepareOverride ?? enabled, choiceLock.withLock({ directBanks != nil }),
            Qwen4ExpPrefillMoENax.gemmEnabled
        else {
            return false
        }
        return usesRegisters(tokens: tokens)
    }

    private static func usesRegisters(tokens: Int) -> Bool {
        let schedule = Qwen4ExpPrefillMoENax.schedule(tokens: tokens)
        return schedule.tileRows == 64 && schedule.depthK == 128
            && Qwen4ExpPrefillMoENax.registersServe(rows: tokens * 8)
    }

    // The record's register kernel text with kBM 32 and the weight prefetch.
    private static let kernel = makeKernel(direct: false)
    private static let directKernel = try? withError { _ in makeKernel(direct: true) }

    private static func makeKernel(direct: Bool) -> MLXFast.MLXFastKernel? {
        var header = Qwen4ExpPrefillMoENax.tileHeader(
            "qwen4_gqmm", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
        let edits = [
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
                direct
                    ? "as_type<ushort4>(uint2(cur[p], cur[p + 1]));"
                    : "transpose_packs(uint2(cur[p], cur[p + 1]), lane);"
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
        if direct { header = "#define QWEN4_PFMOE_DIRECT_CODES 1\n" + header }
        return Qwen4ExpPrefillMoENax.build(
            name: "qwen4_pfmoe_nax_affine4_bm32_bk64_reg_pf" + (direct ? "_direct" : ""),
            source: Qwen4ExpPrefillMoENax.source,
            header: header)
    }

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

    private static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        bank: Qwen4ExpSparseMoePrefill.Bank, swiGLU: Bool, direct: Bool
    ) -> MLXArray? {
        guard let project = direct ? directKernel : kernel else { return nil }
        return try? withError { _ -> MLXArray? in
            // MLX may make a contiguous copy for a custom kernel. Only
            // compete on already materialized, contiguous expert banks.
            if direct {
                func ready(_ array: MLXArray) -> Bool {
                    var value = false
                    return _mlx_array_is_available(&value, array.ctx) == 0 && value
                        && _mlx_array_is_row_contiguous(&value, array.ctx) == 0 && value
                }
                guard ready(bank.weight), ready(bank.scales), ready(bank.biases) else { return nil }
            }
            return Qwen4ExpPrefillMoENax.launchRegisters(
                x: x, sorted: sorted, rowMap: rowMap, weight: bank.weight,
                scales: bank.scales, biases: bank.biases, swiGLU: swiGLU, kernel: project)
        }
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
        let rows = owned.ids.size
        let name = "pfmoe-regfast \(kind) bm32"
        func run(_ direct: Bool) -> MLXArray? {
            launch(
                x: input, sorted: owned, rowMap: rowMap, bank: bank, swiGLU: swiGLU, direct: direct)
        }
        func disabled(_ label: String) -> Bool {
            Qwen4ExpNAXGateUp.isDisabled(Qwen4ExpNAXGateUp.key(label, rows: rows, experts: experts))
        }
        guard !disabled(name) else { return fallback() }
        func original() -> MLXArray {
            guard let result = run(false) else { return fallback() }
            return Qwen4ExpNAXGateUp.checked(
                name, rows: rows, experts: experts, kernel: { result }, stock: fallback)
        }
        let candidate = name + " direct"
        guard rows > 8 * experts, choiceLock.withLock({ directBanks?.contains(swiGLU) == true }),
            !disabled(candidate), let result = run(true)
        else { return original() }
        return Qwen4ExpNAXGateUp.checked(
            candidate, rows: rows, experts: experts, kernel: { result }, stock: original)
    }

    /// The load-time bit check against the record's register kernel; true when
    /// the fast kernel may serve.
    static func prepare(block: Qwen35SparseMoeBlock) -> Bool {
        choiceLock.withLock { directBanks = nil }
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
        var direct = Set<Bool>()
        if allowDirect, enabled, usesRegisters(tokens: routes[0].1) {
            direct = [true, false]
        }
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
                        guard
                            let want = Qwen4ExpPrefillMoENax.launchRegisters(
                                x: x, sorted: s64, rowMap: gateUp ? s64.rowMap : nil,
                                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                                swiGLU: gateUp)
                        else { return false }
                        func run(_ direct: Bool) -> MLXArray? {
                            launch(
                                x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                                bank: bank, swiGLU: gateUp, direct: direct)
                        }
                        guard let got = run(false) else { return false }
                        try error.check()
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        try checkedEval(want, got, s64.ids, s32.ids)
                        let same =
                            Qwen4ExpPrefillMoE.sameBits(s64.ids, s32.ids)
                            && Qwen4ExpPrefillMoE.sameBits(want, got)
                        lines.append(
                            "\(name) \(gateUp ? "gateup" : "down") \(got.shape): "
                                + (same ? "same" : "DIFFERENT"))
                        if !same { return false }
                        // Reuse every REG_FAST parity fixture. Time the
                        // skewed one, which also exercises repeated tiles.
                        guard direct.contains(gateUp) else { continue }
                        let wins = try? withError { trial -> Bool in
                            guard let probe = run(true) else { return false }
                            try checkedEval(probe)
                            guard Qwen4ExpPrefillMoE.sameBits(got, probe) else { return false }
                            try trial.check()
                            guard name == "skewed" else { return true }
                            return try Qwen4ExpKernelChoice.preferAlternative(
                                "direct codes n\(bank.weight.dim(1)) vs regfast", outputs: 1
                            ) { alternative, _ in
                                guard let y = run(alternative) else { return [] }
                                return [y]
                            }
                        }
                        if wins != true { direct.remove(gateUp) }
                    }
                }
                return true
            }) ?? false
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        choiceLock.withLock { directBanks = ok ? direct : nil }
        if ok, !direct.isEmpty {
            log("direct codes gate/up=\(direct.contains(true)) down=\(direct.contains(false))")
        }
        log(
            "load-time check against the register kernel: \(ok ? "ok" : "failed, off"); "
                + lines.joined(separator: "; ") + String(format: "; %.0f ms", ms)
                + "; switch \(enabled ? "on" : "off")")
        return ok
    }
}
