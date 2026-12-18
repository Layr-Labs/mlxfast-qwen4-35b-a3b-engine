// Copyright © 2026 Eigen Labs.
//
// Fused Lightning MTP input fusion (`Qwen4ExpMTPModule.fuseInputs`) for 1...16
// token windows (chained draft steps, prefold verify windows, copy catch-ups).
// Launch A: `qwen4_mtp_fuse_embed_norms` (fused 8-bit embed + dual RMSNorm,
// 512 threads / 16 SGs, 0 idle SGs) or `qwen4_mtp_fuse_norms`.
// Launch B (`T = 1..4`, `BITS = 4|6|8` g64): `qwen4_mtp_fuse_fc_wide`
// (MLX `affine_qmv_wide` `k_lanes = 8` + `dequantize_wide8` fused over
// `fcEmbedding` + `fcHidden` + broadcast add, `GPR = 46..48`, `0 B` spill,
// `0 B` TGP). Each component is bit-checked & load-raced independently.
// Switches: `DARKBLOOM_QWEN4_MTP_FUSE_INPUTS=0`,
// `DARKBLOOM_QWEN4_MTP_FUSE_FC=0|1|force`,
// `DARKBLOOM_QWEN4_MTP_FUSE_FC_MULTI=0|1|force`,
// `DARKBLOOM_QWEN4_MTP_FUSE_EMBED_NORMS=0|1|force`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpMTPFuseInputs {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_FUSE_INPUTS"
    static let maxTokens = 16
    static let maxFusedFCTokens = 4

    private enum SwitchMode { case off, auto, force }
    private static func switchMode(_ key: String) -> SwitchMode {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return .off }
        return raw == "force" ? .force : .auto
    }

    static let enabledByEnvironment: Bool = switchMode(envFlag) != .off
    private static let fcSingleMode = switchMode("DARKBLOOM_QWEN4_MTP_FUSE_FC")
    private static let fcMultiMode = switchMode("DARKBLOOM_QWEN4_MTP_FUSE_FC_MULTI")
    private static let embedNormsMode = switchMode("DARKBLOOM_QWEN4_MTP_FUSE_EMBED_NORMS")

    private struct NormKey: Hashable {
        let dtype: DType; let weightDType: DType; let batch: Int; let tokens: Int
    }
    private struct EmbedNormKey: Hashable {
        let dtype: DType; let weightDType: DType
        let vocab: Int; let groups: Int; let groupSize: Int; let batch: Int; let tokens: Int
    }
    private struct FCKey: Hashable {
        let dtype: DType; let bits: Int; let batch: Int; let tokens: Int
    }
    private struct EmbedBound {
        let embedId: ObjectIdentifier
        let wPtr: UnsafeMutableRawPointer?; let sPtr: UnsafeMutableRawPointer?; let bPtr: UnsafeMutableRawPointer?
        let weight: MLXArray; let scales: MLXArray; let biases: MLXArray
        let vocab: Int; let groups: Int; let groupSize: Int
    }
    private struct Selection {
        let single: Bool; let multi: Bool
        let fcSingle: Bool; let fcMulti: Bool
        let embedSingle: Bool; let embedMulti: Bool
        let embed: EmbedBound?
    }
    private typealias Banks = (fcE: QuantizedLinear, bE: MLXArray, fcH: QuantizedLinear, bH: MLXArray, bits: Int)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedModules: [ObjectIdentifier: Selection] = [:]
    nonisolated(unsafe) private static var normLaunches: [NormKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var embedNormLaunches: [EmbedNormKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var fcLaunches: [FCKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var countScalars: [Int: MLXArray] = [:]

    private static func cachedCount(_ count: Int) -> MLXArray {
        lock.withLock {
            if let hit = countScalars[count] { return hit }
            let arr = MLXArray([Int32(count)])
            eval(arr)
            if countScalars.count < 32 { countScalars[count] = arr }
            return arr
        }
    }

    private static func compatible(_ module: Qwen4ExpMTPModule) -> Banks? {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            module.hiddenSize == 2_048, module.hcCount == 4,
            module.preFcNormEmbedding.groupSize == nil, module.preFcNormEmbedding.dimensions == 2_048,
            module.preFcNormHidden.groupSize == nil, module.preFcNormHidden.dimensions == 8_192,
            module.preFcNormEmbedding.eps == module.preFcNormHidden.eps,
            module.preFcNormEmbedding.weight.shape == [2_048],
            module.preFcNormHidden.weight.shape == [8_192],
            module.preFcNormEmbedding.weight.dtype == module.preFcNormHidden.weight.dtype,
            [.bfloat16, .float32].contains(module.preFcNormEmbedding.weight.dtype),
            let fcE = module.fcEmbedding as? QuantizedLinear,
            let fcH = module.fcHidden as? QuantizedLinear,
            ObjectIdentifier(type(of: fcE)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: fcH)) == ObjectIdentifier(QuantizedLinear.self),
            fcE.bias == nil, fcH.bias == nil, fcE.mode == .affine, fcH.mode == .affine,
            fcE.bits == fcH.bits, [4, 6, 8].contains(fcE.bits),
            fcE.groupSize == 64, fcH.groupSize == 64,
            let bE = fcE.biases, let bH = fcH.biases
        else { return nil }
        let wCols = 2_048 * fcE.bits / 32
        guard fcE.weight.shape == [2_048, wCols], fcH.weight.shape == [2_048, wCols],
            fcE.scales.shape == [2_048, 32], fcH.scales.shape == [2_048, 32],
            bE.shape == [2_048, 32], bH.shape == [2_048, 32],
            fcE.weight.dtype == .uint32, fcH.weight.dtype == .uint32,
            fcE.scales.dtype == .bfloat16, fcH.scales.dtype == .bfloat16,
            bE.dtype == .bfloat16, bH.dtype == .bfloat16
        else { return nil }
        return (fcE, bE, fcH, bH, fcE.bits)
    }

    private static func bindEmbed(_ embed: Embedding) -> EmbedBound? {
        guard let q = embed as? QuantizedEmbedding,
            q.mode == .affine, q.bits == 8, q.globalScale == nil,
            q.groupSize > 0, q.groupSize % 4 == 0,
            q.weight.dtype == .uint32, q.weight.ndim == 2, q.weight.dim(1) == 512,
            q.scales.dtype == .bfloat16, q.scales.ndim == 2,
            let biases = q.biases, biases.dtype == .bfloat16, biases.shape == q.scales.shape,
            q.scales.dim(0) == q.weight.dim(0), q.scales.dim(1) * q.groupSize == 2_048,
            let bw = Qwen4ExpPLEShardGather.boundRows(q.weight),
            let bs = Qwen4ExpPLEShardGather.boundRows(q.scales),
            let bb = Qwen4ExpPLEShardGather.boundRows(biases)
        else { return nil }
        return EmbedBound(
            embedId: ObjectIdentifier(q), wPtr: q.weight.ctx.ctx,
            sPtr: q.scales.ctx.ctx, bPtr: biases.ctx.ctx,
            weight: bw, scales: bs, biases: bb,
            vocab: q.weight.dim(0), groups: q.scales.dim(1), groupSize: q.groupSize)
    }

    static func apply(
        _ module: Qwen4ExpMTPModule, tokenEmbeddings: MLXArray, hidden: MLXArray
    ) -> MLXArray? {
        let id = ObjectIdentifier(module)
        guard tokenEmbeddings.ndim == 3, hidden.ndim == 3,
            tokenEmbeddings.dim(0) == hidden.dim(0), tokenEmbeddings.dim(1) == hidden.dim(1),
            tokenEmbeddings.dim(2) == 2_048, hidden.dim(2) == 8_192,
            tokenEmbeddings.dtype == .bfloat16, hidden.dtype == .bfloat16,
            let total = Optional(tokenEmbeddings.dim(0) * tokenEmbeddings.dim(1)),
            (1 ... maxTokens).contains(total),
            let sel = lock.withLock({ verifiedModules[id] }),
            total == 1 ? sel.single : sel.multi,
            let banks = compatible(module)
        else { return nil }
        return launchUnchecked(
            module, banks: banks, tokenEmbeddings: tokenEmbeddings, hidden: hidden,
            fcSingle: sel.fcSingle, fcMulti: sel.fcMulti)
    }

    static func apply(
        _ module: Qwen4ExpMTPModule, tokenIds: MLXArray, embedTokens: Embedding, hidden: MLXArray
    ) -> MLXArray? {
        let id = ObjectIdentifier(module)
        guard tokenIds.ndim == 2, hidden.ndim == 3,
            tokenIds.dim(0) == hidden.dim(0), tokenIds.dim(1) == hidden.dim(1),
            hidden.dim(2) == 8_192, hidden.dtype == .bfloat16,
            let total = Optional(tokenIds.dim(0) * tokenIds.dim(1)),
            (1 ... maxTokens).contains(total),
            let sel = lock.withLock({ verifiedModules[id] }),
            total == 1 ? sel.embedSingle : sel.embedMulti,
            let eb = sel.embed, let q = embedTokens as? QuantizedEmbedding,
            eb.embedId == ObjectIdentifier(q),
            eb.wPtr == q.weight.ctx.ctx, eb.sPtr == q.scales.ctx.ctx, eb.bPtr == q.biases?.ctx.ctx,
            let banks = compatible(module)
        else { return nil }
        return launchEmbedUnchecked(
            module, banks: banks, embed: eb, tokenIds: tokenIds, hidden: hidden,
            fcSingle: sel.fcSingle, fcMulti: sel.fcMulti)
    }

    private static func runNorms(
        _ module: Qwen4ExpMTPModule, tokenEmbeddings: MLXArray, hidden: MLXArray,
        batch: Int, tokens: Int, total: Int
    ) -> [MLXArray] {
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(module.preFcNormEmbedding.eps)
        let countArr = cachedCount(total)
        let nKey = NormKey(
            dtype: .bfloat16, weightDType: module.preFcNormEmbedding.weight.dtype,
            batch: batch, tokens: tokens)
        let nLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = normLaunches[nKey] { return hit }
            let built = normsKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", module.preFcNormEmbedding.weight.dtype)],
                grid: (512, 1, total * 2), threadGroup: (512, 1, 1),
                outputShapes: [[total, 2_048], [total, 8_192]], outputDTypes: [.bfloat16, .bfloat16])
            if normLaunches.count < 32 { normLaunches[nKey] = built }
            return built
        }
        return nLaunch([
            tokenEmbeddings, hidden, module.preFcNormEmbedding.weight,
            module.preFcNormHidden.weight, eps, countArr,
        ])
    }

    private static func runEmbedNorms(
        _ module: Qwen4ExpMTPModule, embed: EmbedBound, tokenIds: MLXArray, hidden: MLXArray,
        batch: Int, tokens: Int, total: Int
    ) -> [MLXArray] {
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(module.preFcNormEmbedding.eps)
        let countArr = cachedCount(total)
        let flatIds = tokenIds.dtype == .int32 ? tokenIds.reshaped(total) : tokenIds.reshaped(total).asType(.int32)
        let eKey = EmbedNormKey(
            dtype: .bfloat16, weightDType: module.preFcNormEmbedding.weight.dtype,
            vocab: embed.vocab, groups: embed.groups, groupSize: embed.groupSize,
            batch: batch, tokens: tokens)
        let eLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = embedNormLaunches[eKey] { return hit }
            let built = embedNormsKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("WT", module.preFcNormEmbedding.weight.dtype),
                    ("VOCAB", embed.vocab), ("GROUPS", embed.groups), ("GS", embed.groupSize),
                ],
                grid: (512, 1, total * 2), threadGroup: (512, 1, 1),
                outputShapes: [[total, 2_048], [total, 8_192]], outputDTypes: [.bfloat16, .bfloat16])
            if embedNormLaunches.count < 32 { embedNormLaunches[eKey] = built }
            return built
        }
        return eLaunch([
            flatIds, embed.weight, embed.scales, embed.biases, hidden,
            module.preFcNormEmbedding.weight, module.preFcNormHidden.weight, eps, countArr,
        ])
    }

    private static func finishFC(
        _ module: Qwen4ExpMTPModule, banks: Banks, normed: [MLXArray],
        batch: Int, tokens: Int, total: Int, fcSingle: Bool, fcMulti: Bool
    ) -> MLXArray {
        let useFused = total == 1 ? fcSingle : (fcMulti && total <= maxFusedFCTokens)
        if !useFused {
            let pe = module.fcEmbedding(normed[0].reshaped(batch, tokens, 2_048))
            let ph = module.fcHidden(normed[1].reshaped(batch, tokens, 4, 2_048))
            return (pe.expandedDimensions(axis: -2) + ph).reshaped(batch, tokens, 8_192)
        }
        let fKey = FCKey(dtype: .bfloat16, bits: banks.bits, batch: batch, tokens: tokens)
        let fLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = fcLaunches[fKey] { return hit }
            let built = fcWideKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K_SIZE", 2_048), ("N_SIZE", 2_048),
                    ("GS", 64), ("BITS", banks.bits),
                ],
                grid: (32, 2 * total, 256), threadGroup: (32, 2, 1),
                outputShapes: [[batch, tokens, 8_192]], outputDTypes: [.bfloat16])
            if fcLaunches.count < 64 { fcLaunches[fKey] = built }
            return built
        }
        return fLaunch([
            normed[0], normed[1], banks.fcE.weight, banks.fcE.scales, banks.bE,
            banks.fcH.weight, banks.fcH.scales, banks.bH,
        ])[0]
    }

    private static func launchUnchecked(
        _ module: Qwen4ExpMTPModule, banks: Banks,
        tokenEmbeddings: MLXArray, hidden: MLXArray, fcSingle: Bool, fcMulti: Bool
    ) -> MLXArray {
        let batch = tokenEmbeddings.dim(0), tokens = tokenEmbeddings.dim(1), total = batch * tokens
        let normed = runNorms(
            module, tokenEmbeddings: tokenEmbeddings, hidden: hidden,
            batch: batch, tokens: tokens, total: total)
        return finishFC(
            module, banks: banks, normed: normed,
            batch: batch, tokens: tokens, total: total, fcSingle: fcSingle, fcMulti: fcMulti)
    }

    private static func launchEmbedUnchecked(
        _ module: Qwen4ExpMTPModule, banks: Banks, embed: EmbedBound,
        tokenIds: MLXArray, hidden: MLXArray, fcSingle: Bool, fcMulti: Bool
    ) -> MLXArray {
        let batch = tokenIds.dim(0), tokens = tokenIds.dim(1), total = batch * tokens
        let normed = runEmbedNorms(
            module, embed: embed, tokenIds: tokenIds, hidden: hidden,
            batch: batch, tokens: tokens, total: total)
        return finishFC(
            module, banks: banks, normed: normed,
            batch: batch, tokens: tokens, total: total, fcSingle: fcSingle, fcMulti: fcMulti)
    }

    @discardableResult
    static func preCheck(_ module: Qwen4ExpMTPModule, embedTokens: Embedding? = nil) -> Bool {
        guard let banks = compatible(module) else { return false }
        let id = ObjectIdentifier(module)
        if lock.withLock({ verifiedModules[id] != nil }) { return true }

        func stockGraph(_ e: MLXArray, _ h: MLXArray, tokens: Int) -> MLXArray {
            (module.fcEmbedding(module.preFcNormEmbedding(e)).expandedDimensions(axis: -2)
                + module.fcHidden(module.preFcNormHidden(h).reshaped(1, tokens, 4, 2_048))).reshaped(1, tokens, 8_192)
        }
        // Reference matching MLX's `affine_qmv_wide` (`M = 2` for fcEmbedding, `M = 4` for fcHidden).
        func wideRowStockGraph(_ e: MLXArray, _ h: MLXArray, tokens: Int) -> MLXArray {
            var rows = [MLXArray]()
            rows.reserveCapacity(tokens)
            for t in 0 ..< tokens {
                let ne = module.preFcNormEmbedding(e[0..., t ..< (t + 1), 0...])
                let pe = module.fcEmbedding(concatenated([ne, ne], axis: 1))[0..., 0 ..< 1, 0...]
                let ph = module.fcHidden(module.preFcNormHidden(h[0..., t ..< (t + 1), 0...]).reshaped(1, 1, 4, 2_048))
                rows.append((pe.expandedDimensions(axis: -2) + ph).reshaped(1, 1, 8_192))
            }
            return tokens == 1 ? rows[0] : concatenated(rows, axis: 1)
        }
        func bitsMatch(_ a: MLXArray, _ b: MLXArray) -> Bool {
            eval(a, b)
            return all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)).item(Bool.self)
        }
        func bf16WithinOneULP(_ a: MLXArray, _ b: MLXArray) -> Bool {
            eval(a, b)
            let au = a.view(dtype: .uint16).asType(.int32)
            let bu = b.view(dtype: .uint16).asType(.int32)
            let aFin = (au & Int32(0x7F80)) .!= Int32(0x7F80)
            let bFin = (bu & Int32(0x7F80)) .!= Int32(0x7F80)
            let aOrd = which((au & Int32(0x8000)) .!= 0, -(au & Int32(0x7FFF)), au)
            let bOrd = which((bu & Int32(0x8000)) .!= 0, -(bu & Int32(0x7FFF)), bu)
            let ok = all(aFin .&& bFin .&& (abs(aOrd - bOrd) .<= Int32(1)))
            eval(ok)
            return ok.item(Bool.self)
        }

        // 1. Verify `normsKernel` 0-ULP independently of `fc` bits.
        let normProbes: [(Int, Float)] = [(1, 0.8), (2, 2.5), (4, 0.05), (13, 0.4)]
        var normsOk = true
        for (p, (tokens, scale)) in normProbes.enumerated() where normsOk {
            let e = (MLXRandom.normal([1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5030 + p * 2))) * scale).asType(.bfloat16)
            let h = (MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5031 + p * 2))) * scale).asType(.bfloat16)
            let refNE = module.preFcNormEmbedding(e).reshaped(tokens, 2_048)
            let refNH = module.preFcNormHidden(h).reshaped(tokens, 8_192)
            let cand = runNorms(module, tokenEmbeddings: e, hidden: h, batch: 1, tokens: tokens, total: tokens)
            normsOk = bitsMatch(refNE, cand[0]) && bitsMatch(refNH, cand[1])
        }

        // 2. Verify `fcWideKernel` 0-ULP vs MLX `affine_qmv_wide` (`T = 1` and `T = 2..4` independently).
        var fcSingleOk = normsOk && fcSingleMode != .off
        for (p, scale) in [Float(0.8), 2.5, 0.05].enumerated() where fcSingleOk {
            let e = (MLXRandom.normal([1, 1, 2_048], key: MLXRandom.key(UInt64(0x4D54_5050 + p * 2))) * scale).asType(.bfloat16)
            let h = (MLXRandom.normal([1, 1, 8_192], key: MLXRandom.key(UInt64(0x4D54_5051 + p * 2))) * scale).asType(.bfloat16)
            let cand = launchUnchecked(module, banks: banks, tokenEmbeddings: e, hidden: h, fcSingle: true, fcMulti: false)
            fcSingleOk = bitsMatch(wideRowStockGraph(e, h, tokens: 1), cand)
                && bf16WithinOneULP(stockGraph(e, h, tokens: 1), cand)
        }
        var fcMultiOk = normsOk && fcMultiMode != .off
        for (p, (tokens, scale)) in [(2, Float(2.5)), (3, 0.7), (4, 0.05)].enumerated() where fcMultiOk {
            let e = (MLXRandom.normal([1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5070 + p * 2))) * scale).asType(.bfloat16)
            let h = (MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5071 + p * 2))) * scale).asType(.bfloat16)
            let cand = launchUnchecked(module, banks: banks, tokenEmbeddings: e, hidden: h, fcSingle: false, fcMulti: true)
            fcMultiOk = bitsMatch(wideRowStockGraph(e, h, tokens: tokens), cand)
        }

        // 3. Verify `embedNormsKernel` 0-ULP independently of `fc` bits.
        var eOk = false
        var embedBound: EmbedBound? = nil
        if let embedTokens, embedNormsMode != .off, let eb = bindEmbed(embedTokens) {
            eOk = true
            for (p, (tokens, scale)) in normProbes.enumerated() where eOk {
                var rawIds = [Int32]()
                rawIds.reserveCapacity(tokens)
                for j in 0 ..< tokens {
                    let pick = j == 0 ? (p == 0 ? 0 : eb.vocab / 2)
                        : (j == tokens - 1 ? eb.vocab - 1 : (j * 19_391 + p * 7_919) % eb.vocab)
                    rawIds.append(Int32(pick))
                }
                let idArr = MLXArray(rawIds, [1, tokens])
                let h = (MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5300 + p))) * scale).asType(.bfloat16)
                let refNE = module.preFcNormEmbedding(embedTokens(idArr)).reshaped(tokens, 2_048)
                let refNH = module.preFcNormHidden(h).reshaped(tokens, 8_192)
                let cand = runEmbedNorms(module, embed: eb, tokenIds: idArr, hidden: h, batch: 1, tokens: tokens, total: tokens)
                eOk = bitsMatch(refNE, cand[0]) && bitsMatch(refNH, cand[1])
            }
            if eOk { embedBound = eb }
        }

        // 4. Load-race each verified component independently.
        var useSingle = false, useMulti = false
        var useFCSingle = false, useFCMulti = false
        var useEmbedSingle = false, useEmbedMulti = false
        if normsOk {
            func makeInputs(tokens: Int) -> ([MLXArray], [MLXArray]) {
                var es = [MLXArray](), hs = [MLXArray]()
                es.reserveCapacity(3); hs.reserveCapacity(3)
                for i in 0 ..< 3 {
                    es.append(MLXRandom.normal([1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5100 + tokens * 8 + i))).asType(.bfloat16))
                    hs.append(MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5200 + tokens * 8 + i))).asType(.bfloat16))
                }
                eval(es + hs)
                return (es, hs)
            }
            let (es1, hs1) = makeInputs(tokens: 1)
            let normsSingleWon = (try? Qwen4ExpKernelChoice.preferAlternative("mtp fuse norms T=1 b\(banks.bits)", outputs: 1) { alt, i in
                [alt ? launchUnchecked(module, banks: banks, tokenEmbeddings: es1[i], hidden: hs1[i], fcSingle: false, fcMulti: false)
                     : stockGraph(es1[i], hs1[i], tokens: 1)]
            }) ?? false
            if fcSingleOk {
                let fcWon = fcSingleMode == .force || ((try? Qwen4ExpKernelChoice.preferAlternative(
                    "mtp fuse fc_wide T=1 b\(banks.bits) vs " + (normsSingleWon ? "norms" : "stock"), outputs: 1) { alt, i in
                    if alt { return [launchUnchecked(module, banks: banks, tokenEmbeddings: es1[i], hidden: hs1[i], fcSingle: true, fcMulti: false)] }
                    return [normsSingleWon
                        ? launchUnchecked(module, banks: banks, tokenEmbeddings: es1[i], hidden: hs1[i], fcSingle: false, fcMulti: false)
                        : stockGraph(es1[i], hs1[i], tokens: 1)]
                }) ?? false)
                useFCSingle = fcWon
            }
            useSingle = normsSingleWon || useFCSingle

            let (es4, hs4) = makeInputs(tokens: 4)
            let normsMultiWon = (try? Qwen4ExpKernelChoice.preferAlternative("mtp fuse norms T=4 b\(banks.bits)", outputs: 1) { alt, i in
                [alt ? launchUnchecked(module, banks: banks, tokenEmbeddings: es4[i], hidden: hs4[i], fcSingle: false, fcMulti: false)
                     : stockGraph(es4[i], hs4[i], tokens: 4)]
            }) ?? false
            if fcMultiOk {
                let fcMWon = fcMultiMode == .force || ((try? Qwen4ExpKernelChoice.preferAlternative(
                    "mtp fuse fc_wide T=4 b\(banks.bits) vs " + (normsMultiWon ? "norms" : "stock"), outputs: 1) { alt, i in
                    if alt { return [launchUnchecked(module, banks: banks, tokenEmbeddings: es4[i], hidden: hs4[i], fcSingle: false, fcMulti: true)] }
                    return [normsMultiWon
                        ? launchUnchecked(module, banks: banks, tokenEmbeddings: es4[i], hidden: hs4[i], fcSingle: false, fcMulti: false)
                        : stockGraph(es4[i], hs4[i], tokens: 4)]
                }) ?? false)
                useFCMulti = fcMWon
            }
            useMulti = normsMultiWon || useFCMulti
        }

        if let eb = embedBound, let embedTokens {
            func chooseEmbed(tokens: Int, label: String, hasInc: Bool) -> Bool {
                if embedNormsMode == .force { return true }
                var idBatches = [MLXArray](), hs = [MLXArray]()
                idBatches.reserveCapacity(3); hs.reserveCapacity(3)
                for i in 0 ..< 3 {
                    var vals = [Int32]()
                    vals.reserveCapacity(tokens)
                    for j in 0 ..< tokens { vals.append(Int32((i * 97 + j * 13_109) % eb.vocab)) }
                    idBatches.append(MLXArray(vals, [1, tokens]))
                    hs.append(MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5400 + tokens * 8 + i))).asType(.bfloat16))
                }
                eval(idBatches + hs)
                return (try? Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1) { alt, i in
                    if alt {
                        return [launchEmbedUnchecked(
                            module, banks: banks, embed: eb, tokenIds: idBatches[i], hidden: hs[i],
                            fcSingle: useFCSingle, fcMulti: useFCMulti)]
                    }
                    let emb = module.embedRows.apply(embedTokens, idBatches[i]) ?? embedTokens(idBatches[i])
                    return [hasInc
                        ? launchUnchecked(
                            module, banks: banks, tokenEmbeddings: emb, hidden: hs[i],
                            fcSingle: useFCSingle, fcMulti: useFCMulti)
                        : stockGraph(emb, hs[i], tokens: tokens)]
                }) ?? false
            }
            useEmbedSingle = chooseEmbed(tokens: 1, label: "mtp fuse embed+inputs T=1 b\(banks.bits)", hasInc: useSingle)
            useEmbedMulti = chooseEmbed(tokens: 4, label: "mtp fuse embed+inputs T=4 b\(banks.bits)", hasInc: useMulti)
        }

        let anyOk = normsOk || eOk
        if anyOk {
            lock.withLock {
                verifiedModules[id] = Selection(
                    single: useSingle, multi: useMulti,
                    fcSingle: useFCSingle, fcMulti: useFCMulti,
                    embedSingle: useEmbedSingle, embedMulti: useEmbedMulti,
                    embed: (useEmbedSingle || useEmbedMulti) ? embedBound : nil)
            }
        }
        FileHandle.standardError.write(Data(
            "[qwen4-mtp-fuse-inputs] load-time self-check (bits=\(banks.bits)): normsOk=\(normsOk) fcSingleOk=\(fcSingleOk) fcMultiOk=\(fcMultiOk) eOk=\(eOk) -> active(single=\(useSingle), multi=\(useMulti), fcSingle=\(useFCSingle), fcMulti=\(useFCMulti), embedSingle=\(useEmbedSingle), embedMulti=\(useEmbedMulti))\n".utf8))
        return anyOk
    }

    private static func normSource(embed: Bool) -> String {
        let loadEmb = embed ? """
int64_t r = int64_t(ids[row]);
if (r < 0) r += int64_t(VOCAB);
const bool valid = (r >= 0 && r < int64_t(VOCAB));
const device uint8_t* wb = (const device uint8_t*)ew;
const int base = t * N_READS, grp = base / GS;
const T scale = valid ? es[r * GROUPS + grp] : T(0);
const T bias = valid ? eb[r * GROUPS + grp] : T(0);
T evs[N_READS];
for (int i = 0; i < N_READS; ++i) {
  const uint8_t d = valid ? wb[r * D + base + i] : uint8_t(0);
  evs[i] = valid ? (scale * d + bias) : T(0);
}
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int i = 0; i < N_READS; ++i) {
    const float xv = static_cast<float>(evs[i]);
    vals[i] = xv; tot = (xv * xv) + tot;
  }
  tot = 0.0f + tot;
}
""" : """
const device T* x_row = e + size_t(row) * D;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int i = 0; i < N_READS; ++i) {
    const float xv = static_cast<float>(x_row[t * N_READS + i]);
    vals[i] = xv; tot = (xv * xv) + tot;
  }
  tot = 0.0f + tot;
}
"""
        return """
constexpr int N_READS = 4;
threadgroup float partials[32];
const uint lane = thread_index_in_simdgroup, v = simdgroup_index_in_threadgroup, z = threadgroup_position_in_grid.z;
const uint total = uint(count[0]);
const int t = int(v) * 32 + int(lane);
if (z < total) {
  constexpr int D = 8192, HALF_TG = 512, FULL_TG = 1024;
  const device T* x_row = h + size_t(z) * D;
  device T* y_row = nh + size_t(z) * D;
  float v0[2 * N_READS], v1[2 * N_READS], tot0 = 0.0f, tot1 = 0.0f;
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    for (int blk = 0; blk < 2; ++blk) {
      const int b0 = blk * FULL_TG * N_READS + t * N_READS;
      const int b1 = b0 + HALF_TG * N_READS;
      for (int i = 0; i < N_READS; ++i) {
        const float x0 = static_cast<float>(x_row[b0 + i]);
        v0[blk * N_READS + i] = x0; tot0 = (x0 * x0) + tot0;
        const float x1 = static_cast<float>(x_row[b1 + i]);
        v1[blk * N_READS + i] = x1; tot1 = (x1 * x1) + tot1;
      }
    }
    tot0 = 0.0f + tot0;
    tot1 = 0.0f + tot1;
  }
  const float p0 = simd_sum(tot0), p1 = simd_sum(tot1);
  if (lane == 0) { partials[v] = p0; partials[16u + v] = p1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sum = simd_sum(partials[lane]);
  float inv;
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + eps[0]);
  }
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    for (int blk = 0; blk < 2; ++blk) {
      const int b0 = blk * FULL_TG * N_READS + t * N_READS;
      const int b1 = b0 + HALF_TG * N_READS;
      for (int i = 0; i < N_READS; ++i) {
        y_row[b0 + i] = static_cast<T>((v0[blk * N_READS + i] * inv) * (1.0f + static_cast<float>(wh[b0 + i])));
        y_row[b1 + i] = static_cast<T>((v1[blk * N_READS + i] * inv) * (1.0f + static_cast<float>(wh[b1 + i])));
      }
    }
  }
} else {
  constexpr int D = 2048;
  const uint row = z - total;
  float vals[N_READS], tot = 0.0f;
  \(loadEmb)
  const float part = simd_sum(tot);
  if (lane == 0) partials[v] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device T* y_row = ne + size_t(row) * D;
  const float sum = simd_sum(lane < 16u ? partials[lane] : 0.0f);
  float inv;
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + eps[0]);
  }
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    for (int i = 0; i < N_READS; ++i) {
      const int idx = t * N_READS + i;
      y_row[idx] = static_cast<T>((vals[i] * inv) * (1.0f + static_cast<float>(we[idx])));
    }
  }
}
"""
    }

    private static let mtpWideHeader = """
template <int bits>
inline void mtp_dequantize_wide8(
    const device uint8_t* w,
    float s,
    float b,
    thread float* out) {
  if (bits == 6) {
    const device uint16_t* p = (const device uint16_t*)w;
    const int lo = p[0], mid = p[1], hi = p[2];
    out[0] = (lo & 63) * s + b;
    out[1] = ((lo >> 6) & 63) * s + b;
    out[2] = (((lo >> 12) | (mid << 4)) & 63) * s + b;
    out[3] = ((mid >> 2) & 63) * s + b;
    out[4] = ((mid >> 8) & 63) * s + b;
    out[5] = (((mid >> 14) | (hi << 2)) & 63) * s + b;
    out[6] = ((hi >> 4) & 63) * s + b;
    out[7] = (hi >> 10) * s + b;
  } else if (bits == 4) {
    const device uint32_t* p = (const device uint32_t*)w;
    const uint32_t word = p[0];
    const float high = s / 16.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int byte = int((word >> (8 * i)) & 255u);
      out[2 * i] = s * (byte & 0x0f) + b;
      out[2 * i + 1] = high * (byte & 0xf0) + b;
    }
  } else {
    const device uint32_t* p = (const device uint32_t*)w;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t word = p[j];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[4 * j + i] = s * int((word >> (8 * i)) & 255u) + b;
      }
    }
  }
}
""" + "\n"

    private static let normsKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_norms",
        inputNames: ["e", "h", "we", "wh", "eps", "count"],
        outputNames: ["ne", "nh"],
        source: normSource(embed: false),
        ensureRowContiguous: true)

    private static let embedNormsKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_embed_norms",
        inputNames: ["ids", "ew", "es", "eb", "h", "we", "wh", "eps", "count"],
        outputNames: ["ne", "nh"],
        source: normSource(embed: true),
        ensureRowContiguous: true)

    private static let fcWideKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_fc_wide",
        inputNames: ["ne", "nh", "we", "se", "be", "wh", "sh", "bh"],
        outputNames: ["y"],
        source: """
constexpr int K_LANES = 8, ROWS_PER_SG = 4, NSG = 2, SUB = 8;
const uint tok = threadgroup_position_in_grid.y;
const uint n_tile = threadgroup_position_in_grid.z;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short k_lane = short(lane & 7u), sg_row = short(lane >> 3);
const int out_row = int(n_tile) * (NSG * ROWS_PER_SG) + int(sg) * ROWS_PER_SG + int(sg_row);
if (out_row >= N_SIZE) return;
const int in_vec_size_w = K_SIZE * BITS / 8;
const int in_vec_size_g = K_SIZE / GS;
float res_e = 0.0f;
{
  const device uint8_t* wrow_e = (const device uint8_t*)we + out_row * in_vec_size_w;
  const device T* srow_e = se + out_row * in_vec_size_g;
  const device T* brow_e = be + out_row * in_vec_size_g;
  const device T* xe = ne + size_t(tok) * K_SIZE;
  _Pragma("clang loop unroll(disable)")
  for (int g = k_lane; g < in_vec_size_g; g += K_LANES) {
    const float se_v = float(srow_e[g]), be_v = float(brow_e[g]);
    _Pragma("clang loop unroll(disable)")
    for (int sc = 0; sc < GS / SUB; ++sc) {
      const int k0 = g * GS + sc * SUB;
      float w_dq[SUB];
      mtp_dequantize_wide8<BITS>(wrow_e + k0 * BITS / 8, se_v, be_v, w_dq);
      const device T* xc = xe + k0;
      float acc = 0.0f;
      #pragma unroll
      for (int i = 0; i < SUB; ++i) acc += float(xc[i]) * w_dq[i];
      res_e += acc;
    }
  }
}
res_e += simd_shuffle_down(res_e, 4);
res_e += simd_shuffle_down(res_e, 2);
res_e += simd_shuffle_down(res_e, 1);
const T pe = T(res_e);

float res_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
{
  const device uint8_t* wrow_h = (const device uint8_t*)wh + out_row * in_vec_size_w;
  const device T* srow_h = sh + out_row * in_vec_size_g;
  const device T* brow_h = bh + out_row * in_vec_size_g;
  const device T* xh0 = nh + size_t(tok) * (4 * K_SIZE);
  _Pragma("clang loop unroll(disable)")
  for (int g = k_lane; g < in_vec_size_g; g += K_LANES) {
    const float sh_v = float(srow_h[g]), bh_v = float(brow_h[g]);
    _Pragma("clang loop unroll(disable)")
    for (int sc = 0; sc < GS / SUB; ++sc) {
      const int k0 = g * GS + sc * SUB;
      float w_dq[SUB];
      mtp_dequantize_wide8<BITS>(wrow_h + k0 * BITS / 8, sh_v, bh_v, w_dq);
      #pragma unroll
      for (int v = 0; v < 4; ++v) {
        const device T* xc = xh0 + size_t(v) * K_SIZE + k0;
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < SUB; ++i) acc += float(xc[i]) * w_dq[i];
        res_h[v] += acc;
      }
    }
  }
}
#pragma unroll
for (int v = 0; v < 4; ++v) {
  res_h[v] += simd_shuffle_down(res_h[v], 4);
  res_h[v] += simd_shuffle_down(res_h[v], 2);
  res_h[v] += simd_shuffle_down(res_h[v], 1);
}
if (k_lane == 0) {
  #pragma unroll
  for (int v = 0; v < 4; ++v) {
    y[(size_t(tok) * 4 + size_t(v)) * N_SIZE + out_row] = pe + T(res_h[v]);
  }
}
""",
        header: mtpWideHeader,
        ensureRowContiguous: true)
}
