// Copyright © 2026 Eigen Labs.
//
// Fused Lightning MTP input fusion (`Qwen4ExpMTPModule.fuseInputs`) for 1...16
// token windows (chained draft steps, prefold verify windows, copy catch-ups).
// Launch A: `qwen4_mtp_fuse_embed_norms` (fused 8-bit embed + dual RMSNorm) or
// `qwen4_mtp_fuse_norms`. Launch B (`T = 1`): `qwen4_mtp_fuse_fc_r1` (fused
// `qmv_fast` + `qmv_wide` `k_lanes=8`, `<= 55` GPR, 2 SGs/TG, 0 B TGP, no
// barrier), supporting `(BITS_E, BITS_H) in {4, 6, 8}` with `groupSize == 64`.
// `embedNorms` is decoupled from `fc` bits so `W=1` stays 2 launches.
// Bit-checked at load against stock `fcEmbedding` + `fcHidden`.
// Switches: `DARKBLOOM_QWEN4_MTP_FUSE_INPUTS=0`,
// `DARKBLOOM_QWEN4_MTP_FUSE_FC_LOWGPR=0|1|force`,
// `DARKBLOOM_QWEN4_MTP_FUSE_EMBED_NORMS=0|1|force`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpMTPFuseInputs {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_FUSE_INPUTS"
    static let maxTokens = 16

    private enum SwitchMode { case off, auto, force }
    private static func switchMode(_ key: String) -> SwitchMode {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return .off }
        return raw == "force" ? .force : .auto
    }

    static let enabledByEnvironment: Bool = switchMode(envFlag) != .off
    private static let fcLowGPRMode = switchMode("DARKBLOOM_QWEN4_MTP_FUSE_FC_LOWGPR")
    private static let embedNormsMode = switchMode("DARKBLOOM_QWEN4_MTP_FUSE_EMBED_NORMS")

    private struct NormKey: Hashable {
        let dtype: DType; let weightDType: DType; let batch: Int; let tokens: Int
    }
    private struct EmbedNormKey: Hashable {
        let dtype: DType; let weightDType: DType
        let vocab: Int; let groups: Int; let groupSize: Int; let batch: Int; let tokens: Int
    }
    private struct FCKey: Hashable {
        let dtype: DType; let bitsE: Int; let bitsH: Int; let batch: Int; let tokens: Int
    }
    private struct EmbedBound {
        let embedId: ObjectIdentifier
        let wPtr: UnsafeMutableRawPointer?; let sPtr: UnsafeMutableRawPointer?; let bPtr: UnsafeMutableRawPointer?
        let weight: MLXArray; let scales: MLXArray; let biases: MLXArray
        let vocab: Int; let groups: Int; let groupSize: Int
    }
    private struct Selection {
        let single: Bool; let multi: Bool; let fcSingle: Bool
        let embedSingle: Bool; let embedMulti: Bool; let embed: EmbedBound?
    }
    private typealias Banks = (fcE: QuantizedLinear, bE: MLXArray, fcH: QuantizedLinear, bH: MLXArray)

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

    private static func compatibleNorms(_ module: Qwen4ExpMTPModule) -> Bool {
        enabledByEnvironment && Device.defaultDevice().deviceType == .gpu
            && module.hiddenSize == 2_048 && module.hcCount == 4
            && module.preFcNormEmbedding.groupSize == nil && module.preFcNormEmbedding.dimensions == 2_048
            && module.preFcNormHidden.groupSize == nil && module.preFcNormHidden.dimensions == 8_192
            && module.preFcNormEmbedding.eps == module.preFcNormHidden.eps
            && module.preFcNormEmbedding.weight.shape == [2_048]
            && module.preFcNormHidden.weight.shape == [8_192]
            && module.preFcNormEmbedding.weight.dtype == module.preFcNormHidden.weight.dtype
            && [.bfloat16, .float32].contains(module.preFcNormEmbedding.weight.dtype)
    }

    private static func compatibleFC(_ module: Qwen4ExpMTPModule) -> Banks? {
        guard compatibleNorms(module),
            let fcE = module.fcEmbedding as? QuantizedLinear,
            let fcH = module.fcHidden as? QuantizedLinear,
            ObjectIdentifier(type(of: fcE)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: fcH)) == ObjectIdentifier(QuantizedLinear.self),
            fcE.bias == nil, fcH.bias == nil, fcE.mode == .affine, fcH.mode == .affine,
            [4, 6, 8].contains(fcE.bits), [4, 6, 8].contains(fcH.bits),
            fcE.groupSize == 64, fcH.groupSize == 64,
            let bE = fcE.biases, let bH = fcH.biases,
            fcE.weight.shape == [2_048, 2_048 * fcE.bits / 32],
            fcH.weight.shape == [2_048, 2_048 * fcH.bits / 32],
            fcE.scales.shape == [2_048, 32], fcH.scales.shape == [2_048, 32],
            bE.shape == [2_048, 32], bH.shape == [2_048, 32],
            fcE.weight.dtype == .uint32, fcH.weight.dtype == .uint32,
            fcE.scales.dtype == .bfloat16, fcH.scales.dtype == .bfloat16,
            bE.dtype == .bfloat16, bH.dtype == .bfloat16
        else { return nil }
        return (fcE, bE, fcH, bH)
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
            compatibleNorms(module)
        else { return nil }
        let banks = (total == 1 && sel.fcSingle) ? compatibleFC(module) : nil
        return launchUnchecked(module, banks: banks, tokenEmbeddings: tokenEmbeddings, hidden: hidden)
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
            compatibleNorms(module)
        else { return nil }
        let banks = (total == 1 && sel.fcSingle) ? compatibleFC(module) : nil
        return launchEmbedUnchecked(module, banks: banks, embed: eb, tokenIds: tokenIds, hidden: hidden)
    }

    private static func finishFC(
        _ module: Qwen4ExpMTPModule, banks: Banks?, normed: [MLXArray],
        batch: Int, tokens: Int, total: Int
    ) -> MLXArray {
        guard total == 1, let banks else {
            let pe = module.fcEmbedding(normed[0].reshaped(batch, tokens, 2_048))
            let ph = module.fcHidden(normed[1].reshaped(batch, tokens, 4, 2_048))
            return (pe.expandedDimensions(axis: -2) + ph).reshaped(batch, tokens, 8_192)
        }
        let bitsE = banks.fcE.bits, bitsH = banks.fcH.bits
        let fKey = FCKey(dtype: .bfloat16, bitsE: bitsE, bitsH: bitsH, batch: batch, tokens: tokens)
        let fLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = fcLaunches[fKey] { return hit }
            let built = fcR1Kernel.prepare(
                template: [("T", DType.bfloat16), ("K_SIZE", 2_048), ("N_SIZE", 2_048), ("GS", 64),
                           ("BITS_E", bitsE), ("BITS_H", bitsH)],
                grid: (32, 2, 256), threadGroup: (32, 2, 1),
                outputShapes: [[batch, tokens, 8_192]], outputDTypes: [.bfloat16])
            if fcLaunches.count < 32 { fcLaunches[fKey] = built }
            return built
        }
        return fLaunch([normed[0], normed[1], banks.fcE.weight, banks.fcE.scales, banks.bE,
                        banks.fcH.weight, banks.fcH.scales, banks.bH])[0]
    }

    private static func launchUnchecked(
        _ module: Qwen4ExpMTPModule, banks: Banks?,
        tokenEmbeddings: MLXArray, hidden: MLXArray
    ) -> MLXArray {
        let batch = tokenEmbeddings.dim(0), tokens = tokenEmbeddings.dim(1), total = batch * tokens
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(module.preFcNormEmbedding.eps)
        let countArr = cachedCount(total)
        let nKey = NormKey(dtype: .bfloat16, weightDType: module.preFcNormEmbedding.weight.dtype, batch: batch, tokens: tokens)
        let nLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = normLaunches[nKey] { return hit }
            let built = normsKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", module.preFcNormEmbedding.weight.dtype)],
                grid: (1_024, 1, total * 2), threadGroup: (1_024, 1, 1),
                outputShapes: [[total, 2_048], [total, 8_192]], outputDTypes: [.bfloat16, .bfloat16])
            if normLaunches.count < 32 { normLaunches[nKey] = built }
            return built
        }
        let normed = nLaunch([tokenEmbeddings, hidden, module.preFcNormEmbedding.weight, module.preFcNormHidden.weight, eps, countArr])
        return finishFC(module, banks: banks, normed: normed, batch: batch, tokens: tokens, total: total)
    }

    private static func launchEmbedNormsOnly(
        _ module: Qwen4ExpMTPModule, embed: EmbedBound, tokenIds: MLXArray, hidden: MLXArray
    ) -> (normed: [MLXArray], batch: Int, tokens: Int, total: Int) {
        let batch = tokenIds.dim(0), tokens = tokenIds.dim(1), total = batch * tokens
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(module.preFcNormEmbedding.eps)
        let countArr = cachedCount(total)
        let flatIds = tokenIds.dtype == .int32 ? tokenIds.reshaped(total) : tokenIds.reshaped(total).asType(.int32)
        let eKey = EmbedNormKey(
            dtype: .bfloat16, weightDType: module.preFcNormEmbedding.weight.dtype,
            vocab: embed.vocab, groups: embed.groups, groupSize: embed.groupSize, batch: batch, tokens: tokens)
        let eLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = embedNormLaunches[eKey] { return hit }
            let built = embedNormsKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", module.preFcNormEmbedding.weight.dtype),
                           ("VOCAB", embed.vocab), ("GROUPS", embed.groups), ("GS", embed.groupSize)],
                grid: (1_024, 1, total * 2), threadGroup: (1_024, 1, 1),
                outputShapes: [[total, 2_048], [total, 8_192]], outputDTypes: [.bfloat16, .bfloat16])
            if embedNormLaunches.count < 32 { embedNormLaunches[eKey] = built }
            return built
        }
        let normed = eLaunch([flatIds, embed.weight, embed.scales, embed.biases, hidden,
                              module.preFcNormEmbedding.weight, module.preFcNormHidden.weight, eps, countArr])
        return (normed, batch, tokens, total)
    }

    private static func launchEmbedUnchecked(
        _ module: Qwen4ExpMTPModule, banks: Banks?, embed: EmbedBound,
        tokenIds: MLXArray, hidden: MLXArray
    ) -> MLXArray {
        let res = launchEmbedNormsOnly(module, embed: embed, tokenIds: tokenIds, hidden: hidden)
        return finishFC(
            module, banks: banks, normed: res.normed, batch: res.batch, tokens: res.tokens,
            total: res.total)
    }

    @discardableResult
    static func preCheck(_ module: Qwen4ExpMTPModule, embedTokens: Embedding? = nil) -> Bool {
        guard compatibleNorms(module) else { return false }
        let id = ObjectIdentifier(module)
        if lock.withLock({ verifiedModules[id] != nil }) { return true }
        let banks = compatibleFC(module)
        func stockNorms(_ e: MLXArray, _ h: MLXArray) -> (MLXArray, MLXArray) {
            (module.preFcNormEmbedding(e), module.preFcNormHidden(h))
        }
        func stockGraph(_ e: MLXArray, _ h: MLXArray, tokens: Int) -> MLXArray {
            (module.fcEmbedding(module.preFcNormEmbedding(e)).expandedDimensions(axis: -2)
                + module.fcHidden(module.preFcNormHidden(h).reshaped(1, tokens, 4, 2_048))).reshaped(1, tokens, 8_192)
        }
        func bitsMatch(_ a: MLXArray, _ b: MLXArray) -> Bool {
            eval(a, b)
            return all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)).item(Bool.self)
        }
        let probes: [(Int, Float)] = [(1, 0.8), (2, 2.5), (4, 0.05), (13, 0.4)]
        // 1. Check normsKernel independently of fc bits (T=1...13).
        var normsOk = true
        for (p, (tokens, scale)) in probes.enumerated() where normsOk {
            let e = (MLXRandom.normal([1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5030 + p * 2))) * scale).asType(.bfloat16)
            let h = (MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5031 + p * 2))) * scale).asType(.bfloat16)
            let nLaunch = launchUnchecked(module, banks: nil, tokenEmbeddings: e, hidden: h)
            normsOk = bitsMatch(stockGraph(e, h, tokens: tokens), nLaunch)
        }
        // 2. Check bit-exact fcR1Kernel (qmv_fast + qmv_wide k_lanes=8) for current (BITS_E, BITS_H).
        var fcDetail = ""
        var r1Ok = normsOk && banks != nil && fcLowGPRMode != .off
        if r1Ok, let banks {
            for (p, scale) in [Float(0.8), 2.5, 0.05].enumerated() where r1Ok {
                let e = (MLXRandom.normal([1, 1, 2_048], key: MLXRandom.key(UInt64(0x4D54_5060 + p * 2))) * scale).asType(.bfloat16)
                let h = (MLXRandom.normal([1, 1, 8_192], key: MLXRandom.key(UInt64(0x4D54_5061 + p * 2))) * scale).asType(.bfloat16)
                let ref = stockGraph(e, h, tokens: 1)
                let cand = launchUnchecked(module, banks: banks, tokenEmbeddings: e, hidden: h)
                r1Ok = bitsMatch(ref, cand)
                if !r1Ok {
                    let mism = (ref.view(dtype: .uint16) .!= cand.view(dtype: .uint16)).asType(.int32).sum().item(Int.self)
                    let md = abs(ref.asType(.float32) - cand.asType(.float32)).max().item(Float.self)
                    fcDetail += " r1(p=\(p),m=\(mism),d=\(String(format: "%.3e", md)))"
                }
            }
        }
        var useSingle = false, useMulti = false, useFCSingle = false
        var useEmbedSingle = false, useEmbedMulti = false, eOk = false
        var embedBound: EmbedBound? = nil
        func makeInputs(tokens: Int) -> ([MLXArray], [MLXArray]) {
            var es = [MLXArray](), hs = [MLXArray]()
            for i in 0 ..< 3 {
                es.append(MLXRandom.normal([1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5100 + tokens * 8 + i))).asType(.bfloat16))
                hs.append(MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5200 + tokens * 8 + i))).asType(.bfloat16))
            }
            eval(es + hs)
            return (es, hs)
        }
        if normsOk {
            let (es1, hs1) = makeInputs(tokens: 1)
            useSingle = (fcLowGPRMode == .force && r1Ok) || ((try? Qwen4ExpKernelChoice.preferAlternative("mtp fuse inputs T=1", outputs: 1) { alt, i in
                [alt ? launchUnchecked(module, banks: r1Ok ? banks : nil, tokenEmbeddings: es1[i], hidden: hs1[i])
                     : stockGraph(es1[i], hs1[i], tokens: 1)]
            }) ?? false)
            if useSingle && r1Ok { useFCSingle = true }
            let (es4, hs4) = makeInputs(tokens: 4)
            useMulti = (try? Qwen4ExpKernelChoice.preferAlternative("mtp fuse inputs T=4", outputs: 1) { alt, i in
                [alt ? launchUnchecked(module, banks: nil, tokenEmbeddings: es4[i], hidden: hs4[i])
                     : stockGraph(es4[i], hs4[i], tokens: 4)]
            }) ?? false
        }

        // 3. Check & race embedNorms independently of fc bits (so W=1 stays 2 launches).
        if let embedTokens, embedNormsMode != .off, let eb = bindEmbed(embedTokens) {
            eOk = true
            for (p, (tokens, scale)) in probes.enumerated() where eOk {
                var rawIds = [Int32]()
                for j in 0 ..< tokens {
                    let pick = j == 0 ? (p == 0 ? 0 : eb.vocab / 2)
                        : (j == tokens - 1 ? eb.vocab - 1 : (j * 19_391 + p * 7_919) % eb.vocab)
                    rawIds.append(Int32(pick))
                }
                let idArr = MLXArray(rawIds, [1, tokens])
                let h = (MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5300 + p))) * scale).asType(.bfloat16)
                let (refE, refH) = stockNorms(embedTokens(idArr), h)
                let cand = launchEmbedNormsOnly(module, embed: eb, tokenIds: idArr, hidden: h).normed
                eOk = bitsMatch(refE.reshaped(tokens, 2_048), cand[0])
                    && bitsMatch(refH.reshaped(tokens, 8_192), cand[1])
            }
            if eOk {
                embedBound = eb
                let activeFCBanks = useFCSingle ? banks : nil
                func chooseEmbed(tokens: Int, label: String, hasInc: Bool) -> Bool {
                    if embedNormsMode == .force { return true }
                    var idBatches = [MLXArray](), hs = [MLXArray]()
                    for i in 0 ..< 3 {
                        var vals = [Int32]()
                        for j in 0 ..< tokens { vals.append(Int32((i * 97 + j * 13_109) % eb.vocab)) }
                        idBatches.append(MLXArray(vals, [1, tokens]))
                        hs.append(MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5400 + tokens * 8 + i))).asType(.bfloat16))
                    }
                    eval(idBatches + hs)
                    let fcForT = tokens == 1 ? activeFCBanks : nil
                    return (try? Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1) { alt, i in
                        if alt {
                            return [launchEmbedUnchecked(module, banks: fcForT, embed: eb, tokenIds: idBatches[i], hidden: hs[i])]
                        }
                        let emb = module.embedRows.apply(embedTokens, idBatches[i]) ?? embedTokens(idBatches[i])
                        return [hasInc ? launchUnchecked(module, banks: fcForT, tokenEmbeddings: emb, hidden: hs[i])
                                       : stockGraph(emb, hs[i], tokens: tokens)]
                    }) ?? false
                }
                useEmbedSingle = chooseEmbed(tokens: 1, label: "mtp fuse embed+inputs T=1", hasInc: useSingle)
                useEmbedMulti = chooseEmbed(tokens: 4, label: "mtp fuse embed+inputs T=4", hasInc: useMulti)
            }
        }
        let ok = normsOk || eOk
        if ok {
            lock.withLock {
                verifiedModules[id] = Selection(
                    single: useSingle, multi: useMulti, fcSingle: useFCSingle,
                    embedSingle: useEmbedSingle, embedMulti: useEmbedMulti,
                    embed: (useEmbedSingle || useEmbedMulti) ? embedBound : nil)
            }
        }
        let fcDesc = banks.map { "\($0.fcE.bits)/\($0.fcH.bits)" } ?? "stock"
        FileHandle.standardError.write(Data(
            "[qwen4-mtp-fuse-inputs] load-time self-check: \(ok ? "ok (fc=\(fcDesc), single=\(useSingle), multi=\(useMulti), fcSingle=\(useFCSingle), embedSingle=\(useEmbedSingle), embedMulti=\(useEmbedMulti), r1Ok=\(r1Ok), eOk=\(eOk)\(fcDetail))" : "mismatched (off)")\n".utf8))
        return ok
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
  constexpr int D = 8192, TG = 1024, BLOCKS = 2;
  const device T* x_row = h + size_t(z) * D;
  device T* y_row = nh + size_t(z) * D;
  float vals[BLOCKS * N_READS], tot = 0.0f;
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    for (int blk = 0; blk < BLOCKS; ++blk) {
      for (int i = 0; i < N_READS; ++i) {
        const float xv = static_cast<float>(x_row[blk * TG * N_READS + t * N_READS + i]);
        vals[blk * N_READS + i] = xv; tot = (xv * xv) + tot;
      }
    }
    tot = 0.0f + tot;
  }
  const float part = simd_sum(tot);
  if (lane == 0) partials[v] = part;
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
    for (int blk = 0; blk < BLOCKS; ++blk) {
      for (int i = 0; i < N_READS; ++i) {
        const int idx = blk * TG * N_READS + t * N_READS + i;
        y_row[idx] = static_cast<T>((vals[blk * N_READS + i] * inv) * (1.0f + static_cast<float>(wh[idx])));
      }
    }
  }
} else {
  constexpr int D = 2048, NS = 16;
  const uint row = z - total;
  float vals[N_READS], tot = 0.0f;
  if (v < uint(NS)) {
    \(loadEmb)
    const float part = simd_sum(tot);
    if (lane == 0) partials[v] = part;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (v < uint(NS)) {
    device T* y_row = ne + size_t(row) * D;
    const float sum = simd_sum(int(lane) < NS ? partials[lane] : 0.0f);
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
}
"""
    }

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

    private static let fcHeader = """
using namespace metal;
template <int bits> inline constexpr short fc_pf() { return bits == 6 ? 4 : 32 / bits; }
template <int bits> inline constexpr short fc_bp() { return bits == 6 ? 3 : 4; }
template <typename T, int N, int bits>
inline float fc_load_x(const device T* x, thread float* xt) {
  float sum = 0.0f;
  if constexpr (bits == 4) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      xt[i] = float(x[i]);
      xt[i + 1] = float(x[i + 1]) / 16.0f;
      xt[i + 2] = float(x[i + 2]) / 256.0f;
      xt[i + 3] = float(x[i + 3]) / 4096.0f;
    }
  } else if constexpr (bits == 6) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      xt[i] = float(x[i]);
      xt[i + 1] = float(x[i + 1]) / 64.0f;
      xt[i + 2] = float(x[i + 2]) / 16.0f;
      xt[i + 3] = float(x[i + 3]) / 4.0f;
    }
  } else if constexpr (bits == 8) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < N; ++i) {
      sum += float(x[i]);
      xt[i] = float(x[i]);
    }
  }
  return sum;
}
template <int N, int bits>
inline float fc_qdot_raw(
    const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
  float accum = 0.0f;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < N / 4; ++i) {
      accum += (xt[4 * i] * (ws[i] & 0x000f)
              + xt[4 * i + 1] * (ws[i] & 0x00f0)
              + xt[4 * i + 2] * (ws[i] & 0x0f00)
              + xt[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if constexpr (bits == 6) {
    const device uint16_t* p = (const device uint16_t*)w;
    const int a = p[0], b = p[1], c = p[2];
    accum += (a & 0x3f) * xt[0];
    accum += (a & 0xc0) * xt[1];
    accum += ((a >> 8) & 0x0f) * (xt[1] * 256.0f);
    accum += ((a >> 8) & 0xf0) * xt[2];
    accum += (b & 0x03) * (xt[2] * 256.0f);
    accum += (b & 0xfc) * xt[3];
    accum += ((b >> 8) & 0x3f) * xt[4];
    accum += ((b >> 8) & 0xc0) * xt[5];
    accum += (c & 0x0f) * (xt[5] * 256.0f);
    accum += (c & 0xf0) * xt[6];
    accum += ((c >> 8) & 0x03) * (xt[6] * 256.0f);
    accum += ((c >> 8) & 0xfc) * xt[7];
  } else if constexpr (bits == 8) {
    // Four contiguous 8-bit weights per aligned 32-bit load: the exact same
    // byte, half and float value, in the same accumulation order as w[i].
    static_assert(N % 4 == 0, "8-bit fc_qdot_raw needs groups of four weights");
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < N; i += 4) {
      const device uint32_t* wp = (const device uint32_t*)(w + i);
      const uint32_t word = wp[0];
      accum += xt[i] * float(half(ushort(word & 0xffu)));
      accum += xt[i + 1] * float(half(ushort((word >> 8) & 0xffu)));
      accum += xt[i + 2] * float(half(ushort((word >> 16) & 0xffu)));
      accum += xt[i + 3] * float(half(ushort((word >> 24) & 0xffu)));
    }
  }
  return scale * accum + sum * bias;
}
template <int bits>
inline void fc_dq_wide8(const device uint8_t* w, float s, float b, thread float* out) {
  if constexpr (bits == 6) {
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
  } else {
    const device uint32_t* p = (const device uint32_t*)w;
    if constexpr (bits == 4) {
      const uint32_t word = p[0];
      const float high = s / 16.0f;
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < 4; ++i) {
        const int byte = int((word >> (8 * i)) & 255u);
        out[2 * i] = s * (byte & 0x0f) + b;
        out[2 * i + 1] = high * (byte & 0xf0) + b;
      }
    } else {
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 2; ++j) {
        const uint32_t word = p[j];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) {
          out[4 * j + i] = s * int((word >> (8 * i)) & 255u) + b;
        }
      }
    }
  }
}
""" + "\n"

    private static let fcR1Kernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_fc_r1",
        inputNames: ["ne", "nh", "we", "se", "be", "wh", "sh", "bh"],
        outputNames: ["y"],
        source: """
constexpr int PF_E = fc_pf<BITS_E>(), BP_E = fc_bp<BITS_E>();
constexpr int VPT_E = PF_E * 2, BLOCK_E = VPT_E * 32, SCALE_STEP_E = GS / VPT_E;
const uint n_tile = threadgroup_position_in_grid.z, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int in_vec_size_g = K_SIZE / GS;
T pe_v;
{
  const int out_row = int(n_tile) * 8 + int(sg) * 4;
  const int in_w = K_SIZE * BP_E / PF_E;
  const device uint8_t* wse = (const device uint8_t*)we + out_row * in_w + int(lane) * 2 * BP_E;
  auto sce = se + out_row * in_vec_size_g + int(lane) / SCALE_STEP_E;
  auto bse = be + out_row * in_vec_size_g + int(lane) / SCALE_STEP_E;
  const device T* xpe = ne + int(lane) * VPT_E;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  for (int k = 0; k < K_SIZE; k += BLOCK_E) {
    float xv[VPT_E];
    const float sum = fc_load_x<T, VPT_E, BITS_E>(xpe, xv);
    r0 += fc_qdot_raw<VPT_E, BITS_E>(wse + 0 * in_w, xv, float(sce[0 * in_vec_size_g]), float(bse[0 * in_vec_size_g]), sum);
    r1 += fc_qdot_raw<VPT_E, BITS_E>(wse + 1 * in_w, xv, float(sce[1 * in_vec_size_g]), float(bse[1 * in_vec_size_g]), sum);
    r2 += fc_qdot_raw<VPT_E, BITS_E>(wse + 2 * in_w, xv, float(sce[2 * in_vec_size_g]), float(bse[2 * in_vec_size_g]), sum);
    r3 += fc_qdot_raw<VPT_E, BITS_E>(wse + 3 * in_w, xv, float(sce[3 * in_vec_size_g]), float(bse[3 * in_vec_size_g]), sum);
    wse += BLOCK_E * BP_E / PF_E; sce += BLOCK_E / GS; bse += BLOCK_E / GS; xpe += BLOCK_E;
  }
  const T pe0 = static_cast<T>(simd_sum(r0));
  const T pe1 = static_cast<T>(simd_sum(r1));
  const T pe2 = static_cast<T>(simd_sum(r2));
  const T pe3 = static_cast<T>(simd_sum(r3));
  const short sg_row = short(lane) / 8;
  pe_v = sg_row == 0 ? pe0 : (sg_row == 1 ? pe1 : (sg_row == 2 ? pe2 : pe3));
}
{
  constexpr int K_LANES = 8, SUB = 8;
  const short k_lane = short(lane) % K_LANES;
  const short sg_row = short(lane) / K_LANES;
  const int out_row = int(n_tile) * 8 + int(sg) * 4 + int(sg_row);
  const int in_w = K_SIZE * BITS_H / 8;
  const device uint8_t* wrow = (const device uint8_t*)wh + out_row * in_w;
  const device T* srow = sh + out_row * in_vec_size_g;
  const device T* brow = bh + out_row * in_vec_size_g;
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
  for (int g = k_lane; g < in_vec_size_g; g += K_LANES) {
    const float sc_v = float(srow[g]), bs_v = float(brow[g]);
    _Pragma("clang loop unroll(disable)")
    for (int sc = 0; sc < GS / SUB; ++sc) {
      const int k0 = g * GS + sc * SUB;
      float w_dq[SUB];
      fc_dq_wide8<BITS_H>(wrow + k0 * BITS_H / 8, sc_v, bs_v, w_dq);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      const device T* x0 = nh + 0 * K_SIZE + k0;
      const device T* x1 = nh + 1 * K_SIZE + k0;
      const device T* x2 = nh + 2 * K_SIZE + k0;
      const device T* x3 = nh + 3 * K_SIZE + k0;
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < SUB; ++i) a0 += float(x0[i]) * w_dq[i];
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < SUB; ++i) a1 += float(x1[i]) * w_dq[i];
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < SUB; ++i) a2 += float(x2[i]) * w_dq[i];
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < SUB; ++i) a3 += float(x3[i]) * w_dq[i];
      h0 += a0; h1 += a1; h2 += a2; h3 += a3;
    }
  }
  h0 += simd_shuffle_down(h0, 4); h0 += simd_shuffle_down(h0, 2); h0 += simd_shuffle_down(h0, 1);
  h1 += simd_shuffle_down(h1, 4); h1 += simd_shuffle_down(h1, 2); h1 += simd_shuffle_down(h1, 1);
  h2 += simd_shuffle_down(h2, 4); h2 += simd_shuffle_down(h2, 2); h2 += simd_shuffle_down(h2, 1);
  h3 += simd_shuffle_down(h3, 4); h3 += simd_shuffle_down(h3, 2); h3 += simd_shuffle_down(h3, 1);
  if (k_lane == 0 && out_row < N_SIZE) {
    y[size_t(0) * N_SIZE + out_row] = pe_v + static_cast<T>(h0);
    y[size_t(1) * N_SIZE + out_row] = pe_v + static_cast<T>(h1);
    y[size_t(2) * N_SIZE + out_row] = pe_v + static_cast<T>(h2);
    y[size_t(3) * N_SIZE + out_row] = pe_v + static_cast<T>(h3);
  }
}
""",
        header: fcHeader,
        ensureRowContiguous: true)
}
