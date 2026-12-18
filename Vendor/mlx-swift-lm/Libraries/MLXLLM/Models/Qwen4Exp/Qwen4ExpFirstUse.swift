// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Builds, while the model loads, the pipelines that a request's first
/// speculative decode would otherwise build inside the timed window.
///
/// A ranked leg is a fresh process: it loads, warms the serial stepper, runs
/// the prompt phase through that stepper and then starts the engine for the
/// timed decode. Nothing before the timed decode runs a verify window, a
/// draft or a pair, so every pipeline used only there (the weight reads beside
/// the windows, the one-row mixer, the n-gram ids of a window, the small
/// integer ops of the acceptance, the strided copies, MLX's few-row quantized
/// products and vector attention) is made in the first rounds, between the
/// host's encoding and the GPU.
///
/// Each is launched once here on constant or random arrays of the shapes the
/// rounds use. No token, no forward pass, no request state; results are
/// evaluated and dropped, nothing is selected or cached by value. Pipelines
/// MLX keeps per process are the only effect. A path that does not apply on
/// this model or device returns nothing. `DARKBLOOM_QWEN4_FIRST_USE=0` skips it.
enum Qwen4ExpFirstUse {
    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FIRST_USE")
    private static var allWidths: [Int] { Array(1 ... 4) + CBv2CopiedWide.widths }

    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        guard enabled, !layers.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var count = 0
        var failed: [String] = []
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        func run(_ name: String, _ body: () -> [MLXArray]) {
            do {
                try withError { error in
                    let outputs = body()
                    try error.check()
                    try checkedEval(outputs)
                    try error.check()
                    count += outputs.count
                }
            } catch { failed.append(name) }
        }
        run("weight reads") { weightReads(layers) }
        run("one-row mixer") { oneRowMixer(layers) }
        run("n-gram ids") { ngramIDs(layers) }
        run("acceptance") { acceptance() }
        run("copies") { copies() }
        run("few-row products") { fewRowProducts() }
        run("vector attention") { vectorAttention() }
        Memory.clearCache()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let end = failed.isEmpty ? "" : ", failed: \(failed.joined(separator: ", "))"
        FileHandle.standardError.write(
            Data("[qwen4-first-use] \(count) results, \(String(format: "%.0f", ms)) ms\(end)\n".utf8))
    }

    /// Pre-warms the actual module paths used by wide copied verify windows
    /// (`embedTokens`, `PLE`, `HC` chunks, `GDN` in/out projections, `QSA`
    /// projections/norms/RoPE, and `planeHead.pickWide`) for each active width
    /// in `CBv2CopiedWide.widths` so no wide kernel compiles lazily in decode.
    static func prepareWidePass(
        _ textModel: Qwen4ExpTextModel,
        tile4: Qwen4ExpVerifyTile8.Window?,
        hc4: Qwen4ExpHCWindow.Window?,
        planeHead: Qwen4ExpPlaneHead
    ) {
        let layers = textModel.model.layers
        guard enabled, !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
            !layers.isEmpty
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var count = 0
        var failed: [String] = []
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let hiddenSize = textModel.configuration.hiddenSize
        let hcHidden = textModel.configuration.hcCount * hiddenSize
        let validLimit = Qwen4ExpReservedTokenMask.reservedIDs.lowerBound
        let gdnLayer = layers.first { $0.linearAttn != nil }
        let attnLayer = layers.first { $0.selfAttn != nil }
        let pleLayer = layers.first { $0.ple != nil }
        func run(_ name: String, width: Int, _ body: () -> [MLXArray]) {
            do {
                try withError { error in
                    let outputs = Qwen4ExpWideWindow.$tile4.withValue(tile4) {
                        Qwen4ExpWideWindow.$hc4.withValue(hc4) {
                            Qwen4ExpWideWindow.$rows.withValue(width) {
                                body()
                            }
                        }
                    }
                    try error.check()
                    try checkedEval(outputs)
                    try error.check()
                    count += outputs.count
                }
            } catch { failed.append(name) }
        }
        for w in CBv2CopiedWide.widths {
            run("embed+ple-\(w)", width: w) {
                let ids = MLXArray.zeros([1, w], dtype: .int32)
                let embedded = textModel.model.embedTokens(ids)
                var out = [embedded]
                if let ple = pleLayer?.ple {
                    let pleIn =
                        (ple.keyProj as? QuantizedLinear).map { $0.scales.dim(-1) * $0.groupSize }
                        ?? ple.keyProj.weight.dim(-1)
                    let pe = rows(w, pleIn, 300 + w)
                    let hyper = rows(w, hcHidden, 320 + w)
                    let rawKeys = Qwen4ExpAffineQMM.apply(ple.keyProj, pe)
                    let values = Qwen4ExpAffineQMM.apply(ple.valueProj, pe)
                    out += [ple.normKey(rawKeys), values, ple.normQuery(hyper)]
                }
                return out
            }
            if let layer = gdnLayer ?? attnLayer {
                run("hc-\(w)", width: w) {
                    let hyper = rows(w, hcHidden, 340 + w)
                    let (attnMixed, attnHyper, attnInject) = layer.attnHyperConnection(hyper)
                    var out = [attnMixed, attnHyper, attnInject,
                               textModel.model.hyperConnectionMixer.mix(hyper)]
                    let branch = rows(w, hiddenSize, 360 + w)
                    if layer.mlpHyperConnection.canInjectThenProject(
                        branch: branch, hyper: attnHyper, injection: attnInject)
                    {
                        let y = layer.mlpHyperConnection.injectThenProject(
                            branch: branch, hyper: attnHyper, injection: attnInject)
                        out += [y.0, y.1, y.2]
                    }
                    out.append(
                        layer.materialize(
                            .pending(branch: branch, hyper: attnHyper, injection: attnInject)))
                    return out
                }
            }
            if let gdn = gdnLayer?.linearAttn {
                run("gdn-\(w)", width: w) {
                    let x = rows(w, hiddenSize, 380 + w)
                    let proj = gdn.projectInputs(x, B: 1, S: w)
                    let outIn = rows(w, gdn.numVHeads * gdn.headVDim, 400 + w)
                    let outProj = Qwen4ExpAffineQMM.apply(
                        gdn.outProj, outIn, tile: gdn.qwen4Tile ? true : nil)
                    return [proj.qkv, proj.z, proj.b, proj.a, outProj]
                }
            }
            if let attn = attnLayer?.selfAttn {
                run("qsa-\(w)", width: w) {
                    let x = rows(w, hiddenSize, 420 + w)
                    let qRaw = Qwen4ExpAffineQMM.apply(attn.qProj, x)
                    let kRaw = Qwen4ExpAffineQMM.apply(attn.kProj, x)
                    let vRaw = Qwen4ExpAffineQMM.apply(attn.vProj, x)
                    let oIn = rows(w, attn.attentionHeads * attn.headDim, 440 + w)
                    let oOut = Qwen4ExpAffineQMM.apply(
                        attn.oProj, oIn, tile: attn.tileOutProjection ? true : nil)
                    let qHalf = attn.attentionHeads * attn.headDim
                    let q = qRaw[0..., 0..., 0 ..< qHalf]
                        .reshaped(1, w, attn.attentionHeads, attn.headDim)
                        .transposed(0, 2, 1, 3)
                    let k = kRaw.reshaped(1, w, attn.kvHeads, attn.headDim)
                        .transposed(0, 2, 1, 3)
                    let qRope = attn.rope(attn.qNorm(q), offset: 64)
                    let kRope = attn.rope(attn.kNorm(k), offset: 64)
                    let idxQK = Qwen4ExpAffineQMM.apply(attn.indexer.indexQKProj, x)
                    return [qRaw, kRaw, vRaw, oOut, qRope, kRope, idxQK]
                }
            }
            if planeHead.supportsWide(width: w, limit: validLimit),
                planeHead.admitPair8(limit: validLimit)
            {
                run("head-\(w)", width: w) {
                    let mixed = rows(w, hiddenSize, 460 + w)
                    let seeds = MLXArray(Array(repeating: Int32(-1), count: w))
                    guard
                        let picked = planeHead.pickWide(
                            textModel.lmHead, mixed: mixed, limit: validLimit, seedTokens: seeds)
                    else { return [] }
                    return [picked.tokens, picked.nonFinite]
                }
            }
        }
        Memory.clearCache()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let end = failed.isEmpty ? "" : ", failed: \(failed.joined(separator: ", "))"
        FileHandle.standardError.write(
            Data(
                "[qwen4-first-use-wide] \(count) results, \(String(format: "%.0f", ms)) ms\(end)\n"
                    .utf8))
    }

    private static func rows(_ tokens: Int, _ width: Int, _ seed: Int) -> MLXArray {
        MLXRandom.normal([1, tokens, width], key: MLXRandom.key(UInt64(0x4655_0000 + seed)))
            .asType(.bfloat16)
    }

    /// `Qwen4ExpWeightWarm` at each window width, on a DeltaNet and an
    /// attention layer's banks. No pair is open here (`pairTouch` is nil), so
    /// every call takes the read a single window takes; the pair's second
    /// window only waits on the first one's read and builds nothing.
    private static func weightReads(_ layers: [Qwen4ExpDecoderLayer]) -> [MLXArray] {
        typealias Warm = Qwen4ExpWeightWarm
        var out = [MLXArray]()
        let chosen = [layers.first { $0.isLinear }, layers.first { !$0.isLinear }].compactMap { $0 }
        for layer in chosen {
            let up = (layer.mlpHyperConnection.inputMixWeightUp as? QuantizedLinear)?.weight
            let attnUp = (layer.attnHyperConnection.inputMixWeightUp as? QuantizedLinear)?.weight
            let shared = [
                layer.mlp.sharedExpert.gateProj.weight, layer.mlp.sharedExpert.upProj.weight,
            ]
            for tokens in allWidths {
                let x = rows(tokens, 2048, tokens)
                let anchor = rows(tokens, 2048, 8 + tokens)
                if let gdn = layer.linearAttn {
                    out.append(
                        Warm.beforeAttnIn(
                            x, mixerUp: attnUp, weights: [gdn.inProjQKV.weight], anchor: anchor))
                    out.append(
                        Warm.before(x, .recurrentOut, weights: [gdn.outProj.weight], anchor: anchor))
                }
                if let attention = layer.selfAttn {
                    out.append(
                        Warm.beforeAttnIn(
                            x, mixerUp: attnUp, weights: [attention.qProj.weight], anchor: anchor))
                    out.append(
                        Warm.before(x, .attentionOut, weights: [attention.oProj.weight], anchor: anchor))
                }
                out.append(Warm.beforeMLP(x, mixerUp: up, weights: shared, anchor: anchor))
                out.append(Warm.beforeMLP(x, mixerUp: nil, weights: shared, anchor: anchor))
            }
        }
        return out
    }

    /// The mixer of one row, with and without a pending injection.
    private static func oneRowMixer(_ layers: [Qwen4ExpDecoderLayer]) -> [MLXArray] {
        guard let layer = layers.first(where: { $0.ple == nil }) else { return [] }
        let (branch, hyper) = (rows(1, 2048, 20), rows(1, 8192, 21))
        let injection = (sigmoid(rows(1, 4, 22)) * 2).asType(.bfloat16)
        var out = [MLXArray]()
        for mixer in [layer.attnHyperConnection, layer.mlpHyperConnection] {
            if mixer.canInjectThenProject(branch: branch, hyper: hyper, injection: injection) {
                let y = mixer.injectThenProject(branch: branch, hyper: hyper, injection: injection)
                out += [y.0, y.1, y.2]
            }
            let z = mixer(hyper)
            out += [z.0, z.2]
        }
        return out
    }

    /// The n-gram ids of windows of one to four tokens, on a constant history.
    private static func ngramIDs(_ layers: [Qwen4ExpDecoderLayer]) -> [MLXArray] {
        guard let ple = layers.first(where: { $0.ple != nil })?.ple else { return [] }
        let tables = ple.tables
        return allWidths.compactMap { width in
            let history = MLXArray.zeros([1, tables.ngramSize - 1 + width], dtype: .int64)
            return Qwen4ExpNGramIDKernel.apply(history: history, inputWidth: width, tables: tables)
        }
    }

    /// `CBv2NonFiniteLogits` and the first mismatch of `prefoldVerifyWindow`,
    /// the same ops on the same shapes.
    private static func acceptance() -> [MLXArray] {
        var out = [MLXArray]()
        for width in allWidths {
            for shape in [[width], [1, width]] {
                let flags = MLXArray.zeros(shape, dtype: .int32) + MLXArray(Int32(1))
                let targets = MLXArray.zeros(shape, dtype: .int32) + MLXArray(Int32(2))
                eval(flags, targets)
                out.append(flags .!= 0)
                out.append(flags .== targets)
                out.append(which(flags .!= 0, MLXArray(Int32(-1)), targets.asType(.int32)))
                out.append(which(flags .!= 0, targets, flags))
                out.append(maximum(targets, MLXArray(Int32(0))))
            }
            guard width > 1 else { continue }
            let k = width - 1
            let tokens = MLXArray.zeros([1, width], dtype: .int32) + MLXArray(Int32(3))
            let drafts = MLXArray.zeros([1, k], dtype: .int32) + MLXArray(Int32(3))
            let indices = MLXArray((0 ..< k).map { Int32($0) }).reshaped(1, k)
            eval(tokens, drafts, indices)
            let matches = drafts .== tokens[0..., 0 ..< k]
            out.append(
                MLX.where(matches, MLXArray(Int32(k)), indices).min(axis: 1).asType(.int32))
            out.append(cumprod(matches.asType(.int32), axis: 1).sum(axis: 1).asType(.int32))
        }
        return out
    }

    /// The array copies of a window: a small and a large update in place of an
    /// array that is still held, a strided row and strided heads.
    private static func copies() -> [MLXArray] {
        let ids = MLXArray.zeros([1, 8], dtype: .int32)
        let heads = MLXArray.zeros([1, 2, 256, 256], dtype: .bfloat16)
        let rows = MLXArray.zeros([1, 4, 2, 256], dtype: .bfloat16)
        eval(ids, heads, rows)
        let moved = rows.transposed(0, 2, 1, 3)
        let written = ids + MLXArray(Int32(0))
        let filled = heads + MLXArray(0, dtype: .bfloat16)
        eval(written, filled)
        var (a, b) = (written[0...], filled[0...])
        a[0..., 0 ..< 4] = ids[0..., 0 ..< 4]
        b[0..., 0..., 0 ..< 4, 0...] = moved
        let out = [
            a, b, contiguous(heads[0, 0, 0, .stride(by: 2)]), contiguous(moved),
            concatenated([moved, moved], axis: 2),
        ]
        eval(out)
        var wideOut = [MLXArray]()
        for w in CBv2CopiedWide.widths {
            let wIds = MLXArray.zeros([1, w], dtype: .int32)
            let wRows = MLXArray.zeros([1, w, 2, 256], dtype: .bfloat16)
            let wChunks = (0 ..< w / 4).map { _ in
                MLXArray.zeros([1, 4, 2048], dtype: .bfloat16)
            }
            eval(wIds, wRows)
            let wMoved = wRows.transposed(0, 2, 1, 3)
            let wWritten = wIds + MLXArray(Int32(0))
            eval(wWritten)
            var wa = wWritten[0...]
            wa[0..., 0 ..< w] = wIds[0..., 0 ..< w]
            let part = [wa, wWritten, contiguous(wMoved), concatenated(wChunks, axis: 1)]
            eval(part)
            wideOut += part
        }
        // Both sources live until here, so neither update could take their buffer.
        return out + [written, filled] + wideOut
    }

    /// Few-row quantized products on zero banks: the Qwen4 decode QMV at the
    /// 8-bit 2048-wide shapes its windows take (one pipeline per shape, every
    /// row count; the route is the one serving picks for that row count), and
    /// MLX's few-vector product at 4 and 8 bits, group 64, for two to four
    /// vectors (its pipeline depends on the vector count, not the shape).
    private static func fewRowProducts() -> [MLXArray] {
        var out = [MLXArray]()
        let k = 2048
        for (bits, outputs) in [(8, 2048), (8, 8192)] {
            let w = MLXArray.zeros([outputs, k * bits / 32], dtype: .uint32)
            let s = MLXArray.zeros([outputs, k / 64], dtype: .bfloat16)
            let b = MLXArray.zeros([outputs, k / 64], dtype: .bfloat16)
            for tokens in 1 ... 4 {
                if let y = Qwen4ExpAffineQMV.tryMatmul(
                    x: rows(tokens, k, 30 + tokens), weight: w, scales: s, biases: b,
                    bits: bits, groupSize: 64)
                {
                    out.append(y)
                }
            }
        }
        for bits in [4, 8] {
            let w = MLXArray.zeros([512, k * bits / 32], dtype: .uint32)
            let s = MLXArray.zeros([512, k / 64], dtype: .bfloat16)
            let b = MLXArray.zeros([512, k / 64], dtype: .bfloat16)
            for vectors in 2 ... 4 {
                out.append(
                    quantizedMM(
                        rows(vectors, k, 40 + vectors), w, scales: s, biases: b,
                        transpose: true, groupSize: 64, bits: bits))
            }
        }
        if !CBv2CopiedWide.widths.isEmpty {
            let wideQMVShapes: [(k: Int, n: Int, tokens: [Int], multi: [Bool?])] = [
                (2048, 12_352, [8], [nil]),
                (4096, 2048, [8], [nil]),
                (2048, 8192, [8], [nil, true]),
                (2048, 8192, [16], [nil]),
                (2048, 2048, [8, 16], [nil]),
                (2048, 512, [8, 16], [nil]),
                (2048, 640, [8, 16], [nil]),
                (2048, 128, [8, 16], [nil]),
            ]
            for shape in wideQMVShapes {
                let w = MLXArray.zeros([shape.n, shape.k * 8 / 32], dtype: .uint32)
                let s = MLXArray.zeros([shape.n, shape.k / 64], dtype: .bfloat16)
                let b = MLXArray.zeros([shape.n, shape.k / 64], dtype: .bfloat16)
                for tokens in shape.tokens {
                    let x = rows(tokens, shape.k, 100 + tokens + shape.n)
                    for mt in shape.multi {
                        if let y = Qwen4ExpAffineQMV.tryMatmul(
                            x: x, weight: w, scales: s, biases: b,
                            bits: 8, groupSize: 64, multiToken: mt)
                        {
                            out.append(y)
                        }
                    }
                }
            }
            for bits in [4, 8] {
                let w = MLXArray.zeros([512, k * bits / 32], dtype: .uint32)
                let s = MLXArray.zeros([512, k / 64], dtype: .bfloat16)
                let b = MLXArray.zeros([512, k / 64], dtype: .bfloat16)
                for vectors in [8, 16, 32] {
                    out.append(
                        quantizedMM(
                            rows(vectors, k, 200 + vectors), w, scales: s, biases: b,
                            transpose: true, groupSize: 64, bits: bits))
                }
            }
        }
        return out
    }

    /// MLX's one-pass vector attention at head width 256 (bf16): one query
    /// row without a mask and a causal window of four, on a short history.
    private static func vectorAttention() -> [MLXArray] {
        let keys = MLXRandom.normal([1, 2, 64, 256], key: MLXRandom.key(0x4655_0050))
            .asType(.bfloat16)
        let values = MLXRandom.normal([1, 2, 64, 256], key: MLXRandom.key(0x4655_0051))
            .asType(.bfloat16)
        let scale = 1 / Float(256).squareRoot()
        var out = [MLXArray]()
        for (tokens, mask) in [
            (1, MLXFast.ScaledDotProductAttentionMaskMode.none), (4, .causal),
        ] {
            let queries = MLXRandom.normal(
                [1, 16, tokens, 256], key: MLXRandom.key(UInt64(0x4655_0060 + tokens))
            ).asType(.bfloat16)
            out.append(
                MLXFast.scaledDotProductAttention(
                    queries: queries, keys: keys, values: values, scale: scale, mask: mask))
        }
        return out
    }
}
