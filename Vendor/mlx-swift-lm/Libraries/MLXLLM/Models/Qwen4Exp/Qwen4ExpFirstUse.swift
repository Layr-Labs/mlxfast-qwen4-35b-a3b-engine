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
    /// `DARKBLOOM_QWEN4_FIRST_USE_LATE=0`: skips the five late programs below.
    static let lateEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FIRST_USE_LATE")
    private static var allWidths: [Int] { Array(1 ... 4) + CBv2CopiedWide.widths }

    static func prepare(_ layers: [Qwen4ExpDecoderLayer], head: Linear? = nil) {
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
        if decodeTail {
            run("seed mixer tail") { seedMixerTail() }
            run("draft projections") { draftProjections() }
            run("block products") { blockProducts() }
            run("draft four-bit rows") { draftFourBitRows() }
        }
        if lateEnabled {
            run("late head") { lateHead(head) }
            run("late programs") { latePrograms(layers) }
        }
        Memory.clearCache()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let end = failed.isEmpty ? "" : ", failed: \(failed.joined(separator: ", "))"
        FileHandle.standardError.write(
            Data("[qwen4-first-use] \(count) results, \(String(format: "%.0f", ms)) ms\(end)\n".utf8))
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
            let wChunks = (0 ..< w / 4).map { _ in MLXArray.zeros([1, 4, 2048], dtype: .bfloat16) }
            eval(wIds, wRows)
            let wMoved = wRows.transposed(0, 2, 1, 3)
            let wWritten = wIds + MLXArray(Int32(0))
            eval(wWritten)
            let wa = wWritten[0...]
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
            for tokens in allWidths {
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
            let wideQMV: [(Int, Int, [Bool?])] = [
                (2048, 12_352, [nil]), (4096, 2048, [nil]), (2048, 8192, [nil, true]),
                (2048, 2048, [nil]), (2048, 512, [nil]), (2048, 640, [nil]), (2048, 128, [nil]),
            ]
            for (wk, wn, mts) in wideQMV {
                let w = MLXArray.zeros([wn, wk * 8 / 32], dtype: .uint32)
                let s = MLXArray.zeros([wn, wk / 64], dtype: .bfloat16)
                let b = MLXArray.zeros([wn, wk / 64], dtype: .bfloat16)
                let x = rows(8, wk, 108 + wn)
                for mt in mts {
                    if let y = Qwen4ExpAffineQMV.tryMatmul(
                        x: x, weight: w, scales: s, biases: b, bits: 8, groupSize: 64, multiToken: mt)
                    { out.append(y) }
                }
            }
            let wideVectors = [8] + CBv2CopiedWide.widths.sorted()
            for bits in [4, 6, 8] {
                let w = MLXArray.zeros([512, k * bits / 32], dtype: .uint32)
                let s = MLXArray.zeros([512, k / 64], dtype: .bfloat16)
                let b = MLXArray.zeros([512, k / 64], dtype: .bfloat16)
                for vectors in wideVectors {
                    out.append(quantizedMM(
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

    /// `DARKBLOOM_QWEN4_FIRST_USE_DECODE=0` skips the four groups below.
    private static let decodeTail = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FIRST_USE_DECODE")

    /// The output head's unsplit 4-bit product at the wide opening's 24 and 32
    /// rows. Above 8,192 outputs MLX takes its unsplit `affine_qmm_t_nax`
    /// (`batch_0`); the load's few-row products use 512-wide banks (split form),
    /// so this pipeline is otherwise built in the first timed decode.
    private static func lateHead(_ head: Linear?) -> [MLXArray] {
        guard let q = head as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bias == nil, let biases = q.biases,
            q.weight.dtype == .uint32, q.bits == 4, q.groupSize == 64,
            q.weight.dim(0) > 8_192, q.weight.dim(1) * 32 == q.bits * 2048
        else { return [] }
        var out = [MLXArray]()
        for tokens in [24, 32] {
            let x = rows(tokens, 2048, 300 + tokens).reshaped([tokens, 2048])
            out.append(
                quantizedMM(
                    x, q.weight, scales: q.scales, biases: biases, transpose: true,
                    groupSize: q.groupSize, bits: q.bits, mode: q.mode))
        }
        return out
    }

    /// The remaining four pipelines the first decode round built:
    /// - the draft head's next-state compiled expression (`Qwen4ExpMTPNextState`);
    /// - the copied window's keys-only q/k norm and RoPE (q = k, two key heads,
    ///   widths 2 ... 4, the call `Qwen4ExpCopyCache` and the prime-ahead make);
    /// - the seed row's float32 pick (`qwen4_greedy_pick_partial`, 8,192 columns
    ///   a group);
    /// - the seed row's bf16 non-finite flags (the `x - x` elementwise Subtract
    ///   at 248,320 elements, past MLX's 65,536-element program boundary).
    private static func latePrograms(_ layers: [Qwen4ExpDecoderLayer]) -> [MLXArray] {
        var out = [MLXArray]()
        if Qwen4ExpMTPNextState.strength != nil {
            out += Qwen4ExpMTPNextState.warm()
        }
        if let attention = layers.lazy.compactMap(\.selfAttn).first,
            attention.kvHeads == 2, attention.headDim == 256, attention.ropeDims > 0
        {
            let offsets = MLXArray([Int32(0)])
            for width in 2 ... 4 {
                let k = MLXArray.zeros([1, width, 2, 256], dtype: .bfloat16)
                if let y = Qwen4ExpQSAQKKernel.apply(
                    q: k, k: k, qWeight: attention.kNorm.weight,
                    kWeight: attention.kNorm.weight, eps: attention.qNorm.eps,
                    offsets: offsets, rotaryDim: attention.ropeDims, base: attention.ropeBase)
                {
                    out += [y.queries, y.keys]
                }
            }
        }
        let vocab = 248_320
        if let picked = CBv2ParallelArgMax.pick(
            MLXArray.zeros([1, vocab], dtype: .float32))
        {
            out += [picked.tokens, picked.nonFinite]
        }
        let logits = MLXArray.zeros([1, vocab], dtype: .bfloat16)
        out.append(isNaN(sum(logits - logits, axes: [1])).asType(.int32))
        return out
    }

    /// The mixer tail that ends the seed rows, evaluated with the first round.
    private static func seedMixerTail() -> [MLXArray] {
        let plan = Qwen4ExpHCFused.PrefillPlan(hidden: 2048, hcCount: 4)
        let y = Qwen4ExpHCFused.tail(
            plan, up: rows(9, 8192, 60), normed: rows(9, 8192, 61), injectRaw: rows(9, 4, 62))
        return [y.0, y.1]
    }

    /// The draft layer's 6-bit products: one row of q/k/v in one launch, and eight rows.
    private static func draftProjections() -> [MLXArray] {
        func bank(_ outputs: Int) -> (MLXArray, MLXArray, MLXArray, Int, Int) {
            (MLXArray.zeros([outputs, 2048 * 6 / 32], dtype: .uint32),
             MLXArray.zeros([outputs, 32], dtype: .bfloat16),
             MLXArray.zeros([outputs, 32], dtype: .bfloat16), 6, 64)
        }
        let one = bank(512)
        var out = Qwen4ExpAffineQMV.tryMulti(
            x: rows(1, 2048, 63), projections: [bank(8192), one, one]) ?? []
        out.append(
            quantizedMM(
                rows(8, 2048, 64), one.0, scales: one.1, biases: one.2,
                transpose: true, groupSize: 64, bits: 6))
        return out
    }

    /// MLX's batched bf16 products with a transposed right side, at row and
    /// column counts that are and are not whole blocks (64 and 128).
    private static func blockProducts() -> [MLXArray] {
        var out = [MLXArray]()
        for m in [32, 64] {
            for n in [128, 160] {
                let q = MLXRandom.normal([1, 2, 8, m, 256], key: MLXRandom.key(UInt64(0x4655_0070 + m + n)))
                    .asType(.bfloat16)
                let k = MLXRandom.normal([1, 2, 1, n, 256], key: MLXRandom.key(UInt64(0x4655_0170 + m + n)))
                    .asType(.bfloat16)
                out.append(matmul(q, k.swappedAxes(-1, -2)))
            }
        }
        return out
    }

    /// The draft layer's 4-bit one-row products: `o` (4096 -> 2048) through the same call the
    /// draft layer makes, with and without the tiled form, and `fc_embedding` (2048 -> 2048)
    /// through MLX's one-vector product (its path when the fused inputs decline).
    private static func draftFourBitRows() -> [MLXArray] {
        func bank(_ inputs: Int, _ outputs: Int) -> QuantizedLinear {
            QuantizedLinear(
                weight: MLXArray.zeros([outputs, inputs * 4 / 32], dtype: .uint32), bias: nil,
                scales: MLXArray.zeros([outputs, inputs / 64], dtype: .bfloat16),
                biases: MLXArray.zeros([outputs, inputs / 64], dtype: .bfloat16),
                groupSize: 64, bits: 4, mode: .affine)
        }
        let o = bank(4096, 2048), fc = bank(2048, 2048)
        var out = [MLXArray]()
        for tile in [nil, true] as [Bool?] {
            out.append(Qwen4ExpAffineQMM.apply(o, rows(1, 4096, 65), tile: tile))
        }
        out.append(fc(rows(1, 2048, 66)))
        return out
    }
}
