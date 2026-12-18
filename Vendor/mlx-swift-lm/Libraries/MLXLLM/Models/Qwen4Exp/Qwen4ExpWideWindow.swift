// Qwen4ExpWideWindow.swift
//
// Wide copied verify windows (`CBv2CopiedWide`): which windows the target
// serves, and the forward's scope while one runs. Every row keeps a one-token
// decode's bits: experts are not sorted (`CBv2CopiedWide.sortMinimumAssignments`),
// the wide kernels (experts, GDN step, head) are each bit-checked at load
// against the paired kernels with the ordinary route as fallback, and past 16
// rows dense projections run as 16-row calls and HC mixers as 4-row rows.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideWindow {
    /// Rows of the wide verify window the forward is running (0 outside one).
    @TaskLocal static var rows = 0

    /// `DARKBLOOM_QWEN4_WIDE_HC_CHUNKS=0`: HC mixers of a wide window as one
    /// folded (32 rows) or traced (16 rows) call, the earlier form. Default:
    /// 4-row chunks. Read once.
    static let hcChunks: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_HC_CHUNKS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_WIDE_LAYER_ASYNC=0`: a wide window evaluates once at
    /// the end, the earlier form. Default: per-layer submission
    /// (`Qwen4ExpLayerSubmission`) as narrow verify windows. Read once.
    static let layerAsync: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_LAYER_ASYNC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// The model's prepared 4-token HC window (`Qwen4ExpHCWindow`), set with
    /// `rows` for a wide window's 4-row HC chunks, as a 4-row verify sets it.
    @TaskLocal static var hc4: Qwen4ExpHCWindow.Window?

    /// The checked 4-row tile window of the model (`Qwen4ExpVerifyTile8`),
    /// set with `rows` for a wide window's 4-row projection chunks.
    @TaskLocal static var tile4: Qwen4ExpVerifyTile8.Window?

    /// `DARKBLOOM_QWEN4_WIDE_DENSE_CHUNK` = 0 (16-row calls, the earlier form)
    /// | 4 | 8 | 16: one chunk size for every wide dense projection; unset
    /// takes the per-shape choice below. Read once.
    static let denseChunkOverride: Int? = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_DENSE_CHUNK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let value = Int(raw), [0, 4, 8, 16].contains(value) else { return nil }
        return value
    }()

    /// Row chunk of a wide window's dense projection, or nil for one call. A
    /// one-request window of 4 rows takes the checked tile (8-bit banks) or
    /// the R=4 tile, 8 rows the token-grouped QMV and 16 the token-minor QMV:
    /// each the exact route of a verify window that wide, so every row keeps
    /// its one-row bits. Past 8 rows the QMV runs one row a threadgroup, so
    /// narrower chunks that share each weight tile across their rows are
    /// faster where the shape allows (measured per shape).
    static func denseChunk(_ linear: Linear, rows: Int, plain: Bool) -> Int? {
        guard rows >= 16 else { return nil }
        // Uneven widths keep the 16-row calls (the QMV's one-request limit).
        guard rows % 4 == 0 else { return rows > 16 ? 16 : nil }
        let wider: Int? = rows > 16 ? 16 : nil
        // Only the plain affine banks the exact QMV routes take (as `tryMatmul`).
        guard plain, let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bits == 8, q.bias == nil, q.biases != nil
        else { return wider }
        if let forced = denseChunkOverride { return forced == 0 ? wider : (forced < rows ? forced : nil) }
        let k = q.scales.dim(-1) * q.groupSize
        let n = q.shape.0
        let chunk: Int
        switch (k, n) {
        // GDN `in_proj` and the `out_proj` / `o_proj` shape: 8-row chunks
        // (token-grouped QMV) at ~0.4x / ~0.55x of 16-row calls.
        case (2048, 12_352), (4096, 2048): chunk = 8
        // QSA `q_proj`: 8-row chunks on the multi-token QMV where checked at
        // load (~0.65x of 16-row calls); 16 otherwise.
        case (2048, 8192): chunk = multiTokenChecked(q) ? 8 : 16
        default: chunk = 16
        }
        return chunk < rows ? chunk : nil
    }

    /// Whether 8-row chunks of this 8-bit group-64 shape take the multi-token
    /// QMV (`Qwen4ExpAffineQMV.multiToken`: each weight pack converted once
    /// for the chunk's rows, every row's products and sums in the one-token
    /// order); set at load by `prepareDense` from a bit-for-bit check.
    static func multiTokenChecked(_ linear: Linear) -> Bool {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bits == 8, q.groupSize == 64, q.bias == nil,
            q.scales.dtype == .bfloat16
        else { return false }
        return multiTokenChecked(k: q.scales.dim(-1) * q.groupSize, n: q.shape.0)
    }

    static func multiTokenChecked(k: Int, n: Int) -> Bool {
        denseLock.withLock { multiTokenShapes.contains([k, n]) }
    }

    private static let denseLock = NSLock()
    nonisolated(unsafe) private static var multiTokenShapes = Set<[Int]>()
    static let multiTokenCandidates = [[2048, 8192]]

    /// Load check of the multi-token 8-row chunks (wide windows on only): a
    /// random 8-bit group-64 bank per candidate shape, three input scales,
    /// 16 rows against 16 one-row calls, bit for bit.
    static func prepareDense() {
        var checked = Set<[Int]>()
        defer { denseLock.withLock { multiTokenShapes = checked } }
        guard !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMV.isEnabled()
        else { return }
        var report = [String]()
        for shape in multiTokenCandidates {
            let (k, n) = (shape[0], shape[1])
            let key = MLXRandom.key(UInt64(0x5744_454E + k + n))
            let w = (MLXRandom.normal([n, k], key: key) * 0.02).asType(.bfloat16)
            let (qw, qs, qb) = MLX.quantized(w, groupSize: 64, bits: 8)
            guard let qb else { continue }
            let linear = QuantizedLinear(
                weight: qw, bias: nil, scales: qs, biases: qb, groupSize: 64, bits: 8)
            var ok = true
            for (probe, scale) in [(1, Float(0.5)), (2, Float(4)), (3, Float(0.01))] where ok {
                let x = (MLXRandom.normal(
                    [1, 16, k], key: MLXRandom.key(UInt64(0x5744_0000 + 16 * probe + k)))
                    * scale).asType(.bfloat16)
                let want = concatenated(
                    (0 ..< 16).map { Qwen4ExpAffineQMM.apply(linear, x[0..., $0 ..< ($0 + 1), 0...]) },
                    axis: 1)
                let got = chunked(x, rows: 8) { Qwen4ExpAffineQMM.apply(linear, $0, multiToken: true) }
                // Bit patterns, so a signed zero counts as a difference.
                let differ = (got.view(dtype: .uint16) .!= want.view(dtype: .uint16)).sum()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(differ)
                ok = got.shape == want.shape && differ.item(Int.self) == 0
            }
            if ok { checked.insert(shape) }
            report.append("\(k)x\(n) \(ok ? "multi-token" : "16-row")")
        }
        FileHandle.standardError.write(
            Data("[qwen4-wide-dense] load-time check: \(report.joined(separator: ", "))\n".utf8))
    }

    /// `body` over `x [1, R, K]` in `rows`-row chunks, joined on the row axis.
    /// Each chunk runs outside the wide scope with the scopes of a verify
    /// window of `rows` rows (the 4-row tile window at 4).
    static func chunked(_ x: MLXArray, rows chunk: Int, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        let n = x.dim(1)
        let tile = chunk <= 4 ? tile4 : nil
        return concatenated(
            stride(from: 0, to: n, by: chunk).map { start in
                $rows.withValue(0) {
                    Qwen4ExpVerifyTile8.$window.withValue(tile) {
                        body(x[0..., start ..< min(start + chunk, n), 0...])
                    }
                }
            }, axis: 1)
    }

    static func serves(width: Int, position: Int, tokenBudget: Int) -> Bool {
        // Decided here, before PLE or any layer stages the window's state: the
        // GDN layers stage the deferred (compact) form, which past 16 rows is
        // the wide step, and 16 or more rows have their wide expert block.
        guard CBv2CopiedWide.widths.contains(width), [8, 16, 32].contains(width), position >= 0,
            Qwen4ExpGDNDeferred.active(positions: width),
            width < 16 || (Qwen4ExpPairExperts.wideIsServed(windows: width / 4)
                && Qwen4ExpCompiledMoE.isEnabled && Qwen4ExpFusions.isEnabled)
        else { return false }
        // Sparse attention past the QSA budget is qualified to six query rows.
        return position + width <= tokenBudget
    }

    /// The wide scope for a one-request verify window of `tokens`.
    static func width(of tokens: MLXArray) -> Int {
        guard tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) > 4,
            CBv2CopiedWide.widths.contains(tokens.dim(1))
        else { return 0 }
        return tokens.dim(1)
    }

    /// The routed and shared experts of a 16- or 32-row window as one block
    /// over its 4-row windows (`Qwen4ExpWideBlock`); nil where not served.
    static func experts(_ layer: Qwen4ExpDecoderLayer, _ x: MLXArray) -> MLXArray? {
        let r = x.ndim == 3 ? x.dim(1) : 0
        guard rows > 4, r == rows, x.dim(0) == 1, r % 4 == 0 else { return nil }
        let windows = (0 ..< r / 4).map { x[0..., (4 * $0) ..< (4 * $0 + 4), 0...] }
        guard let out = layer.wideExperts.run(layer.mlp, windows) else { return nil }
        return concatenated(out, axis: 1)
    }
}

extension Qwen4ExpTextModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        Qwen4ExpWideWindow.serves(
            width: width, position: position, tokenBudget: configuration.indexerBudget)
    }
}

extension Qwen4ExpModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        languageModel.cbv2ServesWideVerify(width: width, position: position)
    }
}
