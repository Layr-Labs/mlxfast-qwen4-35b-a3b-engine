// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// Load-time gate of `CBv2MTPDirectSDPA` for the MTP drafter's attention: a
/// bit check against the stock call (MLX SDPA, the transpose copy and
/// `sigmoidGate`), then a fence-chained `< 0.98` race per width 1...4.
/// Kill: `DARKBLOOM_QWEN4_MTP_DIRECT_SDPA=0`.
enum Qwen4ExpMTPDirectSDPA {
    static let selectRow = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_SDPA_ROW")

    static func prepare(_ layer: Qwen4ExpAttention?) {
        layer?.mtpDirectWidths = []
        guard CBv2MTPDirectSDPA.isEnabled, Qwen4ExpFusions.isEnabled, let layer,
            layer.attentionHeads == 16, layer.kvHeads == 2, layer.headDim == 256,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let dtype = Qwen4ExpNativeSparseGQA.activationType(layer.qNorm.weight.dtype)
        // fp16: MLX's half `sigmoid` / product differ from the epilogue's.
        guard dtype == .bfloat16 else { return }
        let scale = layer.scale
        let exact = qwen4PromptLaunchMatches("qwen4-mtp-direct-sdpa") {
            try differing(dtype: dtype, scale: scale)
        }
        guard exact else { return }
        var widths = Set<Int>()
        for width in 1 ... 4 {
            let race = Race(width: width, dtype: dtype, scale: scale)
            guard (try? withError { try race.prepare() }) != nil else { continue }
            let chosen =
                (try? withError {
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "MTP direct SDPA L=\(width)", outputs: 1
                    ) { direct, index in
                        race.run(direct: direct, index: index)
                    }
                }) ?? false
            if chosen { widths.insert(width) }
        }
        layer.mtpDirectWidths = widths
        FileHandle.standardError.write(
            Data("[qwen4-mtp-direct-sdpa] \(dtype) bit check ok, widths \(widths.sorted())\n".utf8))
    }

    /// The stock drafter call after `update`: `CBv2AttentionV1.attend` (no
    /// sinks, no window), the transpose copy and `sigmoidGate`.
    static func reference(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float
    ) -> MLXArray {
        let width = queries.dim(2)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = width == 1 ? .none : .causal
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask, sinks: nil)
            .transposed(0, 2, 1, 3)
            .reshaped(1, width, -1)
        return Qwen35DecodeFusions.sigmoidGate(
            attended.reshaped(1, width, queries.dim(1), -1), gate
        ).reshaped(1, width, -1)
    }

    /// Windows whose output differs from `reference` in any word (0: all equal).
    /// Widths 1...4; histories from none to the key cap, each a strided view of
    /// a larger buffer as `CBv2FullSequenceKV.update` returns; contiguous and
    /// transposed queries; magnitudes 1 and 6; ±Inf, ±0 and ±128 gates.
    static func differing(dtype: DType, scale: Float) throws -> Int {
        let heads = 16
        let kvHeads = 2
        let d = 256
        var cases: [(width: Int, history: Int, magnitude: Float, special: Bool)] = []
        for width in 1 ... 4 {
            for history in [0, 31, 509, 577, 640, CBv2MTPDirectSDPA.maximumKeys - width] {
                cases.append((width: width, history: history, magnitude: 1, special: false))
            }
            cases.append((width: width, history: 577, magnitude: 6, special: false))
            cases.append((width: width, history: 600, magnitude: 1, special: true))
        }
        var differ = 0
        for (index, c) in cases.enumerated() {
            let seed = UInt64(0x4D54_5000 + index * 8)
            func normal(_ shape: [Int], _ key: UInt64, _ magnitude: Float = 1) -> MLXArray {
                (MLXRandom.normal(shape, key: MLXRandom.key(seed + key)) * magnitude).asType(dtype)
            }
            let n = c.history + c.width
            let keys = normal([1, kvHeads, n + 77, d], 1)[0..., 0..., ..<n, 0...]
            let values = normal([1, kvHeads, n + 77, d], 2)[0..., 0..., ..<n, 0...]
            let pair = normal([1, c.width, heads, 2 * d], 3, c.magnitude)
            let queries: MLXArray =
                index % 2 == 0
                ? pair[0..., 0..., 0..., ..<d].transposed(0, 2, 1, 3)
                : normal([1, heads, c.width, d], 4, c.magnitude)
            var gate = pair[0..., 0..., 0..., d...]
            if c.special {
                var bits = normal([1, c.width, heads, d], 5).view(dtype: .uint16)
                    .asArray(UInt16.self)
                let specials: [UInt16] = [0x7f80, 0xff80, 0x8000, 0x0000, 0x4300, 0xc300]
                for (i, value) in specials.enumerated() {
                    for row in 0 ..< c.width { bits[(row * heads + i) * d + i * 37 % d] = value }
                }
                gate = MLXArray(bits).reshaped([1, c.width, heads, d]).view(dtype: dtype)
            }
            guard let direct = CBv2MTPDirectSDPA.launch(
                queries: queries, keys: keys, values: values, gate: gate, scale: scale) else { return 1 }
            let stock = reference(
                queries: queries, keys: keys, values: values, gate: gate, scale: scale)
            if selectRow, c.width > 1 {
                for row in 0 ..< c.width {
                    let id = MLXArray([Int32(row)])
                    guard let one = CBv2MTPDirectSDPA.launch(
                        queries: queries, keys: keys, values: values, gate: gate, scale: scale,
                        selectedRow: id) else { return 1 }
                    let ref = take(stock, id, axis: 1)
                    try checkedEval(one, ref)
                    guard Qwen4ExpPrefillMoE.sameBits(one, ref) else { return 1 }
                }
            }
            try checkedEval(direct, stock)
            if direct.view(dtype: .uint16).asArray(UInt16.self)
                != stock.view(dtype: .uint16).asArray(UInt16.self)
            {
                differ += 1
            }
        }
        return differ
    }

    /// One width's race at 577 keys of history (the scoring regime): three
    /// K/V rows, the three runs of a sample chained by a dependency on the
    /// previous output as consecutive drafter calls are.
    final class Race {
        let width: Int
        let dtype: DType
        let scale: Float
        private struct Row {
            let queries: MLXArray
            let keys: MLXArray
            let values: MLXArray
            let gate: MLXArray
        }
        private var rows: [Row] = []
        private var chain: MLXArray?

        init(width: Int, dtype: DType, scale: Float) {
            self.width = width
            self.dtype = dtype
            self.scale = scale
        }

        func prepare() throws {
            let n = 577 + width
            rows = (0 ..< 3).map { row -> Row in
                let seed = UInt64(0x4D54_5200 + width * 16 + row * 4)
                func normal(_ shape: [Int], _ key: UInt64) -> MLXArray {
                    MLXRandom.normal(shape, key: MLXRandom.key(seed + key)).asType(dtype)
                }
                return Row(
                    queries: normal([1, 16, width, 256], 0),
                    keys: normal([1, 2, n + 256, 256], 1)[0..., 0..., ..<n, 0...],
                    values: normal([1, 2, n + 256, 256], 2)[0..., 0..., ..<n, 0...],
                    gate: normal([1, width, 16, 512], 3)[0..., 0..., 0..., 256...])
            }
            try checkedEval(rows.flatMap { r -> [MLXArray] in [r.queries, r.keys, r.values, r.gate] })
        }

        /// One `Qwen4ExpKernelChoice` run: the direct launch or the stock call.
        func run(direct: Bool, index: Int) -> [MLXArray] {
            if index == 0 { chain = nil }
            guard rows.count == 3 else { return [] }
            let row = rows[index % 3]
            let queries: MLXArray = chain.map { previous -> MLXArray in
                depends(input: row.queries, dependencies: [previous])
            } ?? row.queries
            let out: MLXArray? =
                direct
                ? CBv2MTPDirectSDPA.launch(
                    queries: queries, keys: row.keys, values: row.values, gate: row.gate,
                    scale: scale)
                : Qwen4ExpMTPDirectSDPA.reference(
                    queries: queries, keys: row.keys, values: row.values, gate: row.gate,
                    scale: scale)
            guard let out else { return [] }
            chain = out
            return [out]
        }
    }
}
