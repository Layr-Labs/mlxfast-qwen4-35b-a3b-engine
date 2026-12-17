// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// Cold, blocked D=256 attention, after dadon's 89f94a85 and 0e8c97c1.
/// Both mask modes use MLX's composed SDPA at this width. Keep each score
/// matrix, softmax and value product in its original shape, even on the last
/// layer. The last-block option requires an explicit disposable prefix.
struct Qwen4ExpPromptBlocks {
    private static let block = Qwen4ExpLastLayerTail.tailRows
    private static let useMasks = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
        "DARKBLOOM_QWEN4_PREFILL_SHARED_MASKS")
    private static let useTail =
        Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
            "DARKBLOOM_QWEN4_LAST_LAYER_ATTN_TAIL")
        && Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_PREFILL_LAST_BLOCK")
        && Qwen4ExpLastLayerTail.enabledInProcess && Qwen4ExpPromptTailHead.enabledInProcess

    private let stream: StreamOrDevice
    private let masks: [Int: MaterializedArray]
    private let maskWidths: Set<Int>
    private let tailWidths: Set<Int>

    func apply(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, gate: MLXArray, scale: Float,
        cache: PagedLayerCache, tail: Bool
    ) -> MLXArray? {
        guard q.ndim == 4, stream == .default, gate.dtype == .bfloat16,
            gate.shape == [1, q.dim(2), 16, 256], CBv2CertifiedTokenRequest.current == nil
        else { return nil }
        let n = q.dim(2)
        let last =
            tail && tailWidths.contains(n) && Qwen4ExpLastLayerTail.mixVerified
            && Qwen4ExpLastLayerTail.rows(width: n, batch: 1) == Self.block
        let masked = maskWidths.contains(n)
        guard masked || last else { return nil }
        // Publish the gated result only after the whole optional graph is
        // valid. On failure the cache reuses its written view for stock SDPA.
        var gatedOutput: MLXArray?
        guard
            let output = cache.qwen4AttendPromptBlocks(
                queries: q, keys: k, values: v, scale: scale,
                attend: { q, k, v in
                    let result = try? withError { fault -> (MLXArray, MLXArray)? in
                        guard
                            let attended = try Self.attend(
                                q, k, v, masks: masked ? masks : [:], last: last, fault: fault),
                            let y = try Self.gated(attended, gate, fault: fault)
                        else { return nil }
                        return (attended, y)
                    }
                    gatedOutput = result?.1
                    return result?.0
                })
        else { return nil }
        return gatedOutput
            ?? Qwen35DecodeFusions.sigmoidGate(
                output.transposed(0, 2, 1, 3), gate
            ).reshaped(1, n, -1)
    }

    private static func attend(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, masks: [Int: MaterializedArray],
        last: Bool, fault: ErrorBox
    ) throws -> MLXArray? {
        let n = q.dim(2)
        var outputs = [MLXArray]()
        for end in stride(from: last ? n : block, through: n, by: block) {
            let mask =
                masks[end].map { MLXFast.ScaledDotProductAttentionMaskMode.array($0) }
                ?? .causal
            let queries = q[0..., 0..., (end - block) ..< end, 0...]
            let keys = k[0..., 0..., 0 ..< end, 0...]
            let values = v[0..., 0..., 0 ..< end, 0...]
            try fault.check()
            if case .causal = mask,
                let fused = CBv2Qwen4CausalSoftmax.attend(queries, keys, values, scale: 0.0625)
            {
                outputs.append(fused)
                continue
            }
            let output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: 0.0625, mask: mask, sinks: nil)
            try fault.check()
            guard output.shape == queries.shape, output.dtype == .bfloat16 else { return nil }
            outputs.append(output)
        }
        let result = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
        try fault.check()
        guard result.dtype == .bfloat16, result.shape == [1, 16, last ? block : n, 256]
        else { return nil }
        return result
    }

    /// Restore the original row count before o_proj. In particular 128 rows
    /// there would split K differently. The existing 320-row projection, HC
    /// injection, shared expert and router retain their validated dimensions.
    private static func gated(_ output: MLXArray, _ gate: MLXArray, fault: ErrorBox) throws
        -> MLXArray?
    {
        let count = output.dim(2)
        let skip = gate.dim(1) - count
        let z = skip == 0 ? gate : gate[0..., skip..., 0..., 0...]
        let x = output.transposed(0, 2, 1, 3)
        try fault.check()
        let gated = Qwen35DecodeFusions.sigmoidGate(x, z)
        try fault.check()
        guard gated.shape == z.shape, gated.dtype == .bfloat16 else { return nil }
        let rows = gated.reshaped(1, count, -1)
        try fault.check()
        let result = skip == 0 ? rows : padded(rows, widths: [0, .init((skip, 0)), 0])
        try fault.check()
        guard result.dtype == .bfloat16, result.shape == [1, gate.dim(1), 4096] else { return nil }
        return result
    }

    static func prepare() -> Self? {
        guard useMasks || useTail, block == 128, Qwen4ExpFusions.isEnabled,
            Qwen4ExpDenseIndexKeyOnly.prefillStridedGateEnabled,
            Device.defaultDevice().deviceType == .gpu, !Qwen4ExpDecodeProfile.evaluatingHooksArmed,
            !Qwen4ExpDecodeProfile.coarseEnabled(), Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil, Qwen4ExpStageRepeat.spec == nil
        else { return nil }
        let stream = StreamOrDevice.default
        let masks = useMasks && !CBv2Qwen4CausalSoftmax.isPrepared
            ? (try? makeMasks()) ?? [:] : [:]
        var masked = Set<Int>()
        var trimmed = Set<Int>()
        for n in [3 * block, 4 * block] {
            let last =
                useTail && Qwen4ExpLastLayerTail.mixVerified
                && Qwen4ExpLastLayerTail.rows(width: n, batch: 1) == block
            guard last || !masks.isEmpty else { continue }
            if !masks.isEmpty,
                (try? qualify(n, baseline: [:], candidate: masks, last: false)) == true
            {
                masked.insert(n)
            }
            let active = masked.contains(n) ? masks : [:]
            if last, (try? qualify(n, baseline: active, candidate: active, last: true)) == true {
                trimmed.insert(n)
            }
        }
        guard !masked.isEmpty || !trimmed.isEmpty else { return nil }
        return Self(
            stream: stream, masks: masked.isEmpty ? [:] : masks,
            maskWidths: masked, tailWidths: trimmed)
    }

    private static func makeMasks() throws -> [Int: MaterializedArray] {
        try withError { fault in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var result = [Int: MaterializedArray]()
            for n in stride(from: block, through: 4 * block, by: block) {
                let q = MLXArray(((n - block) ..< n).map(Int32.init), [block, 1])
                let k = MLXArray((0 ..< n).map(Int32.init), [1, n])
                try fault.check()
                let mask = q .>= k
                try fault.check()
                try checkedEval(mask)
                let frozen = mask.materialized()
                try fault.check()
                guard frozen.shape == [block, n], frozen.dtype == .bool else { return [:] }
                result[n] = frozen
            }
            return result
        }
    }

    /// Time whole chains with three independent inputs. Test the same head
    /// strides as the fused Q/K norm output, V transpose and split gate. The
    /// second trial always competes against the winner of the first.
    private static func qualify(
        _ n: Int, baseline: [Int: MaterializedArray], candidate: [Int: MaterializedArray],
        last: Bool
    ) throws -> Bool {
        try withError { fault in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var inputs = [[MLXArray]]()
            func run(_ alternative: Bool, _ i: Int, rawCheck: Bool = false) throws -> [MLXArray] {
                let x = inputs[i]
                guard
                    let raw = try attend(
                        x[0], x[1], x[2], masks: alternative ? candidate : baseline,
                        last: alternative && last, fault: fault)
                else { return [] }
                guard let output = try gated(raw, x[3], fault: fault) else { return [] }
                return rawCheck ? [output, raw] : [output]
            }
            for i in 0 ..< 3 {
                let key = MLXRandom.split(key: MLXRandom.key(UInt64(0x5142_0000 + i + n)), into: 4)
                try fault.check()
                guard key.count == 4 else { return false }
                let q = MLXRandom.normal([1, 16, n, 256], key: key[0]).asType(.bfloat16)
                let k = MLXRandom.normal([1, 2, n, 256], key: key[1]).asType(.bfloat16)
                let v = MLXRandom.normal([1, n, 2, 256], key: key[2]).asType(.bfloat16)
                let gate = MLXRandom.normal([1, n, 16, 512], key: key[3]).asType(.bfloat16)
                try fault.check()
                let x = [q, k, v.transposed(0, 2, 1, 3), gate[0..., 0..., 0..., 256...]]
                try fault.check()
                try checkedEval(x)
                inputs.append(x)
                let ref = try run(false, i, rawCheck: true)
                let got = try run(true, i, rawCheck: true)
                guard ref.count == 2, got.count == 2 else { return false }
                let from = last ? n - block : 0
                let a = [ref[0][0..., from..., 0...], ref[1][0..., 0..., from..., 0...]]
                let b = [got[0][0..., from..., 0...], got[1]]
                try fault.check()
                guard try Qwen4ExpGDNPrefill.sameBits(a, b) else { return false }
            }
            return try Qwen4ExpKernelChoice.preferAlternative(
                last ? "QSA last block \(n)" : "QSA shared masks \(n)", outputs: 1
            ) { try run($0, $1) }
        }
    }
}
