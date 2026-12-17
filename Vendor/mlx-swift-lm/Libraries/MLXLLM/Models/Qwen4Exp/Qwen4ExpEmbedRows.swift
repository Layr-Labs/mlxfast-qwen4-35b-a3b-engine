// Copyright © 2026 Eigen Labs Inc.
//
// The Lightning MTP draft's token embedding in one launch (lit-fuse-003).
// `QuantizedEmbedding` runs `weight[x]`, `scales[x]`, `biases[x]` and then
// `dequantized`: four launches for one 2,048-wide row per draft step. This
// kernel reads the row's bytes, scale and bias in place and writes
// `scale * d + bias` per element: `affine_dequantize`'s 8-bit expression on
// the same bf16 operands, so the values are the same. A load-time probe
// compares it bit for bit with the module call before it is used.
// Kill switch: DARKBLOOM_QWEN4_MTP_EMBED_ROWS=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpEmbedRows: @unchecked Sendable {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_EMBED_ROWS"

    static let enabledByEnvironment: Bool = {
        guard let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }()

    private let lock = NSLock()
    /// The embedding (and its weight handle) the probe passed for, with its
    /// banks bound as leading-row views at their own addresses
    /// (`Qwen4ExpPLEShardGather.boundRows`), so a launch does not add the
    /// whole table to the command buffer's input bytes.
    private var checked: (ObjectIdentifier, UnsafeMutableRawPointer?, Bound, Bool)?

    struct Bound {
        let scalesHandle: UnsafeMutableRawPointer?
        let biasesHandle: UnsafeMutableRawPointer?
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
    }

    /// `embed(ids)` for `[B, T]` int ids, or nil where the probe has not
    /// passed for this embedding or its layout is not 8-bit affine bf16.
    func apply(_ embed: Embedding, _ ids: MLXArray) -> MLXArray? {
        guard ids.ndim == 2, ids.dim(1) <= 16,
            Self.enabledByEnvironment, let quantized = embed as? QuantizedEmbedding,
            let bound = lock.withLock({ () -> Bound? in
                guard let checked, checked.0 == ObjectIdentifier(quantized),
                    checked.1 == quantized.weight.ctx.ctx,
                    checked.2.scalesHandle == quantized.scales.ctx.ctx,
                    checked.2.biasesHandle == quantized.biases?.ctx.ctx
                else { return nil }
                return checked.2
            })
        else { return nil }
        return Self.launch(quantized, bound: bound, ids)
    }

    private static let acceptedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EMBED_PREFOLD_ACCEPTED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    func prefold(_ embed: Embedding, targets: MLXArray, drafts: MLXArray)
        -> (embedding: MLXArray, accepted: MLXArray)?
    {
        guard let q = embed as? QuantizedEmbedding,
            let bound = lock.withLock({ () -> Bound? in
                guard let checked, checked.3, checked.0 == ObjectIdentifier(q),
                    checked.1 == q.weight.ctx.ctx,
                    checked.2.scalesHandle == q.scales.ctx.ctx,
                    checked.2.biasesHandle == q.biases?.ctx.ctx
                else { return nil }
                return checked.2
            })
        else { return nil }
        return Self.joint(q, bound, targets, drafts)
    }

    private static func joint(
        _ q: QuantizedEmbedding, _ bound: Bound, _ targets: MLXArray, _ drafts: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard targets.ndim == 2, targets.dim(0) == 1, (2 ... 4).contains(targets.dim(1)),
            drafts.shape == [1, targets.dim(1) - 1],
            let out = outputs(q, bound: bound, targets, drafts: drafts), out.count == 2
        else { return nil }
        return (out[0].reshaped(1, targets.size, q.weight.dim(1) * 4), out[1])
    }

    private static func checkJoint(_ q: QuantizedEmbedding, _ bound: Bound) throws -> Bool {
        let vocab = q.weight.dim(0)
        guard vocab >= 3, vocab <= Int(Int32.max) else { return false }
        for k in 1 ... 3 {
            let idx = MLXArray((0 ..< k).map(Int32.init)).reshaped(1, k)
            let limit = MLXArray(Int32(k))
            for neg in 0 ..< (1 << (k + 1)) {
                var ids = [Int32(0), Int32(vocab - 1), Int32(vocab / 2), Int32(1)]
                for i in 0 ... k where neg & (1 << i) != 0 {
                    ids[i] = i.isMultiple(of: 2) ? -1 : Int32.min
                }
                let raw = MLXArray(Array(ids.prefix(k + 1))).reshaped(1, k + 1)
                let tokens = maximum(raw, MLXArray(Int32(0)))
                let ref = q(tokens)
                for miss in 0 ..< (1 << k) {
                    var proposals = [Int32]()
                    for i in 0 ..< k {
                        let id = max(ids[i], 0)
                        proposals.append(miss & (1 << i) == 0 ? id : (id == 0 ? -1 : 0))
                    }
                    let draft = MLXArray(proposals).reshaped(1, k)
                    let matches = draft .== tokens[0..., 0 ..< k]
                    let pos = MLX.where(matches, limit, idx).min(axis: 1).asType(.int32)
                    guard let (emb, accepted) = joint(q, bound, raw, draft),
                        emb.shape == ref.shape, emb.dtype == .bfloat16, ref.dtype == emb.dtype,
                        accepted.shape == [1], accepted.dtype == .int32
                    else { return false }
                    let same = all(emb.view(dtype: .uint16) .== ref.view(dtype: .uint16))
                    let exact = all(accepted .== pos)
                    try checkedEval(same, exact)
                    guard same.item(Bool.self), exact.item(Bool.self) else { return false }
                }
            }
        }
        return true
    }

    /// Load time: enable the launch only if it matches the module bit for bit
    /// on the first, a middle and the last vocabulary rows.
    @discardableResult
    func prepare(_ embed: Embedding, prefold: Bool = false) -> Bool {
        lock.withLock { checked = nil }
        guard Self.enabledByEnvironment, let quantized = embed as? QuantizedEmbedding
        else { return false }
        guard let biases = quantized.biases, quantized.weight.ndim == 2,
            quantized.scales.ndim == 2, biases.shape == quantized.scales.shape,
            quantized.scales.dim(0) == quantized.weight.dim(0),
            let weight = Qwen4ExpPLEShardGather.boundRows(quantized.weight),
            let scales = Qwen4ExpPLEShardGather.boundRows(quantized.scales),
            let boundBiases = Qwen4ExpPLEShardGather.boundRows(biases)
        else { return false }
        let bound = Bound(
            scalesHandle: quantized.scales.ctx.ctx, biasesHandle: biases.ctx.ctx,
            weight: weight, scales: scales, biases: boundBiases)
        let vocab = quantized.weight.dim(0)
        let ids = MLXArray([Int32(0), Int32(vocab / 2), Int32(vocab - 1)]).reshaped(1, 3)
        guard let candidate = Self.launch(quantized, bound: bound, ids) else { return false }
        let reference = quantized(ids)
        guard reference.shape == candidate.shape, reference.dtype == candidate.dtype else {
            return false
        }
        let same = all(reference.view(dtype: .uint16) .== candidate.view(dtype: .uint16))
            .item(Bool.self)
        if same {
            let passed = prefold && Self.acceptedEnabled && ((try? withError { error -> Bool in
                let ok = try Self.checkJoint(quantized, bound)
                try error.check()
                return ok
            }) ?? false)
            if prefold {
                FileHandle.standardError.write(Data("[qwen4-embed] accepted=\(passed)\n".utf8))
            }
            lock.withLock {
                checked = (ObjectIdentifier(quantized), quantized.weight.ctx.ctx, bound, passed)
            }
        }
        return same
    }

    private struct LaunchKey: Hashable {
        let vocab: Int
        let width: Int
        let groups: Int
        let groupSize: Int
        let tokens: Int
        let joint: Bool
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func launch(
        _ embed: QuantizedEmbedding, bound: Bound, _ ids: MLXArray
    ) -> MLXArray? {
        guard let out = outputs(embed, bound: bound, ids, drafts: nil), out.count == 1
        else { return nil }
        return out[0].reshaped(ids.dim(0), ids.dim(1), embed.weight.dim(1) * 4)
    }

    private static func outputs(
        _ embed: QuantizedEmbedding, bound: Bound, _ ids: MLXArray, drafts: MLXArray?
    ) -> [MLXArray]? {
        guard Device.defaultDevice().deviceType == .gpu, embed.mode == .affine,
            embed.bits == 8, embed.globalScale == nil, let biases = embed.biases,
            embed.scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            embed.weight.dtype == .uint32, embed.weight.ndim == 2,
            ids.ndim == 2, ids.size >= 1
        else { return nil }
        let words = embed.weight.dim(1)
        let width = words * 4
        let groups = embed.scales.dim(1)
        let vocab = embed.weight.dim(0)
        guard groups * embed.groupSize == width,
            biases.shape == embed.scales.shape
        else { return nil }
        let tokens = ids.size
        let flat = ids.reshaped(tokens).asType(.int32)
        let joint = drafts != nil
        let key = LaunchKey(
            vocab: vocab, width: width, groups: groups, groupSize: embed.groupSize,
            tokens: tokens, joint: joint)
        let prepared = launchLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = launchCache[key] { return cached }
            let built = (joint ? prefoldKernel : kernel).prepare(
                template: [
                    ("VOCAB", vocab), ("T", DType.bfloat16),
                    ("WIDTH", width), ("GROUPS", groups),
                    ("GS", embed.groupSize),
                ],
                grid: (width, tokens, 1),
                threadGroup: (min(width, 256), 1, 1),
                outputShapes: joint ? [[tokens, width], [1]] : [[tokens, width]],
                outputDTypes: joint ? [.bfloat16, .int32] : [.bfloat16])
            if launchCache.count < 64 { launchCache[key] = built }
            return built
        }
        if let drafts {
            return prepared([
                flat, bound.weight, bound.scales, bound.biases,
                drafts.reshaped(tokens - 1).asType(.int32),
            ])
        }
        return prepared([flat, bound.weight, bound.scales, bound.biases])
    }

    /// One thread per output element. MLX's 8-bit `affine_dequantize`:
    /// `uint8_t d = w[offset]; out = scale * d + bias`.
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_embed_rows_q8",
        inputNames: ["ids", "w", "scales", "biases"],
        outputNames: ["out"],
        source: """
                const uint e = thread_position_in_grid.x;
                const uint t = thread_position_in_grid.y;
                int64_t row = int64_t(ids[t]);
                if (row < 0) row += VOCAB;
                if (row < 0 || row >= VOCAB) {
                    out[int64_t(t) * WIDTH + e] = T(0);
                    return;
                }
                const device uint8_t* wb = (const device uint8_t*)w;
                const T scale = scales[row * GROUPS + e / GS];
                const T bias = biases[row * GROUPS + e / GS];
                uint8_t d = wb[row * WIDTH + e];
                out[int64_t(t) * WIDTH + e] = scale * d + bias;
            """,
        ensureRowContiguous: true)

    private static let prefoldKernel = MLXFast.metalKernel(
        name: "qwen4_embed_rows_q8_prefold",
        inputNames: ["ids", "w", "scales", "biases", "drafts"],
        outputNames: ["out", "accepted"],
        source: """
                const uint e = thread_position_in_grid.x;
                const uint t = thread_position_in_grid.y;
                if (e == 0 && t == 0) {
                    const uint k = threads_per_grid.y - 1u;
                    uint p = 0;
                    while (p < k && drafts[p] == max(int(ids[p]), 0)) ++p;
                    accepted[0] = int(p);
                }
                int64_t row = int64_t(max(int(ids[t]), 0));
                if (row < 0 || row >= VOCAB) {
                    out[int64_t(t) * WIDTH + e] = T(0);
                    return;
                }
                const device uint8_t* wb = (const device uint8_t*)w;
                const T scale = scales[row * GROUPS + e / GS];
                const T bias = biases[row * GROUPS + e / GS];
                uint8_t d = wb[row * WIDTH + e];
                out[int64_t(t) * WIDTH + e] = scale * d + bias;
            """,
        ensureRowContiguous: true)
}
