// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A full context-copy streak can evaluate the assistant's cache writes
/// without evaluating its attention result. Keep the wide query projection
/// off the cache graph. The original query graph remains available on a miss.
struct Qwen4ExpCopyCache {
    typealias Rows = (keys: MLXArray, values: MLXArray, index: MLXArray)

    private static let enabled =
        Qwen4ExpInlineMTPAssistant.cacheOnlyOnCopy
        && Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_LAZY_COPY_QUERY")
        && !Qwen4ExpMTPDraftProfile.enabled
    private static let tileEnabled =
        Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COPY_CACHE_TILE")
        && Qwen4ExpMTPModule.selectRowBeforeMoEEnabled
        && Qwen4ExpInlineMTPAssistant.prefoldSkipsHeadOnCopy
        && Qwen4ExpInlineMTPAssistant.prefoldOverride != false
        && Qwen4ExpInlineMTPAssistant.contextCopyOverride != false
        && !Qwen4ExpInlineMTPAssistant.forceDoubleForward
        && Qwen4ExpInlineMTPAssistant.shortlistSize == nil
    private var widths = Set<Int>()
    private var tiles = [Int: Tile]()
    private var stream: StreamOrDevice?

    func project(_ layer: Qwen4ExpAttention, _ x: MLXArray, offsets: MLXArray) -> Rows? {
        guard x.ndim == 3 else { return nil }
        let split = widths.contains(x.dim(1))
        let tile = tiles[x.dim(1)]
        guard split || tile != nil, stream == StreamOrDevice.default,
            x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            let key = layer.indexer.denseKeyOnlyLinear()
        else { return nil }
        if let rows = tile?.project(layer, x, key: key, offsets: offsets) { return rows }
        guard split else { return nil }
        return Self.project(layer, x, key: key, offsets: offsets, split: true)
    }

    /// Only launch descriptors and a constant width survive qualification.
    /// Bind the live banks on every call, before any cache write.
    private struct Tile {
        let width: Int
        let normType: DType
        let tokens: MLXArray
        let fold: MLXFast.MLXFastKernel.Launch
        let rotate: MLXFast.MLXFastKernel.Launch

        init(_ width: Int, normType: DType) {
            self.width = width
            self.normType = normType
            tokens = MLXArray(Int32(width))
            fold = Qwen4ExpLocalTileFold.copyLaunch(width: width)
            rotate = Qwen4ExpQSAQKKernel.copyLaunch(width: width)
        }

        func project(
            _ layer: Qwen4ExpAttention, _ x: MLXArray, key: Linear, offsets: MLXArray
        ) -> Rows? {
            guard Device.defaultDevice().deviceType == .gpu, Qwen4ExpLocalTileFold.isEnabled,
                !CBv2ForwardShapeObservation.isActive, CBv2CertifiedTokenRequest.current == nil,
                Qwen4ExpQSAProjectionFold.isEnabled, Qwen4ExpAffineQMV.isEnabled(),
                Qwen4ExpAffineQMV.multiGroupedOverride ?? Qwen4ExpAffineQMV.multiGroupedEnabled,
                Qwen4ExpQSAQKKernel.isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
                Qwen4ExpQSAQKKernel.contractOverride == nil, layer.ropeDims == 64,
                x.ndim == 3, x.shape3 == (1, width, 2048), x.dtype == .bfloat16,
                offsets.ndim == 1, offsets.dim(0) == 1, offsets.dtype == .int32
            else { return nil }
            let weight = layer.kNorm.weight
            guard weight.ndim == 1, weight.dim(0) == 256, weight.dtype == normType,
                weight.dtype == .bfloat16 || weight.dtype == .float32
            else { return nil }
            func bank(_ linear: Linear, _ n: Int) -> Qwen4ExpMoEDecodeFolds.Packed? {
                guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: width),
                    (linear as? QuantizedLinear)?.globalScale == nil,
                    p.bits == 8, p.groupSize == 64, p.weight.dtype == .uint32,
                    p.weight.ndim == 2, p.weight.shape2 == (n, 512),
                    p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                    p.scales.ndim == 2, p.scales.shape2 == (n, 32),
                    p.biases.ndim == 2, p.biases.shape2 == (n, 32)
                else { return nil }
                return p
            }
            guard let k = bank(layer.kProj, 512), let v = bank(layer.vProj, 512),
                let i = bank(key, 128)
            else { return nil }
            return try? withError { fault -> Rows? in
                let p = fold([
                    x, k.weight, k.scales, k.biases, v.weight, v.scales, v.biases,
                    i.weight, i.scales, i.biases, k.weight, k.scales, k.biases, tokens,
                ])
                try fault.check()
                guard p.count == 4, p[0].dtype == .bfloat16, p[1].dtype == .bfloat16,
                    p[2].dtype == .bfloat16, p[0].ndim == 3, p[0].shape3 == (1, width, 512),
                    p[1].ndim == 3, p[1].shape3 == (1, width, 512),
                    p[2].ndim == 3, p[2].shape3 == (1, width, 128)
                else { return nil }
                let keys = p[0].reshaped(1, width, 2, 256)
                let eps = Qwen4ExpRMSNormKernel.cachedScalar(layer.qNorm.eps)
                let base = Qwen4ExpRMSNormKernel.cachedScalar(log2(layer.ropeBase))
                try fault.check()
                let y = rotate([keys, keys, weight, weight, eps, offsets, base])
                try fault.check()
                guard y.count == 2, y[1].dtype == .bfloat16,
                    y[1].ndim == 4, y[1].shape4 == (1, 2, width, 256)
                else { return nil }
                return (y[1], p[1], p[2])
            }
        }
    }

    private static func project(
        _ layer: Qwen4ExpAttention, _ x: MLXArray, key: Linear, offsets: MLXArray, split: Bool
    ) -> Rows? {
        let w = x.dim(1)
        let q, k, v, index: MLXArray
        if split {
            guard let p = Qwen4ExpQSAProjectionFold.project(x, [layer.kProj, layer.vProj, key]),
                p.count == 3
            else { return nil }
            k = p[0].reshaped(1, w, 2, 256)
            v = p[1]
            index = p[2]
            // Each head of the fused norm/RoPE kernel is independent. Reuse
            // the two key heads for its unused Q output, with no Q weights.
            q = k
        } else {
            let banks = [layer.qProj, layer.kProj, layer.vProj, key]
            let result = w <= 2
                ? Qwen4ExpQSAProjectionFold.project(x, banks, tile: true)
                : Qwen4ExpLocalTileFold.project(x, banks, tile: true)
            guard let p = result, p.count == 4 else { return nil }
            let halves = p[0].reshaped(1, w, 16, 512).split(parts: 2, axis: -1)
            guard halves.count == 2 else { return nil }
            q = halves[0]
            k = p[1].reshaped(1, w, 2, 256)
            v = p[2]
            index = p[3]
        }
        guard let rotated = Qwen4ExpQSAQKKernel.apply(
            q: q, k: k, qWeight: split ? layer.kNorm.weight : layer.qNorm.weight,
            kWeight: layer.kNorm.weight, eps: layer.qNorm.eps, offsets: offsets,
            rotaryDim: layer.ropeDims, base: layer.ropeBase)
        else { return nil }
        return (rotated.keys, v, index)
    }

    static func prepare(_ layer: Qwen4ExpAttention) -> Self {
        var result = Self()
        guard enabled, Device.defaultDevice().deviceType == .gpu, layer.tileProjectionFold,
            layer.rope is RoPE, layer.attentionHeads == 16, layer.kvHeads == 2,
            layer.headDim == 256, layer.indexer.kvHeads == 1, layer.indexer.headDim == 128,
            Qwen4ExpDenseIndexKeyOnly.isEnabled, Qwen4ExpQSAQKKernel.isEnabled,
            let key = layer.indexer.denseKeyOnlyLinear(),
            [layer.qProj, layer.kProj, layer.vProj, key].map({ $0.weight.dim(0) })
                == [8192, 512, 512, 128]
        else { return result }
        result.stream = .default
        for width in 2 ... 4 {
            if preferSplit(layer, key: key, width: width) { result.widths.insert(width) }
        }
        // Check against the full graph, then time against the prior winner.
        // A failed trial must leave that winner available.
        guard tileEnabled, Qwen4ExpLocalTileFold.isEnabled else { return result }
        for width in 2 ... 4 {
            if let tile = try? withError({ Tile(width, normType: layer.kNorm.weight.dtype) }),
                preferSplit(
                    layer, key: key, width: width, tile: tile, overSplit: result.widths.contains(width))
            {
                result.tiles[width] = tile
            }
        }
        return result
    }

    private static func preferSplit(
        _ layer: Qwen4ExpAttention, key: Linear, width: Int, tile: Tile? = nil, overSplit: Bool = false
    ) -> Bool {
        (try? withError { fault -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let probes = try [0, 113, 1_023].enumerated().map { i, offset in
                let seed = MLXRandom.key(UInt64(0x514b_5600 + 4 * width + i))
                let x = MLXRandom.normal([1, width, 2048], key: seed).asType(.bfloat16)
                let position = MLXArray([Int32(offset)])
                try fault.check()
                return (x, position)
            }
            func outputs(_ split: Bool, _ i: Int, trial: Tile? = nil) throws -> [MLXArray] {
                let (x, position) = probes[i]
                let rows: Rows?
                if let trial {
                    rows = trial.project(layer, x, key: key, offsets: position)
                } else {
                    rows = project(layer, x, key: key, offsets: position, split: split)
                }
                try fault.check()
                guard let p = rows else { return [] }
                return [p.keys, p.values, p.index]
            }
            for i in probes.indices {
                let stock = try outputs(false, i)
                let other = try outputs(true, i, trial: tile)
                guard stock.count == 3, other.count == 3 else { return false }
                try checkedEval(stock, other)
                for (a, b) in zip(stock, other) {
                    guard Qwen4ExpPrefillMoE.sameBits(a, b) else { return false }
                }
            }
            let label = tile == nil ? "copy KV and raw index" : "copy cache tile"
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "\(label) width=\(width)", outputs: 3
            ) { alternative, i in
                // The ordinary projection graph is built even on a hit. It is
                // only evaluated if the next round actually needs the draft.
                let original = try outputs(false, i)
                guard original.count == 3 else { return [] }
                if alternative { return try outputs(true, i, trial: tile) }
                return overSplit ? try outputs(true, i) : original
            }
            try fault.check()
            return faster
        }) ?? false
    }
}
