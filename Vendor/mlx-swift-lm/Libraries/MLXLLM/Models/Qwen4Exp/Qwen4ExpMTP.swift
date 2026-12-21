// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Fusion Lightning MTP for `qwen4_exp` (not Qwen 3.5 concat-FC).
// Source of truth: omlx `qwen4_exp/language.py` `Qwen4ExpMTPModule`.
//
// Hidden contract:
//   - Target capture is the pre-mixer residual `[B, T, hc·H]`.
//   - Logits come from the mixed `[B, T, H]` mixer output.
//   - There is no Qwen3.5 `targetFinalNorm` — oQ4e has no final RMSNorm.

import Cmlx
import CoreFoundation
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public protocol Qwen4ExpMTPTargeting: AnyObject {
    var qwen4ExpTextTarget: Qwen4ExpTextModel { get }
}

extension Qwen4ExpTextModel: Qwen4ExpMTPTargeting {
    public var qwen4ExpTextTarget: Qwen4ExpTextModel { self }
}

extension Qwen4ExpModel: Qwen4ExpMTPTargeting {
    public var qwen4ExpTextTarget: Qwen4ExpTextModel { languageModel }
}

public enum Qwen4ExpInlineMTPError: Error, LocalizedError, Sendable, Equatable {
    case invalidConfiguration(String)
    case incompatibleTarget(field: String, artifact: Int, target: Int)
    case invalidWeightIndex(String)
    case missingWeights
    case duplicateWeight(String)
    case missingQuantization(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let detail):
            return "Invalid inline Qwen4 Lightning MTP configuration: \(detail)."
        case .incompatibleTarget(let field, let artifact, let target):
            return
                "Inline Qwen4 Lightning MTP target mismatch at \(field): artifact=\(artifact), target=\(target)."
        case .invalidWeightIndex(let detail):
            return "Invalid inline Qwen4 Lightning MTP weight index: \(detail)."
        case .missingWeights:
            return "The checkpoint declares Lightning MTP but contains no matching tensors."
        case .duplicateWeight(let key):
            return "The Lightning MTP tensor \(key) appears more than once."
        case .missingQuantization(let path):
            return "The quantized Lightning MTP module \(path) has no matching quantization entry."
        }
    }
}

struct Qwen4ExpInlineMTPMetadata: Sendable {
    let textConfiguration: Qwen4ExpTextConfiguration
    let prefix: String
    let blockSize: Int
    let quantization: BaseConfiguration.PerLayerQuantization?

    func resolvedQuantization(
        for path: String
    ) -> BaseConfiguration.Quantization? {
        quantization?.quantization(layer: path)
    }
}

private func lightningMTPLayerConfiguration(
    _ args: Qwen4ExpTextConfiguration
) -> Qwen4ExpTextConfiguration {
    var copy = args
    copy.hiddenLayers = 1
    copy.layerTypes = ["qwen_sparse_attention"]
    copy.fullAttentionInterval = 1
    copy.pleLayerIds = []
    return copy
}

// MARK: - MTPModule

/// Fusion `Qwen4ExpMTPModule`: project embed and each residual stream,
/// add them, run one QSA decoder layer, mix for logits, keep residual.
final class Qwen4ExpMTPModule: Module {
    let hiddenSize: Int
    let hcCount: Int
    /// The draft's token embedding in one launch (`Qwen4ExpEmbedRows`).
    let embedRows = Qwen4ExpEmbedRows()
    /// Verified at load (`preCheckFinalHCFusion`): fuses `mlp_residual` into
    /// `hyperConnectionMixer` via `cbv2ForwardDeferred` + `Qwen4ExpHCFused`.
    private var finalHCResidualFused = false

    private enum FinalHCFuseMode { case off, auto, force }
    private static let finalHCFuseMode: FinalHCFuseMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_FUSE_FINAL_HC_RESIDUAL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return .off }
        if raw == "force" { return .force }
        return .auto
    }()

    @ModuleInfo(key: "pre_fc_norm_embedding") var preFcNormEmbedding: Qwen4ExpRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFcNormHidden: Qwen4ExpRMSNorm
    @ModuleInfo(key: "fc_embedding") var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") var fcHidden: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration) throws {
        self.hiddenSize = args.hiddenSize
        self.hcCount = args.hcCount
        let hcHidden = args.hcCount * args.hiddenSize
        _preFcNormEmbedding.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps,
            simdGroups: Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: args.modelType))
        _preFcNormHidden.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: false)
        _fcHidden.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: false)
        let layerConfig = lightningMTPLayerConfiguration(args)
        let layerCount = max(1, args.mtpNumHiddenLayers)
        _layers.wrappedValue = try (0 ..< layerCount).map { _ in
            try Qwen4ExpDecoderLayer(
                layerConfig, layerIdx: 0, mmapPLE: false, fuseGateUp: true)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(
            layerConfig, useCombine: false)
        super.init()
    }

    func fuseInputs(tokenEmbeddings: MLXArray, hiddenStates: MLXArray) -> MLXArray {
        let expectedWidth = hcCount * hiddenSize
        var hidden = hiddenStates
        if hidden.ndim == 4 {
            let prefix = Array(hidden.shape.dropLast(2))
            hidden = hidden.reshaped(prefix + [expectedWidth])
        }
        precondition(
            hidden.ndim == 3 && hidden.dim(-1) == expectedWidth,
            "Qwen4 Lightning MTP expects hidden shape [batch, tokens, hc_count * hidden_size]")
        if let fast = Qwen4ExpMTPFuseInputs.apply(
            self, tokenEmbeddings: tokenEmbeddings, hidden: hidden)
        {
            return fast
        }
        let projectedEmbedding = fcEmbedding(preFcNormEmbedding(tokenEmbeddings))
        let streams = preFcNormHidden(hidden).reshaped(
            hidden.dim(0), hidden.dim(1), hcCount, hiddenSize)
        let projectedHidden = fcHidden(streams)
        return (projectedEmbedding.expandedDimensions(axis: -2) + projectedHidden)
            .reshaped(hidden.shape)
    }

    func fuseInputs(tokenIds: MLXArray, embedTokens: Embedding, hiddenStates: MLXArray) -> MLXArray {
        let expectedWidth = hcCount * hiddenSize
        var hidden = hiddenStates
        if hidden.ndim == 4 {
            let prefix = Array(hidden.shape.dropLast(2))
            hidden = hidden.reshaped(prefix + [expectedWidth])
        }
        precondition(
            hidden.ndim == 3 && hidden.dim(-1) == expectedWidth,
            "Qwen4 Lightning MTP expects hidden shape [batch, tokens, hc_count * hidden_size]")
        if let fast = Qwen4ExpMTPFuseInputs.apply(
            self, tokenIds: tokenIds, embedTokens: embedTokens, hidden: hidden)
        {
            return fast
        }
        return fuseInputs(
            tokenEmbeddings: embedRows.apply(embedTokens, tokenIds) ?? embedTokens(tokenIds),
            hiddenStates: hidden)
    }

    static let selectRowBeforeMoEEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_SELECT_ROW_BEFORE_MOE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private func fusePendingFinalHC(
        branch: MLXArray, hyper: MLXArray, injection: MLXArray
    ) -> (mixed: MLXArray, residual: MLXArray)? {
        let m = hyperConnectionMixer
        guard let z = Qwen4ExpFinalHCFused.verifiedInject(for: m),
            let plan = Qwen4ExpHCFused.plan(
                hyper: hyper, norm: m.hcNorm, down: m.inputMixWeightDown, injection: z,
                up: m.inputMixWeightUp, hcCount: m.hcCount, hiddenSize: m.hiddenSize,
                foldedRows: false, wideSplit: m.wideSplit, actOnce: m.hcActOnce,
                fold: m.hcFold, foldRPT8: m.hcFoldRPT8),
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyper, pending: (branch, injection), norm: m.hcNorm,
                down: m.inputMixWeightDown, injection: z)
        else { return nil }
        return (out.1, out.0)
    }

    @discardableResult
    func preCheckFinalHCFusion() -> Bool {
        finalHCResidualFused = false
        guard Self.finalHCFuseMode != .off, Device.defaultDevice().deviceType == .gpu,
            layers.count == 1, let layer = layers.first,
            Qwen4ExpFinalHCFused.verifiedInject(for: hyperConnectionMixer) != nil
        else { return false }
        let width = hcCount * hiddenSize
        var ok = true
        for (i, (tokens, scale)) in [(1, Float(0.7)), (2, 2.5), (4, 0.02)].enumerated() where ok {
            let h = (MLXRandom.normal([1, tokens, width], key: MLXRandom.key(UInt64(0x4D46_4800 + i * 3))) * scale).asType(.bfloat16)
            let b = (MLXRandom.normal([1, tokens, hiddenSize], key: MLXRandom.key(UInt64(0x4D46_4801 + i * 3))) * scale).asType(.bfloat16)
            let j = (MLXRandom.normal([1, tokens, hcCount], key: MLXRandom.key(UInt64(0x4D46_4802 + i * 3))) * scale).asType(.bfloat16)
            let rr = layer.materialize(.pending(branch: b, hyper: h, injection: j))
            let rm = hyperConnectionMixer.mix(rr)
            guard let c = fusePendingFinalHC(branch: b, hyper: h, injection: j) else { ok = false; break }
            eval(rr, rm, c.residual, c.mixed)
            ok = all(rr.view(dtype: .uint16) .== c.residual.view(dtype: .uint16)).item(Bool.self)
                && all(rm.view(dtype: .uint16) .== c.mixed.view(dtype: .uint16)).item(Bool.self)
        }
        var won = false
        if ok {
            if Self.finalHCFuseMode == .force {
                won = true
            } else {
                var hs = [MLXArray](), bs = [MLXArray](), js = [MLXArray]()
                for i in 0 ..< 3 {
                    hs.append(MLXRandom.normal([1, 1, width], key: MLXRandom.key(UInt64(0x4D46_4900 + i * 3))).asType(.bfloat16))
                    bs.append(MLXRandom.normal([1, 1, hiddenSize], key: MLXRandom.key(UInt64(0x4D46_4901 + i * 3))).asType(.bfloat16))
                    js.append(MLXRandom.normal([1, 1, hcCount], key: MLXRandom.key(UInt64(0x4D46_4902 + i * 3))).asType(.bfloat16))
                }
                eval(hs + bs + js)
                won = (try? Qwen4ExpKernelChoice.preferAlternative("mtp fuse mlp_residual+final_hc T=1", outputs: 2) { alt, i in
                    if alt, let f = self.fusePendingFinalHC(branch: bs[i], hyper: hs[i], injection: js[i]) { return [f.mixed, f.residual] }
                    let r = layer.materialize(.pending(branch: bs[i], hyper: hs[i], injection: js[i]))
                    return [self.hyperConnectionMixer.mix(r), r]
                }) ?? false
            }
            finalHCResidualFused = won
        }
        FileHandle.standardError.write(Data("[qwen4-mtp-final-hc] load-time self-check: \(ok ? "ok (active=\(won))" : "mismatched (off)")\n".utf8))
        return ok
    }

    func forwardResidual(
        hidden: MLXArray, nextTokenIds: MLXArray, embedTokens: Embedding,
        cache: [any CBv2AttendingLayerCache], selectOutputRow: MLXArray? = nil,
        deferCopyQuery: Bool = false
    ) -> MLXArray {
        var residual = Qwen4ExpDecodeProfile.stage("embed+mask") {
            fuseInputs(tokenIds: nextTokenIds, embedTokens: embedTokens, hiddenStates: hidden)
        }
        precondition(cache.count == layers.count, "Qwen4 Lightning MTP cache count mismatch")
        for lc in cache { Qwen4ExpMTPFullSeqSDPA.syncOffset(lc) }
        let canSelectEarly = Self.selectRowBeforeMoEEnabled && selectOutputRow != nil
            && layers.count == 1 && residual.dim(0) == 1 && residual.dim(1) > 1
            && Qwen4ExpStageRepeat.spec == nil && Qwen4ExpDecodeProfile.dumpDirectory == nil
            && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        for (layer, layerCache) in zip(layers, cache) {
            residual = layer.cbv2Forward(
                residual, inputIds: nextTokenIds, modelLayerIndex: 0, attentionCache: layerCache,
                recurrentState: [], positionIds: nil,
                selectOutputRow: canSelectEarly ? selectOutputRow : nil,
                deferCopyQuery: canSelectEarly && deferCopyQuery)
        }
        if let row = selectOutputRow, !canSelectEarly { residual = take(residual, row, axis: 1) }
        return residual
    }

    func forwardMixedAndResidual(
        hidden: MLXArray, nextTokenIds: MLXArray, embedTokens: Embedding,
        cache: [any CBv2AttendingLayerCache], selectOutputRow: MLXArray? = nil,
        deferCopyQuery: Bool = false, isSpeculativeDraft: Bool = false
    ) -> (mixed: MLXArray, residual: MLXArray) {
        if layers.count == 1, let layer = layers.first, layer.ple == nil,
            Qwen4ExpStageRepeat.spec == nil, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        {
            precondition(cache.count == 1, "Qwen4 Lightning MTP cache count mismatch")
            let input = Qwen4ExpDecodeProfile.stage("embed+mask") {
                fuseInputs(tokenIds: nextTokenIds, embedTokens: embedTokens, hiddenStates: hidden)
            }
            let canSelectEarly = Self.selectRowBeforeMoEEnabled && selectOutputRow != nil
                && input.dim(0) == 1 && input.dim(1) > 1
            if selectOutputRow == nil || canSelectEarly {
                let direct = (!deferCopyQuery && !Qwen4ExpPrimeQueryFree.active)
                    ? Qwen4ExpMTPFullSeqSDPA.runLayer(
                        layer, input: input, cache: cache[0],
                        selectOutputRow: canSelectEarly ? selectOutputRow : nil,
                        skipIndexer: isSpeculativeDraft)
                    : nil
                if direct == nil { Qwen4ExpMTPFullSeqSDPA.syncOffset(cache[0]) }
                if finalHCResidualFused || direct != nil {
                    let deferred = layer.cbv2ForwardDeferred(
                        .hidden(input), inputIds: nextTokenIds, modelLayerIndex: 0,
                        attentionCache: cache[0], recurrentState: [], positionIds: nil,
                        selectOutputRow: canSelectEarly ? selectOutputRow : nil,
                        deferCopyQuery: canSelectEarly && deferCopyQuery,
                        preparedInput: direct?.prepared, attentionBranch: direct?.branch)
                    if finalHCResidualFused,
                        case .pending(let b, let h, let j) = deferred,
                        let fused = fusePendingFinalHC(branch: b, hyper: h, injection: j)
                    { return fused }
                    let residual = layer.materialize(deferred)
                    return (Qwen4ExpDecodeProfile.stage("final_hc") { hyperConnectionMixer.mix(residual) }, residual)
                }
            }
        }
        let residual = forwardResidual(
            hidden: hidden, nextTokenIds: nextTokenIds, embedTokens: embedTokens, cache: cache,
            selectOutputRow: selectOutputRow, deferCopyQuery: deferCopyQuery)
        return (Qwen4ExpDecodeProfile.stage("final_hc") { hyperConnectionMixer.mix(residual) }, residual)
    }

    func callAsFunction(
        hidden: MLXArray,
        nextTokenIds: MLXArray,
        embedTokens: Embedding,
        cache: [any CBv2AttendingLayerCache]
    ) -> (mixed: MLXArray, residual: MLXArray) {
        forwardMixedAndResidual(
            hidden: hidden, nextTokenIds: nextTokenIds, embedTokens: embedTokens, cache: cache)
    }
}

// MARK: - Artifact-scoped assistant

public final class Qwen4ExpInlineMTPAssistant: Module, @unchecked Sendable {
    static let cacheAllocationStep = 256

    private let mtp: Qwen4ExpMTPModule
    private let target: Qwen4ExpTextModel
    /// The draft-only low-bit head rows (`draftHeadBits`) and whether making
    /// them was refused; guarded by `draftHeadLock`.
    private final class DraftHeadStorage: @unchecked Sendable {
        var rows: DraftHeadRows?
        var refused = false
    }
    private let draftHeadStorage = DraftHeadStorage()
    private let draftHeadLock = NSLock()
    /// Tests: this assistant's prefold choice (nil: `resolvedPrefold`).
    final class PrefoldStorage: @unchecked Sendable { var forTesting: Bool? }
    let prefoldStorage = PrefoldStorage()
    /// Tests: this assistant's step-history choices (nil: the resolved
    /// switches, `resolvedStepCompact` / `resolvedStepHistoryStorage`).
    final class StepHistoryStorage: @unchecked Sendable {
        var compactForTesting: Bool?
        var storageForTesting: Bool?
    }
    let stepHistoryStorage = StepHistoryStorage()
    /// Witness only: this assistant's history-maintenance calls.
    final class HistoryMaintenanceWitness: @unchecked Sendable {
        private let lock = NSLock()
        private var calls = 0
        private var compactions = 0
        private var maxTrailingViews = 0
        func record(trailingViews: Int, compacted: Bool) {
            lock.withLock {
                calls += 1
                if compacted { compactions += 1 }
                maxTrailingViews = max(maxTrailingViews, trailingViews)
            }
        }
        /// Calls, compactions, and the most trailing views a call found.
        var snapshot: (calls: Int, compactions: Int, maxTrailingViews: Int) {
            lock.withLock { (calls, compactions, maxTrailingViews) }
        }
    }
    let historyMaintenanceWitness = HistoryMaintenanceWitness()
    private let installedVerificationMode: CBv2MTPVerificationMode
    private let primeChunkTokens: Int
    /// Newest trusted pairs a cold head replays (0 = whole history).
    let primeTokenLimit: Int
    private let skipColdPromptReplay: Bool
    let skipUnprimedRestoredReplay: Bool

    public let blockSize: Int
    public var targetIdentity: ObjectIdentifier { ObjectIdentifier(target) }

    var prefixCheckpointGeometry:
        (width: Int, dtype: DType, vocabulary: Int, maximumLength: Int, verification: String)
    {
        (
            target.configuration.hcCount * target.configuration.hiddenSize,
            Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens),
            target.vocabularySize, target.configuration.maxPositionEmbeddings,
            installedVerificationMode.rawValue
        )
    }

    init(
        configuration: Qwen4ExpTextConfiguration,
        blockSize: Int,
        target: Qwen4ExpTextModel,
        verificationMode: CBv2MTPVerificationMode?,
        primeChunkTokens: Int? = nil,
        skipColdPromptReplay: Bool? = nil,
        primeTokenLimit: Int? = nil
    ) throws {
        precondition(
            Self.maximumChainedDraftTokens <= CBv2MTPConfig.testedMaxDraftTokens,
            "Qwen4 Lightning draft depth exceeds CBv2's verified rectangle")
        self.mtp = try Qwen4ExpMTPModule(configuration)
        self.blockSize = blockSize
        self.target = target
        self.primeTokenLimit = max(
            0,
            primeTokenLimit
                ?? Self.resolvedPrimeTokens(
                    modelType: target.configuration.modelType,
                    override: Self.primeTokensOverride))
        self.primeChunkTokens = Qwen4ExpMTPPriming.validatedChunkTokens(
            primeChunkTokens ?? Qwen4ExpMTPPriming.environmentChunkTokens())
        let replayPolicy =
            skipColdPromptReplay.map {
                $0 ? Qwen4ExpMTPPriming.ReplayPolicy.coldOnly : .full
            }
            ?? Qwen4ExpMTPPriming.replayPolicy(
                defaultPolicy: Qwen4ExpMTPPriming.defaultReplayPolicy(
                    modelType: target.configuration.modelType))
        self.skipColdPromptReplay = replayPolicy != .full
        self.skipUnprimedRestoredReplay = replayPolicy == .unprimed
        self.installedVerificationMode = Self.resolvedVerificationMode(
            requested: verificationMode,
            forceSerialEnvironment: Self.forceSerialVerification)
        super.init()
    }

    static func resolvedVerificationMode(
        requested: CBv2MTPVerificationMode?, forceSerialEnvironment: Bool
    ) -> CBv2MTPVerificationMode {
        if forceSerialEnvironment { return .serialTarget }
        return requested ?? .rectangular
    }

    public func makeCache() -> [any KVCache] {
        mtp.layers.enumerated().map { index, _ in
            let kind = CBv2LayerKind(
                attention: .full,
                headDim: target.configuration.headDim,
                kvHeads: target.configuration.kvHeads,
                queryHeads: target.configuration.attentionHeads,
                modelLayerIndex: 0,
                extraStorageBytesPerToken: Qwen4ExpPrefillMemory.qsaSidecarBytesPerToken(
                    indexerHeadDim: target.configuration.indexerHeadDim,
                    compressRatio: target.configuration.indexerCompressRatio))
            let row = CBv2FullSequenceKV(
                promptLength: 0,
                maxLength: target.configuration.maxPositionEmbeddings,
                kvHeads: target.configuration.kvHeads,
                headDim: target.configuration.headDim,
                growthStep: compactsHistory ? Self.cacheAllocationStep : nil)
            return CBv2LayerCache(layerIndex: index, kind: kind, rows: [row])
        }
    }

    public func forward(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache]
    ) -> (logits: MLXArray, hidden: MLXArray) {
        let output = moduleForward(hidden: hidden, tokens: tokens, cache: cache)
        return (headLogits(output.mixed), output.residual)
    }

    func headLogits(_ mixed: MLXArray) -> MLXArray {
        // Draft rows see the target's reserved-token mask, so a draft never
        // proposes a token the verifier can't sample.
        if target.configuration.tieWordEmbeddings {
            return target.maskReserved(target.model.embedTokens.asLinear(mixed))
        }
        return target.maskReserved(target.lmHead!(mixed))
    }

    func moduleForwardLast(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache],
        isSpeculativeDraft: Bool = false
    ) -> (mixed: MLXArray, residual: MLXArray) {
        let selectLast: MLXArray? =
            hidden.dim(0) == 1 && hidden.dim(1) > 1
            ? MLXArray([Int32(hidden.dim(1) - 1)]) : nil
        if hidden.dim(0) == 1 {
            return mtp.forwardMixedAndResidual(
                hidden: hidden,
                nextTokenIds: tokens,
                embedTokens: target.model.embedTokens,
                cache: attendingCaches(cache),
                selectOutputRow: selectLast,
                isSpeculativeDraft: isSpeculativeDraft)
        }
        let residual = mtp.forwardResidual(
            hidden: hidden,
            nextTokenIds: tokens,
            embedTokens: target.model.embedTokens,
            cache: attendingCaches(cache),
            selectOutputRow: selectLast)
        let lastResidual =
            residual.dim(1) == 1
            ? residual : residual[0..., (residual.dim(1) - 1)..., 0...]
        let lastMixed = Qwen4ExpDecodeProfile.stage("final_hc") {
            mtp.hyperConnectionMixer.mix(lastResidual)
        }
        return (lastMixed, lastResidual)
    }

    func moduleForward(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache]
    ) -> (mixed: MLXArray, residual: MLXArray) {
        mtp(
            hidden: hidden,
            nextTokenIds: tokens,
            embedTokens: target.model.embedTokens,
            cache: attendingCaches(cache))
    }

    func shortlistLogits(hidden: MLXArray, ids: MLXArray) -> MLXArray {
        if target.configuration.tieWordEmbeddings {
            let embed = target.model.embedTokens
            if let quantized = embed as? QuantizedEmbedding {
                return quantizedMM(
                    hidden, quantized.weight[ids],
                    scales: quantized.scales[ids],
                    biases: quantized.biases.map { $0[ids] },
                    transpose: true,
                    groupSize: quantized.groupSize, bits: quantized.bits,
                    mode: quantized.mode)
            }
            return matmul(hidden, embed.weight[ids].transposed(1, 0))
        }
        let head = target.lmHead!
        if let quantized = head as? QuantizedLinear {
            var logits = quantizedMM(
                hidden, quantized.weight[ids],
                scales: quantized.scales[ids],
                biases: quantized.biases.map { $0[ids] },
                transpose: true,
                groupSize: quantized.groupSize, bits: quantized.bits,
                mode: quantized.mode)
            if let bias = quantized.bias { logits = logits + bias[ids] }
            return logits
        }
        var logits = matmul(hidden, head.weight[ids].transposed(1, 0))
        if let bias = head.bias { logits = logits + bias[ids] }
        return logits
    }

    public static func load(
        from modelDirectory: URL,
        target: any LanguageModel,
        verificationMode: CBv2MTPVerificationMode? = nil
    ) throws -> Qwen4ExpInlineMTPAssistant {
        let target = try qwen4TextTarget(target)
        let metadata = try loadMetadata(from: modelDirectory)
        try validate(metadata.textConfiguration, against: target.configuration)

        var indexed: [String: MLXArray]
        if metadata.prefix.isEmpty {
            indexed = try loadStandaloneWeights(from: modelDirectory)
        } else {
            indexed = try loadIndexedWeights(
                from: modelDirectory, prefix: metadata.prefix)
        }
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: metadata.textConfiguration,
            blockSize: metadata.blockSize,
            target: target,
            verificationMode: verificationMode)

        // Prefix-stripped official Q4 assistant experts retain their stacked
        // gate/up layout. Re-key the packed tensors with their scales/biases;
        // split compatible checkpoints use the same checked fusion helper.
        if metadata.textConfiguration.numExperts > 0 {
            indexed = qwen35FuseSwitchMLPGateUp(
                weights: indexed,
                perLayerQuantization: metadata.quantization,
                setFused: { qwen35SetSwitchGLUGateUpFused($1, at: $0, in: assistant.mtp) })
        }

        let scaledPaths = Set(
            indexed.keys.compactMap { key -> String? in
                guard key.hasSuffix(".scales") else { return nil }
                return String(key.dropLast(".scales".count))
            })
        for path in scaledPaths
        where metadata.resolvedQuantization(for: path) == nil {
            throw Qwen4ExpInlineMTPError.missingQuantization(path)
        }
        if !scaledPaths.isEmpty {
            quantize(model: assistant.mtp) { path, _ in
                guard scaledPaths.contains(path) else { return nil }
                return metadata.resolvedQuantization(for: path)?.asTuple
            }
        }

        try assistant.mtp.update(
            parameters: ModuleParameters.unflattened(indexed), verify: [.all])
        eval(assistant.mtp)
        indexed.removeAll()
        Qwen4ExpMTPCompress.apply(to: assistant.mtp)
        Qwen4ExpWideRMSNorm.preCheck(
            assistant.mtp.preFcNormHidden,
            dtype: Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens))
        Qwen4ExpDenseIndexKeyOnly.warmKeyOnlySlices(in: assistant.mtp.layers)
        for layer in assistant.mtp.layers {
            _ = layer.selfAttn?.prepareTile3()
            if let attn = layer.selfAttn, attn.tileProjectionFold,
                Qwen4ExpDenseIndexKeyOnly.isEnabled,
                let q = attn.qProj as? QuantizedLinear, q.bits != 8,
                let keyOnly = attn.indexer.denseKeyOnlyLinear()
            {
                _ = Qwen4ExpLocalTileFold.preCheck([attn.qProj, attn.kProj, attn.vProj, keyOnly])
            }
        }
        Qwen4ExpFinalHCFused.preCheck(assistant.mtp.hyperConnectionMixer)
        Qwen4ExpFinalHCFused.enableMixedCache(for: target.model.hyperConnectionMixer)
        assistant.mtp.preCheckFinalHCFusion()
        assistant.mtp.embedRows.prepare(assistant.target.model.embedTokens)
        Qwen4ExpMTPFuseInputs.preCheck(assistant.mtp, embedTokens: assistant.target.model.embedTokens)
        Qwen4ExpMTPFullSeqSDPA.preCheck(assistant.mtp.layers.first?.selfAttn)
        Qwen4ExpPrimeQueryFree.preCheck(assistant.mtp.layers.first?.selfAttn)
        Qwen4ExpExpertFront.prepareAssistant(assistant.mtp.layers)
        assistant.prepareDraftHeadRows()
        if Self.isMoETarget(modelType: target.configuration.modelType),
            assistant.mtp.layers.count == 1, let attention = assistant.mtp.layers.first?.selfAttn
        {
            attention.projectionRows = .prepare(attention, assistant: true)
            attention.copyCache = .prepare(attention)
        }
        assistant.warmWideFold()
        return assistant
    }

    private static func qwen4TextTarget(
        _ target: any LanguageModel
    ) throws -> Qwen4ExpTextModel {
        if let targeting = target as? any Qwen4ExpMTPTargeting {
            return targeting.qwen4ExpTextTarget
        }
        throw Qwen4ExpInlineMTPError.invalidConfiguration(
            "target type \(String(describing: type(of: target))) is not Qwen4 Lightning")
    }

    private static let globalQuantizationKeys: Set<String> = [
        "group_size", "bits", "mode",
    ]

    private static let quantizationMetadataKeys =
        globalQuantizationKeys.union([
            "quant_method", "linear_class", "quantization_mode",
        ])

    private static func selectedJSONObject(
        in root: [String: Any],
        primaryKey: String,
        fallbackKey: String
    ) throws -> [String: Any]? {
        for key in [primaryKey, fallbackKey] {
            guard let raw = root[key], !(raw is NSNull) else { continue }
            guard let object = raw as? [String: Any] else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "Lightning MTP quantization must be an object")
            }
            return object
        }
        return nil
    }

    private static func decodeQuantization(
        _ rawQuantization: [String: Any]
    ) throws -> BaseConfiguration.PerLayerQuantization {
        var perLayer = [String: BaseConfiguration.QuantizationOption]()
        for (path, raw) in rawQuantization
        where !quantizationMetadataKeys.contains(path) {
            if CFGetTypeID(raw as CFTypeRef) == CFBooleanGetTypeID() {
                guard (raw as? Bool) == false else {
                    throw Qwen4ExpInlineMTPError.invalidConfiguration(
                        "quantization entry \(path) must be false or an object")
                }
                perLayer[path] = .skip
            } else {
                guard let object = raw as? [String: Any] else {
                    throw Qwen4ExpInlineMTPError.invalidConfiguration(
                        "quantization entry \(path) must be false or an object")
                }
                let data = try JSONSerialization.data(withJSONObject: object)
                perLayer[path] = .quantize(
                    try JSONDecoder().decode(
                        BaseConfiguration.Quantization.self, from: data))
            }
        }

        let hasGlobalQuantization = rawQuantization.keys.contains {
            globalQuantizationKeys.contains($0)
        }
        let global: BaseConfiguration.Quantization?
        if hasGlobalQuantization {
            let data = try JSONSerialization.data(withJSONObject: rawQuantization)
            global = try JSONDecoder().decode(
                BaseConfiguration.Quantization.self, from: data)
        } else {
            global = nil
        }
        return BaseConfiguration.PerLayerQuantization(
            quantization: global, perLayerQuantization: perLayer)
    }

    static func loadMetadata(from directory: URL) throws -> Qwen4ExpInlineMTPMetadata {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration("config.json is not an object")
        }
        guard let text = root["text_config"] as? [String: Any] else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration("text_config is required")
        }

        let prefix: String
        let blockSize: Int
        let rawQuantization: [String: Any]?
        if let inline = root["mtplx_mtp"] as? [String: Any],
            inline["included"] as? Bool == true
        {
            prefix = (inline["prefix"] as? String) ?? "mtp."
            guard prefix == "mtp." else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "only the mtp. prefix is supported")
            }
            blockSize = (inline["block_size"] as? NSNumber)?.intValue ?? 3
            guard let quantization = root["mtplx_mtp_quantization"] as? [String: Any]
            else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "mtplx_mtp_quantization is required")
            }
            rawQuantization = quantization
        } else if let inTree = try huggingFaceInTreeMTP(root: root, directory: directory) {
            prefix = inTree.prefix
            blockSize = inTree.blockSize
            rawQuantization = inTree.quantization
        } else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "Fusion in-tree mtp.* tensors or mtplx_mtp.included=true is required")
        }
        guard (2 ... 8).contains(blockSize) else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "block_size \(blockSize) is outside 2...8")
        }
        let textData = try JSONSerialization.data(withJSONObject: text)
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpTextConfiguration.self, from: textData)
        guard configuration.mtpNumHiddenLayers > 0,
            configuration.mtpNumHiddenLayers <= 4
        else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "mtp_num_hidden_layers must be within 1...4")
        }

        let quantization: BaseConfiguration.PerLayerQuantization?
        if let rawQuantization, !rawQuantization.isEmpty {
            quantization = try decodeQuantization(rawQuantization)
        } else {
            quantization = nil
        }
        return Qwen4ExpInlineMTPMetadata(
            textConfiguration: configuration,
            prefix: prefix,
            blockSize: blockSize,
            quantization: quantization)
    }

    private static func huggingFaceInTreeMTP(
        root: [String: Any], directory: URL
    ) throws -> (prefix: String, blockSize: Int, quantization: [String: Any]?)? {
        let text = root["text_config"] as? [String: Any]
        let layers =
            (text?["mtp_num_hidden_layers"] as? NSNumber)?.intValue
            ?? (root["mtp_num_hidden_layers"] as? NSNumber)?.intValue
            ?? 0
        guard (1 ... 4).contains(layers) else { return nil }

        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        guard FileManager.default.fileExists(atPath: indexURL.path),
            let indexData = try? Data(contentsOf: indexURL),
            let index = try? JSONDecoder().decode(WeightIndex.self, from: indexData)
        else { return nil }

        let prefix: String
        if index.weightMap.keys.contains(where: { $0.hasPrefix("language_model.mtp.") }) {
            prefix = "language_model.mtp."
        } else if index.weightMap.keys.contains(where: { $0.hasPrefix("mtp.") }) {
            prefix = "mtp."
        } else {
            return nil
        }

        let blockSize =
            (root["block_size"] as? NSNumber)?.intValue
            ?? (text?["block_size"] as? NSNumber)?.intValue
            ?? 3
        var quantization = try selectedJSONObject(
            in: root, primaryKey: "mtplx_mtp_quantization", fallbackKey: "quantization")
        if quantization == nil {
            quantization = try selectedJSONObject(
                in: root, primaryKey: "quantization_config", fallbackKey: "quantization_config")
        }
        if let raw = quantization {
            var global: [String: Any] = [:]
            for key in globalQuantizationKeys where raw[key] != nil {
                global[key] = raw[key]
            }
            for (key, value) in raw
            where key.hasPrefix("language_model.mtp.") || key.hasPrefix("mtp.") {
                let stripped =
                    key.hasPrefix("language_model.mtp.")
                    ? String(key.dropFirst("language_model.mtp.".count))
                    : String(key.dropFirst("mtp.".count))
                global[stripped] = value
            }
            quantization = global.isEmpty ? nil : global
        }
        return (prefix, blockSize, quantization)
    }

    private struct WeightIndex: Decodable {
        let weightMap: [String: String]
        enum CodingKeys: String, CodingKey { case weightMap = "weight_map" }
    }

    private static func loadIndexedWeights(
        from directory: URL,
        prefix: String
    ) throws -> [String: MLXArray] {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        let index: WeightIndex
        do {
            index = try JSONDecoder().decode(WeightIndex.self, from: Data(contentsOf: indexURL))
        } catch {
            throw Qwen4ExpInlineMTPError.invalidWeightIndex(String(describing: error))
        }

        var byFile: [String: [(source: String, destination: String)]] = [:]
        for (key, file) in index.weightMap where key.hasPrefix(prefix) {
            guard file == URL(fileURLWithPath: file).lastPathComponent,
                file.hasSuffix(".safetensors")
            else {
                throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                    "unsafe shard path for \(key)")
            }
            let destination = String(key.dropFirst(prefix.count))
            guard !destination.isEmpty else {
                throw Qwen4ExpInlineMTPError.invalidWeightIndex("empty stripped key")
            }
            byFile[file, default: []].append((key, destination))
        }
        guard !byFile.isEmpty else { throw Qwen4ExpInlineMTPError.missingWeights }

        var weights: [String: MLXArray] = [:]
        for file in byFile.keys.sorted() {
            let url = directory.appendingPathComponent(file)
            let (shard, _) = try loadArraysAndMetadata(url: url)
            for entry in byFile[file]! {
                guard let value = shard[entry.source] else {
                    throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                        "indexed tensor \(entry.source) is absent from \(file)")
                }
                guard weights.updateValue(value, forKey: entry.destination) == nil else {
                    throw Qwen4ExpInlineMTPError.duplicateWeight(entry.destination)
                }
            }
        }
        return weights
    }

    static func loadStandaloneWeights(
        from directory: URL
    ) throws -> [String: MLXArray] {
        let urls: [URL]
        do {
            urls = try FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            )
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        } catch {
            throw Qwen4ExpInlineMTPError.invalidWeightIndex(String(describing: error))
        }
        guard !urls.isEmpty, urls.count <= 64 else {
            throw Qwen4ExpInlineMTPError.missingWeights
        }

        var weights: [String: MLXArray] = [:]
        for url in urls {
            let (shard, _) = try loadArraysAndMetadata(url: url)
            for (key, value) in shard {
                guard !key.isEmpty, key.utf8.count <= 1024 else {
                    throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                        "standalone tensor key is empty or oversized")
                }
                guard weights.updateValue(value, forKey: key) == nil else {
                    throw Qwen4ExpInlineMTPError.duplicateWeight(key)
                }
            }
        }
        guard !weights.isEmpty else { throw Qwen4ExpInlineMTPError.missingWeights }
        return weights
    }

    private static func validate(
        _ artifact: Qwen4ExpTextConfiguration,
        against target: Qwen4ExpTextConfiguration
    ) throws {
        let fields: [(String, Int, Int)] = [
            ("hidden_size", artifact.hiddenSize, target.hiddenSize),
            ("vocab_size", artifact.vocabularySize, target.vocabularySize),
            ("num_attention_heads", artifact.attentionHeads, target.attentionHeads),
            ("num_key_value_heads", artifact.kvHeads, target.kvHeads),
            ("head_dim", artifact.headDim, target.headDim),
            ("num_experts", artifact.numExperts, target.numExperts),
            ("num_experts_per_tok", artifact.numExpertsPerTok, target.numExpertsPerTok),
            ("hc_count", artifact.hcCount, target.hcCount),
        ]
        for (field, artifactValue, targetValue) in fields
        where artifactValue != targetValue {
            throw Qwen4ExpInlineMTPError.incompatibleTarget(
                field: field, artifact: artifactValue, target: targetValue)
        }
    }

    private func attendingCaches(_ cache: [any KVCache]) -> [any CBv2AttendingLayerCache] {
        cache.map { entry in
            guard let attending = entry as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 Lightning MTP requires CBv2 QSA caches")
            }
            return attending
        }
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPRequestStatefulDrafter, CBv2MTPSelectedPrefolding {
    /// A verify window's target rows folded into the head behind the
    /// verification (`prefoldVerifyWindow`).
    final class Prefold {
        /// Head rows before the fold: the round's valid history.
        let baseOffset: Int
        /// Window columns folded (the seed and every draft).
        let width: Int
        /// The next round's first proposal and head residual at the accepted
        /// row, selected on the device. `draft` is nil when the fold skipped
        /// the head because the next round was predicted to copy its drafts
        /// (`prefoldSkipsHeadOnCopy`); `mixed` then holds the head input so
        /// `consumePrefold` can score it if no copy comes.
        var draft: MLXArray?
        let mixed: MLXArray?
        let residual: MLXArray
        /// Only cache writes were submitted. The unchanged output graph is
        /// available until the next round chooses its actual proposal source.
        let cacheOnly: Bool
        /// Set by `finalizeRound`: rows kept (the committed drafts' and the
        /// carry's), and the committed pairs the ordinary state would queue.
        var keptRows: Int?
        var committedTokens: MLXArray?
        var committedHidden: MLXArray?
        /// The proposal's probability under the rows it was scored on
        /// (`draftWidthGate`).
        var confidence: MLXArray?

        init(
            baseOffset: Int, width: Int, draft: MLXArray?, mixed: MLXArray? = nil,
            residual: MLXArray, cacheOnly: Bool = false
        ) {
            precondition(draft != nil || mixed != nil, "Lightning MTP prefold holds no head input")
            self.baseOffset = baseOffset
            self.width = width
            self.draft = draft
            self.mixed = mixed
            self.residual = residual
            self.cacheOnly = cacheOnly
        }

        var arrays: [MLXArray] {
            (cacheOnly ? [] : [draft, mixed].compactMap { $0 } + [residual])
                + [committedTokens, committedHidden, confidence].compactMap { $0 }
        }
    }

    /// A copied round never consumes its own head. Retain its inputs, not
    /// predictions. If needed later, run the identical prime, single carry,
    /// and rectangular folds in their original order, including rejected rows.
    final class DelayedWindow {
        let input: MLXArray
        let hidden: MLXArray
        let drafts: [Int]
        var verify: (
            hidden: MLXArray, tokens: MLXArray, drafts: MLXArray, selection: CBv2MTPPrefoldSelection?
        )?
        var accepted: (tokens: MLXArray, hidden: MLXArray)?
        init(_ input: MLXArray, _ hidden: MLXArray, _ drafts: [Int]) {
            self.input = input
            self.hidden = hidden
            self.drafts = drafts
        }
    }

    final class RequestState: CBv2MTPCopyWindowState, CBv2MTPRequestResidencyReporting {
        var delayedPrime = false
        var delayedWindows: [DelayedWindow] = []
        var delayedCurrent: DelayedWindow?
        var delayedRows = 0
        var openingPrewarmWidth: Int? = nil
        var preferredOpeningPrewarmWidth: Int? { openingPrewarmWidth }
        let owner: ObjectIdentifier
        var caches: [any KVCache]
        var backlogHidden: [MLXArray] = []
        var backlogTokens: [MLXArray] = []
        var targetHiddenFrontier: MLXArray?
        var roundBaseOffset = 0
        var roundValidHistoryOffset = 0
        var roundDraftSteps = 0
        var roundSkippedColdInputCount = 0
        var roundInFlight = false
        var isReleased = false
        /// Logical target inputs deliberately absent from the cold assistant
        /// cache. They remain part of the target-authoritative request cursor.
        var logicalInputBase = 0
        /// True only for a process-local, newly-created request state. Restored
        /// prefix/state checkpoints explicitly keep the established replay path.
        var coldPromptReplayEligible: Bool
        var roundTrustedHidden: [MLXArray] = []
        var roundTrustedTokens: [MLXArray] = []
        var roundRoots: [MLXArray] = []
        /// Largest committed target token id seen on the host
        /// (`observeCommittedHostTokens`); -1 before any.
        var maximumHostToken = -1
        /// Absolute position of the newest committed non-control token past
        /// the last draft tier (-1: none) and the committed host count.
        var lastHighHostToken = -1
        var committedHostEnd = 0
        /// True while such a token is among the newest `recentHighWindow`
        /// committed tokens: the request is writing in ids the tiered head
        /// rows cannot propose.
        var recentHighTokens: Bool {
            lastHighHostToken >= 0
                && committedHostEnd - lastHighHostToken <= Qwen4ExpInlineMTPAssistant.recentHighWindow
        }
        /// Committed host tokens for context-copy drafts; nil when disabled.
        let contextCopy: Qwen4ExpMTPContextCopy?
        /// This round's copied drafts (empty: the head drafts).
        var roundCopy: [Int] = []
        /// True when `roundCopy` came from the short-match context-copy source.
        var roundCopyShort = false
        /// `roundCopy` came from a tiny (3..5-token) match: no source pauses on it.
        var roundCopyTiny = false
        /// The head's first draft and probability as the copy gates read them
        /// for the round whose newest committed token is at `count - 1`.
        var copyHead: (count: Int, head: (token: Int, probability: Float)?)?
        var cachedCopyProposal: (
            count: Int, limit: Int, hasPrefold: Bool,
            proposal: (drafts: [Int], short: Bool, tiny: Bool)
        )?
        var singleRequestCopyDepth: Int?

        func packRemainingDrafts(
            depth: Int, _ build: ([Int]) throws -> MLXArray?
        ) rethrows -> MLXArray? {
            guard !isReleased, roundInFlight, roundStepCopied,
                roundDraftSteps == 1, singleRequestCopyDepth == depth,
                copiesFullLongWindow, !roundCopyTiny, roundCopy.count == depth,
                CBv2CopiedWide.widths.contains(depth + 1),
                Qwen4ExpInlineMTPAssistant.copyStepDirect,
                !Qwen4ExpInlineMTPAssistant.roundLog,
                !Qwen4ExpInlineMTPAssistant.forceDoubleForward
            else { return nil }
            guard let result = try build(roundCopy) else { return nil }
            // After the first draft the direct path only appends one host
            // scalar per step. The packed window now owns those same values.
            roundDraftSteps = depth
            return result
        }
        var copiesFullLongWindow: Bool {
            guard let depth = singleRequestCopyDepth, depth > 0,
                depth <= Qwen4ExpInlineMTPAssistant.qwen4MoEMaximumDraftTokens
                    || CBv2CopiedWide.widths.contains(depth + 1)
            else { return false }
            return !roundCopyShort && roundCopy.count >= depth
        }
        /// The round's newest draft step was a copy that ran no head row.
        var roundStepCopied = false
        /// A wide lead was staged and not yet adopted: none is staged again.
        var wideLeadOutstanding = false
        /// Adaptive cooldown after a speculative copy-prefix miss; decrements
        /// on a confirmed full-accept long-copy round.
        var copyPrefixMissCooldown = 0
        /// Lockstep gate (`pairArmStreak`): confirmed full-depth long-copy
        /// rounds in a row, and paired next windows this request discarded.
        var fullCopyStreak = 0
        var nonCopyRounds = 0
        var pairMisses = 0
        /// This request's full-depth long-copy windows that held, and those
        /// that broke (`pairPays`). `copyBreakCounted`: the newest finalized
        /// round is already counted as broken.
        var copyWindowsHeld = 0
        var copyWindowsBroken = 0
        var copyBreakCounted = false
        var copiedTokensHeld = 0
        var copySpansBroken = 0
        /// The copy opened with `CBv2CopiedWide.opening` rows: the tokens it holds less than 32.
        var openingShortfall = 0
        /// The source's token after a held opening, and its position, until the target's own
        /// token there is committed (`settleOpening`).
        var openingNext: (position: Int, token: Int32)?

        /// An opening holds only if the target's token after its drafts is the source's too.
        /// Else the copy broke there: counted once, as a break inside a longer window is.
        func settleOpening(_ tokens: ArraySlice<Int>, startingAt start: Int) {
            guard let next = openingNext, start + tokens.count > next.position else { return }
            openingNext = nil
            guard next.position >= start else { return }
            let index: Int = tokens.startIndex + (next.position - start)
            guard tokens[index] != Int(next.token), copySpansBroken == 0 else { return }
            copyWindowsHeld = max(0, copyWindowsHeld - 1)
            copyWindowsBroken += 1
            copySpansBroken += 1
            copyBreakCounted = true
            fullCopyStreak = 0
            nonCopyRounds += 1
        }
        /// Post-break wide re-admission state (`wideRearmWindows`): consecutive
        /// full narrow copy windows since the last break (or last burst end),
        /// wide rounds completed in the current burst, and completed bursts.
        var postBreakCleanWindows = 0
        var postBreakWideBurst = 0
        var postBreakBurstsCompleted = 0
        /// `postBreakBurstsCompleted` when the second copy span broke
        /// (`wideRearmSecondWindows`).
        var firstSpanBursts = 0

        /// A continuous run of eight accepted four-row windows covers
        /// one wide pass. Keep the accumulated evidence test for runs
        /// interrupted by ordinary drafts; after one broken copy span,
        /// `wideRearmWindows` re-admits wide rounds in bounded bursts once
        /// a clean narrow streak rebuilds.
        func wideCopyReady(ahead: Int = 0) -> Bool {
            if copySpansBroken == 0 {
                return fullCopyStreak + ahead >= 8
                    || (copyWindowsHeld + ahead >= 8 && copiedTokensHeld + 3 * ahead >= 48)
            }
            let rearm = Qwen4ExpInlineMTPAssistant.wideRearmWindows
            guard rearm > 0 else { return false }
            if copySpansBroken == 2 {
                // One more wide round after the second break, only for a request
                // whose first post-break wide round held and before it runs one
                // in this span.
                let second = Qwen4ExpInlineMTPAssistant.wideRearmSecondWindows
                guard second > 0, firstSpanBursts >= 1,
                    postBreakBurstsCompleted == firstSpanBursts
                else { return false }
                return postBreakCleanWindows + ahead >= second
                    && copiedTokensHeld + 3 * ahead >= 24
            }
            guard copySpansBroken == 1 else { return false }
            if Qwen4ExpInlineMTPAssistant.wideRearmImmediate,
                copyWindowsBroken == 1, postBreakBurstsCompleted == 0, postBreakWideBurst == 0,
                copiedTokensHeld + 3 * ahead >= 18
            {
                return true
            }
            let needed =
                postBreakBurstsCompleted == 0
                ? rearm : Qwen4ExpInlineMTPAssistant.wideRearmReprobeWindows
            return postBreakCleanWindows + ahead >= needed
                && copiedTokensHeld + 3 * ahead >= 24
        }
        /// Whether a paired window is expected to pay (`pairRate`). A pair
        /// saves time when the next four tokens follow the copy and wastes up
        /// to 39 layers when they do not; with the estimated costs it beats
        /// the ordinary early start from a chance of about 0.7 to 0.8 on. The
        /// chance is estimated from this request's own long-copy windows,
        /// starting from nine in ten:
        /// `(4.5 + held) / (5 + held + broken) >= 0.8`, in integers. So a
        /// request pairs from its first long copy, and each broken window has
        /// to be outweighed by about four that held. `ahead`: windows in
        /// flight that are taken to hold.
        func pairPays(ahead: Int = 0) -> Bool {
            let partialCredit = copyWindowsBroken == 1 && copiedTokensHeld >= 18 ? 2 : 0
            return 2 * (copyWindowsHeld + partialCredit + ahead) + 5 >= 8 * copyWindowsBroken
        }
        /// Pairing (and the head work it defers) runs only inside a run of
        /// confirmed full copies, and much later again after a paired miss.
        var pairingArmed: Bool {
            let arm: Int = Qwen4ExpInlineMTPAssistant.pairArmStreak
            guard arm > 0 else { return true }
            if Qwen4ExpInlineMTPAssistant.pairRate { return pairPays() }
            let needed: Int = pairMisses == 0 ? arm : Qwen4ExpInlineMTPAssistant.pairRearmStreak
            return fullCopyStreak >= needed
        }
        /// `DARKBLOOM_QWEN4_MTP_ROUND_LOG`: this round's carry and drafts.
        var roundLogTokens: [MLXArray] = []
        /// Committed ids (prompt and output) at or past the draft list's
        /// leading rows and below the low-bit draft rows
        /// (`draftListLeadingRows`), and the draft rows gathered for them.
        var draftListIDs = Set<Int>()
        var draftListStale = false
        var draftListReady = false
        var draftListPrefix: (weight: MLXArray, scales: MLXArray, biases: MLXArray)?
        var draftListRows: (weight: MLXArray, scales: MLXArray, biases: MLXArray, entries: MLXArray)?
        var draftListColumns: MLXArray?
        /// This round's first proposal's probability when it came from the
        /// fold ahead (`draftWidthGate`).
        var roundFirstConfidence: MLXArray?
        /// Scored columns of the listed rows without the repeats of the last
        /// id that fill their last 64-row block (`draftWidthGate`).
        var draftListDistinctColumns = 0
        /// Lists per leading size (`Qwen4ExpDraftDepthList`), rebuilt when
        /// `draftListVersion` moves (a newly committed id past the leading rows).
        var draftListCaches: [Int: Qwen4ExpDraftListCache] = [:]
        var draftListVersion = 0
        /// The verify window folded into the head behind its verification
        /// (`prefoldVerifyWindow`), until the next round consumes it or any
        /// other use of the state reverts it (`revertPrefold`).
        var prefold: Prefold?
        /// A full copy round's consumed cache-only prefold (`CBv2MTPGapReorder`):
        /// dropping its lazy head tail is host work the verify window does not
        /// need. Dropped at the next `prefoldVerifyWindow` (the round is
        /// submitted), before any later head step, at discard or release.
        /// Never read.
        var heldPrefold: Prefold?
        /// The prompt pairs folded into the head by `primeObservedPromptHistory`
        /// (kept until the first round finalizes, for prefix checkpoints).
        var primedPrompt: (hidden: MLXArray, tokens: MLXArray, frontier: MLXArray)?

        var cacheOffset: Int {
            guard let first = caches.first else { return 0 }
            precondition(
                caches.dropFirst().allSatisfy { $0.offset == first.offset },
                "Lightning MTP cache offsets diverged")
            return first.offset
        }

        var backlogInputCount: Int {
            backlogTokens.reduce(0) { total, tokens in
                let (next, overflow) = total.addingReportingOverflow(tokens.dim(1))
                return overflow ? Int.max : next
            }
        }

        var committedInputCount: Int {
            // A finalized prefold also holds the next carry's row, which the
            // ordinary state keeps out of the head until the next round.
            let prefoldCarry = !roundInFlight && prefold?.keptRows != nil ? 1 : 0
            let committedCache =
                roundInFlight ? roundValidHistoryOffset : cacheOffset - prefoldCarry
            let inFlightColdBase = roundInFlight ? roundSkippedColdInputCount : 0
            let (base, baseOverflow) = logicalInputBase.addingReportingOverflow(
                inFlightColdBase)
            let (withCache, cacheOverflow) = base.addingReportingOverflow(
                committedCache)
            let (total, backlogOverflow) = withCache.addingReportingOverflow(
                backlogInputCount)
            let (withDelayed, delayedOverflow) = total.addingReportingOverflow(
                delayedRows + (delayedCurrent == nil ? 0 : 1))
            if delayedOverflow { return Int.max }
            return baseOverflow || cacheOverflow || backlogOverflow ? Int.max : withDelayed
        }

        /// Also true before a round whose drafts will be copied from the
        /// context: that round runs no head chain, so its wall time is not a
        /// sample of an ordinary round at its depth
        /// (`DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES=1` counts them again).
        var hasPendingPrefillForCostAccounting: Bool {
            Qwen4ExpMTPPriming.isPrefillCost(
                cacheTokens: cacheOffset, backlogTokens: backlogInputCount)
                || (!Qwen4ExpInlineMTPAssistant.copyRoundsAsSamples && !roundInFlight
                    && contextCopy.map {
                        !$0.isPaused
                            && !$0.proposeRound(
                                limit: Qwen4ExpInlineMTPAssistant.defaultMaximumDraftTokens
                            )
                            .drafts.isEmpty
                    } == true)
        }

        var stagedInputCount: Int {
            guard roundInFlight else { return 0 }
            return max(0, cacheOffset - roundValidHistoryOffset)
        }

        /// `CBv2LayerCache.innerState()` includes Qwen4 index sidecars only
        /// for multi-row caches. The Lightning assistant is permanently B1,
        /// so its evaluation fence and live-byte accounting must name them
        /// explicitly before a round can finalize or roll back.
        var qwen4Sidecars: [MLXArray] {
            caches.compactMap { $0 as? CBv2LayerCache }.flatMap { layer in
                [
                    layer.qwen4IndexKeys, layer.qwen4IndexPositionIds,
                    layer.qwen4PooledIndexKeys,
                ].compactMap { $0 }
            }
        }

        // A lazy tail can retain shared projections and views of the KV.
        // Priming and the gathered shortlist can also retain buffers beyond
        // the measured roots. Keep the partial-byte flag until release.
        var hasUnmeasuredResidency: Bool {
            delayedPrime || !delayedWindows.isEmpty || delayedCurrent != nil
                || prefold?.cacheOnly == true || heldPrefold != nil || primedPrompt != nil
                || draftListRows != nil || draftListColumns != nil || !draftListCaches.isEmpty
        }

        var materializedBytes: Int {
            let arrays =
                caches.flatMap { $0.innerState() }
                + qwen4Sidecars
                + backlogHidden + backlogTokens
                + [targetHiddenFrontier].compactMap { $0 }
                + roundTrustedHidden + roundTrustedTokens + roundRoots
                + (prefold?.arrays ?? [])
            return arrays.reduce(0) { total, array in
                let (next, overflow) = total.addingReportingOverflow(array.nbytes)
                return overflow ? Int.max : next
            }
        }

        init(
            owner: ObjectIdentifier, caches: [any KVCache],
            coldPromptReplayEligible: Bool, contextCopy: Bool = false
        ) {
            self.contextCopy = contextCopy ? Qwen4ExpMTPContextCopy() : nil
            self.owner = owner
            self.caches = caches
            self.coldPromptReplayEligible = coldPromptReplayEligible
        }

        func clearRound() {
            roundBaseOffset = cacheOffset
            roundValidHistoryOffset = cacheOffset
            roundDraftSteps = 0
            roundSkippedColdInputCount = 0
            roundInFlight = false
            roundTrustedHidden.removeAll(keepingCapacity: true)
            roundTrustedTokens.removeAll(keepingCapacity: true)
            roundRoots.removeAll(keepingCapacity: true)
            roundCopy.removeAll(keepingCapacity: true)
            roundCopyShort = false
            roundCopyTiny = false
            singleRequestCopyDepth = nil
            roundStepCopied = false
            roundLogTokens.removeAll(keepingCapacity: true)
            roundFirstConfidence = nil
            cachedCopyProposal = nil
        }

        func clearAll() {
            delayedPrime = false
            delayedCurrent = nil
            delayedWindows.removeAll()
            delayedRows = 0
            openingPrewarmWidth = nil
            prefold = nil
            heldPrefold = nil
            primedPrompt = nil
            caches.removeAll(keepingCapacity: false)
            backlogHidden.removeAll(keepingCapacity: false)
            backlogTokens.removeAll(keepingCapacity: false)
            targetHiddenFrontier = nil
            roundTrustedHidden.removeAll(keepingCapacity: false)
            roundTrustedTokens.removeAll(keepingCapacity: false)
            roundRoots.removeAll(keepingCapacity: false)
            roundCopy.removeAll(keepingCapacity: false)
            roundCopyShort = false
            roundCopyTiny = false
            singleRequestCopyDepth = nil
            roundStepCopied = false
            copyPrefixMissCooldown = 0
            fullCopyStreak = 0
            nonCopyRounds = 0
            pairMisses = 0
            copyWindowsHeld = 0
            copyWindowsBroken = 0
            copyBreakCounted = false
            copiedTokensHeld = 0
            copySpansBroken = 0
            openingShortfall = 0
            openingNext = nil
            postBreakCleanWindows = 0
            postBreakWideBurst = 0
            postBreakBurstsCompleted = 0
            firstSpanBursts = 0
            roundLogTokens.removeAll(keepingCapacity: false)
            cachedCopyProposal = nil
            draftListIDs.removeAll(keepingCapacity: false)
            draftListStale = false
            draftListReady = false
            draftListPrefix = nil
            draftListRows = nil
            draftListColumns = nil
            draftListDistinctColumns = 0
            draftListCaches.removeAll(keepingCapacity: false)
            roundFirstConfidence = nil
            roundBaseOffset = 0
            roundValidHistoryOffset = 0
            roundDraftSteps = 0
            roundSkippedColdInputCount = 0
            logicalInputBase = 0
            coldPromptReplayEligible = false
            roundInFlight = false
            isReleased = true
        }
    }

    private final class UnusedPreparedCapture: CBv2MTPPreparedCapture {}

    public var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
    public var requiredVerificationMode: CBv2MTPVerificationMode? {
        installedVerificationMode
    }
    /// Five-step-capable Lightning chain. Production stays at the measured
    /// four-draft ceiling, three for `qwen4_moe` targets (the reference
    /// runtime's Lightning MTP default depth for Qwen4);
    /// `DARKBLOOM_QWEN_MTP_MAX_DRAFT=1...5` is the explicit
    /// qualification/rollback control. Verify columns past the accepted
    /// prefix are pure GPU cost on low-acceptance prose.
    static let maximumChainedDraftTokens = 5
    static let defaultMaximumDraftTokens = 4
    static let qwen4MoEMaximumDraftTokens = 3

    static func validatedMaxDraftOverride(
        environment: [String: String]
    ) -> Int? {
        guard let raw = environment["DARKBLOOM_QWEN_MTP_MAX_DRAFT"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            (1 ... maximumChainedDraftTokens).contains(value)
        else { return nil }
        return value
    }

    static let maxDraftOverride: Int? = {
        validatedMaxDraftOverride(environment: ProcessInfo.processInfo.environment)
    }()

    static func resolvedMaximumDraftTokens(
        forceDoubleForward: Bool, maxDraftOverride: Int?, modelType: String = ""
    ) -> Int {
        if forceDoubleForward { return 1 }
        if let maxDraftOverride { return maxDraftOverride }
        return isMoETarget(modelType: modelType)
            ? qwen4MoEMaximumDraftTokens : defaultMaximumDraftTokens
    }

    public var maximumDraftTokens: Int? {
        Self.resolvedMaximumDraftTokens(
            forceDoubleForward: Self.forceDoubleForward,
            maxDraftOverride: Self.maxDraftOverride,
            modelType: target.configuration.modelType)
    }
    /// Cohorts: on an exact multirow target (`Qwen4ExpMultirow`) up to eight
    /// decode rows speculate together. Each row drafts on its own history
    /// and one captured `[B, 1 + k]` verification scores every row's window
    /// with the bits of that row's own window, so each row commits its own
    /// accepted prefix. `DARKBLOOM_QWEN4_MTP_COHORTS=0` keeps one speculating
    /// row (any multirow plan then decodes target-only, as before);
    /// `DARKBLOOM_QWEN4_MTP_ROW_WIDTHS=0` keeps one common committed width.
    /// Flash-Next keeps one row.
    public var maximumSpeculativeBatch: Int? {
        target.model.exactMultirow && Self.cohorts ? Qwen4ExpMultirow.maximumRows : 1
    }
    public var commitsAcceptedPrefixPerRow: Bool {
        Self.rowWidths && (maximumSpeculativeBatch ?? 1) > 1
    }
    static let cohorts = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COHORTS")
    static let rowWidths = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_ROW_WIDTHS")
    /// Observation only queues lazy views of target rows (`backlogHidden`),
    /// and every committed position, prompt row, seed step or ordinary
    /// decode, hands over the same pre-mixer residual from the same target
    /// forward. So on an exact multirow target a plan the controller holds at
    /// depth zero runs as ordinary chained decode that feeds this history
    /// (instead of a synchronous seed step), and the final prompt row seeds
    /// the first carry. Committed tokens are the target's either way.
    /// `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0` keeps seed steps; Flash-Next
    /// keeps them too.
    public var supportsOrdinaryDecodeHistory: Bool {
        target.model.exactMultirow && Self.ordinaryHistory
    }
    public var supportsDepthZeroChaining: Bool { supportsOrdinaryDecodeHistory }
    static let ordinaryHistory = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY")
    /// A cohort's plain step is priced at its chained commit cadence for the
    /// marginal depth policy, so a cohort drafts only when a round beats the
    /// chained target-only steps it displaces.
    /// `DARKBLOOM_QWEN4_MTP_CHAINED_BASELINE=0` keeps the isolated probe.
    public var pricesCohortPlainStepsAsChained: Bool {
        supportsDepthZeroChaining && Self.chainedBaseline
    }
    static let chainedBaseline = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_CHAINED_BASELINE")
    /// Exact multirow cohorts of `cohortMaximumRows` or more decode rows run
    /// plain (depth zero): measured on sd2, a cohort round at c5/c8 costs
    /// about two plain steps, so drafting there runs slower than plain at any
    /// acceptance. `qwen4_moe` caps at four rows: its c4 rounds lose to the
    /// plain steps they displace at 69-77 % acceptance, while two and three
    /// rows gain or break even. Policy only (tokens are the target's at any
    /// depth). `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=N` sets the cap for every
    /// Qwen4 target (`5` restores the earlier A3B cap); `0` removes it
    /// (cohorts draft at every size). Read once.
    public var cohortMaximumDraftRows: Int? {
        Self.cohortMaximumRows(
            modelType: target.configuration.modelType,
            environment: Self.cohortMaximumRowsEnvironment)
    }
    static let defaultCohortMaximumRows = 5
    static let moeDefaultCohortMaximumRows = 4
    static let cohortMaximumRowsKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"
    static let cohortMaximumRowsEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortMaximumRowsKey].map { [cohortMaximumRowsKey: $0] }
        ?? [:]
    static func cohortMaximumRows(modelType: String = "", environment: [String: String]) -> Int? {
        guard
            let raw = environment[cohortMaximumRowsKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw)
        else {
            return isMoETarget(modelType: modelType)
                ? moeDefaultCohortMaximumRows : defaultCohortMaximumRows
        }
        return value > 0 ? value : nil
    }

    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH=D` (off by default): exact
    /// multirow plans of `cohortDepthMinimumRows` or more decode rows draft
    /// at most D tokens per row, and the depth controller never offers,
    /// explores or probes deeper for them. Measured on sd2 (A3B, every row
    /// equal to plain): a c3/c4 depth-2 round or a c5+ depth-1 round runs
    /// past the eight-row verify kernels and costs more than the plain steps
    /// it displaces, while a c4 depth-1 round fits them. Policy only (tokens
    /// are the target's at any depth). Unset, `0`, negative or not a number:
    /// no cap. Applies to every Qwen4 target when set. Read once.
    public func cohortMaximumDraftDepth(decodeRows: Int) -> Int? {
        Self.cohortMaximumDepth(
            decodeRows: decodeRows, environment: Self.cohortMaximumDepthEnvironment)
    }
    static let cohortDepthMinimumRows = 3
    static let cohortMaximumDepthKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"
    static let cohortMaximumDepthEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortMaximumDepthKey].map {
            [cohortMaximumDepthKey: $0]
        } ?? [:]
    static func cohortMaximumDepth(decodeRows: Int, environment: [String: String]) -> Int? {
        guard decodeRows >= cohortDepthMinimumRows,
            let raw = environment[cohortMaximumDepthKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value > 0
        else { return nil }
        return value
    }

    /// `qwen4_moe`: a grammar-verified row (held tool-call frame, constrained
    /// answer) drafts only in a plan of at most `constrainedRowsMaximumDraftRows`
    /// decode rows (alone, or beside one neighbour); a larger cohort holding
    /// one runs plain, as with grammar-aware MTP off. Measured on sd2, a c3/c4
    /// cohort drafting with such a row cost its neighbours 3-10 % of their
    /// decode speed, while the row alone ran 22-24 % faster. Policy only
    /// (tokens are the target's at any depth).
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE=0` lets such rows draft in cohorts
    /// of any size; Flash-Next never takes the rule. Read once.
    public var constrainedRowsDraftOnlyAlone: Bool {
        Self.grammarAloneApplies(
            modelType: target.configuration.modelType, enabled: Self.grammarAlone)
    }
    static let grammarAlone = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE")
    static func grammarAloneApplies(modelType: String, enabled: Bool) -> Bool {
        enabled && isMoETarget(modelType: modelType)
    }

    /// `qwen4_moe`, with the alone rule: a grammar-verified row also drafts
    /// beside exactly one decoding neighbour; three or more rows still run
    /// plain. Measured on sd2 (warm), drafting at c2 beside a forced
    /// tool-call frame, a constrained JSON answer or an auto call left the
    /// neighbour as fast or faster and the cohort 2-13 % faster.
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR=0` restores alone only. Read once.
    public var constrainedRowsMaximumDraftRows: Int {
        Self.grammarPairApplies(
            modelType: target.configuration.modelType, enabled: Self.grammarPair) ? 2 : 1
    }
    static let grammarPair = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR")
    static func grammarPairApplies(modelType: String, enabled: Bool) -> Bool {
        enabled && isMoETarget(modelType: modelType)
    }

    static func enabledUnlessOff(
        _ key: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
        else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }
    public var supportsTargetPrefixAcceptance: Bool { true }

    static let forceSerialVerification: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN_MTP_SERIAL"]
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()
    static let forceDoubleForward: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment[
                "DARKBLOOM_QWEN_MTP_DOUBLE_FORWARD"]
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()
    static let shortlistSize: Int? = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN_MTP_SHORTLIST"],
            let value = Int(raw), value > 0
        else { return nil }
        return value
    }()

    public var draftShortlistSize: Int? {
        Self.forceDoubleForward ? nil : Self.shortlistSize
    }

    /// `DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS`: submit every chained draft step's
    /// graph as soon as it is built (`submitsEveryDraftStepEarly`), not only
    /// the first, so the GPU runs step k while the host builds step k + 1 and
    /// the target window. The graphs are the same; outputs and drafts are
    /// unchanged. With the prefold (`DARKBLOOM_QWEN4_MTP_PREFOLD`) a round's
    /// first draft step is already on the GPU behind the previous
    /// verification, so the chained step was the round's first new GPU work,
    /// and it waited for the target window's first commit (~0.3 ms of host
    /// build) while the GPU idled once the fold finished (~0.25 ms a round on
    /// sd2). Unset: on for `qwen4_moe` targets, off for Flash-Next; `1` on,
    /// `0` only the first step (the old timing), for any target. Read once.
    static let earlyDraftsOverride: Bool? =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS"])

    static func resolvedEarlyDrafts(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var submitsEveryDraftStepEarly: Bool {
        Self.resolvedEarlyDrafts(
            modelType: target.configuration.modelType, override: Self.earlyDraftsOverride)
    }

    /// `DARKBLOOM_QWEN4_MTP_COST_REFRESH`: whether the depth policy keeps
    /// its measured round costs fresh (`refreshesColdCostEstimates`). Without
    /// it one cold sample decides the depth for the engine's life: the first
    /// isolated plain step is the engine's first decode (92-120 ms against a
    /// warm 12 ms for Qwen4-35B-A3B on an M5 Ultra), so every round looked
    /// cheap and the policy drafted at the maximum depth; and a window
    /// width's first kernel compiles (56 ms against a warm 18 ms) can leave
    /// it never drafting. Unset: on for `qwen4_moe` targets, off (the previous
    /// behavior) for `qwen4_exp`; `1/true/yes/on` or `0/false/no/off` sets it
    /// for every Qwen4 target. Read once per process; tokens are unaffected.
    static let costRefreshOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COST_REFRESH"])

    static func parseSwitch(_ raw: String?) -> Bool? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["1", "true", "yes", "on"].contains(value) { return true }
        if ["0", "false", "no", "off"].contains(value) { return false }
        return nil
    }

    /// The Qwen4 MoE family (`qwen4_moe`, `qwen4_moe_text`) whose serving
    /// defaults this assistant may differ in from Flash-Next (`qwen4_exp`).
    static func isMoETarget(modelType: String) -> Bool {
        modelType.hasPrefix("qwen4_moe")
    }

    static func resolvedCostRefresh(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var refreshesColdCostEstimates: Bool {
        Self.resolvedCostRefresh(
            modelType: target.configuration.modelType, override: Self.costRefreshOverride)
    }

    /// `qwen4_moe`: a fully accepted two-draft round does not raise the third
    /// draft's acceptance estimate (`fullAcceptanceOptimismLimit` 2). On the
    /// bench text the third draft is accepted 24-44 % of the times it is
    /// reached against 57-80 % for the first two, and the optimism kept its
    /// estimate high enough to draft three in about half the rounds.
    /// `DARKBLOOM_QWEN4_MTP_D3_BUMP=1` restores the bump; Flash-Next keeps it.
    /// Read once.
    static let thirdDraftBumpOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_D3_BUMP"])

    static func resolvedOptimismLimit(modelType: String, thirdDraftBump: Bool?) -> Int? {
        if thirdDraftBump ?? !isMoETarget(modelType: modelType) { return nil }
        return 2
    }

    public var fullAcceptanceOptimismLimit: Int? {
        Self.resolvedOptimismLimit(
            modelType: target.configuration.modelType, thirdDraftBump: Self.thirdDraftBumpOverride)
    }
    public var requestStateBytesPerToken: Int {
        if let specs = requestStateAllocationSpecs {
            return Self.declaredBytesPerToken(specs)
        }
        return Self.stateBytesPerToken(
            configuration: target.configuration,
            layerCount: mtp.layers.count,
            cacheElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size,
            hiddenElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size)
    }

    /// `DARKBLOOM_QWEN4_MTP_STATE_SPECS`: the request state declares its
    /// buffer families (`requestStateAllocationSpecs`, built by
    /// `stateAllocationSpecs`), so admission prices each at its own growth
    /// and live copies. Undeclared, admission prices
    /// `requestStateBytesPerToken` as that many one-byte allocations, each
    /// at the allocator's worst ratio (×4 under 16 KiB pages). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it for
    /// every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let stateSpecsOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STATE_SPECS"])

    static func resolvedStateSpecs(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// Declared only where `stateAllocationSpecs` bounds the state: the
    /// chained drafter with a chunked cold-head replay (an unchunked replay
    /// holds a whole-backlog head output until the round settles) and its
    /// history compacted (`compactsHistory`; without it a queued decode row
    /// keeps its whole batch's buffer alive after the batch's other requests
    /// finish, which no per-request rate bounds). Element
    /// bytes: the wider of the head's norm weights and the target's
    /// activation dtype, four when `DARKBLOOM_QWEN4_BF16_HIDDEN=0` lets the
    /// residual widen to float32.
    public var requestStateAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? {
        guard
            Self.resolvedStateSpecs(
                modelType: target.configuration.modelType, override: Self.stateSpecsOverride),
            !Self.forceDoubleForward, primeChunkTokens > 0, compactsHistory
        else { return nil }
        let elementBytes =
            Qwen4ExpActivation.isEnabled()
            ? max(
                mtp.hyperConnectionMixer.hcNorm.weight.dtype.size,
                Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens).size)
            : max(4, mtp.hyperConnectionMixer.hcNorm.weight.dtype.size)
        let index =
            Self.resolvedDeclareNative(
                modelType: target.configuration.modelType, override: Self.declareNativeOverride)
            ? headIndexPricing(activationBytes: elementBytes) : .envelope
        return Self.stateAllocationSpecs(
            configuration: target.configuration, layerCount: mtp.layers.count,
            elementBytes: elementBytes, contextCopy: usesContextCopy, index: index,
            backlog: backlogPricing)
    }

    /// `DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`: the trusted hidden backlog is
    /// declared at what its buffers can hold (`BacklogPricing.tight`) instead
    /// of as a partitioned family at the allocator's worst ratio per row (2×
    /// for a 16 KiB row). Only where that bound holds: history compacted
    /// (`compactsHistory`, required by `requestStateAllocationSpecs`), every
    /// prompt cut on the target's fixed chunk grid
    /// (`CBv2ModelCapabilities.prefillPartitionIgnoresCompany`), and the decode
    /// rows of MTP steps compacted as well (`compactsStepObservedHistory`,
    /// which also requires `compactsHistory`). Unset: on
    /// for `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it
    /// for every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let backlogTightOverride: Bool? = parseSwitch(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT"])

    /// The allocator's bound on one buffer (`AllocationFootprintPolicy`):
    /// what a buffer of n bytes can occupy, at most n + `maximumExtraBytes`.
    struct BufferBound: Sendable {
        let upperBound: @Sendable (Int) -> Int?
        let maximumExtraBytes: Int

        init(upperBound: @escaping @Sendable (Int) -> Int?, maximumExtraBytes: Int) {
            self.upperBound = upperBound
            self.maximumExtraBytes = maximumExtraBytes
        }

        init?(policy: AllocationFootprintPolicy?) {
            guard let policy, let extra = policy.maximumExtraBytes, extra >= 0 else { return nil }
            self.init(upperBound: { policy.upperBound(byteCount: $0) }, maximumExtraBytes: extra)
        }
    }

    /// How `stateAllocationSpecs` declares the trusted hidden backlog.
    enum BacklogPricing: Sendable {
        /// A partitioned family: each row at the allocator's worst ratio for
        /// one row's bytes, padded by the queued views' foreign rows.
        case partitioned
        /// One family at what the backlog's buffers can hold under `bound`
        /// (`tightBacklogSpec`).
        case tight(BufferBound)
    }

    /// `DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED`: the tight backlog
    /// (`DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`) only while the target's prompt
    /// mirror keeps its bytes inside admission
    /// (`Qwen4ExpPrefillMirror.reservesItsBytes`: charged, or off). A3B's
    /// tighter line leaves a mirrored prompt's 2,048 B a token per QSA layer
    /// to the charged mirror's own reservation (PROVIDER, b1 + b3 build: held
    /// memory 0.65 GiB above the line for one 128K prompt, 1.8 GiB at a 72 GiB
    /// cap, 8.0 GiB at 1M, each covered by that reservation). The charge's
    /// `off` rollback (`DARKBLOOM_QWEN4_PREFILL_MIRROR_CHARGED=0`, an uncharged
    /// mirror of up to 1/8 of memory across the 10 QSA layers) then declares
    /// the partitioned backlog again, the line before the tight backlog,
    /// instead of leaving that margin to a runbook pairing. Unset or an `on`
    /// word: wherever the tight backlog applies (it only ever narrows it);
    /// `0/off`: the tight backlog regardless of the mirror. Admission only:
    /// tokens and allocations are unchanged. Read once.
    static let backlogMirrorCoupledOverride: Bool? = parseSwitch(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED"])

    /// `.tight` when the switch (`override`, else the target family), the
    /// fixed prompt grid and both history compactions hold, the allocator's
    /// bound is known and, coupled (`mirrorCoupled`), the target's prompt
    /// mirror reserves its own bytes; otherwise `.partitioned`.
    static func resolvedBacklogPricing(
        modelType: String, override: Bool?, fixedPrefillGrid: Bool,
        stepHistoryCompacts: Bool, bufferBound: BufferBound?,
        mirrorCoupled: Bool = true, mirrorReservesItsBytes: Bool = true
    ) -> BacklogPricing {
        guard override ?? isMoETarget(modelType: modelType), fixedPrefillGrid,
            stepHistoryCompacts, let bufferBound,
            !mirrorCoupled || mirrorReservesItsBytes
        else { return .partitioned }
        return .tight(bufferBound)
    }

    var backlogPricing: BacklogPricing {
        Self.resolvedBacklogPricing(
            modelType: target.configuration.modelType, override: Self.backlogTightOverride,
            fixedPrefillGrid: target.configuration.cbv2Capabilities.prefillPartitionIgnoresCompany,
            stepHistoryCompacts: compactsStepObservedHistory,
            bufferBound: BufferBound(policy: Memory.allocationFootprintPolicy()),
            mirrorCoupled: Self.backlogMirrorCoupledOverride ?? true,
            mirrorReservesItsBytes: Qwen4ExpPrefillMirror.reservesItsBytes(
                modelType: target.configuration.modelType))
    }

    /// `DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE`: the head's QSA index side-state
    /// is declared at the dtypes it stores (`headIndexPricing`), as the
    /// target's is (`Qwen4ExpQSAStateDeclaration`); off, at float32 keys and
    /// three int64 position planes (`IndexPricing.envelope`). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it for
    /// every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let declareNativeOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE"])

    static func resolvedDeclareNative(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// Per-token bytes one head QSA layer's index side-state is priced at.
    struct IndexPricing: Equatable, Sendable {
        /// One raw index key value.
        var rawElementBytes: Int
        /// One pooled index value.
        var pooledElementBytes: Int
        /// A token's position ids.
        var positionBytes: Int

        /// Float32 keys and three int64 position planes, whatever the build
        /// stores.
        static let envelope = IndexPricing(
            rawElementBytes: 4, pooledElementBytes: 4,
            positionBytes: Qwen4ExpPrefillMemory.mropeCoordinateBytes)
    }

    /// The dtypes the head's QSA layers store (`Qwen4ExpQSAStateDeclaration`):
    /// raw keys at the wider of the head's activations (`activationBytes`)
    /// and each indexer projection's output dtype, the pooled bank also at
    /// the k-LayerNorm weights' dtype (a quantized module counts its scales,
    /// non-float scales count as float32), and positions at three int32
    /// planes, whatever the request.
    func headIndexPricing(activationBytes: Int) -> IndexPricing {
        let floor = max(DType.bfloat16.size, activationBytes)
        var raw = floor
        var pooled = floor
        for layer in mtp.layers {
            guard let indexer = layer.selfAttn?.indexer else { continue }
            let projection = Qwen4ExpQSAStateDeclaration.dtypeSources(indexer.indexQKProj)
            let keys = max(floor, Qwen4ExpQSAStateDeclaration.elementBytes(projection))
            raw = max(raw, keys)
            pooled = max(
                pooled, keys,
                Qwen4ExpQSAStateDeclaration.elementBytes(projection + [indexer.kLayerNorm.weight]))
        }
        return IndexPricing(
            rawElementBytes: raw, pooledElementBytes: pooled,
            positionBytes: Qwen4ExpQSAStateDeclaration.positionBytesPerToken)
    }

    /// `DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT`: keep the request state within
    /// its own rows. (1) Ordinary-decode history queues each row as a view of
    /// its step's whole `[B, 1, W]` hidden, and a cohort round's committed
    /// rows as a view of its whole verify output: while a row goes without a
    /// round (a held grammar frame, depth zero, or any plan at the cohort cap)
    /// those views keep every batch neighbour's rows alive, also after the
    /// neighbours finish. Every `historyCompactViews` queued views are copied
    /// into one buffer of their own (`historyMaintenanceTargets`; the same
    /// rows in the same order, so drafts and tokens are unchanged). (2) The
    /// head's K/V rows grow in `cacheAllocationStep` steps instead of
    /// doubling. Unset: on for `qwen4_moe` targets, off for Flash-Next;
    /// `0/off` or `1/on` sets it for every Qwen4 target. Read once.
    static let historyCompactOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT"])

    static func resolvedHistoryCompact(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    var compactsHistory: Bool {
        Self.resolvedHistoryCompact(
            modelType: target.configuration.modelType, override: Self.historyCompactOverride)
    }

    /// `DARKBLOOM_QWEN4_MTP_STEP_COMPACT`: the engine also compacts the queued
    /// history of rows an MTP step observed outside a round
    /// (`compactsStepObservedHistory`): seeds, non-drafting decode neighbours
    /// and prompt chunks. A seed or neighbour's row is a one-row view of the
    /// step's shared decode buffer, which it keeps alive; a row that seeds
    /// step after step queued one such view a step until its next round,
    /// beyond the declared backlog. With ordinary-decode history off
    /// (`DARKBLOOM_TTFT_QWEN_MTP_CHAINED=0`, `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0`)
    /// every row of a cohort held at depth zero does (cohort cap, a protected
    /// span with grammar-aware MTP off: a Qwen4 target decodes no ineligible
    /// row beside speculation); with it on, decode rows of mixed prefill
    /// steps held at depth zero, until the next ordinary step. With it, those
    /// views are copied together every `historyCompactViews` as ordinary-decode
    /// history's are. Same rows in the same order; drafts are unchanged.
    /// Needs `compactsHistory`. Unset: on for `qwen4_moe` targets, off for
    /// Flash-Next; `1/on` any Qwen4 target, `0/off` off. Read once.
    static let stepCompactOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STEP_COMPACT"])

    static func resolvedStepCompact(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var compactsStepObservedHistory: Bool {
        compactsHistory
            && (stepHistoryStorage.compactForTesting
                ?? Self.resolvedStepCompact(
                    modelType: target.configuration.modelType, override: Self.stepCompactOverride))
    }

    /// `DARKBLOOM_QWEN4_MTP_STEP_HISTORY_STORAGE`: a decode row inside an MTP
    /// step feeds history only when its KV takes speculative writes
    /// (`stepHistoryRequiresSpeculativeStorage`), as ordinary-decode history
    /// requires: such a row never drafts, so its history would only queue.
    /// Unset: on for `qwen4_moe` targets, off for Flash-Next; `1/on` any
    /// Qwen4 target, `0/off` off. Read once.
    static let stepHistoryStorageOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STEP_HISTORY_STORAGE"])

    static func resolvedStepHistoryStorage(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var stepHistoryRequiresSpeculativeStorage: Bool {
        stepHistoryStorage.storageForTesting
            ?? Self.resolvedStepHistoryStorage(
                modelType: target.configuration.modelType,
                override: Self.stepHistoryStorageOverride)
    }

    /// Queued history fragments of at most this many rows are views a target
    /// step handed over (one decode row, or a round's committed rows).
    static let historyViewRows = maximumChainedDraftTokens + 1
    /// Queued views copied together into one buffer (`historyMaintenanceTargets`).
    static let historyCompactViews = 8
    /// Rows of one target buffer a queued view can keep alive: a decode batch
    /// (the provider qualifies at most 16 rows) or a cohort round's verify
    /// output (at most 8 rows of 6 columns).
    static let historySharedRowsBound = 48

    public func historyMaintenanceTargets(requestState: any CBv2MTPRequestState) -> [MLXArray] {
        guard compactsHistory, let state = requestState as? RequestState, !state.isReleased,
            !state.roundInFlight
        else { return [] }
        let views = Self.trailingHistoryViews(state.backlogTokens)
        let compacts =
            views >= Self.historyCompactViews
            && state.backlogHidden.count == state.backlogTokens.count
        historyMaintenanceWitness.record(trailingViews: views, compacted: compacts)
        guard compacts else { return [] }
        let start = state.backlogTokens.count - views
        let hidden = concatenated(Array(state.backlogHidden[start...]), axis: 1)
        let tokens = concatenated(Array(state.backlogTokens[start...]), axis: 1)
        state.backlogHidden.replaceSubrange(start..., with: [hidden])
        state.backlogTokens.replaceSubrange(start..., with: [tokens])
        Qwen4ExpHistoryCompaction.record(views: views)
        return [hidden, tokens]
    }

    /// Trailing queued fragments short enough to be a step's views.
    static func trailingHistoryViews(_ tokens: [MLXArray]) -> Int {
        var count = 0
        for fragment in tokens.reversed() {
            guard fragment.dim(1) <= historyViewRows else { break }
            count += 1
        }
        return count
    }

    /// Host bytes a token can cost the context-copy index
    /// (`Qwen4ExpMTPContextCopy`) at worst: its token (4) and one end position
    /// (4), each in an array grown by doubling (16), and, when every 3-gram is
    /// new, a dictionary slot (16 at a load under 0.75 in a power-of-two
    /// table, 43), an array object (32 bytes of header, 48 allocated) and the
    /// table's growth copy (43): 150, rounded up.
    static let contextCopyBytesPerToken = 160

    /// The request state's buffer families, per request, with its history
    /// compacted (`compactsHistory`):
    /// - K and V of each head layer (`CBv2FullSequenceKV`): one allocation
    ///   each, grown in `cacheAllocationStep` steps, so it stays within the
    ///   rows held rounded up to a step plus one step; a growth keeps the old
    ///   and the new buffer live, and an append that cannot donate its buffer
    ///   copies it. Two allocations of `kvHeads × headDim` elements a token
    ///   in those steps, padded by a step and the in-flight drafts.
    /// - The QSA index side-state of each head layer: raw keys and position
    ///   ids grow in `Qwen4ExpPooledIndex.tokenStep` steps with at most one
    ///   step of headroom (`Qwen4ExpIndexCapacity.growthCapacity`), and a
    ///   rollback leaves a logical view whose next append rebuilds the bank:
    ///   current, successor and a non-donated copy. Pooled keys double from
    ///   one step of blocks: four. Priced at `index`: the dtypes the head
    ///   stores (`headIndexPricing`), or float32 keys and three int64
    ///   position planes (`IndexPricing.envelope`).
    /// - The trusted hidden backlog: committed target residual rows
    ///   (`hcCount × hiddenSize`) queued for the head as views of the
    ///   target's prefill-chunk, decode and verify outputs. Each committed row
    ///   is held at most once. `backlog`:
    ///   - `.partitioned`: independent buffers of any size, each row at the
    ///     allocator's worst ratio for its bytes. The padding covers the
    ///     target buffers still behind views: up to `historyCompactViews`
    ///     queued views, the frontier, the carry and a round's committed rows,
    ///     each at most `historySharedRowsBound` rows.
    ///   - `.tight(bound)` (`backlogPricing`): what the buffers hold. Prompt
    ///     rows are views of their own `[1, c, W]` chunk residual, and on the
    ///     fixed grid every chunk is whole (at least `historyCompactViews`
    ///     rows) but the prompt's last and a restore's first. Decode rows of
    ///     ordinary and MTP steps are copied into buffers of at least
    ///     `historyCompactViews` rows once that many queue
    ///     (`historyMaintenanceTargets`), and a restored prefix is one buffer.
    ///     So a row costs at most what a row of a buffer of at least
    ///     `historyCompactViews` rows can occupy (`tightBacklogSpec`). The
    ///     padding covers the rest: `historyCompactViews + 3` buffers behind
    ///     views (queued views, one being compacted, the frontier, the carry,
    ///     a round's committed rows), each of at most `historySharedRowsBound`
    ///     rows, and three short buffers' extra (the two partial chunks and a
    ///     restored prefix). One allocation. An MTP step can queue two views
    ///     for a row (a pending history carry, then the step's own row), so a
    ///     maintenance call can find `historyCompactViews + 1`: the extra one
    ///     is the carry moved into the backlog, which takes the carry's place
    ///     among the three rather than adding a buffer. The bound needs every
    ///     step that observes a row outside a round to compact it
    ///     (`compactsStepObservedHistory`).
    /// - Their token ids (int32), partitioned.
    /// - With `contextCopy`, the host context-copy index
    ///   (`contextCopyBytesPerToken`).
    /// Excluded, as the round's activations: the round's head outputs (at
    /// most one replay chunk of residual and mixed rows until the round
    /// settles) and a cold replay's feed (one chunk of at most
    /// `primeChunkTokens` rows joined at a time, freed before the next).
    static func stateAllocationSpecs(
        configuration c: Qwen4ExpTextConfiguration, layerCount: Int, elementBytes: Int,
        contextCopy: Bool, index: IndexPricing = .envelope, backlog: BacklogPricing = .partitioned
    ) -> [CBv2AuxiliaryAllocationSpec]? {
        let drafts = maximumChainedDraftTokens
        let step = Qwen4ExpPooledIndex.tokenStep
        let (kvElements, kvOverflow) = c.kvHeads.multipliedReportingOverflow(by: c.headDim)
        let (kvRow, kvRowOverflow) = kvElements.multipliedReportingOverflow(by: elementBytes)
        let (indexElements, indexOverflow) = max(1, c.indexerKVHeads)
            .multipliedReportingOverflow(by: c.indexerHeadDim)
        let (indexRow, indexRowOverflow) = indexElements.multipliedReportingOverflow(
            by: index.rawElementBytes)
        let (pooledValues, pooledOverflow) = indexElements.multipliedReportingOverflow(
            by: index.pooledElementBytes)
        let ratio = max(1, c.indexerCompressRatio)
        let (width, widthOverflow) = c.hcCount.multipliedReportingOverflow(by: c.hiddenSize)
        let (hiddenRow, hiddenRowOverflow) = width.multipliedReportingOverflow(by: elementBytes)
        guard layerCount > 0, elementBytes > 0, kvRow > 0, indexRow > 0, pooledValues > 0,
            hiddenRow > 0, index.positionBytes > 0,
            !kvOverflow, !kvRowOverflow, !indexOverflow, !indexRowOverflow, !pooledOverflow,
            !widthOverflow, !hiddenRowOverflow
        else { return nil }
        let pooledRow = (pooledValues + ratio - 1) / ratio
        let historyPadding = (historyCompactViews + 3) * historySharedRowsBound
        var specs: [CBv2AuxiliaryAllocationSpec] = []
        for _ in 0 ..< layerCount {
            for _ in 0 ..< 2 {
                specs.append(
                    .init(
                        bytesPerToken: kvRow, allocationCount: 2,
                        tokenGranularity: cacheAllocationStep,
                        tokenPadding: cacheAllocationStep + drafts))
            }
            specs.append(
                .init(
                    bytesPerToken: indexRow, allocationCount: 3, tokenGranularity: step,
                    tokenPadding: step + drafts))
            specs.append(
                .init(
                    bytesPerToken: index.positionBytes,
                    allocationCount: 3, tokenGranularity: step, tokenPadding: step + drafts))
            specs.append(
                .init(
                    bytesPerToken: pooledRow, allocationCount: 4, tokenGranularity: step,
                    tokenPadding: step + drafts))
        }
        switch backlog {
        case .partitioned:
            specs.append(
                .init(bytesPerToken: hiddenRow, tokenPadding: historyPadding, partitioned: true))
        case .tight(let bound):
            guard let backlog = tightBacklogSpec(hiddenRow: hiddenRow, bound: bound)
            else { return nil }
            specs.append(backlog)
        }
        specs.append(
            .init(
                bytesPerToken: MemoryLayout<Int32>.stride, tokenPadding: historyPadding,
                partitioned: true))
        if contextCopy {
            specs.append(.init(bytesPerToken: contextCopyBytesPerToken))
        }
        return declaredBytesPerToken(specs) == Int.max ? nil : specs
    }

    /// The backlog family under `.tight` (see `stateAllocationSpecs`). Rate:
    /// the most a row costs in a buffer of at least `historyCompactViews`
    /// rows under `bound`, scanned until `B(n) <= n + extra` rules out any
    /// larger buffer. Padding: `historyCompactViews + 3` buffers of
    /// `historySharedRowsBound` rows plus three buffers' extra, in rows of the
    /// rate. nil on overflow or an unknown bound.
    static func tightBacklogSpec(hiddenRow: Int, bound: BufferBound) -> CBv2AuxiliaryAllocationSpec?
    {
        let extra = bound.maximumExtraBytes
        guard hiddenRow > 0, extra >= 0 else { return nil }
        func ceilDiv(_ a: Int, _ b: Int) -> Int { a / b + (a % b == 0 ? 0 : 1) }
        var rate = hiddenRow
        var rows = historyCompactViews
        while true {
            let (bytes, overflow) = rows.multipliedReportingOverflow(by: hiddenRow)
            guard !overflow, let held = bound.upperBound(bytes) else { return nil }
            rate = max(rate, ceilDiv(held, rows))
            if hiddenRow + ceilDiv(extra, rows) <= rate { break }
            if rows > extra {
                // Every larger buffer costs at most one byte a row more.
                rate = max(rate, hiddenRow + 1)
                break
            }
            rows += 1
        }
        let (shared, sharedOverflow) = hiddenRow.multipliedReportingOverflow(
            by: historySharedRowsBound)
        guard !sharedOverflow, let buffer = bound.upperBound(shared) else { return nil }
        let (views, viewsOverflow) = buffer.multipliedReportingOverflow(by: historyCompactViews + 3)
        let (short, shortOverflow) = extra.multipliedReportingOverflow(by: 3)
        let (fixed, fixedOverflow) = views.addingReportingOverflow(short)
        guard !(viewsOverflow || shortOverflow || fixedOverflow) else { return nil }
        return .init(bytesPerToken: rate, tokenPadding: ceilDiv(fixed, rate))
    }

    /// Σ bytesPerToken × allocationCount: the linear rate beside the
    /// declared families. `Int.max` on overflow.
    static func declaredBytesPerToken(_ specs: [CBv2AuxiliaryAllocationSpec]) -> Int {
        var total = 0
        for spec in specs {
            let (bytes, overflow) = spec.bytesPerToken.multipliedReportingOverflow(
                by: spec.allocationCount)
            let (sum, sumOverflow) = total.addingReportingOverflow(bytes)
            if overflow || sumOverflow { return Int.max }
            total = sum
        }
        return total
    }
    public var requestStateTokenGranularity: Int { Self.cacheAllocationStep }
    public var requestStateTokenAllocationPadding: Int {
        max(Self.maximumChainedDraftTokens, CBv2CopiedWide.depth)
    }

    static func cacheBytesPerToken(
        configuration: Qwen4ExpTextConfiguration,
        layerCount: Int,
        elementBytes: Int
    ) -> Int {
        let (headsByDimension, geometryOverflow) = configuration.kvHeads
            .multipliedReportingOverflow(by: configuration.headDim)
        let (kvElements, kvOverflow) = headsByDimension.multipliedReportingOverflow(by: 2)
        let (layerElements, layerOverflow) = kvElements.multipliedReportingOverflow(
            by: layerCount)
        let (bytes, byteOverflow) = layerElements.multipliedReportingOverflow(
            by: elementBytes)
        guard !geometryOverflow, !kvOverflow, !layerOverflow, !byteOverflow else {
            return Int.max
        }
        let sidecar = Qwen4ExpPrefillMemory.qsaSidecarBytesPerToken(
            indexerHeadDim: configuration.indexerHeadDim,
            compressRatio: configuration.indexerCompressRatio)
        let (withSidecar, sidecarOverflow) = bytes.addingReportingOverflow(
            sidecar * layerCount)
        return sidecarOverflow ? Int.max : withSidecar
    }

    static func stateBytesPerToken(
        configuration: Qwen4ExpTextConfiguration,
        layerCount: Int,
        cacheElementBytes: Int,
        hiddenElementBytes: Int
    ) -> Int {
        let cacheBytes = cacheBytesPerToken(
            configuration: configuration, layerCount: layerCount,
            elementBytes: cacheElementBytes)
        let residualWidth = configuration.hcCount * configuration.hiddenSize
        let (hiddenBytes, hiddenOverflow) =
            residualWidth
            .multipliedReportingOverflow(by: hiddenElementBytes)
        guard cacheBytes != Int.max, !hiddenOverflow else { return Int.max }
        let (withHidden, hiddenAdditionOverflow) = cacheBytes.addingReportingOverflow(
            hiddenBytes)
        let (withToken, tokenAdditionOverflow) = withHidden.addingReportingOverflow(
            MemoryLayout<Int32>.stride)
        return hiddenAdditionOverflow || tokenAdditionOverflow ? Int.max : withToken
    }

    public func makeRequestState() -> any CBv2MTPRequestState {
        RequestState(
            owner: ObjectIdentifier(self), caches: makeCache(),
            coldPromptReplayEligible: skipColdPromptReplay,
            contextCopy: usesContextCopy)
    }

    public func snapshotRequestState(
        _ requestState: any CBv2MTPRequestState
    ) throws -> Qwen4ExpMTPStateSnapshot {
        guard let state = requestState as? RequestState else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning received foreign request state")
        }
        guard !state.isReleased, !state.roundInFlight else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning snapshot requires settled live state")
        }
        revertPrefold(state)
        guard state.backlogHidden.count == state.backlogTokens.count else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning backlog arrays diverged")
        }
        var layers: [Qwen4ExpMTPSequenceSnapshot] = []
        layers.reserveCapacity(state.caches.count)
        for (index, cache) in state.caches.enumerated() {
            guard let layer = cache as? CBv2LayerCache, layer.rows.count == 1,
                let row = layer.rows[0] as? CBv2Qwen4IndexerRow
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache layer \(index) is not snapshot-capable")
            }
            Qwen4ExpMTPFullSeqSDPA.syncOffset(layer)
            CBv2Qwen4IndexerBind.harvest(layer, into: row)
            let kv = row.snapshot()
            let qsa = kv.offset > 0 ? try row.snapshotQwen4Indexer() : nil
            layers.append(
                Qwen4ExpMTPSequenceSnapshot(
                    layerIndex: index,
                    keys: kv.keys,
                    values: kv.values,
                    offset: kv.offset,
                    qwen4Indexer: qsa))
        }
        try validateBacklog(
            hidden: state.backlogHidden,
            tokens: state.backlogTokens,
            frontier: state.targetHiddenFrontier)
        let snapshot = Qwen4ExpMTPStateSnapshot(
            cacheLayers: layers,
            backlogHidden: state.backlogHidden,
            backlogTokens: state.backlogTokens,
            targetHiddenFrontier: state.targetHiddenFrontier,
            committedInputCount: state.committedInputCount,
            logicalInputBase: state.logicalInputBase)
        guard snapshot.committedInputCount >= 0 else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning committed frontier overflowed")
        }
        return snapshot
    }

    public func restoreRequestState(
        from snapshot: Qwen4ExpMTPStateSnapshot
    ) throws -> any CBv2MTPRequestState {
        guard snapshot.cacheLayers.count == mtp.layers.count,
            snapshot.cacheLayers.enumerated().allSatisfy({ $0.offset == $0.element.layerIndex })
        else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning cache layer layout changed")
        }
        try validateBacklog(
            hidden: snapshot.backlogHidden,
            tokens: snapshot.backlogTokens,
            frontier: snapshot.targetHiddenFrontier)

        let caches = makeCache()
        var commonOffset: Int?
        for (layerSnapshot, cache) in zip(snapshot.cacheLayers, caches) {
            guard layerSnapshot.offset >= 0,
                layerSnapshot.offset <= target.configuration.maxPositionEmbeddings,
                layerSnapshot.keys.ndim == 4,
                layerSnapshot.values.ndim == 4,
                layerSnapshot.keys.shape == layerSnapshot.values.shape,
                layerSnapshot.keys.dim(0) == 1,
                layerSnapshot.keys.dim(1) == target.configuration.kvHeads,
                layerSnapshot.keys.dim(2) == layerSnapshot.offset,
                layerSnapshot.keys.dim(3) == target.configuration.headDim,
                let layer = cache as? CBv2LayerCache,
                layer.rows.count == 1,
                let row = layer.rows[0] as? CBv2Qwen4IndexerRow
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache tensor geometry changed")
            }
            if let existing = commonOffset, existing != layerSnapshot.offset {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache offsets diverged")
            }
            commonOffset = layerSnapshot.offset
            if layerSnapshot.offset > 0 {
                guard let qsa = layerSnapshot.qwen4Indexer else {
                    throw Qwen4ExpMTPStateError.incompatible(
                        "Qwen4 Lightning QSA side-state is missing")
                }
                _ = row.update(keys: layerSnapshot.keys, values: layerSnapshot.values)
                // Direct row rehydration advances the row's host offset but
                // not the layer cache's device-side RoPE offset. Recompose
                // while the QSA sidecar is still empty, then install it.
                layer.setRows(layer.rows)
                try row.restoreQwen4Indexer(qsa)
                guard CBv2Qwen4IndexerBind.restore(layer, from: row) else {
                    throw Qwen4ExpMTPStateError.incompatible(
                        "Qwen4 Lightning QSA side-state could not be rebound")
                }
            } else if layerSnapshot.qwen4Indexer != nil {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning empty cache has QSA side-state")
            }
        }
        let state = RequestState(
            owner: ObjectIdentifier(self), caches: caches,
            coldPromptReplayEligible: skipUnprimedRestoredReplay
                && snapshot.logicalInputBase == 0 && commonOffset == 0,
            contextCopy: usesContextCopy)
        state.backlogHidden = snapshot.backlogHidden
        state.backlogTokens = snapshot.backlogTokens
        state.targetHiddenFrontier = snapshot.targetHiddenFrontier
        guard snapshot.logicalInputBase >= 0,
            snapshot.logicalInputBase <= snapshot.committedInputCount,
            snapshot.committedInputCount <= target.configuration.maxPositionEmbeddings
        else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning logical input frontier is invalid")
        }
        state.logicalInputBase = snapshot.logicalInputBase
        guard state.committedInputCount == snapshot.committedInputCount else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning committed input frontier changed")
        }
        return state
    }

    private func validateBacklog(
        hidden: [MLXArray],
        tokens: [MLXArray],
        frontier: MLXArray?
    ) throws {
        let width = target.configuration.hcCount * target.configuration.hiddenSize
        guard hidden.count == tokens.count else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning backlog pair count changed")
        }
        for (hiddenRows, tokenRows) in zip(hidden, tokens) {
            guard hiddenRows.ndim == 3, tokenRows.ndim == 2,
                hiddenRows.dim(0) == 1, tokenRows.dim(0) == 1,
                hiddenRows.dim(1) == tokenRows.dim(1),
                hiddenRows.dim(1) > 0,
                hiddenRows.dim(2) == width
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning backlog tensor geometry changed")
            }
        }
        if let frontier {
            guard frontier.shape == [1, 1, width] else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning hidden frontier geometry changed")
            }
        }
    }

    public func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP observed released request state")
        precondition(!state.roundInFlight, "Lightning MTP observed target during a round")
        revertPrefold(state)
        precondition(
            observation.tokens.ndim == 2 && observation.hidden.ndim == 3
                && observation.tokens.dim(0) == 1 && observation.hidden.dim(0) == 1
                && observation.tokens.dim(1) == observation.hidden.dim(1),
            "Lightning MTP target observation shape mismatch")
        precondition(
            observation.hidden.dim(-1) == target.configuration.hcCount
                * target.configuration.hiddenSize,
            "Lightning MTP target hidden must be the pre-mixer residual")

        let count = observation.tokens.dim(1)
        guard count > 0 else { return }

        if let frontier = state.targetHiddenFrontier {
            state.backlogHidden.append(frontier)
            state.backlogTokens.append(observation.tokens[0..., 0 ..< 1])
        }
        if count > 1 {
            state.backlogHidden.append(observation.hidden[0..., 0 ..< count - 1, 0...])
            state.backlogTokens.append(observation.tokens[0..., 1 ..< count])
        }
        state.targetHiddenFrontier =
            observation.hidden[0..., (count - 1) ..< count, 0...]
    }

    /// `DARKBLOOM_QWEN4_MTP_PRIME_AHEAD`: fold the observed prompt into the
    /// empty head inside the prompt's own step (`primeObservedPromptHistory`),
    /// so the first draft round feeds only its carry. Unset: on;
    /// `0/false/no/off`: the first round replays the prompt. Read once.
    static let primeAhead = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_PRIME_AHEAD")
    /// Shorter prompt histories stay with the first round.
    static let primeAheadMinimumTokens = 16
    static let longOpening = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_LONG_OPENING")
    static let omitCopyToken = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_OMISSION")
    /// Avoid computing unused head rows on a fresh long copy. Set to 0 for
    /// the eager prime and eager verification folds.
    static let delayWideHead = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_DELAY_WIDE_HEAD")
    /// Only defer prompt priming when pre-carry history also supports an
    /// unambiguous long opening (W=128). Shorter or realigned seams that fall
    /// back to W=24+104 and break avoid synchronous settleDelayed replay.
    /// Set to 0 to restore delaying every seamSource prompt.
    // When a shorter opening is likely, keep the prompt KV work overlapped
    // but allow a verified copy to defer just the generated windows.
    static let holdAfterPrime = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_HOLD_AFTER_PRIME")
    static let eagerCopyCacheOnly = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_EAGER_COPY_CACHE_ONLY")
    static let delayWideHeadLongOnly = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_DELAY_LONG_ONLY")

    private static let stageFullCopy = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_STAGE_FULL_COPY")
    private static let stageCarryCache = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_STAGE_CARRY_CACHE")

    /// This is bounded to two consecutive wide copies over one fresh prompt.
    /// A planning probe may ask for a draft after a realignment. In that case
    /// materialize history before consulting the head, exactly as for a break.
    private func settleDelayed(_ state: RequestState) {
        guard state.delayedPrime, !state.roundInFlight else { return }
        if state.delayedWindows.isEmpty, state.primedPrompt != nil {
            // No copy was held. Preserve the eager prime and all its ownership.
            state.delayedPrime = false
            return
        }
        let replay = RequestState(
            owner: state.owner, caches: state.caches, coldPromptReplayEligible: false)
        replay.backlogTokens = state.backlogTokens
        replay.backlogHidden = state.backlogHidden
        replay.targetHiddenFrontier = state.targetHiddenFrontier
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let initial = primeObservedPromptHistory(requestState: replay)
        eval(initial)
        state.delayedPrime = false
        state.backlogTokens = replay.backlogTokens
        state.backlogHidden = replay.backlogHidden
        state.primedPrompt = state.delayedWindows.isEmpty ? replay.primedPrompt : nil
        state.coldPromptReplayEligible = false
        var carryRoots: [MLXArray] = []
        if let first = state.delayedWindows.first {
            state.targetHiddenFrontier = nil
            // The copy already supplied this carry's proposal. Only its cache
            // rows and index sidecars feed the following verification windows.
            // Submit them before building the first replay fold. Keep all
            // roots until its completion, including the index snapshots.
            _ = moduleForwardLast(
                hidden: first.hidden, tokens: first.input, cache: replay.caches)
            let ready = replay.caches.flatMap { $0.innerState() } + replay.qwen4Sidecars
            if Self.stageCarryCache, first.verify != nil {
                carryRoots = ready
                asyncEval(ready)
            } else {
                eval(ready)
            }
        }
        for part in state.delayedWindows {
            guard let accepted = part.accepted else {
                preconditionFailure("Only committed copy windows can be replayed")
            }
            replay.prefold = nil
            replay.roundValidHistoryOffset = replay.cacheOffset
            replay.roundBaseOffset = replay.cacheOffset
            replay.roundCopy = part.drafts
            replay.roundDraftSteps = part.drafts.count
            replay.singleRequestCopyDepth = part.drafts.count
            replay.roundInFlight = true
            if let (hidden, tokens, drafts, selection) = part.verify,
                let roots = prefoldSelectedVerifyWindow(
                    targetHidden: hidden, targetTokens: tokens, draftTokens: drafts,
                    requestState: replay, selection: selection),
                let folded = replay.prefold
            {
                let kept = accepted.tokens.dim(1) + 1
                // Defer the fence only for a completely retained first fold.
                // No rollback is possible here. Retain cache and index roots
                // until the next fold or that fold's explicit fallback fence.
                if Self.stageFullCopy, kept == folded.width,
                    replay.cacheOffset == folded.baseOffset + kept,
                    state.delayedWindows.count == 2, part === state.delayedWindows[0],
                    state.delayedWindows[1].verify != nil
                {
                    asyncEval(roots)
                    carryRoots += roots
                } else {
                    eval(carryRoots + roots)
                    carryRoots.removeAll()
                }
                trim(state: replay, to: folded.baseOffset + kept)
                folded.keptRows = kept
                if kept > 1 {
                    folded.committedTokens = accepted.tokens
                    folded.committedHidden = accepted.hidden
                }
            } else if accepted.tokens.dim(1) > 0 {
                state.backlogTokens.append(accepted.tokens)
                state.backlogHidden.append(accepted.hidden)
            }
            replay.clearRound()
        }
        if !carryRoots.isEmpty { eval(carryRoots) }
        // These are references to the live cache rows. All writes use the
        // standard attention and trim paths, including the indexer sidecars.
        state.prefold = replay.prefold
        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.delayedWindows.removeAll()
        state.delayedRows = 0
    }
    static let primeHeadRoom = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_PRIME_HEADROOM")

    /// The final prompt chunk was observed: run the head over the queued
    /// prompt pairs now (the same `moduleForward` the first round would run
    /// over them, without the carry, whose token is not sampled yet) and
    /// return the head's cache arrays, which join the prompt step's
    /// evaluation. Only the head's KV and index rows are needed; its outputs
    /// for these rows are never read (the first round drafts from the carry's
    /// row), so they are not evaluated. Applies only to an empty head whose
    /// policy replays the whole prompt (`Qwen4ExpMTPPriming`) within one
    /// replay chunk and the priming bound; otherwise nothing changes and the
    /// first round replays as before. Drafter state only: the target verifies
    /// every proposal, so committed tokens are unchanged.
    public func primeObservedPromptHistory(requestState: any CBv2MTPRequestState)
        -> [MLXArray]
    {
        guard Self.primeAhead, !Self.forceDoubleForward,
            let state = requestState as? RequestState, !state.isReleased,
            !state.roundInFlight, state.prefold == nil, state.primedPrompt == nil,
            state.cacheOffset == 0, state.logicalInputBase == 0,
            !state.backlogTokens.isEmpty,
            state.backlogHidden.count == state.backlogTokens.count,
            let frontier = state.targetHiddenFrontier,
            !shouldSkipColdPromptReplay(state), boundedPrimingDrop(state) == 0,
            !Qwen4ExpMTPPriming.needsChunking(
                backlog: state.backlogTokens, chunkTokens: primeChunkTokens),
            state.backlogInputCount >= Self.primeAheadMinimumTokens
        else { return [] }
        var holdFromCarry = false
        if let copy = state.contextCopy, !copy.isPaused,
            copy.count == state.committedHostEnd,
            copy.seamSource(depth: Self.wideSeamReach, margin: Self.wideSeamMargin) != nil
        {
            let width = CBv2CopiedWide.maximumWidth
            var longOpeningReady = !Self.delayWideHeadLongOnly
            if !longOpeningReady, width == 128, Self.longOpening, Self.wideSeam,
                let remaining = copy.seamRemaining(),
                remaining >= 1 + Self.wideSeamMargin
            {
                let remainingPost = remaining - 1
                let usablePost = remainingPost - Self.wideSeamMargin
                let postRun: Int
                if usablePost >= width && usablePost < 2 * width {
                    postRun = max(Qwen4ExpMTPContextCopy.maximumMatch, (usablePost + 1) / 2)
                } else {
                    postRun = width
                }
                let minLen = max(
                    Qwen4ExpMTPContextCopy.enterMatch,
                    Qwen4ExpMTPContextCopy.maximumMatch - 1)
                let reqRun = max(1, postRun - 1)
                if let raw = copy.unambiguousOpeningPreCarry(
                    minLength: minLen, lookahead: width,
                    margin: Self.wideSeamMargin, requiredRun: reqRun),
                    let seam = copy.seamSource(
                        depth: max(width, Self.wideSeamReach), margin: Self.wideSeamMargin),
                    seam.prefix(width).elementsEqual(raw)
                {
                    longOpeningReady = true
                }
            }
            if longOpeningReady || Self.holdAfterPrime, Self.delayWideHead, Self.wideSeam, Self.prefoldSkipsHeadOnCopy,
                !Self.roundLog, compactsHistory, Self.shortlistSize == nil,
                Self.resolvedPrefold(
                    modelType: target.configuration.modelType, override: Self.prefoldOverride),
                prefoldStorage.forTesting == nil, mtp.layers.count == 1, !mtp.layers[0].hasPLE,
                let attention = mtp.layers[0].selfAttn,
                state.backlogInputCount < attention.indexer.tokenBudget - 2 * width
            {
                if longOpeningReady {
                    state.delayedPrime = true
                    state.openingPrewarmWidth = width
                    return []
                }
                holdFromCarry = true
            }
            state.openingPrewarmWidth = CBv2CopiedWide.opening ?? CBv2CopiedWide.widths.last
        } else if state.contextCopy != nil {
            state.openingPrewarmWidth = 0
        }
        let hidden =
            state.backlogHidden.count == 1
            ? state.backlogHidden[0] : concatenated(state.backlogHidden, axis: 1)
        let tokens =
            state.backlogTokens.count == 1
            ? state.backlogTokens[0] : concatenated(state.backlogTokens, axis: 1)
        // Only a prompt-primed direct head can avoid a synchronous
        // concat on its first draft. Keep all other row policies intact.
        let length = tokens.dim(1)
        if Self.primeHeadRoom, compactsHistory, length >= Self.cacheAllocationStep,
            hidden.dtype == .bfloat16, mtp.layers.count == 1, !mtp.layers[0].hasPLE,
            let attention = mtp.layers[0].selfAttn,
            Qwen4ExpMTPFullSeqSDPA.canPrime(attention, positions: length),
            state.caches.count == 1, let layer = state.caches[0] as? CBv2LayerCache,
            layer.rows.count == 1, let row = layer.rows[0] as? CBv2FullSequenceKV
        {
            row.reserveInitialPrompt(length)
        }
        // Only the cache arrays below are evaluated: no Q projection
        // (`Qwen4ExpPrimeQueryFree`, checked at load).
        _ = Qwen4ExpPrimeQueryFree.$active.withValue(Qwen4ExpPrimeQueryFree.enabled) {
            moduleForward(hidden: hidden, tokens: tokens, cache: state.caches)
        }
        // Unlike a deferred prompt, these cache rows already exist and the
        // replay has no token backlog. Its first work is the carry itself.
        state.primedPrompt = (hidden, tokens, frontier)
        state.delayedPrime = holdFromCarry
        state.backlogHidden.removeAll(keepingCapacity: true)
        state.backlogTokens.removeAll(keepingCapacity: true)
        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.coldPromptReplayEligible = false
        Qwen4ExpPrimeAheadInvocation.record(rows: tokens.dim(1))
        return state.caches.flatMap { $0.innerState() } + state.qwen4Sidecars
    }

    public func observeCommittedHostTokens(
        _ tokens: ArraySlice<Int>, startingAt start: Int,
        requestState: any CBv2MTPRequestState
    ) {
        guard let state = requestState as? RequestState, !state.isReleased else { return }
        if let maximum = tokens.lazy.filter({ $0 < Self.qwen4ControlTokenStart }).max() {
            state.maximumHostToken = max(state.maximumHostToken, maximum)
        }
        let lastTier = Self.qwen4MoEDraftVocabularyTiers.last!
        for (offset, token) in tokens.enumerated()
        where token >= lastTier && token < Self.qwen4ControlTokenStart {
            state.lastHighHostToken = max(state.lastHighHostToken, start + offset)
        }
        state.committedHostEnd = max(state.committedHostEnd, start + tokens.count)
        if let leading = Self.draftListLeadingRows {
            let listLimit = Self.draftListHighEnabled ? Self.qwen4ControlTokenStart : lastTier
            for token in tokens where token >= leading && token < listLimit {
                if state.draftListIDs.insert(token).inserted {
                    state.draftListStale = true
                    state.draftListVersion &+= 1
                }
            }
        }
        state.contextCopy?.record(tokens, startingAt: start)
        state.settleOpening(tokens, startingAt: start)
        state.cachedCopyProposal = nil
    }

    /// `DARKBLOOM_QWEN4_MTP_COPY_VS_HEAD=0` disables. When a short-match copy
    /// (6..11 tokens) is proposed and the prefolded head's first draft and its
    /// confidence are already finished (non-blocking check), let a confident
    /// head (`>= draftWidthGate.lo`) outvote a disagreeing short copy.
    static let copyVersusHead: Bool = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COPY_VS_HEAD")

    private static func isAvailableNow(_ array: MLXArray) -> Bool {
        var available = false
        return _mlx_array_is_available(&available, array.ctx) == 0 && available
    }

    private func headOutvotesShortCopy(_ state: RequestState, copyFirst: Int) -> Bool {
        guard Self.copyVersusHead, let prefold = state.prefold, prefold.keptRows != nil,
            let head = prefold.draft, let confidence = prefold.confidence,
            Self.isAvailableNow(head), Self.isAvailableNow(confidence)
        else { return false }
        let line = Self.draftWidthGate?.lo ?? 0.6
        return confidence.item(Float.self) >= line && head.item(Int32.self) != Int32(copyFirst)
    }

    public func copiedDraftCount(requestState: any CBv2MTPRequestState, limit: Int) -> Int {
        guard let state = requestState as? RequestState, !state.isReleased,
            !state.roundInFlight, let copy = state.contextCopy, !copy.isPaused
        else { return 0 }
        return gatedCopyProposal(state, copy: copy, limit: min(limit, maximumDraftTokens ?? limit))
            .drafts.count
    }

    /// `DARKBLOOM_QWEN4_MTP_COPY_HEAD_WAIT=1`: the copy gates wait for the
    /// prefolded first draft; by default they read it only when it is already
    /// finished (else unknown). Read per round.
    nonisolated(unsafe) static var copyHeadWaits: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_HEAD_WAIT"] == "1"
    /// Lab counters: head reads finished already / waited for / unknown
    /// (no prefolded draft, or not finished without waiting); copies opened
    /// from a tiny match; short copies the agreement gate closed.
    nonisolated(unsafe) static var copyHeadReady = 0
    nonisolated(unsafe) static var copyHeadWaited = 0
    nonisolated(unsafe) static var copyHeadUnknown = 0
    nonisolated(unsafe) static var copyHeadWaitSeconds = 0.0
    nonisolated(unsafe) static var copyTinyOpened = 0
    nonisolated(unsafe) static var copyShortClosed = 0

    /// The round's copy proposal with the head gates
    /// (`Qwen4ExpMTPContextCopy.proposeRound(limit:head:)`); the head is read
    /// at most once per round and the depth policy and the first draft step
    /// see the same answer.
    private func gatedCopyProposal(
        _ state: RequestState, copy: Qwen4ExpMTPContextCopy, limit: Int
    ) -> (drafts: [Int], short: Bool, tiny: Bool) {
        let hasPrefold = state.prefold?.keptRows != nil
        if let hit = state.cachedCopyProposal,
            hit.count == copy.count, hit.limit == limit, hit.hasPrefold == hasPrefold
        {
            return hit.proposal
        }
        let result: (drafts: [Int], short: Bool, tiny: Bool)
        if Self.omitCopyToken, state.delayedPrime, state.delayedWindows.count == 1,
            state.copySpansBroken == 1, state.copyWindowsBroken == 1,
            state.copyBreakCounted, state.copyPrefixMissCooldown == 0,
            state.committedHostEnd == copy.count,
            limit > Self.qwen4MoEMaximumDraftTokens,
            CBv2CopiedWide.widths.contains(limit + 1),
            let continuation = copy.continuationAfterOmission(
                depth: limit, margin: Self.wideSeamMargin)
        {
            result = (continuation, false, false)
        } else if !Qwen4ExpMTPContextCopy.gatesOnHead {
            let p = copy.proposeRound(limit: limit)
            result = (p.drafts, p.short, false)
        } else {
            result = copy.proposeRound(
                limit: limit,
                head: { [self] in
                    if let cached = state.copyHead, cached.count == copy.count { return cached.head }
                    let head = prefoldedHead(state)
                    state.copyHead = (copy.count, head)
                    return head
                },
                consult: { [self] in consultedHead(state) })
        }
        state.cachedCopyProposal = (copy.count, limit, hasPrefold, result)
        return result
    }

    /// The head's first draft for a realigned copy (`realignedProposal`).
    /// After a full long copy the fold skipped the head (`Prefold.draft` is
    /// nil, `mixed` holds its input): score it now, as `consumePrefold` would
    /// if no copy came, and keep the result on the prefold so that it is not
    /// scored twice and the width gate sees its confidence. The host waits for
    /// the result (the cost of this source).
    private func consultedHead(_ state: RequestState) -> (token: Int, probability: Float)? {
        if !state.delayedWindows.isEmpty { settleDelayed(state) }
        guard let prefold = state.prefold, prefold.keptRows != nil else { return nil }
        if prefold.draft == nil {
            guard let mixed = prefold.mixed else { return nil }
            let (draft, confidence) = draftToken(
                hidden: mixed, shortlist: nil, chained: true,
                maximumHostToken: state.maximumHostToken,
                recentHighTokens: state.recentHighTokens, requestState: state,
                captureConfidence: Self.draftWidthGate != nil)
            eval([draft] + [confidence].compactMap { $0 })
            prefold.draft = draft
            prefold.confidence = confidence
        }
        return prefoldedHead(state)
    }

    /// The prefolded first draft and its probability, read on the host.
    private func prefoldedHead(_ state: RequestState) -> (token: Int, probability: Float)? {
        guard let prefold = state.prefold, prefold.keptRows != nil,
            let head = prefold.draft, let confidence = prefold.confidence
        else {
            Self.copyHeadUnknown += 1
            return nil
        }
        if Self.isAvailableNow(head), Self.isAvailableNow(confidence) {
            Self.copyHeadReady += 1
        } else if Self.copyHeadWaits {
            let t0 = CFAbsoluteTimeGetCurrent()
            CBv2ReadbackSpin.spinUntilAvailable([head, confidence])
            Self.copyHeadWaitSeconds += CFAbsoluteTimeGetCurrent() - t0
            Self.copyHeadWaited += 1
        } else {
            Self.copyHeadUnknown += 1
            return nil
        }
        return (Int(head.item(Int32.self)), confidence.item(Float.self))
    }

    public func roundUsesCopiedDrafts(_ requestState: any CBv2MTPRequestState) -> Bool {
        guard let state = requestState as? RequestState else { return false }
        return state.roundInFlight && !state.roundCopy.isEmpty
    }

    private func copyLimit(_ state: RequestState) -> Int {
        if let wide = state.singleRequestCopyDepth, CBv2CopiedWide.widths.contains(wide + 1) {
            return wide
        }
        return maximumDraftTokens ?? Self.defaultMaximumDraftTokens
    }

    /// `DARKBLOOM_QWEN4_MTP_WIDE_REARM` (default 4; `0/off/false/no` disables):
    /// after one broken copy span, re-admit 32-row copied verification once
    /// this many consecutive full four-row copy windows hold (with at least 24
    /// copied drafts held overall), in bursts of `wideRearmBurst` wide rounds
    /// separated by `wideRearmReprobeWindows` narrow windows
    /// (`DARKBLOOM_QWEN4_MTP_WIDE_REARM_BURST`, default 3; `1` restores one
    /// wide round per burst). Proposals/width
    /// only; target verifies every committed token. Read once.
    static let wideRearmWindows: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_WIDE_REARM"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let raw, !raw.isEmpty else { return 2 }
        if ["0", "off", "false", "no"].contains(raw) { return 0 }
        guard let value = Int(raw), value >= 2 else { return 2 }
        return value
    }()
    /// `DARKBLOOM_QWEN4_MTP_WIDE_REARM_SECOND` (default 2; `0/off/false/no`
    /// disables): after a second broken copy span, re-admit one 32-row copied
    /// verification once this many consecutive full four-row copy windows hold,
    /// only when a post-break wide round already held after the first break.
    /// Proposals/width only; target verifies every committed token. Read once.
    static let wideRearmSecondWindows: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_WIDE_REARM_SECOND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let raw, !raw.isEmpty else { return 2 }
        if ["0", "off", "false", "no"].contains(raw) { return 0 }
        guard let value = Int(raw), value >= 2 else { return 2 }
        return value
    }()
    static let wideRearmBurst: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_WIDE_REARM_BURST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let value = Int(raw), value >= 1 else { return 3 }
        return value
    }()
    /// `DARKBLOOM_QWEN4_MTP_WIDE_REARM_MAX` (32, 64, 96 or 104; default 104): the widest
    /// round of the first burst after a break. A round counts as width / 32.
    static let postBreakMaximumWidth: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_WIDE_REARM_MAX"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let value = Int(raw), [32, 64, 96, 104].contains(value) else { return 104 }
        return value
    }()
    /// `DARKBLOOM_QWEN4_MTP_WIDE_REARM_IMMEDIATE` (default on; `0/off/false/no` disables):
    /// after one broken span that already held at least 18 copied drafts, allow immediate
    /// wide re-entry when a full non-short copy proposal (such as a tight realignment) is ready.
    static let wideRearmImmediate = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_WIDE_REARM_IMMEDIATE")
    static let wideRearmReprobeWindows: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_WIDE_REARM_REPROBE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let value = Int(raw), value >= 2 else { return 16 }
        return value
    }()

    /// `DARKBLOOM_QWEN4_MTP_WIDE_SEAM` (default on; `0/off/false/no`: the
    /// eight-window rule alone): a request that has held no copy window yet
    /// may open with a 32-row copied round when the source has
    /// `DARKBLOOM_QWEN4_MTP_WIDE_SEAM_REACH` (default 64) more tokens, and
    /// `DARKBLOOM_QWEN4_MTP_WIDE_SEAM_MARGIN` (default 4) beyond them, before
    /// it reaches the start of the copy itself
    /// (`Qwen4ExpMTPContextCopy.seamSource`); while every window it has held
    /// was such a round and no copy span broke, the next one needs its own 31
    /// drafts and the margin. Any other state: the eight-window rule.
    /// Proposals/width only; the target verifies every committed token.
    static let wideSeam = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_WIDE_SEAM")
    static let wideSeamMargin: Int = wideSeamCount("DARKBLOOM_QWEN4_MTP_WIDE_SEAM_MARGIN", 4)
    static let wideSeamReach: Int = wideSeamCount("DARKBLOOM_QWEN4_MTP_WIDE_SEAM_REACH", 64)
    private static func wideSeamCount(_ key: String, _ fallback: Int) -> Int {
        guard
            let raw = Qwen4ExpEnvironment.snapshot[key]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value >= 0
        else { return fallback }
        return value
    }

    /// No wide round over a copy whose known seam (`seamRemaining`) is nearer
    /// than three quarters of the round: the narrow windows cover what is left
    /// for less. `DARKBLOOM_QWEN4_MTP_WIDE_SEAM_VETO=0/off`: as without it.
    static let wideSeamVeto = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_WIDE_SEAM_VETO")
    private static func seamForbids(
        _ copy: Qwen4ExpMTPContextCopy, ahead: Int = 0, width: Int
    ) -> Bool {
        guard wideSeamVeto, let remaining = copy.seamRemaining() else { return false }
        let left = remaining - ahead
        return left >= 0 && 4 * left < 3 * width
    }

    /// After a post-break burst that held, the next 32-row round needs no
    /// narrow windows while the seam is known to lie beyond it.
    private static func seamContinues(
        _ state: RequestState, _ copy: Qwen4ExpMTPContextCopy, ahead: Int = 0, width: Int
    ) -> Bool {
        wideSeam && wideSeamVeto && width == 32 && state.copySpansBroken == 1
            && state.postBreakBurstsCompleted > 0 && state.fullCopyStreak > 0
            && copy.seamSource(depth: ahead + width - 1, margin: wideSeamMargin) != nil
    }

    /// Only risk a longer proposal after the target accepted an entire
    /// wide opening. Small windows or any interruption disqualify the span.
    private static func canExtendWide(_ state: RequestState) -> Bool {
        state.copySpansBroken == 0 && state.copyWindowsBroken == 0
            && state.nonCopyRounds == 0 && state.fullCopyStreak > 0
            && state.copyWindowsHeld > 0
            && state.copiedTokensHeld + state.openingShortfall >= 31 * state.copyWindowsHeld
    }

    /// The seam rule for a wide round whose drafts start `ahead` source
    /// tokens after the newest committed one. Reads only.
    private static func wideSeamAdmits(
        state: RequestState, copy: Qwen4ExpMTPContextCopy, ahead: Int = 0,
        width: Int = CBv2CopiedWide.maximumWidth
    ) -> Bool {
        guard wideSeam, state.copySpansBroken == 0, ahead >= 0,
            width <= 32 || canExtendWide(state),
            CBv2CopiedWide.widths.contains(width)
        else { return false }
        let drafts = width - 1
        let entering = state.copyWindowsHeld == 0 && state.copiedTokensHeld == 0
        if width < 32, !entering { return false }
        // Every held window was a full copied round of some ladder width.
        let n = state.copyWindowsHeld
        let extra = state.copiedTokensHeld + state.openingShortfall - 31 * n
        let maxExtra = max(64, CBv2CopiedWide.maximumWidth - 32)
        guard entering || (n > 0 && extra >= 0 && extra % 8 == 0 && extra <= maxExtra * n)
        else { return false }
        let depth = ahead + (entering ? max(drafts, wideSeamReach) : drafts)
        return copy.seamSource(depth: depth, margin: wideSeamMargin) != nil
    }

    static func wideWidthPays(
        state: any CBv2MTPRequestState, width: Int, projectedPairs: Int = 0
    ) -> Bool {
        guard let state = state as? RequestState else { return false }
        if width == 32 { return state.wideCopyReady(ahead: 2 * projectedPairs) }
        // Wider rounds (`CBv2CopiedWide.widths`) only inside one unbroken copy
        // span: a break wastes the whole window. Proposals/width only.
        guard width > 32, CBv2CopiedWide.widths.contains(width) else { return false }
        // The first burst after a break: wider rounds over the tokens its
        // 32-row rounds would cover (GordoAR, 1cf9a884).
        if state.copySpansBroken == 1 {
            return width <= postBreakMaximumWidth && state.postBreakBurstsCompleted == 0
                && state.postBreakWideBurst + width / 32 <= wideRearmBurst
                && state.wideCopyReady(ahead: 2 * projectedPairs)
        }
        guard canExtendWide(state) else { return false }
        return state.wideCopyReady(ahead: 2 * projectedPairs)
    }

    // Two accepted depth-three windows add six drafts. If the next
    // verification will be wide, neither half of the 21-layer lead can
    // be reused. Leave the actual width decision to the committed cursor.
    package func expectsWideCopyAfterPair(
        requestState: any CBv2MTPRequestState, remaining: Int, stopTokens: Set<Int>
    ) -> Bool {
        guard remaining >= 32, Self.wideWidthPays(state: requestState, width: 32, projectedPairs: 1),
            let state = requestState as? RequestState, state.singleRequestCopyDepth == 3,
            state.roundDraftSteps == 3, state.copiesFullLongWindow,
            state.copyPrefixMissCooldown == 0, let copy = state.contextCopy,
            !Self.seamForbids(copy, ahead: 8, width: 32),
            target.cbv2ServesWideVerify(width: 32, position: copy.count - 1 + 8)
        else { return false }
        return copy.hasWideContinuation(
            after: state.roundCopy, stopTokens: stopTokens,
            allowResumed: state.copySpansBroken > 0 && Self.wideRearmWindows > 0)
    }

    public func canTryWideCopy(requestState: any CBv2MTPRequestState, width: Int) -> Bool {
        wideCopyAdmission(requestState: requestState, width: width) != nil
    }

    /// nil: no wide round. false: the held-window rule admits it. true: only
    /// the seam rule (`wideSeam`) does.
    private func wideCopyAdmission(
        requestState: any CBv2MTPRequestState, width: Int
    ) -> Bool? {
        guard CBv2CopiedWide.widths.contains(width),
            !Self.forceDoubleForward,
            let state = requestState as? RequestState, !state.isReleased, !state.roundInFlight,
            let copy = state.contextCopy, !copy.isPaused,
            state.copyPrefixMissCooldown == 0, state.pairPays()
        else { return nil }
        if Self.seamForbids(copy, width: width) { return nil }
        // When just one block fits before the repeat, require at least
        // half that remaining span in exact consecutive history. A longer
        // source still needs one whole block of evidence. Measure on the
        // committed host view, then check again with the actual carry.
        func openingRun(_ remaining: Int) -> Int {
            guard remaining >= Self.wideSeamMargin else { return width }
            let usable = remaining - Self.wideSeamMargin
            guard usable >= width, usable < 2 * width else { return width }
            return max(Qwen4ExpMTPContextCopy.maximumMatch, (usable + 1) / 2)
        }
        if width == 128, Self.longOpening, Self.wideSeam,
            state.copyWindowsHeld == 0, state.copiedTokensHeld == 0,
            state.copyWindowsBroken == 0, state.copySpansBroken == 0, state.nonCopyRounds == 0,
            copy.count == state.committedHostEnd,
            let remaining = copy.seamRemaining(),
            let raw = copy.unambiguousOpening(
                minLength: Qwen4ExpMTPContextCopy.maximumMatch, lookahead: width - 1,
                margin: Self.wideSeamMargin, requiredRun: openingRun(remaining)),
            let seam = copy.seamSource(
                depth: max(width - 1, Self.wideSeamReach), margin: Self.wideSeamMargin),
            seam.prefix(width - 1).elementsEqual(raw)
        { return true }
        if Self.wideWidthPays(state: requestState, width: width) { return false }
        // The short opening replaces the 32-row one wherever the target serves it.
        if width == 32, let opening = CBv2CopiedWide.opening, state.copyWindowsHeld == 0,
            state.copiedTokensHeld == 0,
            target.cbv2ServesWideVerify(width: opening, position: copy.count - 1)
        { return nil }
        guard
            Self.wideSeamAdmits(state: state, copy: copy, width: width)
                || Self.seamContinues(state, copy, width: width)
        else { return nil }
        return true
    }

    public func wideCopySpan(requestState: any CBv2MTPRequestState, depth: Int) -> [Int]? {
        guard depth > Self.qwen4MoEMaximumDraftTokens,
            let seamOnly = wideCopyAdmission(requestState: requestState, width: depth + 1),
            let state = requestState as? RequestState,
            let copy = state.contextCopy
        else { return nil }
        let proposal = gatedCopyProposal(state, copy: copy, limit: depth)
        guard !proposal.short, !proposal.tiny, proposal.drafts.count == depth else { return nil }
        // Admitted by the seam rule alone: the proposal must be that very source.
        if seamOnly {
            guard copy.count == state.committedHostEnd,
                let source = copy.seamSource(depth: depth, margin: Self.wideSeamMargin),
                source.elementsEqual(proposal.drafts, by: { Int($0) == $1 })
            else { return nil }
        }
        // At the earlier handoff, require a full raw match, not a realignment's carried length.
        // The seam rule has already matched the proposal to its own source.
        if state.copySpansBroken == 0, state.copiedTokensHeld < 48,
            !(seamOnly && Qwen4ExpMTPContextCopy.seamRealign)
        {
            guard copy.count == state.committedHostEnd,
                let source = copy.continuousSource(depth: depth),
                source.elementsEqual(proposal.drafts, by: { Int($0) == $1 })
            else { return nil }
        }
        return proposal.drafts
    }

    /// `DARKBLOOM_QWEN4_MTP_COPY_STEP_DIRECT`: in a round copied to its full
    /// depth, a step that ran no head row has no GPU work to overlap, so the
    /// engine does not submit it on its own ahead of the target window.
    /// Submission only; `0/off` submits every step. Read once.
    static let copyStepDirect = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COPY_STEP_DIRECT")

    public func draftStepHasNoDeviceWork(
        _ requestState: any CBv2MTPRequestState, planned: Int
    ) -> Bool {
        guard Self.copyStepDirect, let state = requestState as? RequestState else { return false }
        return state.roundInFlight && state.roundStepCopied && state.roundCopy.count >= planned
    }

    /// `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY`: propose a round's drafts by
    /// copying from the request's own committed tokens when its newest tokens
    /// repeat an earlier stretch (`Qwen4ExpMTPContextCopy`). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `1/true/yes/on` or
    /// `0/false/no/off` sets it for every Qwen4 target. Read once.
    /// `DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES=1`: rounds whose drafts
    /// are copied from the context count as depth cost samples again (the
    /// behaviour before they were excluded). Read once.
    static let copyRoundsAsSamples: Bool =
        parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES"])
        ?? false

    static let contextCopyOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_CONTEXT_COPY"])

    var usesContextCopy: Bool {
        Self.contextCopyOverride ?? Self.isMoETarget(modelType: target.configuration.modelType)
    }

    public func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        UnusedPreparedCapture()
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        preconditionFailure("Lightning MTP requires request-owned assistant state")
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP drafted with released request state")
        precondition(
            tokens.ndim == 2 && hidden.ndim == 3
                && tokens.dim(0) == 1 && tokens.dim(1) == 1
                && hidden.dim(0) == 1 && hidden.dim(1) == 1,
            "Lightning MTP draft input shape mismatch")

        if Self.forceDoubleForward {
            return legacyDoubleForwardDraftStep(tokens: tokens, hidden: hidden, state: state)
        }

        let isFirstStep = !state.roundInFlight
        state.roundStepCopied = false
        if isFirstStep, let copy = state.contextCopy {
            // The same proposal the depth policy saw (`copiedDraftCount`).
            if copy.isPaused {
                copy.notePausedProposal()
                state.roundCopy = []
                state.roundCopyShort = false
            } else {
                let proposal = gatedCopyProposal(state, copy: copy, limit: copyLimit(state))
                state.roundCopy = proposal.drafts
                state.roundCopyShort = proposal.short
                state.roundCopyTiny = proposal.tiny
                if proposal.tiny { Self.copyTinyOpened += 1 }
                if Qwen4ExpMTPContextCopy.shortNeedsAgreement, proposal.drafts.isEmpty,
                    let known = state.copyHead?.head, state.copyHead?.count == copy.count,
                    !copy.proposeRound(limit: maximumDraftTokens ?? Self.defaultMaximumDraftTokens)
                        .drafts.isEmpty, known.token >= 0
                {
                    Self.copyShortClosed += 1
                }
                if proposal.short, let firstCopy = proposal.drafts.first,
                    headOutvotesShortCopy(state, copyFirst: firstCopy)
                {
                    state.roundCopy = []
                    state.roundCopyShort = false
                    state.roundCopyTiny = false
                }
                if proposal.drafts.isEmpty { copy.noteRoundWithoutCopy() }
            }
        } else if !isFirstStep, state.roundDraftSteps < state.roundCopy.count {
            // A copied draft: the head's chain is not needed this round.
            precondition(
                state.roundDraftSteps < max(Self.maximumChainedDraftTokens, CBv2CopiedWide.depth),
                "Lightning MTP exceeded its copied draft chain")
            let draft = MLXArray([Int32(state.roundCopy[state.roundDraftSteps])])
            state.roundRoots.append(draft)
            state.roundStepCopied = true
            if Self.roundLog { state.roundLogTokens.append(draft) }
            state.roundDraftSteps += 1
            return (draft, hidden)
        }
        if isFirstStep { state.heldPrefold = nil }
        // Only the engine's exact single-request path can set this depth.
        // Draft proposals, target validation and prefix accounting stay eager.
        if isFirstStep, state.delayedPrime {
            if state.copiesFullLongWindow, !state.roundCopyTiny,
                state.delayedWindows.count < 2,
                let depth = state.singleRequestCopyDepth, state.roundCopy.count == depth,
                CBv2CopiedWide.widths.contains(depth + 1)
            {
                let draft = MLXArray([Int32(state.roundCopy[0])])
                state.delayedCurrent = DelayedWindow(tokens, hidden, state.roundCopy)
                state.roundInFlight = true
                state.roundRoots.append(draft)
                state.roundStepCopied = true
                state.roundDraftSteps = 1
                return (draft, hidden)
            }
            settleDelayed(state)
        }
        if isFirstStep, state.prefold != nil {
            if let consumed = consumePrefold(tokens: tokens, hidden: hidden, state: state) {
                return consumed
            }
            revertPrefold(state)
        }
        if isFirstStep { Qwen4ExpMTPDraftProfile.beginRound() }
        let profiledStep = isFirstStep ? 0 : state.roundDraftSteps
        let profiledFeed = isFirstStep ? state.backlogInputCount + 1 : 1
        let (draft, lastResidual) = Qwen4ExpMTPDraftProfile.time(
            step: profiledStep, feedTokens: profiledFeed,
            {
                let output: (mixed: MLXArray, residual: MLXArray)
                if isFirstStep {
                    let skipsColdHistory = shouldSkipColdPromptReplay(state)
                    let dropped = skipsColdHistory ? 0 : boundedPrimingDrop(state)
                    if !skipsColdHistory
                        && (dropped > 0
                            || Qwen4ExpMTPPriming.needsChunking(
                                backlog: state.backlogTokens, chunkTokens: primeChunkTokens))
                    {
                        prepareRound(
                            tokens: tokens, hidden: hidden, state: state,
                            skippedColdInputCount: dropped)
                        let feed = Self.trustedSuffix(
                            hidden: state.roundTrustedHidden, tokens: state.roundTrustedTokens,
                            dropping: dropped)
                        let feedCount = feed.tokens.reduce(0) { $0 + $1.dim(1) }
                        if Qwen4ExpMTPPriming.validatedChunkTokens(primeChunkTokens) > 0,
                            feedCount > primeChunkTokens
                        {
                            output = Qwen4ExpMTPPriming.forward(
                                hidden: feed.hidden, tokens: feed.tokens,
                                chunkTokens: primeChunkTokens,
                                forward: { hidden, tokens in
                                    self.moduleForward(
                                        hidden: hidden, tokens: tokens, cache: state.caches)
                                },
                                materialize: { output in
                                    // A chunk boundary must drain the graph, including the
                                    // sidecars omitted by CBv2LayerCache.innerState(). Original
                                    // trusted observations stay owned until round settlement.
                                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                                    eval(
                                        [output.mixed, output.residual]
                                            + state.caches.flatMap { $0.innerState() }
                                            + state.qwen4Sidecars)
                                })
                        } else {
                            output = moduleForwardLast(
                                hidden: feed.hidden.count == 1
                                    ? feed.hidden[0] : concatenated(feed.hidden, axis: 1),
                                tokens: feed.tokens.count == 1
                                    ? feed.tokens[0] : concatenated(feed.tokens, axis: 1),
                                cache: state.caches)
                        }
                    } else {
                        let feed = beginRound(
                            tokens: tokens, hidden: hidden, state: state,
                            skipColdPromptReplay: skipsColdHistory)
                        output = moduleForwardLast(
                            hidden: feed.hidden, tokens: feed.tokens, cache: state.caches)
                    }
                } else {
                    precondition(
                        state.roundDraftSteps < Self.maximumChainedDraftTokens,
                        "Lightning MTP exceeded its five-step draft chain")
                    output = moduleForwardLast(
                        hidden: hidden, tokens: tokens, cache: state.caches,
                        isSpeculativeDraft: true)
                }
                // A verified full copy supplies every draft in this window.
                // The first step has still appended its trusted KV and index
                // rows, so keep the first-step submission and all cache roots.
                // No later step in this copy consumes the assistant residual.
                if isFirstStep, Self.eagerCopyCacheOnly, !state.roundCopyTiny,
                    let depth = state.singleRequestCopyDepth,
                    CBv2CopiedWide.widths.contains(depth + 1), state.roundCopy.count == depth,
                    canPrefoldCacheOnly(state, base: state.cacheOffset, width: depth + 1)
                {
                    let copyDraft = MLXArray([Int32(state.roundCopy[0])])
                    state.roundRoots.append(copyDraft)
                    state.roundDraftSteps = 1
                    return (copyDraft, hidden)
                }
                let lastResidual = output.residual[0..., (output.residual.dim(1) - 1)..., 0...]
                let lastMixed = output.mixed[0..., (output.mixed.dim(1) - 1)..., 0...]
                let draft =
                    isFirstStep && !state.roundCopy.isEmpty
                    ? MLXArray([Int32(state.roundCopy[0])])
                    : draftToken(
                        hidden: lastMixed, shortlist: shortlist, chained: !isFirstStep,
                        maximumHostToken: state.maximumHostToken,
                        recentHighTokens: state.recentHighTokens, requestState: state,
                        depth: isFirstStep ? 1 : state.roundDraftSteps + 1).token
                state.roundRoots.append(contentsOf: [lastResidual, lastMixed, draft])
                if Self.roundLog {
                    if isFirstStep { state.roundLogTokens.append(tokens.reshaped([-1])) }
                    state.roundLogTokens.append(draft)
                }
                state.roundDraftSteps += 1
                return (draft, lastResidual)
            },
            targets: { result in
                [result.0, result.1] + state.caches.flatMap { $0.innerState() }
                    + state.qwen4Sidecars
            })

        if isFirstStep {
            state.roundValidHistoryOffset = state.cacheOffset
        }
        return (draft, lastResidual)
    }

    /// A cohort draft step (`maximumSpeculativeBatch` > 1): a round's first
    /// step stays per row (each row replays its own trusted backlog, so the
    /// engine calls `draftStep`); later steps run the head's decoder layer
    /// once for every row over a transient bank of the rows' own caches, and
    /// rows without a shortlist take their proposals from one shared head
    /// product. Each row's history (cache rows, index side-state, round
    /// roots) advances as its own `draftStep` would advance it; a proposal may
    /// differ in bits (shared products), which changes only acceptance.
    /// `DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS=0` drafts row by row.
    public func draftRowsStep(
        tokens: [MLXArray], hiddens: [MLXArray], shortlists: [MLXArray?],
        requestStates: [any CBv2MTPRequestState]
    ) -> (tokens: [MLXArray], hiddens: [MLXArray])? {
        let rows = tokens.count
        guard Self.cohortDrafts, !Self.forceDoubleForward, rows > 1,
            rows <= Qwen4ExpMultirow.maximumRows, target.model.exactMultirow,
            mtp.layers.count == 1, hiddens.count == rows, shortlists.count == rows,
            requestStates.count == rows
        else { return nil }
        var states: [RequestState] = []
        var layers: [CBv2LayerCache] = []
        states.reserveCapacity(rows)
        layers.reserveCapacity(rows)
        for case let state as RequestState in requestStates where !state.roundInFlight {
            revertPrefold(state)
        }
        for requestState in requestStates {
            guard let state = requestState as? RequestState, !state.isReleased,
                state.roundInFlight,
                state.roundDraftSteps < Self.maximumChainedDraftTokens,
                state.caches.count == 1,
                let layer = state.caches[0] as? CBv2LayerCache, layer.rows.count == 1
            else { return nil }
            states.append(state)
            layers.append(layer)
        }
        guard Set(states.map { ObjectIdentifier($0) }).count == rows else { return nil }
        for (token, hidden) in zip(tokens, hiddens) {
            guard token.shape == [1, 1], hidden.ndim == 3, hidden.dim(0) == 1, hidden.dim(1) == 1
            else { return nil }
        }
        // Each request cache's index side-state lives on its row between calls.
        for layer in layers {
            Qwen4ExpMTPFullSeqSDPA.syncOffset(layer)
            CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0])
        }
        let bank = CBv2LayerCache(
            layerIndex: layers[0].layerIndex, kind: layers[0].kind,
            rows: layers.map { $0.rows[0] })
        let output = mtp(
            hidden: concatenated(hiddens, axis: 0),
            nextTokenIds: concatenated(tokens, axis: 0),
            embedTokens: target.model.embedTokens,
            cache: [bank])
        bank.setRows([])
        // The rows advanced through the transient bank: rebuild each request
        // cache's offsets and index side-state from its own row.
        for layer in layers {
            _ = CBv2Qwen4IndexerBind.restore(layer, from: layer.rows[0])
            layer.setRows(layer.rows)
        }
        var drafts = [MLXArray?](repeating: nil, count: rows)
        var headRows: [Int] = []
        for row in 0 ..< rows {
            if let shortlist = shortlists[row] {
                drafts[row] = draftToken(
                    hidden: output.mixed[row ..< row + 1], shortlist: shortlist).token
            } else {
                headRows.append(row)
            }
        }
        if !headRows.isEmpty {
            let mixed =
                headRows.count == rows
                ? output.mixed : concatenated(headRows.map { output.mixed[$0 ..< $0 + 1] }, axis: 0)
            let ids = argMax(headLogits(mixed)[0..., -1, 0...], axis: -1).asType(.int32)
            for (index, row) in headRows.enumerated() { drafts[row] = ids[index ..< index + 1] }
        }
        var residuals: [MLXArray] = []
        residuals.reserveCapacity(rows)
        for (row, state) in states.enumerated() {
            let residual = output.residual[row ..< row + 1]
            let mixed = output.mixed[row ..< row + 1]
            state.roundRoots.append(contentsOf: [residual, mixed, drafts[row]!])
            state.roundDraftSteps += 1
            residuals.append(residual)
        }
        Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
        return (drafts.map { $0! }, residuals)
    }

    static let cohortDrafts = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS")

    private func beginRound(
        tokens: MLXArray, hidden: MLXArray, state: RequestState,
        skipColdPromptReplay: Bool
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let skipped = skipColdPromptReplay ? state.backlogInputCount : 0
        prepareRound(
            tokens: tokens, hidden: hidden, state: state,
            skippedColdInputCount: skipped)
        // Match the unprimed cold behavior: seed the empty assistant head with
        // only the current trusted carry. The full backlog remains round-owned
        // until commit so discard can restore it byte-for-byte.
        if skipped > 0 { return (tokens, hidden) }
        if state.roundTrustedTokens.count == 1 {
            return (state.roundTrustedTokens[0], state.roundTrustedHidden[0])
        }
        let feedTokens = concatenated(state.roundTrustedTokens, axis: 1)
        let feedHidden = concatenated(state.roundTrustedHidden, axis: 1)
        return (feedTokens, feedHidden)
    }

    private func prepareRound(
        tokens: MLXArray, hidden: MLXArray, state: RequestState,
        skippedColdInputCount: Int
    ) {
        precondition(!state.roundInFlight, "Lightning MTP round already in flight")
        precondition(
            state.backlogHidden.count == state.backlogTokens.count,
            "Lightning MTP trusted backlog diverged")

        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.roundDraftSteps = 0
        state.roundSkippedColdInputCount = skippedColdInputCount
        state.roundInFlight = true
        state.roundTrustedHidden = state.backlogHidden
        state.roundTrustedTokens = state.backlogTokens
        state.backlogHidden.removeAll(keepingCapacity: true)
        state.backlogTokens.removeAll(keepingCapacity: true)

        state.roundTrustedHidden.append(hidden)
        state.roundTrustedTokens.append(tokens)
        state.targetHiddenFrontier = nil
    }

    /// `DARKBLOOM_QWEN4_MTP_PRIME_TOKENS=<n>`: an empty (cold) assistant head
    /// replays at most the newest `n` trusted pairs; older ones count as
    /// skipped cold inputs exactly like the carry-only policy's. Bounds the
    /// head's one-time catch-up after a long prompt or a restored prefix (one
    /// head layer over the history, in `primeChunkTokens` chunks, delays the
    /// first round). `0` replays the whole history. Unset: 4,096 for
    /// `qwen4_moe` targets, whole history for Flash-Next. Read once.
    static let primeTokensOverride: Int? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PRIME_TOKENS"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 0
        else { return nil }
        return value
    }()
    static let qwen4MoEPrimeTokens = 4096

    static func resolvedPrimeTokens(modelType: String, override: Int?) -> Int {
        override ?? (isMoETarget(modelType: modelType) ? qwen4MoEPrimeTokens : 0)
    }

    /// Oldest trusted pairs a cold head skips under the priming bound.
    private func boundedPrimingDrop(_ state: RequestState) -> Int {
        let limit = primeTokenLimit
        guard limit > 0, state.cacheOffset == 0 else { return 0 }
        let (total, overflow) = state.backlogInputCount.addingReportingOverflow(1)
        guard !overflow, total > limit else { return 0 }
        return total - limit
    }

    /// The trusted fragments without their first `dropping` pairs.
    static func trustedSuffix(
        hidden: [MLXArray], tokens: [MLXArray], dropping: Int
    ) -> (hidden: [MLXArray], tokens: [MLXArray]) {
        var remaining = max(0, dropping)
        var hiddenParts: [MLXArray] = []
        var tokenParts: [MLXArray] = []
        for (hiddenRows, tokenRows) in zip(hidden, tokens) {
            let count = tokenRows.dim(1)
            if remaining >= count {
                remaining -= count
                continue
            }
            if remaining > 0 {
                hiddenParts.append(hiddenRows[0..., remaining..., 0...])
                tokenParts.append(tokenRows[0..., remaining...])
                remaining = 0
            } else {
                hiddenParts.append(hiddenRows)
                tokenParts.append(tokenRows)
            }
        }
        return (hiddenParts, tokenParts)
    }

    private func shouldSkipColdPromptReplay(_ state: RequestState) -> Bool {
        skipColdPromptReplay
            && state.coldPromptReplayEligible
            && state.cacheOffset == 0
            && state.backlogInputCount > 0
    }

    private typealias DraftProposal = (token: MLXArray, confidence: MLXArray?)

    private static func draftConfidence(_ row: MLXArray) -> MLXArray {
        let scored = row.asType(.float32)
        return exp(scored.max(axis: -1) - logSumExp(scored, axis: -1)).reshaped([1])
    }

    private func draftToken(
        hidden: MLXArray, shortlist: MLXArray?, chained: Bool = false,
        maximumHostToken: Int = -1, recentHighTokens: Bool = false,
        requestState: RequestState? = nil, captureConfidence: Bool = false, depth: Int = 1
    ) -> DraftProposal {
        if let shortlist {
            let logits = shortlistLogits(hidden: hidden, ids: shortlist)
            let token = shortlist[argMax(logits[0..., -1, 0...], axis: -1)].asType(.int32)
            return (token, nil)
        }
        if let rows = draftVocabularyRows(
            maximumHostToken: maximumHostToken, recentHighTokens: recentHighTokens),
            chained || draftsEveryStepFromPrefix
        {
            if let state = requestState,
                let proposal = draftListProposal(
                    state, hidden: hidden, prefixRows: rows, captureConfidence: captureConfidence,
                    depth: depth)
            {
                return proposal
            }
            if let logits = leadingRowLogits(hidden: hidden, rows: rows) {
                let row = logits[0..., -1, 0...]
                let k = Qwen4ExpDraftDepthList.rescores(
                    depth: depth, modelType: target.configuration.modelType)
                let token =
                    k != 0
                    ? rescoredDraft(hidden: hidden, row: row, columns: nil, k: k, leading: rows)
                    : nil
                Qwen4ExpDraftDepthList.record(depth: depth, leading: rows, rescoredStep: token != nil)
                return (token ?? Self.draftPick(row), captureConfidence ? Self.draftConfidence(row) : nil)
            }
        } else if Self.draftListHighEnabled, Self.draftVocabularyOverride == nil,
            Self.isMoETarget(modelType: target.configuration.modelType),
            chained || draftsEveryStepFromPrefix
        {
            // Recent ordinary token in [151,680, 248,044): keep the compact
            // draft list whenever it fits, else fall back to the 4-bit 248,044-
            // row bank (272.5 MiB) instead of the 6-bit full head (394.1 MiB).
            let highRows = Self.qwen4ControlTokenStart
            if let state = requestState,
                let proposal = draftListProposal(
                    state, hidden: hidden, prefixRows: highRows,
                    captureConfidence: captureConfidence, depth: depth)
            {
                return proposal
            }
            if let logits = leadingRowLogits(hidden: hidden, rows: highRows) {
                let row = logits[0..., -1, 0...]
                let k = Qwen4ExpDraftDepthList.rescores(
                    depth: depth, modelType: target.configuration.modelType)
                let token =
                    k != 0
                    ? rescoredDraft(hidden: hidden, row: row, columns: nil, k: k, leading: highRows)
                    : nil
                Qwen4ExpDraftDepthList.record(
                    depth: depth, leading: highRows, rescoredStep: token != nil)
                return (
                    token ?? Self.draftPick(row), captureConfidence ? Self.draftConfidence(row) : nil
                )
            }
        }
        let row = headLogits(hidden)[0..., -1, 0...]
        return (Self.draftPick(row), captureConfidence ? Self.draftConfidence(row) : nil)
    }

    /// `argMax(rows, axis: -1)` as int32 for draft logits `[B, V]`, split over
    /// many threadgroups (`CBv2ParallelArgMax`, MLX's ArgMax comparator, so the
    /// same ids). MLX's argmax reduces each row in one threadgroup.
    /// `DARKBLOOM_QWEN4_MTP_DRAFT_PICK=0` keeps MLX's argmax.
    static func draftPick(_ rows: MLXArray) -> MLXArray {
        if draftPickEnabled, let picked = CBv2ParallelArgMax.pick(rows) {
            return picked.tokens
        }
        return argMax(rows, axis: -1).asType(.int32)
    }

    static let draftPickEnabled: Bool =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_PICK"]) ?? true

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB`: a round's chained draft steps
    /// score only the first rows of the quantized head (a contiguous view:
    /// that share of the bytes a full-head draft reads) while every committed
    /// target token of the request so far is below that row count. A request
    /// that commits a later id moves to a larger prefix, then the whole head
    /// (control tokens, `qwen4ControlTokenStart...`, do not count).
    /// Committed tokens remain target tokens; only which drafts are proposed
    /// can change. Unset: the smallest of `qwen4MoEDraftVocabularyTiers`
    /// above every committed token, for `qwen4_moe` targets (token ids follow
    /// BPE merge order: the 151,643-id Qwen2-era vocabulary carries English,
    /// code and CJK, later ids other scripts); off for Flash-Next. `<n>`
    /// (>= 1024) sets one prefix; `0/off` disables it.
    /// The first draft step of a round scores the same prefix for `qwen4_moe`
    /// targets (`DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL=0` keeps the whole head
    /// for it; `=1` applies the prefix to the first step of any target).
    /// Read once.
    static let draftVocabularyOverride: Int?? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB"]
        else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "off", "false", "no"].contains(value) { return .some(nil) }
        guard let rows = Int(value), rows >= 1024 else { return nil }
        return .some(rows)
    }()
    static let draftVocabularyEveryStepOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL"])

    static func resolvedDraftVocabularyEveryStep(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    var draftsEveryStepFromPrefix: Bool {
        Self.resolvedDraftVocabularyEveryStep(
            modelType: target.configuration.modelType,
            override: Self.draftVocabularyEveryStepOverride)
    }
    /// Head-row prefixes (64-row multiples) a `qwen4_moe` draft may score.
    static let qwen4MoEDraftVocabularyTiers = [65_536, 98_304, 131_072, 151_680]
    /// First control-token id of the Qwen3.5/Qwen4 tokenizer (248,044
    /// `<|endoftext|>` ... 248,076; ordinary BPE ids end at 248,043). Chat
    /// templates put `<|im_start|>` and friends in every prompt, so control
    /// tokens never select a head-row prefix (a draft scored on a prefix then
    /// cannot propose one; the target still commits it).
    static let qwen4ControlTokenStart = 248_044

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP`: once a `qwen4_moe` request
    /// commits an id past the last tier (151,680: the Qwen2-era vocabulary),
    /// its drafts keep scoring that tier instead of all 248,320 head rows, so
    /// one rare token does not raise every later draft step's head read from
    /// 310 MB to 508 MB for the rest of the request. Drafts cannot propose
    /// those later ids; the target still commits them. On unless
    /// `0/false/no/off` (the whole head, the old rule). Read once.
    static let draftVocabularyCap: Bool =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP"])
        ?? true

    static func resolvedDraftVocabularyRows(
        modelType: String, override: Int??, maximumHostToken: Int, capped: Bool = false,
        recentHighTokens: Bool = false
    ) -> Int? {
        if let override {
            guard let rows = override, maximumHostToken < rows else { return nil }
            return rows
        }
        guard isMoETarget(modelType: modelType) else { return nil }
        return qwen4MoEDraftVocabularyTiers.first { maximumHostToken < $0 }
            ?? (capped && !recentHighTokens ? qwen4MoEDraftVocabularyTiers.last : nil)
    }

    /// A request that committed a token past the last tier within this many
    /// committed tokens scores the whole head (`DRAFT_VOCAB_CAP` otherwise
    /// pins it to the last tier for the rest of the request, so text living
    /// in ids above it could never be proposed). Drafts only.
    static let recentHighWindow = 32

    private func draftVocabularyRows(maximumHostToken: Int, recentHighTokens: Bool) -> Int? {
        Self.resolvedDraftVocabularyRows(
            modelType: target.configuration.modelType, override: Self.draftVocabularyOverride,
            maximumHostToken: maximumHostToken, capped: Self.draftVocabularyCap,
            recentHighTokens: recentHighTokens)
    }

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS`: draft steps that score a
    /// head-row prefix read a 4-bit (affine, group 64) copy of the head's
    /// first `qwen4MoEDraftVocabularyTiers.last` rows, made once from the
    /// quantized head (dequantize, requantize), instead of the head's own
    /// (6/8-bit) rows. Only drafts read it; the target verifies with its own
    /// head, so outputs are unchanged and only which drafts are proposed can
    /// change. Unset: 4 for `qwen4_moe` targets, off for Flash-Next; `4`
    /// enables for any target; `0/off/false/no` disables it. Read once.
    static let draftHeadBitsOverride: Int?? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS"]
        else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "off", "false", "no"].contains(value) { return .some(nil) }
        guard let bits = Int(value), bits == 4 else { return nil }
        return .some(bits)
    }()

    static func resolvedDraftHeadBits(modelType: String, override: Int??) -> Int? {
        if let override { return override }
        return isMoETarget(modelType: modelType) ? 4 : nil
    }

    static let draftHeadBits: Int? = draftHeadBitsOverride ?? nil
    static let draftHeadGroupSize = 64

    /// The draft-only low-bit head rows (`draftHeadBits`), built eagerly at
    /// assistant load (or lazily on first use for direct initializers).
    final class DraftHeadRows: @unchecked Sendable {
        let rows: Int
        let bits: Int
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let leadingSlices: [Int: (weight: MLXArray, scales: MLXArray, biases: MLXArray?)]
        // Set only during load, before this assistant is published.
        fileprivate var listQMV: Qwen4ExpDraftListQMV?

        init(rows: Int, bits: Int, weight: MLXArray, scales: MLXArray, biases: MLXArray?) {
            self.rows = rows
            self.bits = bits
            self.weight = weight
            self.scales = scales
            self.biases = biases
            var slices: [Int: (weight: MLXArray, scales: MLXArray, biases: MLXArray?)] = [:]
            var toEval: [MLXArray] = []
            for prefix in Set(
                [Qwen4ExpInlineMTPAssistant.draftListDefaultRows]
                    + Qwen4ExpInlineMTPAssistant.qwen4MoEDraftVocabularyTiers)
            where prefix > 0 && prefix < rows {
                let sw = weight[0 ..< prefix]
                let ss = scales[0 ..< prefix]
                let sb = biases.map { $0[0 ..< prefix] }
                slices[prefix] = (sw, ss, sb)
                toEval.append(sw)
                toEval.append(ss)
                if let sb { toEval.append(sb) }
            }
            if !toEval.isEmpty { eval(toEval) }
            self.leadingSlices = slices
        }
    }

    /// Requantizes the head's first rows to `bits` once (chunked, evaluated
    /// before returning); nil when the head cannot be requantized (it is not
    /// affine-quantized, its width is not a multiple of the group).
    static func makeDraftHeadRows(_ head: QuantizedLinear, rows requested: Int, bits: Int)
        -> DraftHeadRows?
    {
        let rows = min(requested, head.weight.dim(0))
        let width = head.weight.dim(1) * 32 / head.bits
        guard rows > 0, head.mode == .affine, head.bias == nil, bits < head.bits,
            width % draftHeadGroupSize == 0
        else { return nil }
        var weights: [MLXArray] = []
        var scales: [MLXArray] = []
        var biases: [MLXArray] = []
        let chunk = 16 * 1024
        var start = 0
        while start < rows {
            let end = min(start + chunk, rows)
            let dense = dequantized(
                head.weight[start ..< end], scales: head.scales[start ..< end],
                biases: head.biases.map { $0[start ..< end] },
                groupSize: head.groupSize, bits: head.bits, mode: head.mode)
            let q = quantized(dense, groupSize: draftHeadGroupSize, bits: bits, mode: .affine)
            guard let b = q.biases else { return nil }
            eval(q.wq, q.scales, b)
            weights.append(q.wq)
            scales.append(q.scales)
            biases.append(b)
            start = end
        }
        let w = concatenated(weights, axis: 0)
        let sc = concatenated(scales, axis: 0)
        let bi = concatenated(biases, axis: 0)
        eval(w, sc, bi)
        return DraftHeadRows(rows: rows, bits: bits, weight: w, scales: sc, biases: bi)
    }

    private func prepareDraftHeadRows() {
        guard !target.configuration.tieWordEmbeddings,
            let head = target.lmHead as? QuantizedLinear,
            head.bias == nil
        else { return }
        if let low = draftHeadRows(head), low.scales.dtype == .bfloat16,
            let leading = Self.draftListLeadingRows, leading == 49_152, low.rows >= leading,
            let prefix = draftVocabularyRows(maximumHostToken: 0, recentHighTokens: false),
            prefix > leading, prefix < head.weight.dim(0)
        {
            Qwen4ExpDraftListPick.preCheck()
            low.listQMV = Qwen4ExpDraftListQMV.prepare(
                low, confidenceGate: Self.draftWidthGate != nil,
                rescoreHead: head,
                rescoreK: Qwen4ExpDraftDepthList.resolvedRescoreK(
                    modelType: target.configuration.modelType))
        }
        prepareDraftTopK(head)
    }

    private func prepareDraftTopK(_ head: QuantizedLinear) {
        let k = Qwen4ExpDraftDepthList.resolvedRescoreK(
            modelType: target.configuration.modelType)
        let rows = head.weight.dim(0)
        var sizes = Self.qwen4MoEDraftVocabularyTiers.filter { $0 < rows }
        if Self.draftListHighEnabled, Self.qwen4ControlTokenStart < rows {
            sizes.append(Self.qwen4ControlTokenStart)
        }
        if let forced = Self.draftVocabularyOverride, let prefix = forced, prefix < rows {
            sizes.append(prefix)
        }
        Qwen4ExpDraftTopK.preCheck(
            k: k, sizes: sizes, head: head,
            logits: { x, count in self.leadingRowLogits(hidden: x, rows: count) },
            stock: { x, row, count in
                self.rescoredDraft(
                    hidden: x, row: row, columns: nil, k: k, leading: count, allowFast: false)
            })
    }

    private func draftHeadRows(_ head: QuantizedLinear) -> DraftHeadRows? {
        guard
            let bits = Self.resolvedDraftHeadBits(
                modelType: target.configuration.modelType, override: Self.draftHeadBitsOverride)
        else { return nil }
        draftHeadLock.lock()
        defer { draftHeadLock.unlock() }
        if let made = draftHeadStorage.rows { return made }
        if draftHeadStorage.refused { return nil }
        let requestedRows =
            Self.draftListHighEnabled
            ? Self.qwen4ControlTokenStart : Self.qwen4MoEDraftVocabularyTiers.last!
        let made = Self.makeDraftHeadRows(head, rows: requestedRows, bits: bits)
        draftHeadStorage.rows = made
        draftHeadStorage.refused = made == nil
        return made
    }

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_LIST_HIGH=0` limits the 4-bit draft head and
    /// compact draft list to 151,680 rows (falling back to the 6-bit full head
    /// on recent ordinary tokens in `[151_680, 248_044)`).
    static let draftListHighEnabled = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_DRAFT_LIST_HIGH")

    /// `DARKBLOOM_QWEN4_MTP_LIST_CAP_PER_DEPTH=0` applies the 128-ID draft-list
    /// cap before filtering against each depth's `leading` rows.
    static let draftListCapPerDepthEnabled = enabledUnlessOff(
        "DARKBLOOM_QWEN4_MTP_LIST_CAP_PER_DEPTH")

    private static let draftListDefaultRows = 49_152

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_LIST`: a one-row draft step scores the
    /// low-bit draft rows' first 49,152 rows plus the rows of
    /// every id the request has committed (prompt and output) at or past
    /// them, instead of the whole head-row prefix, whenever that list is the
    /// smaller. Each listed row is the same QMV as in the prefix and the
    /// columns keep ascending id order, so the draft equals the prefix draft
    /// whenever that id is listed; ids outside the list cannot be proposed.
    /// Committed tokens remain target tokens. `0/off/false/no` keeps the
    /// prefix. Read once.
    static let draftListLeadingRows: Int? = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_LIST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let raw, ["0", "off", "false", "no"].contains(raw) { return nil }
        return draftListDefaultRows
    }()

    /// Committed ids past the leading rows a request may list (one 64-row
    /// block); beyond that its drafts score the head-row prefix.
    static let draftListMaximumIDs = Qwen4ExpDraftDepthList.maximumIDs

    private nonisolated(unsafe) static let draftListDefaultBase: MLXArray = {
        let base = MLXArray(Array(Int32(0) ..< Int32(draftListDefaultRows)))
        eval(base)
        return base
    }()

    private static func draftListBase(_ leading: Int) -> MLXArray {
        if leading == draftListDefaultRows { return draftListDefaultBase }
        return MLXArray(Array(Int32(0) ..< Int32(leading)))
    }

    private func draftListProposal(
        _ state: RequestState, hidden: MLXArray, prefixRows: Int, captureConfidence: Bool,
        depth: Int = 1
    ) -> DraftProposal? {
        guard let leadingDefault = Self.draftListLeadingRows,
            hidden.dim(-1) > 0, hidden.size == hidden.dim(-1),
            !target.configuration.tieWordEmbeddings,
            let head = target.lmHead as? QuantizedLinear, head.bias == nil,
            prefixRows < head.weight.dim(0),
            let low = draftHeadRows(head),
            let lowBiases = low.biases
        else { return nil }
        let leading = min(
            Qwen4ExpDraftDepthList.leading(depth: depth, default: leadingDefault), low.rows)
        // Text that keeps committing new ids past the leading rows (other
        // scripts) drafts from the whole prefix again.
        if !Self.draftListCapPerDepthEnabled {
            guard state.draftListIDs.count <= Self.draftListMaximumIDs else { return nil }
        }
        let list = state.draftListCaches[leading] ?? {
            let made = Qwen4ExpDraftListCache()
            state.draftListCaches[leading] = made
            return made
        }()
        if list.version != state.draftListVersion {
            var ids = state.draftListIDs.filter { $0 >= leading && $0 < low.rows }.sorted()
            if Self.draftListCapPerDepthEnabled, ids.count > Self.draftListMaximumIDs {
                list.exceededCap = true
                list.rows = nil
                list.columns = nil
                list.distinctColumns = 0
                list.version = state.draftListVersion
                return nil
            }
            list.exceededCap = false
            list.distinctColumns = leading + ids.count
            // Whole 64-row blocks: the last id repeats (a later column with
            // the same logit never wins the first-index argmax).
            if let last = ids.last {
                while ids.count % 64 != 0 { ids.append(last) }
            }
            list.columns = nil
            if ids.isEmpty {
                list.rows = nil
            } else {
                let distinct = list.distinctColumns - leading
                let entries = MLXArray([Int32(distinct)] + ids.map { Int32($0) })
                let index = entries[1...]
                list.rows = (
                    take(low.weight, index, axis: 0), take(low.scales, index, axis: 0),
                    take(lowBiases, index, axis: 0), entries
                )
            }
            list.version = state.draftListVersion
        }
        guard !list.exceededCap else { return nil }
        let padded = list.rows?.weight.dim(0) ?? 0
        guard leading + padded < prefixRows else { return nil }
        let k = Qwen4ExpDraftDepthList.rescores(
            depth: depth, modelType: target.configuration.modelType)
        // The three lazy gathers above are needed only on the stock path.
        if k == 0, leading == 49_152, padded == 0 || padded == 64,
            let result = low.listQMV?.apply(
                hidden, entries: list.rows?.entries, confidence: captureConfidence)
        {
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: false)
            return result
        }
        // Single-TG fused finish + Top-K + exact 6-bit pinned-head rescore
        // (2 launches total instead of 18+ launches). Falls through to the
        // multi-launch path below when disabled or declined at load.
        if k > 0, leading == 49_152, padded == 0 || padded == 64,
            let rescored = low.listQMV?.applyRescored(
                hidden, entries: list.rows?.entries, confidence: captureConfidence, k: k)
        {
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: true)
            return rescored
        }
        // Exact rescoring inside the fused DraftListQMV path: keep the fused
        // single-pass pick and its confidence, and rescore the per-SIMD-group
        // best candidates with the pinned head's own rows. The fused QMV and
        // pick are not bypassed; only the candidate rescore is added.
        if k > 0, leading == 49_152, padded == 0 || padded == 64,
            let fused = low.listQMV?.applyWithCandidates(
                hidden, entries: list.rows?.entries, confidence: captureConfidence)
        {
            if let ids = fusedTopCandidateIDs(
                peak: fused.candidatePeak, best: fused.candidateBest,
                entries: list.rows?.entries, k: k),
                let rescored = rescoredCandidates(
                    hidden: hidden,
                    ids: concatenated(
                        [fused.token.reshaped([1]).asType(.int32), ids], axis: 0))
            {
                Qwen4ExpDraftDepthList.record(
                    depth: depth, leading: leading, rescoredStep: true)
                return (rescored, fused.confidence)
            }
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: false)
            return (fused.token, fused.confidence)
        }
        // Only cache immutable views. Each call projects the current hidden row.
        let bank =
            list.prefix
            ?? {
                if let slice = low.leadingSlices[leading], let sb = slice.biases {
                    return (weight: slice.weight, scales: slice.scales, biases: sb)
                }
                return (
                    weight: low.weight[0 ..< leading], scales: low.scales[0 ..< leading],
                    biases: lowBiases[0 ..< leading])
            }()
        if list.prefix == nil { list.prefix = bank }
        let logits = quantizedMM(
            hidden, bank.weight, scales: bank.scales, biases: bank.biases,
            transpose: true, groupSize: Self.draftHeadGroupSize, bits: low.bits, mode: .affine)
        let tail = list.rows.map { listed in
            quantizedMM(
                hidden, listed.weight, scales: listed.scales, biases: listed.biases,
                transpose: true, groupSize: Self.draftHeadGroupSize, bits: low.bits, mode: .affine)
        }
        if k == 0,
            let picked = Qwen4ExpDraftListPick.apply(
                logits, tail: tail, entries: list.rows?.entries, confidence: captureConfidence)
        {
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: false)
            return picked
        }
        let row = (tail.map { concatenated([logits, $0], axis: -1) } ?? logits).reshaped([1, -1])
        if let listed = list.rows, list.columns == nil {
            list.columns = concatenated(
                [Self.draftListBase(leading), listed.entries[1...]], axis: 0)
        }
        let rescored =
            k != 0
            ? rescoredDraft(hidden: hidden, row: row, columns: list.columns, k: k, leading: leading)
            : nil
        Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: rescored != nil)
        let token =
            rescored
            ?? {
                let picked = Self.draftPick(row)
                return list.columns.map { take($0, picked).asType(.int32) } ?? picked
            }()
        guard captureConfidence else { return (token, nil) }
        let n = list.distinctColumns
        return (token, Self.draftConfidence(n < row.dim(-1) ? row[0..., 0 ..< n] : row))
    }

    /// The ids of the `k` highest per-SIMD-group candidates from the fused
    /// DraftListQMV partial kernel. `best` encodes a finite winner as
    /// `0x80000000 | column`, a NaN as its column, and none as `0xffffffff`.
    private func fusedTopCandidateIDs(
        peak: MLXArray, best: MLXArray, entries: MLXArray?, k: Int
    ) -> MLXArray? {
        let count = peak.size
        guard count > 0, k > 0, best.size == count else { return nil }
        let valid = best .!= MLXArray(UInt32.max)
        let peaks = MLX.where(valid, peak, MLXArray(-Float.infinity))
        let takeK = min(k, count)
        let top = argPartition(-peaks, kth: takeK - 1)[0 ..< takeK]
        let encoded = take(best, top)
        let cols = encoded & MLXArray(UInt32(0x7fff_ffff))
        let ids: MLXArray
        if let entries {
            let isPrefix = cols .< MLXArray(UInt32(49_152))
            let tailIndex = MLX.where(
                isPrefix, MLXArray(UInt32(0)),
                cols - UInt32(49_152) + UInt32(1))
            let safeTail = MLX.where(
                tailIndex .< MLXArray(UInt32(entries.size)), tailIndex, MLXArray(UInt32(0)))
            let tailIDs = take(entries, safeTail.asType(DType.int32))
            ids = MLX.where(isPrefix, cols, tailIDs).asType(DType.int32)
        } else {
            ids = cols.asType(DType.int32)
        }
        return ids
    }

    /// The pinned head's exact argmax over the given candidate ids.
    private func rescoredCandidates(hidden: MLXArray, ids: MLXArray) -> MLXArray? {
        guard let head = target.lmHead as? QuantizedLinear, head.bias == nil,
            !target.configuration.tieWordEmbeddings, ids.size > 0
        else { return nil }
        let exact = quantizedMM(
            hidden.reshaped([1, -1]), take(head.weight, ids, axis: 0),
            scales: take(head.scales, ids, axis: 0),
            biases: head.biases.map { take($0, ids, axis: 0) },
            transpose: true, groupSize: head.groupSize, bits: head.bits, mode: head.mode)
        let best = argMax(exact.reshaped([-1]), axis: 0)
        return take(ids, best).reshaped([1])
    }

    /// The pinned head's exact argmax over the `k` best 4-bit candidates of
    /// `row` (`columns` maps a row position to its id; nil: position = id).
    /// `k == Qwen4ExpDraftDepthList.blockMode`: the best of every 1,024-row
    /// block of the `leading` rows plus every later column.
    private func rescoredDraft(
        hidden: MLXArray, row: MLXArray, columns: MLXArray?, k: Int, leading: Int,
        allowFast: Bool = true
    ) -> MLXArray? {
        guard let head = target.lmHead as? QuantizedLinear, head.bias == nil,
            !target.configuration.tieWordEmbeddings, k != 0
        else { return nil }
        let flat = row.reshaped([-1])
        let positions: MLXArray
        if k == Qwen4ExpDraftDepthList.blockMode {
            guard leading % 1024 == 0, leading <= flat.dim(0) else { return nil }
            let blocks = leading / 1024
            let winners =
                argMax(flat[0 ..< leading].reshaped([blocks, 1024]), axis: -1).asType(.int32)
                + MLXArray(Int32(0) ..< Int32(blocks)) * 1024
            positions =
                flat.dim(0) > leading
                ? concatenated([winners, MLXArray(Int32(leading) ..< Int32(flat.dim(0)))])
                : winners
        } else {
            let count = min(k, flat.dim(0))
            if allowFast, columns == nil,
                let token = Qwen4ExpDraftTopK.rescored(
                    hidden: hidden, flat: flat, k: count, head: head)
            {
                return token
            }
            positions =
                (allowFast ? Qwen4ExpDraftTopK.select(flat, k: count) : nil)
                ?? argPartition(-flat.asType(.float32), kth: count - 1)[0 ..< count]
        }
        let ids = (columns.map { take($0, positions) } ?? positions).asType(.int32)
        let exact = quantizedMM(
            hidden.reshaped([1, -1]), take(head.weight, ids, axis: 0),
            scales: take(head.scales, ids, axis: 0),
            biases: head.biases.map { take($0, ids, axis: 0) },
            transpose: true, groupSize: head.groupSize, bits: head.bits, mode: head.mode)
        let best = argMax(exact.reshaped([-1]), axis: 0)
        return take(ids, best).reshaped([1])
    }

    private func leadingRowLogits(hidden: MLXArray, rows: Int) -> MLXArray? {
        guard !target.configuration.tieWordEmbeddings,
            let head = target.lmHead as? QuantizedLinear,
            head.bias == nil, rows < head.weight.dim(0)
        else { return nil }
        if let low = draftHeadRows(head), rows <= low.rows {
            if rows == low.rows {
                return quantizedMM(
                    hidden, low.weight,
                    scales: low.scales,
                    biases: low.biases,
                    transpose: true, groupSize: Self.draftHeadGroupSize, bits: low.bits,
                    mode: .affine)
            }
            let slice = low.leadingSlices[rows]
            return quantizedMM(
                hidden, slice?.weight ?? low.weight[0 ..< rows],
                scales: slice?.scales ?? low.scales[0 ..< rows],
                biases: slice != nil ? slice!.biases : low.biases.map { $0[0 ..< rows] },
                transpose: true, groupSize: Self.draftHeadGroupSize, bits: low.bits,
                mode: .affine)
        }
        return quantizedMM(
            hidden, head.weight[0 ..< rows],
            scales: head.scales[0 ..< rows],
            biases: head.biases.map { $0[0 ..< rows] },
            transpose: true, groupSize: head.groupSize, bits: head.bits, mode: head.mode)
    }

    private func legacyDoubleForwardDraftStep(
        tokens: MLXArray, hidden: MLXArray, state: RequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        precondition(!state.roundInFlight, "Lightning MTP round already in flight")
        let feed = beginRound(
            tokens: tokens, hidden: hidden, state: state,
            skipColdPromptReplay: shouldSkipColdPromptReplay(state))
        let output = moduleForward(
            hidden: feed.hidden, tokens: feed.tokens, cache: state.caches)
        let lastResidual = output.residual[0..., (output.residual.dim(1) - 1)..., 0...]
        let lastMixed = output.mixed[0..., (output.mixed.dim(1) - 1)..., 0...]
        let draft = argMax(headLogits(lastMixed)[0..., -1, 0...], axis: -1).asType(.int32)
        state.roundRoots.append(contentsOf: [lastResidual, lastMixed, draft])
        state.roundDraftSteps = 1
        state.roundValidHistoryOffset = state.cacheOffset

        eval(
            [draft, lastResidual] + state.caches.flatMap { $0.innerState() }
                + state.qwen4Sidecars)
        _ = forward(
            hidden: lastResidual, tokens: draft.reshaped([1, 1]), cache: state.caches)
        return (draft, lastResidual)
    }

    public func evaluationTargets(
        for requestState: any CBv2MTPRequestState
    ) -> [MLXArray] {
        guard let state = requestState as? RequestState, !state.isReleased else {
            return []
        }
        return state.caches.flatMap { $0.innerState() } + state.qwen4Sidecars
            + state.backlogHidden + state.backlogTokens
            + [state.targetHiddenFrontier].compactMap { $0 }
            + state.roundTrustedHidden + state.roundTrustedTokens + state.roundRoots
    }

    public func finalizeRound(
        requestState: any CBv2MTPRequestState,
        confirmedInputTokens: Int,
        committedDraftTokens: MLXArray,
        committedTargetHidden: MLXArray
    ) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP finalized released request state")
        precondition(state.roundInFlight, "Lightning MTP finalized without a round")
        precondition(
            (0 ... state.roundDraftSteps + 1).contains(confirmedInputTokens),
            "Lightning MTP confirmed prefix exceeds the draft round")
        precondition(
            committedDraftTokens.ndim == 2 && committedTargetHidden.ndim == 3
                && committedDraftTokens.dim(0) == 1
                && committedTargetHidden.dim(0) == 1
                && committedDraftTokens.dim(1) == committedTargetHidden.dim(1),
            "Lightning MTP committed target rows mismatch")
        let committedDraftCount = committedDraftTokens.dim(1)
        precondition(
            committedDraftCount <= state.roundDraftSteps
                && committedDraftCount <= max(0, confirmedInputTokens - 1),
            "Lightning MTP committed drafts exceed confirmed target inputs")

        let (logicalInputBase, overflow) = state.logicalInputBase
            .addingReportingOverflow(state.roundSkippedColdInputCount)
        precondition(!overflow, "Lightning MTP logical input frontier overflowed")
        var settleAfterCommit = false
        if let part = state.delayedCurrent {
            state.delayedCurrent = nil
            part.accepted = (committedDraftTokens, committedTargetHidden)
            state.delayedWindows.append(part)
            state.delayedRows += committedDraftCount + 1
            settleAfterCommit = part.verify == nil || committedDraftCount != part.drafts.count
        } else if let prefold = state.prefold, prefold.keptRows == nil,
            committedDraftCount + 1 <= prefold.width,
            state.cacheOffset == prefold.baseOffset + prefold.width
        {
            // The fold already holds the committed drafts' rows and the next
            // carry's: keep exactly those.
            let kept = committedDraftCount + 1
            trim(state: state, to: prefold.baseOffset + kept)
            prefold.keptRows = kept
            if committedDraftCount > 0 {
                prefold.committedTokens = committedDraftTokens
                prefold.committedHidden = committedTargetHidden
            }
        } else {
            state.prefold = nil
            trim(state: state, to: state.roundValidHistoryOffset)
            if committedDraftCount > 0 {
                state.backlogTokens.append(committedDraftTokens)
                state.backlogHidden.append(committedTargetHidden)
            }
        }
        let fullLongCopy: Bool =
            state.copiesFullLongWindow && state.roundDraftSteps > 0
            && state.singleRequestCopyDepth == state.roundDraftSteps
            && committedDraftCount == state.roundDraftSteps
        state.fullCopyStreak = fullLongCopy ? state.fullCopyStreak + 1 : 0
        if !fullLongCopy { state.nonCopyRounds += 1 }
        state.copyBreakCounted = false
        if fullLongCopy {
            if let opening = CBv2CopiedWide.opening, committedDraftCount == opening - 1,
                let copy = state.contextCopy
            {
                state.openingShortfall = 32 - opening
                if let source = copy.seamSource(depth: opening, margin: 0), let next = source.last {
                    state.openingNext = (copy.count + opening - 1, next)
                }
            }
            state.copyWindowsHeld += 1
            state.copiedTokensHeld += committedDraftCount
            if state.copySpansBroken > 0 {
                if CBv2CopiedWide.widths.contains(state.roundDraftSteps + 1) {
                    state.postBreakWideBurst += (state.roundDraftSteps + 1) / 32
                    if state.postBreakWideBurst >= Self.wideRearmBurst {
                        state.postBreakWideBurst = 0
                        state.postBreakBurstsCompleted += 1
                        state.postBreakCleanWindows = 0
                    }
                } else {
                    state.postBreakCleanWindows += 1
                }
            }
        } else {
            state.postBreakCleanWindows = 0
            state.postBreakWideBurst = 0
            if state.copiesFullLongWindow, state.roundDraftSteps > 0,
                state.singleRequestCopyDepth == state.roundDraftSteps
            {
                state.copyWindowsBroken += 1
                state.copiedTokensHeld += committedDraftCount
                if state.copySpansBroken == 1 {
                    state.firstSpanBursts = state.postBreakBurstsCompleted
                }
                state.copySpansBroken += 1
                state.copyBreakCounted = true
            }
        }
        if !state.roundCopy.isEmpty, !state.roundCopyTiny {
            state.contextCopy?.observe(accepted: committedDraftCount, short: state.roundCopyShort)
            if !state.roundCopyShort, state.roundDraftSteps > 0,
                committedDraftCount == state.roundDraftSteps,
                state.copyPrefixMissCooldown > 0
            {
                state.copyPrefixMissCooldown -= 1
            }
        }
        if Self.roundLog { logRound(state, kept: committedDraftCount, outcome: "final") }
        state.coldPromptReplayEligible = false
        state.primedPrompt = nil
        state.clearRound()
        state.logicalInputBase = logicalInputBase
        if settleAfterCommit { settleDelayed(state) }
    }

    /// `DARKBLOOM_QWEN4_MTP_ROUND_LOG=1` (diagnostic, DEBUG builds only): one
    /// stderr line per finalized or discarded round with its carry token, its
    /// drafts and how many drafts it kept, so drafting can be compared token by
    /// token with another runtime on the same text. Reads only arrays the
    /// round already evaluated. The lines carry generated token ids, so a
    /// release build refuses the variable (one stderr line) and never logs.
    /// Read once.
    static let roundLog: Bool = {
        let requested =
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_ROUND_LOG"] == "1"
        #if DEBUG
        return requested
        #else
        if requested {
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-mtp-round] DARKBLOOM_QWEN4_MTP_ROUND_LOG refused: "
                        + "DEBUG-only diagnostic (it logs generated token ids)\n").utf8))
        }
        return false
        #endif
    }()

    private func logRound(_ state: RequestState, kept: Int, outcome: String) {
        let ids = state.roundLogTokens.map {
            $0.asArray(Int32.self).map(String.init).joined(separator: ",")
        }
        guard let carry = ids.first else { return }
        let line =
            "[qwen4-mtp-round] \(outcome) carry=\(carry) drafts=[\(ids.dropFirst().joined(separator: ","))]"
            + " kept=\(kept) copied=\(!state.roundCopy.isEmpty)\n"
        FileHandle.standardError.write(line.data(using: .utf8)!)
    }

    public func discardRound(requestState: any CBv2MTPRequestState) {
        guard let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight
        else { return }
        if Self.roundLog { logRound(state, kept: 0, outcome: "discard") }
        if let part = state.delayedCurrent {
            let opening = state.delayedWindows.isEmpty
            state.delayedCurrent = nil
            state.clearRound()
            settleDelayed(state)
            revertPrefold(state)
            if opening { state.targetHiddenFrontier = nil }
            state.backlogHidden.append(part.hidden)
            state.backlogTokens.append(part.input)
            return
        }

        state.prefold = nil
        state.heldPrefold = nil
        trim(state: state, to: state.roundBaseOffset)
        state.backlogHidden =
            state.roundTrustedHidden + state.backlogHidden
        state.backlogTokens =
            state.roundTrustedTokens + state.backlogTokens
        state.clearRound()
    }

    /// `DARKBLOOM_QWEN4_MTP_PREFOLD`: fold each one-request verify window
    /// into the head behind its verification (`prefoldVerifyWindow`), so the
    /// next round's first proposal is on the GPU before the engine has read
    /// the acceptance back; the next round starts drafting from it instead of
    /// folding its committed rows then. Unset: on for `qwen4_moe` targets,
    /// off for Flash-Next; `1` on, `0` the ordinary fold at the next round's
    /// first draft step, for any target. Read once.
    static let prefoldOverride: Bool? =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PREFOLD"])

    /// `DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_HEAD_SKIP`: a prefold behind a
    /// round that verifies a full 12-token context copy skips the draft head
    /// (the next round most likely copies too) and keeps the head input instead.
    /// Unset/`1`: on; `0/off/false/no`: always score the head, as before.
    static let prefoldSkipsShortCopies: Bool =
        parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PREFOLD_SKIP_SHORT"])
        ?? false

    /// Lockstep gate (`DARKBLOOM_QWEN4_MTP_PAIR_GATE`, default 0; 0 leaves
    /// pairing ungated): a paired next window, and the head work deferred
    /// for it, only after this many confirmed full-depth long-copy rounds in
    /// a row; after a paired window is discarded, `pairRearmStreak`.
    /// Elsewhere the request runs as before lockstep (the 20-layer early
    /// start behind readback). Changes no target value.
    static let pairArmStreak: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_GATE"]
        else { return 0 }
        guard let count = Int(raw), (0 ... 64).contains(count) else { return 0 }
        return count
    }()
    static let pairRearmStreak: Int = 8
    /// `DARKBLOOM_QWEN4_MTP_PAIR_RATE=0/false/no/off`: the fixed streaks above.
    /// Unset: pair by expected value (`RequestState.pairPays`). With
    /// `DARKBLOOM_QWEN4_MTP_PAIR_GATE=0` pairing stays ungated. Read once.
    static let pairRate: Bool = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_PAIR_RATE")

    static let prefoldSkipsHeadOnCopy: Bool =
        parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_HEAD_SKIP"])
        ?? true

    /// Keep a full long-copy prefold's last-layer output lazy. KV, RoPE
    /// offsets and the QSA banks are independent of this layer's SDPA and MoE.
    static let cacheOnlyOnCopy =
        enabledUnlessOff("DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_CACHE_ONLY")
        && !Qwen4ExpDecodeProfile.evaluatingHooksArmed && !Qwen4ExpDecodeProfile.coarseEnabled()
        && Qwen4ExpDecodeProfile.dumpDirectory == nil
        && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        && Qwen4ExpStageRepeat.spec == nil && !roundLog

    private func canPrefoldCacheOnly(_ state: RequestState, base: Int, width: Int) -> Bool {
        guard Self.cacheOnlyOnCopy, state.copiesFullLongWindow,
            state.singleRequestCopyDepth == width - 1, state.cacheOffset == base,
            Self.isMoETarget(modelType: target.configuration.modelType),
            mtp.layers.count == 1, let attention = mtp.layers[0].selfAttn,
            !mtp.layers[0].hasPLE, width <= attention.indexer.tokenBudget,
            base <= attention.indexer.tokenBudget - width,
            state.caches.count == 1, let layer = state.caches[0] as? CBv2LayerCache,
            layer.rows.count == 1, layer.rows[0] is CBv2FullSequenceKV,
            !layer.qwen4SerializesRectangularAttention,
            let positions = layer.qwen4IndexPositionIds, positions.ndim == 2, positions.dim(0) == 1
        else { return false }
        return CBv2Qwen4IndexerFrontier.covers(
            base, count: layer.qwen4IndexTokenCount, keys: layer.qwen4IndexKeys, positions: positions)
    }

    nonisolated(unsafe) private static let firstMismatchTables: [(k: MLXArray, indices: MLXArray)] = (
        0 ... maximumChainedDraftTokens
    ).map { k in
        let kArr = MLXArray(Int32(k))
        let idx = MLXArray((0 ..< max(k, 1)).map(Int32.init)).reshaped([1, max(k, 1)])
        eval(kArr, idx)
        return (kArr, idx)
    }

    private static let firstMismatchEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_FIRST_MISMATCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static let earlyWidthGateEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_EARLY_WIDTH_GATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func resolvedPrefold(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// Load-time warm of a copied verify window's fold through the draft head
    /// at every served wide width (`CBv2CopiedWide.widths`), so the wide
    /// projections and mixer tail do not compile at first use.
    /// Kill: `DARKBLOOM_QWEN4_MTP_WIDE_FOLD_WARM=0`.
    func warmWideFold() {
        guard Self.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_WIDE_FOLD_WARM"),
            Device.defaultDevice().deviceType == .gpu,
            Self.isMoETarget(modelType: target.configuration.modelType),
            mtp.layers.count == 1, !CBv2CopiedWide.widths.isEmpty
        else { return }
        let started = DispatchTime.now().uptimeNanoseconds
        let hiddenWidth = target.configuration.hcCount * target.configuration.hiddenSize
        let dtype = Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens)
        let handle = makeRequestState()
        defer { releaseRequestState(handle) }
        guard let state = handle as? RequestState else { return }
        let widths = CBv2CopiedWide.widths.sorted()
        let ok =
            (try? withError { error -> Bool in
                for (index, rows) in widths.enumerated() {
                    let seed = UInt64(0x4D57_4600 + index * 2)
                    let hidden =
                        (MLXRandom.normal([1, rows, hiddenWidth], key: MLXRandom.key(seed)) * 0.5)
                        .asType(dtype)
                    let tokens = MLXArray((0 ..< rows).map { Int32(1_000 + $0) })
                        .reshaped([1, rows])
                    let (mixed, residual) = mtp.forwardMixedAndResidual(
                        hidden: hidden, nextTokenIds: tokens,
                        embedTokens: target.model.embedTokens,
                        cache: attendingCaches(state.caches),
                        selectOutputRow: MLXArray([Int32(rows - 1)]))
                    try error.check()
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    eval([mixed, residual] + state.caches.flatMap { $0.innerState() })
                    try error.check()
                }
                return true
            }) ?? false
        let ms = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6
        FileHandle.standardError.write(
            Data(
                ("[qwen4-mtp-wide-warm] load-time wide fold rows \(widths): "
                    + "\(ok ? "warmed" : "failed (kernels build at first use)"), "
                    + "\(String(format: "%.0f", ms)) ms\n").utf8))
    }

    public func prefoldVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState
    ) -> [MLXArray]? {
        prefoldSelectedVerifyWindow(
            targetHidden: targetHidden, targetTokens: targetTokens, draftTokens: draftTokens,
            requestState: requestState, selection: nil)
    }

    package func prefoldSelectedVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState, selection: CBv2MTPPrefoldSelection?
    ) -> [MLXArray]? {
        // The round is submitted: drop the prefold it consumed.
        (requestState as? RequestState)?.heldPrefold = nil
        guard
            prefoldStorage.forTesting
                ?? Self.resolvedPrefold(
                    modelType: target.configuration.modelType, override: Self.prefoldOverride),
            !Self.forceDoubleForward,
            Self.shortlistSize == nil,
            let state = requestState as? RequestState, !state.isReleased, state.roundInFlight,
            state.prefold == nil, state.roundSkippedColdInputCount == 0,
            targetHidden.ndim == 3, targetHidden.dim(0) == 1,
            targetHidden.dim(-1) == target.configuration.hcCount * target.configuration.hiddenSize,
            targetTokens.ndim == 2, targetTokens.dim(0) == 1,
            targetTokens.dim(1) == targetHidden.dim(1),
            draftTokens.ndim == 2, draftTokens.dim(0) == 1,
            draftTokens.dim(1) == targetTokens.dim(1) - 1,
            draftTokens.dim(1) == state.roundDraftSteps,
            targetHidden.dim(1) <= max(Self.maximumChainedDraftTokens, CBv2CopiedWide.depth) + 1,
            state.cacheOffset >= state.roundValidHistoryOffset
        else { return nil }
        let width = targetHidden.dim(1)
        let base = state.roundValidHistoryOffset
        let skipHead = Self.prefoldSkipsHeadOnCopy && !state.roundCopy.isEmpty
            && state.roundCopy.count >= width - 1
            && (!state.roundCopyShort || Self.prefoldSkipsShortCopies)
        if let pending = state.delayedCurrent {
            pending.verify = (targetHidden, targetTokens, draftTokens, selection)
            Qwen4ExpFinalHCFused.discardCachedMixed(
                for: target.model.hyperConnectionMixer, hyper: targetHidden)
            return nil
        }
        let cacheOnly = skipHead && canPrefoldCacheOnly(state, base: base, width: width)
        // This round's chained proposals' rows go; the window's target rows
        // take their place (the verification read them already).
        trim(state: state, to: base)
        // An invalidated target column (non-finite logits) fails the step;
        // keep its embedding lookup in range regardless.
        let tokens: MLXArray
        let accepted: MLXArray
        if Self.firstMismatchEnabled, width > 1,
            let prepared = selection?.inputs(matching: targetTokens, drafts: draftTokens)
        {
            tokens = prepared.tokens
            accepted = prepared.position
        } else {
            tokens = maximum(targetTokens.asType(.int32), MLXArray(Int32(0)))
            if width == 1 {
                accepted = MLXArray([Int32(0)])
            } else {
                let k = width - 1
                let matches = draftTokens.asType(.int32) .== tokens[0..., 0 ..< k]
                if Self.firstMismatchEnabled, k <= Self.maximumChainedDraftTokens {
                    let table = Self.firstMismatchTables[k]
                    accepted = MLX.where(matches, table.k, table.indices).min(axis: 1).asType(.int32)
                } else {
                    accepted = cumprod(matches.asType(.int32), axis: 1).sum(axis: 1).asType(.int32)
                }
            }
        }
        let (mixed, residual) = mtp.forwardMixedAndResidual(
            hidden: targetHidden, nextTokenIds: tokens,
            embedTokens: target.model.embedTokens, cache: attendingCaches(state.caches),
            selectOutputRow: width > 1 ? accepted : nil, deferCopyQuery: cacheOnly)
        // A round that verifies a full 12-token context copy is very likely
        // followed by another copy round, whose first draft is the copy. Skip
        // the head GEMV over the draft tier then; `consumePrefold` scores
        // `mixed` if the prediction misses.
        if skipHead {
            Qwen4ExpFinalHCFused.discardCachedMixed(
                for: target.model.hyperConnectionMixer, hyper: targetHidden)
            state.prefold = Prefold(
                baseOffset: base, width: width, draft: nil, mixed: mixed, residual: residual,
                cacheOnly: cacheOnly)
            Qwen4ExpPrefoldHeadSkip.record(skipped: true)
            return (cacheOnly ? [] : [mixed, residual]) + state.caches.flatMap { $0.innerState() }
                + state.qwen4Sidecars
        }
        let captureGate = Self.draftWidthGate != nil
        let (draft, confidence) = draftToken(
            hidden: mixed, shortlist: nil, chained: true,
            maximumHostToken: state.maximumHostToken,
            recentHighTokens: state.recentHighTokens, requestState: state,
            captureConfidence: captureGate)
        // The second draft reads an estimate of the target's next residual.
        let chained =
            Qwen4ExpMTPNextState.estimate(
                window: targetHidden, row: accepted, headMixed: mixed,
                targetMixer: target.model.hyperConnectionMixer) ?? residual
        state.prefold = Prefold(baseOffset: base, width: width, draft: draft, residual: chained)
        if let confidence {
            state.prefold?.confidence = confidence
            return [draft, chained, confidence] + state.caches.flatMap { $0.innerState() }
                + state.qwen4Sidecars
        }
        return [draft, chained] + state.caches.flatMap { $0.innerState() } + state.qwen4Sidecars
    }

    /// The first draft step of a round that follows a finalized prefold: the
    /// committed rows and this carry's are in the head already, so the
    /// round's state is set as `prepareRound` plus the fold would have left
    /// it (a discard restores the same trusted pairs) and the folded
    /// proposal is returned. nil when the state does not match (the caller
    /// reverts the prefold and folds as usual).
    private func consumePrefold(
        tokens: MLXArray, hidden: MLXArray, state: RequestState
    ) -> (tokens: MLXArray, hidden: MLXArray)? {
        guard let prefold = state.prefold, let kept = prefold.keptRows,
            !state.roundInFlight, state.backlogTokens.isEmpty, state.backlogHidden.isEmpty,
            state.targetHiddenFrontier == nil,
            state.cacheOffset == prefold.baseOffset + kept,
            (prefold.committedTokens?.dim(1) ?? 0) == kept - 1
        else { return nil }
        state.prefold = nil
        state.roundBaseOffset = prefold.baseOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.roundSkippedColdInputCount = 0
        state.roundInFlight = true
        state.roundTrustedHidden = [prefold.committedHidden].compactMap { $0 } + [hidden]
        state.roundTrustedTokens = [prefold.committedTokens].compactMap { $0 } + [tokens]
        state.targetHiddenFrontier = nil
        let draft: MLXArray
        if !state.roundCopy.isEmpty {
            draft = MLXArray([Int32(state.roundCopy[0])])
        } else if let folded = prefold.draft {
            draft = folded
        } else if let mixed = prefold.mixed {
            draft = draftToken(
                hidden: mixed, shortlist: nil, chained: true,
                maximumHostToken: state.maximumHostToken,
                recentHighTokens: state.recentHighTokens, requestState: state).token
            Qwen4ExpPrefoldHeadSkip.record(skipped: false)
        } else {
            preconditionFailure("Lightning MTP prefold holds no head input")
        }
        // The engine evaluates both roundRoots and the returned hidden. A
        // full copy consumes neither output, so pass the trusted carry through
        // the copy steps. A partial copy can still chain into a model step.
        let copyOnly = prefold.cacheOnly && state.copiesFullLongWindow
        if copyOnly, CBv2MTPGapReorder.enabled { state.heldPrefold = prefold }
        if copyOnly {
            state.roundRoots.append(draft)
        } else {
            state.roundRoots.append(contentsOf: [prefold.residual, draft])
        }
        // Even a short copy may have to submit a previously lazy residual.
        state.roundStepCopied = copyOnly || (!prefold.cacheOnly && !state.roundCopy.isEmpty)
        if Self.roundLog {
            state.roundLogTokens.append(tokens.reshaped([-1]))
            state.roundLogTokens.append(draft)
        }
        state.roundDraftSteps = 1
        state.roundFirstConfidence = state.roundCopy.isEmpty ? prefold.confidence : nil
        Qwen4ExpPrefoldInvocation.record(consumed: true)
        return (draft, copyOnly ? hidden : prefold.residual)
    }

    /// Undo a finalized prefold: the head drops the folded rows and the
    /// committed pairs return to the backlog, exactly the state an ordinary
    /// finalize leaves. A prefold still in its round is left to the round.
    func revertPrefold(_ state: RequestState) {
        settleDelayed(state)
        guard let prefold = state.prefold, prefold.keptRows != nil, !state.roundInFlight else {
            return
        }
        state.prefold = nil
        trim(state: state, to: prefold.baseOffset)
        if let tokens = prefold.committedTokens, let hidden = prefold.committedHidden {
            state.backlogTokens.append(tokens)
            state.backlogHidden.append(hidden)
        }
        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        Qwen4ExpPrefoldInvocation.record(consumed: false)
    }

    /// In a round that starts from the fold ahead, after the second draft
    /// step was submitted, the first proposal's probability under its scored
    /// rows (computed behind the previous verification) picks the window:
    /// below 0.6 one draft (the second proposal and its head row are
    /// dropped), else two: a head round never builds a third draft (`hi` is
    /// infinite). Copied rounds (no gate) keep their planned depth.
    /// `DARKBLOOM_QWEN4_MTP_WIDTH_GATE=0/off/false/no`: every round at its
    /// planned depth. Read once.
    static let draftWidthGate: (lo: Float, hi: Float)? = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_WIDTH_GATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let raw, ["0", "off", "false", "no"].contains(raw) { return nil }
        return (0.6, .infinity)
    }()

    /// `DARKBLOOM_QWEN4_MTP_BLIND_ROUND_CAP=0/off/false/no` disables. A head
    /// round whose first proposal has no probability to read (the request's
    /// first round, or the round after a copied window whose fold ahead
    /// skipped the head) used to draft the whole planned depth. The width
    /// gate keeps a third head draft only at `hi`; with nothing to read
    /// there, such a round now stops at two. Drafts only: the target
    /// verifies every one, so committed tokens are unchanged. Read once.
    static let blindRoundCap = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_BLIND_ROUND_CAP")

    public func narrowedDraftDepth(
        requestState: any CBv2MTPRequestState, drafted: Int, planned: Int
    ) -> Int? {
        if CBv2CopiedWide.widths.contains(planned + 1), let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight, state.singleRequestCopyDepth == planned,
            state.roundCopy.count < planned, drafted >= max(1, state.roundCopy.count)
        {
            return CBv2CopiedWide.widths.first { $0 >= 32 && $0 - 1 <= drafted }.map { $0 - 1 }
                ?? min(drafted, Self.qwen4MoEMaximumDraftTokens)
        }
        guard planned > 1, drafted == 1 || drafted == 2, let gate = Self.draftWidthGate,
            let state = requestState as? RequestState, !state.isReleased, state.roundInFlight,
            state.roundCopy.isEmpty, state.roundDraftSteps == drafted
        else { return nil }
        guard let confidence = state.roundFirstConfidence else {
            // Two drafts are built and no third yet: nothing to trim.
            return Self.blindRoundCap && drafted == 2 && planned > 2 ? 2 : nil
        }
        if drafted == 1 {
            guard Self.earlyWidthGateEnabled else { return nil }
            // Nonblocking probe: if the prefolded confidence is already ready
            // and below `gate.lo`, stop at 1 draft without building/discarding step 2.
            var ready = false
            guard _mlx_array_is_available(&ready, confidence.ctx) == 0, ready else { return nil }
            return confidence.item(Float.self) < gate.lo ? 1 : nil
        }
        // Already submitted: poll, so the GPU does not wait on a thread wake-up.
        CBv2ReadbackSpin.spinUntilAvailable([confidence])
        let p = confidence.item(Float.self)
        if p >= gate.hi, planned > 2 { return nil }
        if p >= gate.lo { return 2 }
        // One draft: the second step added one head row past the round's
        // valid history.
        let offset = state.roundValidHistoryOffset
        guard state.cacheOffset >= offset else { return 2 }
        trim(state: state, to: offset)
        state.roundDraftSteps = 1
        return 1
    }

    private func trim(state: RequestState, to offset: Int) {
        let rollback = state.cacheOffset - offset
        precondition(rollback >= 0, "Lightning MTP cache checkpoint moved forward")
        guard rollback > 0 else { return }
        for cache in state.caches {
            guard let layer = cache as? CBv2LayerCache else {
                preconditionFailure("Lightning MTP trim requires CBv2LayerCache")
            }
            let keys = layer.qwen4IndexKeys
            let positions = layer.qwen4IndexPositionIds
            for row in layer.rows {
                row.rollback(rollback)
                (row as? CBv2FullSequenceKV)?.directOffsetNeedsSync = false
            }
            layer.setRows(layer.rows)
            if offset > 0 {
                layer.qwen4IndexKeys = Qwen4ExpIndexCapacity.logicalTokens(
                    keys, length: offset)
                layer.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.logicalPositions(
                    positions, length: offset)
            }
        }
    }

    public func releaseRequestState(_ requestState: any CBv2MTPRequestState) {
        guard let state = requestState as? RequestState, !state.isReleased else {
            return
        }
        state.clearAll()
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPCopyPrefixPredicting {
    package func predictNextCopyVerifyWindow(
        requestState: any CBv2MTPRequestState,
        depth: Int
    ) -> [Int]? {
        predictCopyVerifyWindow(requestState: requestState, depth: depth, ahead: 1)
    }

    package func predictCopyVerifyWindow(
        requestState: any CBv2MTPRequestState,
        depth: Int,
        ahead: Int
    ) -> [Int]? {
        guard !Self.forceDoubleForward,
            let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight,
            state.copiesFullLongWindow,
            depth <= Self.qwen4MoEMaximumDraftTokens,
            state.singleRequestCopyDepth == depth,
            state.roundDraftSteps == depth,
            let copy = state.contextCopy,
            state.copyPrefixMissCooldown == 0 || copy.resumesCopy
        else { return nil }
        // Keep the adjacent window. If both windows hold, their paired
        // lead would prepare the first layers of a pair the wide verifier
        // cannot adopt. Only suppress that lookahead on a capable target.
        // The planner still checks the actual proposal and all constraints.
        if ahead >= 2, depth == 3, state.wideCopyReady(ahead: 2),
            !Self.seamForbids(copy, ahead: 8, width: 32),
            target.cbv2ServesWideVerify(width: 32, position: copy.count + 7)
        {
            return nil
        }
        // The pair in flight already reaches the seam: the window after it
        // would never be adopted (sleepdefic1t's rule).
        if Self.wideSeamVeto, ahead >= 2, depth == 3, state.copySpansBroken == 0,
            let left = copy.seamRemaining(), left >= 0, left < 2 * (1 + depth)
        {
            return nil
        }
        return copy.predictNextLongCopyWindow(
            currentDrafts: state.roundCopy, depth: depth, ahead: ahead)
    }

    package func roundCopiedHostDrafts(
        requestState: any CBv2MTPRequestState,
        depth: Int
    ) -> [Int]? {
        guard !Self.forceDoubleForward,
            let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight,
            depth > 0,
            state.roundDraftSteps == depth,
            state.roundCopy.count >= depth
        else { return nil }
        return Array(state.roundCopy.prefix(depth))
    }

    package func recordCopyPrefixOutcome(
        requestState: any CBv2MTPRequestState,
        hit: Bool
    ) {
        guard let state = requestState as? RequestState, !state.isReleased else { return }
        state.copyPrefixMissCooldown = hit ? 0 : 1
        if !hit, !state.copyBreakCounted {
            // Every draft was accepted but the predicted bonus token was not
            // the target's: that window did not hold either.
            state.copyWindowsHeld = max(0, state.copyWindowsHeld - 1)
            state.copyWindowsBroken += 1
            if state.copySpansBroken == 1 {
                state.firstSpanBursts = state.postBreakBurstsCompleted
            }
            state.copySpansBroken += 1
            state.postBreakCleanWindows = 0
            state.postBreakWideBurst = 0
            state.copyBreakCounted = true
        }
    }

    package func releaseCopyPrefixHold(requestState: any CBv2MTPRequestState) {
        guard let state = requestState as? RequestState, !state.isReleased else { return }
        state.copyPrefixMissCooldown = 0
    }

    package func copyPairingArmed(requestState: any CBv2MTPRequestState) -> Bool {
        guard let state = requestState as? RequestState, !state.isReleased else { return false }
        return state.pairingArmed
    }

    package func copyPairingArmsNext(requestState: any CBv2MTPRequestState) -> Bool {
        guard Qwen4ExpCopyPrefix.adjacentLayers > 0,
            let state = requestState as? RequestState
        else { return false }
        if Self.pairArmStreak == 0 { return true }
        if Self.pairRate { return state.pairPays(ahead: 1) }
        let needed: Int = state.pairMisses == 0 ? Self.pairArmStreak : Self.pairRearmStreak
        return state.fullCopyStreak + 1 >= needed
    }

    package func recordCopyPairOutcome(
        requestState: any CBv2MTPRequestState,
        hit: Bool
    ) {
        guard let state = requestState as? RequestState, !state.isReleased, !hit else { return }
        state.pairMisses += 1
        state.fullCopyStreak = 0
        state.postBreakCleanWindows = 0
        state.postBreakWideBurst = 0
    }

    static let openingLead = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_OPENING_LEAD")
    static let wideLeadEarly: Bool = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_WIDE_LEAD_EARLY"] == "1"
    /// The next round's wide window, when the round in flight is a full copy
    /// and the record's gate passes on the counts finalize records if it holds.
    /// The counts are restored: nothing is written.
    package func predictWideLeadWindow(
        requestState: any CBv2MTPRequestState, width: Int, remaining: Int,
        stopTokens: Set<Int>
    ) -> [Int]? {
        guard Qwen4ExpCopyPrefix.wideLeadLayers > 0 else { return nil }
        guard CBv2CopiedWide.widths.contains(width), remaining >= width,
            !Self.forceDoubleForward,
            let state = requestState as? RequestState, !state.isReleased, state.roundInFlight,
            !state.wideLeadOutstanding,
            let depth = state.singleRequestCopyDepth, state.roundDraftSteps == depth,
            CBv2CopiedWide.widths.contains(depth + 1) || depth == Self.qwen4MoEMaximumDraftTokens,
            state.copiesFullLongWindow, !state.roundCopyTiny,
            let copy = state.contextCopy
        else { return nil }
        let shortfall = state.openingShortfall
        let projectedOpening = Self.openingLead && depth + 1 == CBv2CopiedWide.opening
            && width == 104 && state.roundCopy.count == depth
            && state.copyWindowsHeld == 0 && state.copiedTokensHeld == 0
            && state.copyWindowsBroken == 0 && state.copySpansBroken == 0
            && state.nonCopyRounds == 0 && copy.count == state.committedHostEnd
            && Qwen4ExpCopyPrefix.wideLeadLayers == 1 && Self.wideSeam
        // Apply exactly the held opening's credit, then restore it before returning.
        if projectedOpening { state.openingShortfall = 32 - (depth + 1) }
        defer { state.openingShortfall = shortfall }
        let saved = (
            state.copyWindowsHeld, state.copiedTokensHeld, state.fullCopyStreak,
            state.copyPrefixMissCooldown,
            state.postBreakCleanWindows, state.postBreakWideBurst, state.postBreakBurstsCompleted
        )
        state.copyWindowsHeld += 1
        state.copiedTokensHeld += depth
        state.fullCopyStreak += 1
        state.copyPrefixMissCooldown = max(0, state.copyPrefixMissCooldown - 1)
        if state.copySpansBroken > 0 {
            if CBv2CopiedWide.widths.contains(depth + 1) {
                state.postBreakWideBurst += (depth + 1) / 32
                if state.postBreakWideBurst >= Self.wideRearmBurst {
                    state.postBreakWideBurst = 0
                    state.postBreakBurstsCompleted += 1
                    state.postBreakCleanWindows = 0
                }
            } else {
                state.postBreakCleanWindows += 1
            }
        }
        // The seam rule: this round's drafts, the next carry and its drafts.
        let seamOpens =
            CBv2CopiedWide.widths.contains(width) && CBv2CopiedWide.widths.contains(depth + 1)
            && Self.wideSeamAdmits(state: state, copy: copy, ahead: depth + 1, width: width)
        let opens =
            (Self.wideWidthPays(state: state, width: width) || seamOpens
                || Self.seamContinues(state, copy, ahead: depth + 1, width: width))
            && state.copyPrefixMissCooldown == 0 && state.pairPays()
            && !Self.seamForbids(copy, ahead: depth + 1, width: width)
        // Below 48 held drafts `wideCopySpan` also needs the post-commit raw anchor match, which is
        // not known yet: no lead there (an unadopted lead ends leads for the request).
        let early = state.copySpansBroken == 0 && state.copiedTokensHeld < 48
            && !Self.wideLeadEarly && !projectedOpening
        (
            state.copyWindowsHeld, state.copiedTokensHeld, state.fullCopyStreak,
            state.copyPrefixMissCooldown,
            state.postBreakCleanWindows, state.postBreakWideBurst, state.postBreakBurstsCompleted
        ) = saved
        guard opens, !early, let next = copy.wideContinuation(after: state.roundCopy, width: width),
            !next.contains(where: stopTokens.contains)
        else { return nil }
        if projectedOpening {
            // Validate the current drafts, the predicted bonus and the entire next
            // window against the same seam. Adoption still requires the real tokens.
            guard seamOpens, let source = copy.unambiguousOpening(
                minLength: Qwen4ExpMTPContextCopy.maximumMatch, lookahead: depth + width,
                margin: Self.wideSeamMargin),
                source.prefix(depth).elementsEqual(state.roundCopy, by: { Int($0) == $1 }),
                source.dropFirst(depth).elementsEqual(next, by: { Int($0) == $1 })
            else { return nil }
        }
        return next
    }

    package func noteWideLeadStaged(requestState: any CBv2MTPRequestState) {
        (requestState as? RequestState)?.wideLeadOutstanding = true
    }

    package func noteWideLeadAdopted(requestState: any CBv2MTPRequestState) {
        (requestState as? RequestState)?.wideLeadOutstanding = false
    }
}

/// Prompt histories folded into the head inside the prompt's step
/// (`primeObservedPromptHistory`). Witness only.
public enum Qwen4ExpPrimeAheadInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var rowCount = 0
    static func record(rows: Int) {
        lock.withLock {
            calls += 1
            rowCount += rows
        }
    }
    public static func snapshot() -> (calls: Int, rows: Int) {
        lock.withLock { (calls, rowCount) }
    }
}

/// Queued history views compacted (`historyMaintenanceTargets`). Witness only.
public enum Qwen4ExpHistoryCompaction {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var compactions = 0
    nonisolated(unsafe) private static var viewCount = 0
    static func record(views: Int) {
        lock.withLock {
            compactions += 1
            viewCount += views
        }
    }
    public static func snapshot() -> (compactions: Int, views: Int) {
        lock.withLock { (compactions, viewCount) }
    }
}

/// Cohort draft steps built as shared launches (`draftRowsStep`). Witness only.
public enum Qwen4ExpMTPCohortDraftInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var rowCount = 0
    static func record(rows: Int) {
        lock.withLock {
            calls += 1
            rowCount += rows
        }
    }
    public static func snapshot() -> (calls: Int, rows: Int) { lock.withLock { (calls, rowCount) } }
}

/// Prefold head skips on predicted copy rounds (`skipped`) and the misses
/// that scored the head at the next round's first step (`lateScored`).
/// Witness only.
public enum Qwen4ExpPrefoldHeadSkip {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var skipped = 0
    nonisolated(unsafe) private static var lateScored = 0
    static func record(skipped wasSkipped: Bool) {
        lock.withLock {
            if wasSkipped { skipped += 1 } else { lateScored += 1 }
        }
    }
    public static func snapshot() -> (skipped: Int, lateScored: Int) {
        lock.withLock { (skipped, lateScored) }
    }
}

/// Prefolded verify windows the next round consumed or reverted.
public enum Qwen4ExpPrefoldInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var consumed = 0
    nonisolated(unsafe) private static var reverted = 0

    static func record(consumed wasConsumed: Bool) {
        lock.withLock {
            if wasConsumed { consumed += 1 } else { reverted += 1 }
        }
    }

    public static func snapshot() -> (consumed: Int, reverted: Int) {
        lock.withLock { (consumed, reverted) }
    }
}

// Fused flat-contiguous MTP QSA (`Q/K RMSNorm+RoPE+KV write+sdpa_vector+Sigmoid`) for L=1..4 below budget 2048.
// Switch: `DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA=0|race|force`.
private enum Qwen4ExpMTPFullSeqSDPA {
  private enum Mode { case off, race, force }
  private static let mode: Mode = {
    let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
    return ["0", "false", "off", "no"].contains(r) ? .off : (r == "force" ? .force : .race)
  }()
  private struct Key: Hashable { let wt: DType; let outL: Int; let sel: Bool; let parts: Int }
  private static let lock = NSLock()
  nonisolated(unsafe) private static var active = false
  /// `sdpaSplitKernel`: threadgroups per head (0 = off) and the shortest
  /// history it runs on, both set at load. `DARKBLOOM_QWEN4_MTP_SDPA_SPLIT=0`
  /// keeps `sdpaKernel`; `2`/`4` pins the split; `force` skips the race.
  private static let splitMode: String = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_SDPA_SPLIT"]?
    .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
  nonisolated(unsafe) private static var splitParts = 0
  nonisolated(unsafe) private static var splitMinFrontier = Int.max
  nonisolated(unsafe) private static var splitSlot: Int32 = 0
  /// Arrival counters (two alternating slots of 4 rows x 16 heads) and the
  /// published per-SIMD-group states; every split launch takes both as
  /// mutable inputs, so MLX orders those launches one after another.
  nonisolated(unsafe) private static let splitCounters: MLXArray = { let z = MLXArray([UInt32](repeating: 0, count: 128)); eval(z); return z }()
  nonisolated(unsafe) private static let splitScratch: MLXArray = { let z = MLXArray.zeros([4 * 16 * 8_256], dtype: .float32); eval(z); return z }()
  nonisolated(unsafe) private static var checked = false
  nonisolated(unsafe) private static var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
  nonisolated(unsafe) private static let zeroI32: MLXArray = { let z = MLXArray([Int32(0)]); eval(z); return z }()

  static func syncOffset(_ c: any CBv2AttendingLayerCache) {
    if let lc = c as? CBv2LayerCache, lc.rows.count == 1, let f = lc.rows[0] as? CBv2FullSequenceKV, f.directOffsetNeedsSync {
      lc.setRows(lc.rows); f.directOffsetNeedsSync = false
    }
  }
  static func canPrime(_ a: Qwen4ExpAttention, positions: Int) -> Bool {
    positions < a.indexer.tokenBudget && lock.withLock({ active }) && okAttn(a)
  }
  private static func okAttn(_ a: Qwen4ExpAttention) -> Bool {
    Device.defaultDevice().deviceType == .gpu && a.attentionHeads == 16 && a.kvHeads == 2 && a.headDim == 256
      && a.ropeDims == 64 && a.rope is RoPE && a.qNorm.groupSize == nil && a.kNorm.groupSize == nil
      && a.qNorm.eps == a.kNorm.eps && a.qNorm.weight.shape == [256] && a.kNorm.weight.shape == [256]
      && a.qNorm.weight.dtype == a.kNorm.weight.dtype && [.bfloat16, .float32].contains(a.qNorm.weight.dtype)
  }
  private static func launch(
    _ xq: MLXArray, _ xk: MLXArray, _ xv: MLXArray, _ g: MLXArray, _ kb: MLXArray, _ vb: MLXArray,
    fr: Int, qL: Int, cap: Int, sel: MLXArray?, prev: MLXArray?, a: Qwen4ExpAttention, parts: Int? = nil
  ) -> (out: MLXArray, fence: MLXArray) {
    let chosen: Int = parts ?? lock.withLock { fr >= splitMinFrontier ? splitParts : 0 }
    let split = chosen == 2 || chosen == 4
    let hs = sel != nil, outL = hs ? 1 : qL, wt = a.qNorm.weight.dtype
    let k = Key(wt: wt, outL: outL, sel: hs, parts: split ? chosen : 0)
    let fn: MLXFast.MLXFastKernel.Launch = lock.withLock {
      if let hit = launches[k] { return hit }
      let b = split
        ? sdpaSplitKernel.prepare(
          template: [("T", DType.bfloat16), ("WT", wt), ("UNR", 2), ("HAS_SELECT", hs), ("SPLIT", chosen)],
          grid: (16_384, outL, 1), threadGroup: (1024 / chosen, 1, 1),
          outputShapes: [[1, outL, 4_096], [1]], outputDTypes: [.bfloat16, .int32])
        : sdpaKernel.prepare(
          template: [("T", DType.bfloat16), ("WT", wt), ("UNR", 2), ("RB", 3), ("HAS_SELECT", hs)],
          grid: (16_384, outL, 1), threadGroup: (1024, 1, 1),
          outputShapes: [[1, outL, 4_096], [1]], outputDTypes: [.bfloat16, .int32])
      if launches.count < 32 { launches[k] = b }; return b
    }
    let cs = Qwen4ExpRMSNormKernel.cachedScalar
    let common: [MLXArray] = [sel ?? zeroI32, prev ?? zeroI32, cs(a.scale), a.qNorm.weight, a.kNorm.weight,
                              cs(a.qNorm.eps), cs(log2(a.ropeBase))]
    let r: [MLXArray]
    if split {
      let slot: Int32 = lock.withLock { splitSlot ^= 1; return splitSlot }
      let meta = MLXArray([Int32(fr), Int32(qL), Int32(cap), slot])
      r = fn([xq, xk, xv, g, kb, vb, meta] + common + [splitCounters, splitScratch])
    } else {
      r = fn([xq, xk, xv, g, kb, vb, MLXArray([Int32(fr), Int32(qL), Int32(cap)])] + common)
    }
    return (r[0], r[1])
  }
  static func runLayer(
    _ layer: Qwen4ExpDecoderLayer, input: MLXArray, cache: any CBv2AttendingLayerCache,
    selectOutputRow: MLXArray?, skipIndexer: Bool
  ) -> (prepared: Qwen4ExpDecoderLayer.PreparedInput, branch: MLXArray)? {
    let L = input.dim(1)
    guard mode != .off, input.dtype == .bfloat16, lock.withLock({ active }),
      input.ndim == 3, input.dim(0) == 1, (1 ... 4).contains(L),
      let a = layer.selfAttn, okAttn(a), let lc = cache as? CBv2LayerCache, lc.rows.count == 1,
      let row = lc.rows[0] as? CBv2FullSequenceKV, row.absoluteOffset + L <= a.indexer.tokenBudget
    else { return nil }
    if let s = selectOutputRow, !(s.dtype == .int32 && s.ndim == 1 && s.dim(0) == 1) { return nil }
    let keyOnly: Linear? = skipIndexer ? nil : (
      Qwen4ExpDenseIndexKeyOnly.isEnabled && a.indexer.kvHeads == 1 && Qwen4ExpIndexCapacity.isEnabled()
        ? a.indexer.denseKeyOnlyLinear() : nil)
    if !skipIndexer && keyOnly == nil { return nil }
    guard let d = row.prepareDirectWrite(count: L, dtype: .bfloat16) else { return nil }
    let (xm, xh, xi) = Qwen4ExpDecodeProfile.stage3("attn_hc") { layer.attnHyperConnection(input) }
    let bs: [Linear] = keyOnly.map { [a.qProj, a.kProj, a.vProj, $0] } ?? [a.qProj, a.kProj, a.vProj]
    let proj: [MLXArray]
    if let p = (keyOnly != nil && L >= 3 && a.tileProjectionFold ? Qwen4ExpLocalTileFold.project(xm, bs, tile: true) : nil)
      ?? Qwen4ExpQSAProjectionFold.project(xm, bs, tile: a.tileProjectionFold)
    { proj = p } else {
      var tmp = [MLXArray](); tmp.reserveCapacity(bs.count)
      for lin in bs { tmp.append(lin(xm)) }
      proj = tmp
    }
    if keyOnly != nil {
      let fr = d.frontier
      if lc.qwen4IndexKeys == nil { _ = CBv2Qwen4IndexerBind.restore(lc, from: row) }
      if CBv2Qwen4IndexerFrontier.covers(fr, count: lc.qwen4IndexTokenCount, keys: lc.qwen4IndexKeys, positions: lc.qwen4IndexPositionIds),
        fr == 0 || ((lc.qwen4IndexKeys?.dim(1) ?? 0) >= fr && (lc.qwen4IndexPositionIds?.dim(-1) ?? 0) >= fr)
      {
        let pos = Qwen4ExpTextPositions.indexerPositions(positionIds: nil, textPositions: nil, offset: fr, length: L)
        let al = lc.qwen4IndexPositionIds.map { Qwen4ExpIndexCapacity.alignPositionRanks(stored: $0, rows: pos) }
        lc.qwen4IndexKeys = Qwen4ExpIndexCapacity.appendTokens(buffer: fr == 0 ? nil : lc.qwen4IndexKeys, offset: fr, rows: proj[3])
        lc.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.appendPositions(buffer: fr == 0 ? nil : al?.stored, offset: fr, rows: al?.rows ?? pos)
        lc.qwen4IndexTokenCount = fr + L; CBv2Qwen4IndexerBind.harvest(lc, into: row)
      } else { lc.clearQwen4IndexerState() }
    }
    let qs = proj[0].reshaped(1, L, 16, 512).split(parts: 2, axis: -1)
    let r = launch(qs[0], proj[1].reshaped(1, L, 2, 256), proj[2].reshaped(1, L, 2, 256), qs[1],
                   d.keys, d.values, fr: d.frontier, qL: L, cap: d.capacity, sel: selectOutputRow, prev: d.prev, a: a)
    row.commitDirectWrite(count: L, fence: r.fence)
    return (.init(mixer: (xh, xm, xi), projection: nil), Qwen4ExpAffineQMM.apply(a.oProj, r.out, tile: a.tileOutProjection ? true : nil))
  }

  @discardableResult
  static func preCheck(_ a: Qwen4ExpAttention?) -> Bool {
    guard mode != .off, let a, okAttn(a) else { return false }
    if lock.withLock({ checked }) { return lock.withLock { active } }
    func eq(_ x: MLXArray, _ y: MLXArray) -> Bool { eval(x, y); return all(x.view(dtype: .uint16) .== y.view(dtype: .uint16)).item(Bool.self) }
    func rnd(_ sh: [Int], _ s: UInt64, _ sc: Float = 0.6) -> MLXArray { (MLXRandom.normal(sh, key: MLXRandom.key(s)) * sc).asType(.bfloat16) }
    var ok = true, failTag = ""
    for (p, (fr, qL, si)) in [(0, 1, nil), (17, 1, nil), (65, 4, nil), (65, 4, 2 as Int?)].enumerated() where ok {
      let cap = max(128, fr + qL + 16), s = UInt64(0x4D53_4400 + p * 8)
      let qP = rnd([1, qL, 8_192], s), kR = rnd([1, qL, 2, 256], s + 1), vR = rnd([1, qL, 2, 256], s + 2)
      let kH = rnd([1, 2, max(1, fr), 256], s + 3, 0.4), vH = rnd([1, 2, max(1, fr), 256], s + 4, 0.4)
      let selA = si.map { MLXArray([Int32($0)]) }, qs = qP.reshaped(1, qL, 16, 512).split(parts: 2, axis: -1)
      guard let qk = Qwen4ExpQSAQKKernel.apply(q: qs[0], k: kR, qWeight: a.qNorm.weight, kWeight: a.kNorm.weight,
        eps: a.qNorm.eps, offsets: MLXArray([Int32(fr)]), rotaryDim: 64, base: a.ropeBase) else { ok = false; failTag = "p\(p) qk=nil"; break }
      let vT = vR.transposed(0, 2, 1, 3)
      let sd = MLXFast.scaledDotProductAttention(
        queries: qk.queries, keys: fr > 0 ? concatenated([kH, qk.keys], axis: 2) : qk.keys,
        values: fr > 0 ? concatenated([vH, vT], axis: 2) : vT, scale: a.scale, mask: qL == 1 ? .none : .causal)
      let refG = Qwen35DecodeFusions.sigmoidGate(sd.transposed(0, 2, 1, 3), qs[1]).reshaped(1, qL, 4_096)
      let kb = MLXArray(Data(count: 2 * cap * 256 * 2), [1, 2, cap, 256], dtype: .bfloat16)
      let vb = MLXArray(Data(count: 2 * cap * 256 * 2), [1, 2, cap, 256], dtype: .bfloat16)
      if fr > 0 { kb[.ellipsis, 0 ..< fr, 0...] = kH; vb[.ellipsis, 0 ..< fr, 0...] = vH }
      eval(kb, vb)
      let c = launch(qs[0], kR, vR, qs[1], kb, vb, fr: fr, qL: qL, cap: cap, sel: selA, prev: nil, a: a)
      eval(c.out, c.fence)
      let oOk = eq(selA.map { take(refG, $0, axis: 1) } ?? refG, c.out)
      let kOk = eq(qk.keys, kb[.ellipsis, fr ..< (fr + qL), 0...])
      let vOk = eq(vT, vb[.ellipsis, fr ..< (fr + qL), 0...])
      ok = oOk && kOk && vOk
      if !ok { failTag = "p\(p)(fr=\(fr),qL=\(qL),o=\(oOk),k=\(kOk),v=\(vOk))" }
    }
    var won = false
    if ok {
      if mode == .force { won = true } else {
        let fr = 512, cap = 528, kb = rnd([1, 2, cap, 256], 0x4D53_4500, 0.4), vb = rnd([1, 2, cap, 256], 0x4D53_4501, 0.4)
        let kS = kb + MLXArray(0, dtype: .bfloat16), vS = vb + MLXArray(0, dtype: .bfloat16), offA = MLXArray([Int32(fr)])
        var qs = [MLXArray](), ks = [MLXArray](), vs = [MLXArray]()
        for i in 0 ..< 3 {
          qs.append(rnd([1, 1, 8_192], UInt64(0x4D53_4510 + i), 1)); ks.append(rnd([1, 1, 2, 256], UInt64(0x4D53_4520 + i), 1)); vs.append(rnd([1, 1, 2, 256], UInt64(0x4D53_4530 + i), 1))
        }
        eval([kb, vb, kS, vS, offA] + qs + ks + vs)
        won = (try? Qwen4ExpKernelChoice.preferAlternative("mtp fullseq direct sdpa W=1", outputs: 1) { alt, i in
          let sp = qs[i].reshaped(1, 1, 16, 512).split(parts: 2, axis: -1)
          if alt { return [launch(sp[0], ks[i], vs[i], sp[1], kb, vb, fr: fr, qL: 1, cap: cap, sel: nil, prev: nil, a: a).out] }
          let qk = Qwen4ExpQSAQKKernel.apply(q: sp[0], k: ks[i], qWeight: a.qNorm.weight, kWeight: a.kNorm.weight, eps: a.qNorm.eps, offsets: offA, rotaryDim: 64, base: a.ropeBase)!
          kS[.ellipsis, fr ..< (fr + 1), 0...] = qk.keys; vS[.ellipsis, fr ..< (fr + 1), 0...] = vs[i].transposed(0, 2, 1, 3)
          let sd = MLXFast.scaledDotProductAttention(queries: qk.queries, keys: kS[.ellipsis, 0 ..< (fr + 1), 0...], values: vS[.ellipsis, 0 ..< (fr + 1), 0...], scale: a.scale, mask: .none)
          return [Qwen35DecodeFusions.sigmoidGate(sd.transposed(0, 2, 1, 3), sp[1]).reshaped(1, 1, 4_096)]
        }) ?? false
      }
    }
    lock.withLock { checked = true; active = ok && won }
    FileHandle.standardError.write(Data("[qwen4-mtp-fullseq-sdpa] load-time self-check: \(ok ? "ok (active=\(won))" : "mismatched \(failTag) (off)")\n".utf8))
    if ok && won { preCheckSplit(a) }
    return ok
  }

  /// Bit-checks `sdpaSplitKernel` (2 and 4 threadgroups per head) against
  /// `sdpaKernel` on the same caches: outputs, fences and whole K/V buffers.
  /// Then races it on a 1,536-key history (on from there), then 1,024 and
  /// 512 keys (each win lowers the shortest history it runs on).
  private static func preCheckSplit(_ a: Qwen4ExpAttention) {
    guard !["0", "false", "off", "no"].contains(splitMode) else { return }
    func rnd(_ sh: [Int], _ s: UInt64, _ sc: Float = 0.6) -> MLXArray { (MLXRandom.normal(sh, key: MLXRandom.key(s)) * sc).asType(.bfloat16) }
    func same(_ x: MLXArray, _ y: MLXArray) -> Bool {
      eval(x, y); return x.shape == y.shape && all(x.view(dtype: .uint16) .== y.view(dtype: .uint16)).item(Bool.self)
    }
    let probes: [(Int, Int, Int?, Float)] = [
      (0, 1, nil, 0.6), (17, 1, nil, 0.6), (31, 2, nil, 1e-30), (33, 3, 1, 30), (65, 4, nil, 0.6), (65, 4, 2, 0.6),
      (511, 1, nil, 0.05), (1_023, 4, 3, 0.6), (1_500, 1, nil, 4), (2_043, 4, nil, 0.6),
    ]
    var verified: [Int] = []
    var failTag = ""
    for parts in [4, 2] {
      var ok = true
      for (p, (fr, qL, si, sc)) in probes.enumerated() where ok {
        let cap = max(128, fr + qL + 16), s = UInt64(0x4D53_5300 + p * 8 + parts)
        let qP = rnd([1, qL, 8_192], s, sc), kR = rnd([1, qL, 2, 256], s + 1, sc), vR = rnd([1, qL, 2, 256], s + 2, sc)
        let hist = rnd([1, 2, cap, 256], s + 3, 0.4), histV = rnd([1, 2, cap, 256], s + 4, 0.4)
        let selA = si.map { MLXArray([Int32($0)]) }, qs = qP.reshaped(1, qL, 16, 512).split(parts: 2, axis: -1)
        let kb1 = hist + MLXArray(0, dtype: .bfloat16), vb1 = histV + MLXArray(0, dtype: .bfloat16)
        let kb2 = hist + MLXArray(0, dtype: .bfloat16), vb2 = histV + MLXArray(0, dtype: .bfloat16)
        eval(kb1, vb1, kb2, vb2)
        let r = launch(qs[0], kR, vR, qs[1], kb1, vb1, fr: fr, qL: qL, cap: cap, sel: selA, prev: nil, a: a, parts: 0)
        eval(r.out, r.fence)
        let matched = try? withError { error -> Bool in
          let c = launch(qs[0], kR, vR, qs[1], kb2, vb2, fr: fr, qL: qL, cap: cap, sel: selA, prev: nil, a: a, parts: parts)
          try error.check()
          try checkedEval([c.out, c.fence, kb2, vb2])
          return same(r.out, c.out) && same(r.fence, c.fence) && same(kb1, kb2) && same(vb1, vb2)
        }
        ok = matched ?? false
        if !ok { failTag += " split\(parts) p\(p)(fr=\(fr),qL=\(qL))" }
      }
      if ok { verified.append(parts) }
    }
    var chosen = 0, minFrontier = Int.max
    if let pinned = Int(splitMode), verified.contains(pinned) {
      chosen = pinned; minFrontier = 0
    } else if !verified.isEmpty {
      func race(_ parts: Int, frontier fr: Int) -> Bool {
        if splitMode == "force" { return true }
        let cap = fr + 16, kb = rnd([1, 2, cap, 256], 0x4D53_5500 + UInt64(fr), 0.4), vb = rnd([1, 2, cap, 256], 0x4D53_5501 + UInt64(fr), 0.4)
        var qs = [MLXArray](), ks = [MLXArray](), vs = [MLXArray]()
        for i in 0 ..< 3 {
          qs.append(rnd([1, 1, 8_192], UInt64(0x4D53_5510 + i), 1)); ks.append(rnd([1, 1, 2, 256], UInt64(0x4D53_5520 + i), 1)); vs.append(rnd([1, 1, 2, 256], UInt64(0x4D53_5530 + i), 1))
        }
        eval([kb, vb] + qs + ks + vs)
        return (try? Qwen4ExpKernelChoice.preferAlternative(
          "mtp fullseq sdpa split\(parts) W=1 fr=\(fr)", outputs: 1, cutoff: 0.99
        ) { alt, i in
          let sp = qs[i].reshaped(1, 1, 16, 512).split(parts: 2, axis: -1)
          return [launch(sp[0], ks[i], vs[i], sp[1], kb, vb, fr: fr, qL: 1, cap: cap, sel: nil, prev: nil, a: a, parts: alt ? parts : 0).out]
        }) ?? false
      }
      for parts in verified where race(parts, frontier: 1_536) {
        chosen = parts
        minFrontier = !race(parts, frontier: 1_024) ? 1_536 : (race(parts, frontier: 512) ? 0 : 1_024)
        break
      }
    }
    lock.withLock { splitParts = chosen; splitMinFrontier = minFrontier }
    let exact: String = verified.map { "split\($0)" }.joined(separator: ",")
    let pick: String = chosen == 0 ? "kept sdpaKernel" : "split\(chosen) selected for histories >= \(minFrontier)"
    let state: String = verified.isEmpty ? "mismatched\(failTag) (off)" : "bit-exact \(exact); \(pick)"
    FileHandle.standardError.write(Data("[qwen4-mtp-sdpa-split] load-time self-check: \(state)\n".utf8))
  }

  private static let sdpaHeader = """
struct MTPFSSig {
  template <typename U> U operator()(U x) thread { auto y = 1/(1+metal::precise::exp(metal::abs(x))); return x<0?y:1-y; }
};
template <typename T> inline void fs_u8(uint4 p, thread float* o) {
  ushort2 a=as_type<ushort2>(p.x),b=as_type<ushort2>(p.y),c=as_type<ushort2>(p.z),d=as_type<ushort2>(p.w);
  o[0]=float(as_type<T>(a.x)); o[1]=float(as_type<T>(a.y)); o[2]=float(as_type<T>(b.x)); o[3]=float(as_type<T>(b.y));
  o[4]=float(as_type<T>(c.x)); o[5]=float(as_type<T>(c.y)); o[6]=float(as_type<T>(d.x)); o[7]=float(as_type<T>(d.y));
}
template <typename T> inline void fs_c8(device T* d, const device T* s, int64_t b, int64_t st) {
  uint4 p;
  p.x=as_type<uint>(ushort2(as_type<ushort>(s[b]),as_type<ushort>(s[b+st])));
  p.y=as_type<uint>(ushort2(as_type<ushort>(s[b+2*st]),as_type<ushort>(s[b+3*st])));
  p.z=as_type<uint>(ushort2(as_type<ushort>(s[b+4*st]),as_type<ushort>(s[b+5*st])));
  p.w=as_type<uint>(ushort2(as_type<ushort>(s[b+6*st]),as_type<ushort>(s[b+7*st])));
  *((device uint4*)d)=p;
}
inline float fs_d8(const thread float* a, const thread float* b) {
  float s=0; _Pragma("clang loop unroll(full)") for(int j=0;j<8;++j) s+=a[j]*b[j]; return simd_sum(s);
}
inline void fs_upd(float sc, const thread float* v, thread float& ms, thread float& se, thread float* o) {
  float nm=max(ms,sc), f=metal::fast::exp(ms-nm), e=metal::fast::exp(sc-nm);
  ms=nm; se=se*f+e; _Pragma("clang loop unroll(full)") for(int j=0;j<8;++j) o[j]=o[j]*f+e*v[j];
}
""" + "\n"

  private static let sdpaKernel = MLXFast.metalKernel(
    name: "qwen4_mtp_fullseq_direct_sdpa",
    inputNames: ["xq","xk","xv","gate","k_buf","v_buf","meta","sel_row","previous","scale","wq","wk","eps","log_base"],
    outputNames: ["out","fence"],
    source: """
constexpr int BN=32, BDP=33, D=256, HQ=16, GQA=8, ROT=64, HALF=32;
threadgroup float outputs[RB][BN*BDP], max_s[BN], sum_s[BN];
alignas(16) threadgroup T qrow[D], krow[4][D];
const int qh=int(threadgroup_position_in_grid.x), gy=int(threadgroup_position_in_grid.y);
const int qs=HAS_SELECT?int(sel_row[0]):gy, os=HAS_SELECT?0:gy;
const uint lin=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup, lid=thread_index_in_simdgroup;
const int fr=meta[0], qL=meta[1], cap=meta[2], kvh=qh/GQA, d0=int(lid)*8, jl=int(lid&7u);
if (int(sg)<=qL) {
  const bool isq=(sg==0); const int l=isq?qs:(int(sg)-1);
  const int64_t base=isq?int64_t(l)*xq_strides[1]+int64_t(qh)*xq_strides[2]:int64_t(l)*xk_strides[1]+int64_t(kvh)*xk_strides[2];
  const int64_t step=isq?xq_strides[3]:xk_strides[3];
  const float pos=float(l+fr); float ct[4], st[4], vals[8], wvs[8], tot=0;
  for (int i2=0;i2<4;++i2) { float th=pos*metal::precise::exp2(-(float(int(lid)*4+i2)/32.0f)*log_base[0]); ct[i2]=metal::fast::cos(th); st[i2]=metal::fast::sin(th); }
  for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) { int idx=blk*128+int(lid)*4+i2; wvs[blk*4+i2]=float(isq?wq[idx]:wk[idx]); }
  {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) { int idx=blk*128+int(lid)*4+i2; float v0=float(isq?xq[base+idx*step]:xk[base+idx*step]); vals[blk*4+i2]=v0; tot=(v0*v0)+tot; }
    tot=0.0f+tot;
  }
  tot=simd_sum(tot); T nrm[8], pt[4];
  {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float inv=metal::precise::rsqrt(tot*(1.0f/256.0f)+eps[0]);
    for (int e=0;e<8;++e) nrm[e]=static_cast<T>((vals[e]*inv)*(1.0f+wvs[e]));
  }
  threadgroup T* row=isq?qrow:krow[sg-1];
  for (int i2=0;i2<4;++i2) pt[i2]=as_type<T>(simd_shuffle_down(as_type<ushort>(nrm[i2]),ushort(8)));
  for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) {
    int d=blk*128+int(lid)*4+i2;
    if (d>=ROT) row[d]=nrm[blk*4+i2];
    else if (d<HALF) { float x1=float(nrm[i2]), x2=float(pt[i2]); row[d]=static_cast<T>(x1*ct[i2]-x2*st[i2]); row[d+HALF]=static_cast<T>(x1*st[i2]+x2*ct[i2]); }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (gy==0 && (qh%GQA)==0) {
  int64_t vs1=xv_strides[1], vs2=xv_strides[2], vs3=xv_strides[3];
  for (int vi=int(lin);vi<qL*32;vi+=1024) {
    int vd=vi&31, wt=vi>>5; size_t dst=(size_t(kvh)*size_t(cap)+size_t(fr+wt))*D+size_t(vd)*8;
    *((device uint4*)(k_buf+dst))=*((const threadgroup uint4*)(&krow[wt][vd*8]));
    fs_c8<T>(v_buf+dst,xv,int64_t(wt)*vs1+int64_t(kvh)*vs2+int64_t(vd*8)*vs3,vs3);
  }
  if (qh==0 && lin==0) fence[0]=previous[0]+1;
}
float qv[8], o[8], kv[8], vv[8], qsc=scale[0], ms=-metal::numeric_limits<float>::max(), se=0;
_Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { qv[j]=qsc*float(qrow[d0+j]); o[j]=0; }
const device T* kb=k_buf+size_t(kvh)*size_t(cap)*D+size_t(d0);
const device T* vb=v_buf+size_t(kvh)*size_t(cap)*D+size_t(d0);
int i=int(sg);
for (;i+BN*(UNR-1)<fr;i+=BN*UNR) {
  uint4 kp[UNR], vp[UNR]; float sc[UNR];
  _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { size_t src=size_t(i+BN*u)*D; kp[u]=*((const device uint4*)(kb+src)); vp[u]=*((const device uint4*)(vb+src)); }
  _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { fs_u8<T>(kp[u],kv); sc[u]=fs_d8(qv,kv); }
  _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { fs_u8<T>(vp[u],vv); fs_upd(sc[u],vv,ms,se,o); }
}
for (;i<fr;i+=BN) { size_t src=size_t(i)*D; fs_u8<T>(*((const device uint4*)(kb+src)),kv); fs_u8<T>(*((const device uint4*)(vb+src)),vv); fs_upd(fs_d8(qv,kv),vv,ms,se,o); }
if (i<fr+qs+1) {
  int wt=i-fr; int64_t v0=int64_t(wt)*xv_strides[1]+int64_t(kvh)*xv_strides[2]+int64_t(d0)*xv_strides[3], vs=xv_strides[3];
  _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { kv[j]=float(krow[wt][d0+j]); vv[j]=float(xv[v0+int64_t(j)*vs]); }
  fs_upd(fs_d8(qv,kv),vv,ms,se,o);
}
const int od0=int(sg)*8; constexpr int ROUNDS=(8+RB-1)/RB; float x[8], fac=0, tsum=0;
_Pragma("clang loop unroll(full)") for (int r=0;r<ROUNDS;++r) {
  if (r>0) threadgroup_barrier(mem_flags::mem_threadgroup);
  if (r==0 && lid==0) { max_s[sg]=ms; sum_s[sg]=se; }
  _Pragma("clang loop unroll(full)") for (int b=0;b<RB;++b) { int f=r*RB+b; if (f<8) outputs[b][lid*BDP+sg]=o[f]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (r==0) { float m=max_s[lid], nm=simd_max(m); fac=metal::fast::exp(m-nm); tsum=simd_sum(sum_s[lid]*fac); }
  _Pragma("clang loop unroll(full)") for (int b=0;b<RB;++b) { int f=r*RB+b; if (f<8) x[f]=outputs[b][sg*BDP+lid]*fac; }
}
float acc=0; _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { float t=simd_sum(x[j]); acc=(jl==j)?t:acc; }
const float val=tsum==0.0f?acc:metal::precise::divide(acc,tsum);
if (lid<8) {
  T gv=gate[int64_t(qs)*gate_strides[1]+int64_t(qh)*gate_strides[2]+int64_t(od0+int(lid))*gate_strides[3]];
  MTPFSSig sig; out[(size_t(os)*size_t(HQ)+size_t(qh))*D+size_t(od0)+size_t(lid)]=static_cast<T>(val)*sig(gv);
}
""",
    header: sdpaHeader, ensureRowContiguous: false, mutableInputs: ["k_buf", "v_buf"])

  // `sdpaKernel` with each head's 32 SIMD groups spread over SPLIT
  // threadgroups (1024 / SPLIT threads each). SIMD group s of a head still
  // visits keys s, s + 32, ... in the same order with the same code, so its
  // (max, sum, o[8]) are those of `sdpaKernel`. Each threadgroup publishes
  // them; the head's last threadgroup to arrive (an arrival counter that it
  // clears) reads them back and merges them with `sdpaKernel`'s arithmetic on
  // the same lanes: reader (s, l) holds source SIMD group l's lane s, scaled
  // by l's factor, then `simd_sum` over lanes. The published values travel
  // through device-coherent memory, ordered by the counter's fences. Every value, order and
  // rounding is `sdpaKernel`'s, so the outputs and cache rows are bitwise
  // the same. No threadgroup waits for another.
  private static let sdpaSplitKernel = MLXFast.metalKernel(
    name: "qwen4_mtp_fullseq_direct_sdpa_split",
    inputNames: ["xq","xk","xv","gate","k_buf","v_buf","meta","sel_row","previous","scale","wq","wk","eps","log_base","counters","scratch"],
    outputNames: ["out","fence"],
    source: """
constexpr int BN=32, D=256, HQ=16, GQA=8, ROT=64, HALF=32, SGT=32/SPLIT, TPT=1024/SPLIT, CTR=4*HQ, SLOT=BN*BN*8+2*BN;
alignas(16) threadgroup T qrow[D], krow[4][D];
threadgroup uint arrival[1];
const int tgx=int(threadgroup_position_in_grid.x), qh=tgx/SPLIT, part=tgx%SPLIT, gy=int(threadgroup_position_in_grid.y);
const int qs=HAS_SELECT?int(sel_row[0]):gy, os=HAS_SELECT?0:gy;
const uint lin=thread_index_in_threadgroup, sgl=simdgroup_index_in_threadgroup, lid=thread_index_in_simdgroup;
const uint sg=uint(part)*uint(SGT)+sgl;
const int fr=meta[0], qL=meta[1], cap=meta[2], kvh=qh/GQA, d0=int(lid)*8, jl=int(lid&7u);
if (int(sgl)<=qL) {
  const bool isq=(sgl==0); const int l=isq?qs:(int(sgl)-1);
  const int64_t base=isq?int64_t(l)*xq_strides[1]+int64_t(qh)*xq_strides[2]:int64_t(l)*xk_strides[1]+int64_t(kvh)*xk_strides[2];
  const int64_t step=isq?xq_strides[3]:xk_strides[3];
  const float pos=float(l+fr); float ct[4], st[4], vals[8], wvs[8], tot=0;
  for (int i2=0;i2<4;++i2) { float th=pos*metal::precise::exp2(-(float(int(lid)*4+i2)/32.0f)*log_base[0]); ct[i2]=metal::fast::cos(th); st[i2]=metal::fast::sin(th); }
  for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) { int idx=blk*128+int(lid)*4+i2; wvs[blk*4+i2]=float(isq?wq[idx]:wk[idx]); }
  {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) { int idx=blk*128+int(lid)*4+i2; float v0=float(isq?xq[base+idx*step]:xk[base+idx*step]); vals[blk*4+i2]=v0; tot=(v0*v0)+tot; }
    tot=0.0f+tot;
  }
  tot=simd_sum(tot); T nrm[8], pt[4];
  {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float inv=metal::precise::rsqrt(tot*(1.0f/256.0f)+eps[0]);
    for (int e=0;e<8;++e) nrm[e]=static_cast<T>((vals[e]*inv)*(1.0f+wvs[e]));
  }
  threadgroup T* row=isq?qrow:krow[sgl-1];
  for (int i2=0;i2<4;++i2) pt[i2]=as_type<T>(simd_shuffle_down(as_type<ushort>(nrm[i2]),ushort(8)));
  for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) {
    int d=blk*128+int(lid)*4+i2;
    if (d>=ROT) row[d]=nrm[blk*4+i2];
    else if (d<HALF) { float x1=float(nrm[i2]), x2=float(pt[i2]); row[d]=static_cast<T>(x1*ct[i2]-x2*st[i2]); row[d+HALF]=static_cast<T>(x1*st[i2]+x2*ct[i2]); }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (gy==0 && (qh%GQA)==0 && part==0) {
  int64_t vs1=xv_strides[1], vs2=xv_strides[2], vs3=xv_strides[3];
  for (int vi=int(lin);vi<qL*32;vi+=TPT) {
    int vd=vi&31, wt=vi>>5; size_t dst=(size_t(kvh)*size_t(cap)+size_t(fr+wt))*D+size_t(vd)*8;
    *((device uint4*)(k_buf+dst))=*((const threadgroup uint4*)(&krow[wt][vd*8]));
    fs_c8<T>(v_buf+dst,xv,int64_t(wt)*vs1+int64_t(kvh)*vs2+int64_t(vd*8)*vs3,vs3);
  }
  if (qh==0 && lin==0) fence[0]=previous[0]+1;
}
float qv[8], o[8], kv[8], vv[8], qsc=scale[0], ms=-metal::numeric_limits<float>::max(), se=0;
_Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { qv[j]=qsc*float(qrow[d0+j]); o[j]=0; }
const device T* kb=k_buf+size_t(kvh)*size_t(cap)*D+size_t(d0);
const device T* vb=v_buf+size_t(kvh)*size_t(cap)*D+size_t(d0);
int i=int(sg);
for (;i+BN*(UNR-1)<fr;i+=BN*UNR) {
  uint4 kp[UNR], vp[UNR]; float sc[UNR];
  _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { size_t src=size_t(i+BN*u)*D; kp[u]=*((const device uint4*)(kb+src)); vp[u]=*((const device uint4*)(vb+src)); }
  _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { fs_u8<T>(kp[u],kv); sc[u]=fs_d8(qv,kv); }
  _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { fs_u8<T>(vp[u],vv); fs_upd(sc[u],vv,ms,se,o); }
}
for (;i<fr;i+=BN) { size_t src=size_t(i)*D; fs_u8<T>(*((const device uint4*)(kb+src)),kv); fs_u8<T>(*((const device uint4*)(vb+src)),vv); fs_upd(fs_d8(qv,kv),vv,ms,se,o); }
if (i<fr+qs+1) {
  int wt=i-fr; int64_t v0=int64_t(wt)*xv_strides[1]+int64_t(kvh)*xv_strides[2]+int64_t(d0)*xv_strides[3], vs=xv_strides[3];
  _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { kv[j]=float(krow[wt][d0+j]); vv[j]=float(xv[v0+int64_t(j)*vs]); }
  fs_upd(fs_d8(qv,kv),vv,ms,se,o);
}
coherent(device) device float4* slot=(coherent(device) device float4*)scratch+size_t(gy*HQ+qh)*size_t(SLOT/4);
slot[(size_t(sg)*BN+size_t(lid))*2]=float4(o[0],o[1],o[2],o[3]);
slot[(size_t(sg)*BN+size_t(lid))*2+1]=float4(o[4],o[5],o[6],o[7]);
coherent(device) device float* stat=(coherent(device) device float*)(slot+BN*BN*2);
if (lid==0) { stat[sg]=ms; stat[BN+sg]=se; }
const uint sl=uint(meta[3])&1u;
device atomic_uint* ctr=(device atomic_uint*)counters+sl*uint(CTR)+uint(gy*HQ+qh);
device atomic_uint* spare=(device atomic_uint*)counters+(1u-sl)*uint(CTR)+uint(gy*HQ+qh);
threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
if (lin==0) {
  atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
  arrival[0]=atomic_fetch_add_explicit(ctr,1u,memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
}
threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
if (arrival[0]!=uint(SPLIT-1)) return;
if (lin==0) { atomic_store_explicit(ctr,0u,memory_order_relaxed); atomic_store_explicit(spare,0u,memory_order_relaxed); }
const float m=stat[lid], s0=stat[BN+lid];
const float nm=simd_max(m), fac=metal::fast::exp(m-nm), tsum=simd_sum(s0*fac);
_Pragma("clang loop unroll(full)") for (int k=0;k<SPLIT;++k) {
  const int vsg=int(sgl)+k*SGT, od0=vsg*8;
  const float4 lo=slot[(size_t(lid)*BN+size_t(vsg))*2], hi=slot[(size_t(lid)*BN+size_t(vsg))*2+1];
  const float y[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
  float x[8];
  _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) x[j]=y[j]*fac;
  float acc=0; _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { float t=simd_sum(x[j]); acc=(jl==j)?t:acc; }
  const float val=tsum==0.0f?acc:metal::precise::divide(acc,tsum);
  if (lid<8) {
    T gv=gate[int64_t(qs)*gate_strides[1]+int64_t(qh)*gate_strides[2]+int64_t(od0+int(lid))*gate_strides[3]];
    MTPFSSig sig; out[(size_t(os)*size_t(HQ)+size_t(qh))*D+size_t(od0)+size_t(lid)]=static_cast<T>(val)*sig(gv);
  }
}
""",
    header: sdpaHeader, ensureRowContiguous: false,
    mutableInputs: ["k_buf", "v_buf", "counters", "scratch"])
}

// Targeted on-load in-memory affine requantization (`groupSize == 64` only) of
// the mutable inline MTP drafter body. Never calls `quantize(model:)`, never
// touches checkpoint files or target weights.
// `DARKBLOOM_QWEN4_MTP_COMPRESS=off|safe6|mix_o4_fce4|mix_hc4|all4`
enum Qwen4ExpMTPCompress {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_COMPRESS"
    static let groupSize = 64

    enum Profile: String {
        case off
        case safe6
        case mixO4FCE4 = "mix_o4_fce4"
        case mixHC4 = "mix_hc4"
        case all4

        var bits: (qkvIdx: Int, o: Int, fcE: Int, fcH: Int, hcUp: Int)? {
            switch self {
            case .off: return nil
            case .safe6: return (6, 6, 6, 6, 6)
            case .mixO4FCE4: return (6, 4, 4, 6, 6)
            case .mixHC4: return (6, 4, 4, 4, 4)
            case .all4: return (4, 4, 4, 4, 4)
            }
        }
    }

    static let selectedProfile: Profile = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "none", "off"].contains(raw) { return .off }
        if let profile = Profile(rawValue: raw) { return profile }
        return .mixO4FCE4
    }()

    private static func bytes(of q: QuantizedLinear) -> Int {
        q.weight.nbytes + q.scales.nbytes + (q.biases?.nbytes ?? 0)
    }

    private static func requantize(
        parent: Module, key: String, current: Linear, targetBits: Int
    ) -> (before: Int, after: Int)? {
        guard let q = current as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bias == nil, q.bits == 8, q.groupSize == groupSize,
            targetBits < q.bits, q.weight.ndim == 2, let biases = q.biases,
            q.scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        let width = q.weight.dim(1) * 32 / q.bits
        guard width > 0, width % groupSize == 0 else { return nil }
        let before = bytes(of: q)
        let dense = dequantized(
            q.weight, scales: q.scales, biases: biases,
            groupSize: q.groupSize, bits: q.bits, mode: .affine)
        let rq = quantized(dense, groupSize: groupSize, bits: targetBits, mode: .affine)
        guard let rb = rq.biases, rq.scales.dtype == .bfloat16, rb.dtype == .bfloat16 else {
            return nil
        }
        eval(rq.wq, rq.scales, rb)
        let replacement = QuantizedLinear(
            weight: rq.wq, bias: nil, scales: rq.scales, biases: rb,
            groupSize: groupSize, bits: targetBits, mode: .affine)
        do {
            try parent.update(
                modules: ModuleChildren.unflattened([(key, replacement)]), verify: .noUnusedKeys)
        } catch {
            FileHandle.standardError.write(
                Data("[qwen4-mtp-compress] skipped \(key): \(error)\n".utf8))
            return nil
        }
        return (before, bytes(of: replacement))
    }

    static let hcDownBitsOverride: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_HC_DOWN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["8", "off", "0", "false", "no"].contains(raw) { return 8 }
        return 6
    }()

    static func apply(to mtp: Qwen4ExpMTPModule, profile: Profile = selectedProfile) {
        guard let b = profile.bits, Device.defaultDevice().deviceType == .gpu else { return }
        let hcDown = hcDownBitsOverride
        var swapped = 0
        var beforeTotal = 0
        var afterTotal = 0
        func step(_ parent: Module, _ key: String, _ current: Linear, _ bits: Int) {
            if let r = requantize(parent: parent, key: key, current: current, targetBits: bits) {
                swapped += 1
                beforeTotal += r.before
                afterTotal += r.after
            }
        }
        step(mtp, "fc_embedding", mtp.fcEmbedding, b.fcE)
        step(mtp, "fc_hidden", mtp.fcHidden, b.fcH)
        step(mtp.hyperConnectionMixer, "input_mix_weight_up", mtp.hyperConnectionMixer.inputMixWeightUp, b.hcUp)
        step(mtp.hyperConnectionMixer, "input_mix_weight_down", mtp.hyperConnectionMixer.inputMixWeightDown, hcDown)
        for layer in mtp.layers {
            step(layer.attnHyperConnection, "input_mix_weight_up", layer.attnHyperConnection.inputMixWeightUp, b.hcUp)
            step(layer.attnHyperConnection, "input_mix_weight_down", layer.attnHyperConnection.inputMixWeightDown, hcDown)
            step(layer.mlpHyperConnection, "input_mix_weight_up", layer.mlpHyperConnection.inputMixWeightUp, b.hcUp)
            step(layer.mlpHyperConnection, "input_mix_weight_down", layer.mlpHyperConnection.inputMixWeightDown, hcDown)
            if let attn = layer.selfAttn {
                step(attn, "q_proj", attn.qProj, b.qkvIdx)
                step(attn, "k_proj", attn.kProj, b.qkvIdx)
                step(attn, "v_proj", attn.vProj, b.qkvIdx)
                step(attn.indexer, "index_qk_proj", attn.indexer.indexQKProj, b.qkvIdx)
                step(attn, "o_proj", attn.oProj, b.o)
            }
        }
        if swapped > 0 {
            Memory.clearCache()
        }
        FileHandle.standardError.write(Data(
            "[qwen4-mtp-compress] profile=\(profile.rawValue) swapped=\(swapped) bits=(qkvIdx=\(b.qkvIdx),o=\(b.o),fc=\(b.fcE)/\(b.fcH),hcUp=\(b.hcUp),hcDown=\(hcDown)) staticBytes=\(beforeTotal)->\(afterTotal) (saved=\(beforeTotal - afterTotal)B)\n".utf8))
    }
}
