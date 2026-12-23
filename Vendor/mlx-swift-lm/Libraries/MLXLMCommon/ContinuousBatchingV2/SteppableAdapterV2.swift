// SteppableAdapterV2.swift
//
// Bridges WS-F's model v2 branches into the engine's `CBv2SteppableModel`
// seam. Gemma 4 and GPT-OSS detect CBv2 layer caches through their existing
// `callAsFunction(_:cache:)` entry points (the caches conform to the legacy
// `KVCache` protocol with trapping legacy methods), so the adapter is a
// thin cast-and-forward: no model file changes, no mask construction, no
// padding — the v2 branch inside the model owns the dispatch.
//
// Cache construction stays with `model.newCacheV2(makeLayerCache:)` (the
// single entry point — GPT-OSS primes its sinks-activation probe there);
// wrap the result in a `CBv2LayerCacheBank` for the engine.

import Foundation
import MLX

/// `CBv2SteppableModel` over any `LanguageModel` whose forward path
/// understands `CBv2AttendingLayerCache` (Gemma 4, GPT-OSS, test fixtures).
public final class CBv2SteppableLanguageModelAdapter: CBv2SteppableModel,
    CBv2DecodeCommandBufferLimitsProviding
{

    private let model: any LanguageModel

    public init(_ model: any LanguageModel) {
        self.model = model
    }

    /// The wrapped model's decode command-buffer limits, if it declares any.
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        (model as? CBv2DecodeCommandBufferLimitsProviding)?.decodeCommandBufferLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        (model as? CBv2DecodeCommandBufferLimitsProviding)?.speculativeCommandBufferLimits
    }

    public var wideSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        (model as? CBv2DecodeCommandBufferLimitsProviding)?.wideSpeculativeCommandBufferLimits
    }

    public func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        precondition(
            !(model is any CBv2RecurrentLanguageModelForwardable),
            "CBv2 recurrent model requires explicit request-owned recurrent state")
        return model(tokens, cache: asKVCaches(caches))
    }

    private func asKVCaches(_ caches: [CBv2AttendingLayerCache]) -> [KVCache] {
        caches.map { cache -> KVCache in
            guard let kv = cache as? KVCache else {
                fatalError(
                    "CBv2 layer cache \(type(of: cache)) must conform to KVCache to drive "
                        + "\(type(of: model)) through callAsFunction(_:cache:)")
            }
            return kv
        }
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2CertifiedTokenModel {
    public var cbv2SupportsCertifiedTokens: Bool {
        (model as? any CBv2CertifiedTokenModel)?.cbv2SupportsCertifiedTokens ?? false
    }

    public var cbv2CertifiedVocabularySize: Int {
        (model as? any CBv2CertifiedTokenModel)?.cbv2CertifiedVocabularySize ?? 0
    }

    public func cbv2WarmCertifiedTokens() {
        (model as? any CBv2CertifiedTokenModel)?.cbv2WarmCertifiedTokens()
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2PositionAxisProviding {
    public var cbv2PositionAxisCount: Int? {
        (model as? any CBv2PositionAxisProviding)?.cbv2PositionAxisCount
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2CompleteCheckpointKVTypeProviding {
    public var cbv2CompleteCheckpointKVDTypes: [DType]? {
        (model as? any CBv2CompleteCheckpointKVTypeProviding)?.cbv2CompleteCheckpointKVDTypes
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2Qwen4CheckpointGeometryProviding {
    public var cbv2Qwen4CheckpointGeometries: [CBv2Qwen4CheckpointGeometry]? {
        guard let owner = model as? any CBv2Qwen4CheckpointGeometryProviding else { return [] }
        return owner.cbv2Qwen4CheckpointGeometries
    }
}
extension CBv2SteppableLanguageModelAdapter: CBv2PositionedSteppableModel {
    public var supportsPositionedForwarding: Bool {
        if model is any CBv2RecurrentLanguageModelForwardable {
            return model is any CBv2PositionedRecurrentLanguageModelForwardable
                && model is any CBv2PositionedRecurrentEmbeddingForwardable
        }
        return model is CBv2PositionedLanguageModelForwardable
            && model is CBv2PositionedEmbeddingForwardable
    }

    public func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        positionIds: MLXArray?
    ) -> MLXArray {
        guard let positioned = model as? CBv2PositionedLanguageModelForwardable else {
            preconditionFailure(
                "CBv2 positioned attention capability invariant violated after request validation")
        }
        return positioned.cbv2Forward(
            tokens, cache: asKVCaches(caches), positionIds: positionIds)
    }
}

// MARK: - Request-owned recurrent state

extension CBv2SteppableLanguageModelAdapter: CBv2RecurrentSteppableModel {
    public var cbv2Capabilities: CBv2ModelCapabilities {
        (model as? any CBv2ModelCapabilityProviding)?.cbv2Capabilities ?? .attentionOnly
    }

    public var recurrentStateSpec: CBv2RecurrentStateSpec? {
        (model as? any CBv2RecurrentLanguageModelForwardable)?.cbv2RecurrentStateSpec
    }

    public func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        guard let recurrent = model as? any CBv2RecurrentLanguageModelForwardable else {
            preconditionFailure(
                "CBv2 recurrent forward reached a model without recurrent-state support")
        }
        let kvCaches = asKVCaches(caches)
        guard let pool = standalonePromptSubmissionPool(tokens: tokens, caches: caches) else {
            return recurrent.cbv2Forward(tokens, caches: kvCaches, recurrentState: recurrentState)
        }
        // A whole-prompt forward outside any engine step (the teacher-forced
        // stepper's timed prompt): submit at every attention layer boundary,
        // as the engine does for its own prompt steps
        // (`withPromptLayerSubmission`), so the GPU runs the first layers
        // while the host builds the rest. Evaluation order only: the same
        // kernels on the same inputs, so every value keeps its bits.
        if Self.standalonePromptUnlimitedCBMegabytes {
            return GPU.withCommandBufferLimits(.init(operations: 50, megabytes: 1 << 20)) {
                CBv2LayerSubmission.withScope(
                    stride: 1,
                    mayEvaluate: { !pool.writeValidation.isFaulted },
                    ahead: Self.standalonePromptWritesAhead ? { pool.groups.values.map(\.writeFence) } : nil,
                    operations: Self.standalonePromptOperations,
                    firstOperations: Self.standalonePromptFirstOperations,
                    pace: Self.standalonePromptPace,
                    afterFailedSubmission: { Stream.gpu.synchronize() }
                ) {
                    let logits = recurrent.cbv2Forward(
                        tokens, caches: kvCaches, recurrentState: recurrentState)
                    if Self.standalonePromptTailInside {
                        CBv2LayerSubmission.modelBoundary(
                            [logits] + kvCaches.flatMap { $0.innerState() })
                    }
                    return logits
                }
            }
        }
        return CBv2LayerSubmission.withScope(
            stride: 1,
            mayEvaluate: { !pool.writeValidation.isFaulted },
            afterFailedSubmission: { Stream.gpu.synchronize() }
        ) {
            recurrent.cbv2Forward(tokens, caches: kvCaches, recurrentState: recurrentState)
        }
    }

    /// Prompt-width (more than `standalonePromptSubmissionMinimumTokens`
    /// positions) one-row forwards of a model that submits its prompt layers
    /// early, on plain paged layer caches, with no layer-submission scope
    /// already open: the pool whose write faults gate each submission. nil
    /// keeps whole-graph submission (decode steps, verify windows, engine
    /// steps, which open their own scope). `DARKBLOOM_CBV2_STANDALONE_PROMPT_SUBMIT=0`
    /// (also `false/no/off`, read once) keeps whole-graph submission.
    private func standalonePromptSubmissionPool(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache]
    ) -> PagedKVPool? {
        guard Self.standalonePromptSubmissionEnabled, tokens.ndim == 2, tokens.dim(0) == 1,
            tokens.dim(1) > Self.standalonePromptSubmissionMinimumTokens,
            cbv2SubmitsPromptLayersEarly, CBv2LayerSubmission.current == nil,
            let pool = (caches.first as? PagedLayerCache)?.pool,
            caches.allSatisfy({ cache in
                guard let paged = cache as? PagedLayerCache else { return false }
                return paged.pool === pool && paged.attentionMetadata == nil
                    && paged.attentionPacket == nil
            }),
            !pool.usesStepOwnedAttention, pool.nativeModelBinding == nil
        else { return nil }
        return pool
    }

    static let standalonePromptSubmissionMinimumTokens = 16

    static let standalonePromptSubmissionEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_STANDALONE_PROMPT_SUBMIT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_PREFILL_TAIL_INSIDE`: such a prompt also submits the layers behind its last attention boundary, the
    /// head and the cache writes here. The caller's evaluation has the default byte limit and cut them into 16 buffers, four
    /// times between launches that run side by side. Evaluation order only. Default on, `0`: as before. Read once.
    static let standalonePromptTailInside: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PREFILL_TAIL_INSIDE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_PREFILL_WRITES_AHEAD`: an attention layer's cache write is submitted at the next attention layer's boundary
    /// and runs beside that layer. The writes are one chain through the group's fence: left to the prompt's last submission, ten of
    /// them ran one after another between the launches of the final mixer and beside the head. The last layer's write stays there,
    /// so none runs later than before. Evaluation order only. Default on, `0`: as before. Read once.
    static let standalonePromptWritesAhead: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PREFILL_WRITES_AHEAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_PREFILL_CB_OPS`: operations a command buffer of such a prompt from its third submission on, the first two
    /// keep 50. It decides where inside a layer a buffer ends, so the best number belongs to the launches a layer has: measure
    /// again when one is added or removed. Evaluation order only. From `d1c74287-5120-4238-9659-1276a1e9d8ea` (Meganpark980320). `0` or anything above 50: 50 throughout. Read once.
    static let standalonePromptOperations: Int? = {
        let value = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PREFILL_CB_OPS"]
            .flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) } ?? 25
        return (1 ... 50).contains(value) ? value : nil
    }()

    /// `DARKBLOOM_QWEN4_PREFILL_FIRST_OPS`: operations a command buffer of such a prompt's first two submissions, so that the GPU
    /// starts while the host still encodes them (`977dcc56`). Evaluation order only. Default 8, `0`: 50 as before. Read once.
    static let standalonePromptFirstOperations: Int? = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PREFILL_FIRST_OPS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let value: Int = raw.flatMap { Int($0) } ?? 8
        return value > 0 ? value : nil
    }()

    /// Such a prompt submits every layer by itself, and behind each submission the host waits for the one n places before it
    /// (`CBv2LayerSubmission.pace`). The form of `977dcc56`'s PREFILL_PACE. Evaluation order only. Default 2.
    /// `DARKBLOOM_QWEN4_PROMPT_PACE=<n>`; `0`: a submission an attention layer behind the first three layers, no wait. Read once.
    static let standalonePromptPace: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PROMPT_PACE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return max(0, raw.flatMap { Int($0) } ?? 2)
    }()

    /// `DARKBLOOM_QWEN4_PREFILL_UNLIMITED_CB_MB`: remove the 50 MB input-byte
    /// command-buffer cut during qualifying standalone Qwen4 prompt forwards
    /// while keeping the 50-operation limit and per-layer submission stride 1.
    /// Unset/`1`: on; `0/off/false/no`: keep MLX's default byte limit. Read once.
    static let standalonePromptUnlimitedCBMegabytes: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PREFILL_UNLIMITED_CB_MB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
}

extension CBv2SteppableLanguageModelAdapter: CBv2PositionedRecurrentSteppableModel {
    public func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> MLXArray {
        guard let recurrent = model as? any CBv2PositionedRecurrentLanguageModelForwardable else {
            preconditionFailure(
                "CBv2 positioned recurrent capability invariant violated after request validation")
        }
        return recurrent.cbv2Forward(
            tokens, caches: asKVCaches(caches), recurrentState: recurrentState,
            positionIds: positionIds)
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2RecurrentPrefillSteppableModel {
    /// Recurrent prompt-output narrowing. Fail SAFE, not fatal: a model
    /// without the narrowing conformance reproduces the full positioned
    /// forward and the engine's own slicing, so this conformance can never
    /// change what a non-conforming model computes.
    public func recurrentPrefill(
        tokens: MLXArray,
        inputEmbeddings: MLXArray?,
        caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        if let prefillable = model as? any CBv2RecurrentLanguageModelPrefillForwardable {
            return prefillable.cbv2RecurrentPrefill(
                tokens, inputEmbedding: inputEmbeddings, cache: asKVCaches(caches),
                recurrentState: recurrentState, positionIds: positionIds,
                requirement: requirement)
        }
        let logits: MLXArray
        if let inputEmbeddings {
            guard let positioned = model as? any CBv2PositionedRecurrentEmbeddingForwardable
            else {
                preconditionFailure(
                    "CBv2 recurrent embedding prefill reached an unsupported model")
            }
            logits = positioned.embeddingForward(
                tokens, inputEmbedding: inputEmbeddings,  // non-nil in this branch
                cache: asKVCaches(caches),
                recurrentState: recurrentState, positionIds: positionIds)
        } else if let positioned = model
            as? any CBv2PositionedRecurrentLanguageModelForwardable
        {
            logits = positioned.cbv2Forward(
                tokens, caches: asKVCaches(caches), recurrentState: recurrentState,
                positionIds: positionIds)
        } else {
            // A model conforming only to the unpositioned recurrent protocol
            // keeps its pre-seam prefill path; explicit positions without
            // the positioned refinement were unreachable before the seam
            // and stay a programmer error.
            guard positionIds == nil,
                let recurrent = model as? any CBv2RecurrentLanguageModelForwardable
            else {
                preconditionFailure(
                    "CBv2 recurrent prefill reached an unsupported model")
            }
            logits = recurrent.cbv2Forward(
                tokens, caches: asKVCaches(caches), recurrentState: recurrentState)
        }
        switch requirement {
        case .evaluationOnly: return logits[0..., -1, 0 ..< 1]
        case .lastPositionLogits: return logits[0..., -1, 0...]
        }
    }
}

// MARK: - Prompt-output narrowing (prefill only)

/// Answered at RUNTIME like the multimodal/MTP capabilities: only models
/// conforming to `CBv2LanguageModelPrefillForwardable` (Gemma4TextModel) can
/// narrow their prompt output. Everything else keeps the full-logits
/// `forward` contract and is sliced by the engine, so this conformance can
/// never change what a non-conforming model computes.
extension CBv2SteppableLanguageModelAdapter: CBv2PackedPrefillSteppableModel {

    public var supportsPackedPrefill: Bool {
        guard cbv2Capabilities.supportsPackedPrefill else { return false }
        if let claim = (model as? CBv2LanguageModelPrefillForwardable)?
            .cbv2SupportsPackedPrefill
        {
            return claim
        }
        return (model as? CBv2RecurrentLanguageModelPrefillForwardable)?
            .cbv2SupportsPackedPrefill ?? false
    }

    public var supportsPackedMultimodalPrefill: Bool {
        (model as? CBv2LanguageModelPrefillForwardable)?
            .cbv2SupportsPackedMultimodalPrefill ?? false
    }

    public func prefill(
        tokens: MLXArray,
        inputEmbeddings: MLXArray?,
        caches: [CBv2AttendingLayerCache],
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        guard let prefillable = model as? CBv2LanguageModelPrefillForwardable else {
            // Fail SAFE, not fatal: reproduce `forward` + the engine's own
            // slicing. `EngineLoopV2.prefillOutput` only routes here after a
            // successful cast, so this is belt-and-braces for direct callers.
            let logits: MLXArray
            if let inputEmbeddings {
                logits = forward(
                    tokens: tokens, inputEmbeddings: inputEmbeddings, caches: caches)
            } else {
                logits = forward(tokens: tokens, caches: caches)
            }
            switch requirement {
            case .evaluationOnly: return logits[0..., -1, 0 ..< 1]
            case .lastPositionLogits: return logits[0..., -1, 0...]
            }
        }
        return prefillable.cbv2Prefill(
            tokens,
            inputEmbedding: inputEmbeddings,
            cache: asKVCaches(caches),
            requirement: requirement)
    }
}

// MARK: - Multimodal (vision prefill)

/// The adapter answers the multimodal capability at RUNTIME: it can wrap any
/// `LanguageModel`, and only models conforming to `CBv2EmbeddingForwardable`
/// (Gemma4TextModel) can prefill from spliced embeddings. Conformance alone
/// is structural, not capability — a Gemma4TextModel loaded from a TEXT-ONLY
/// config (`use_bidirectional_attention` nil/non-`vision`) can execute the
/// embedding forward but was never trained for the bidirectional span masks
/// CBv2 applies, so the capability check also consults the model-level
/// `supportsVisionSpanPrefill` flag (PR#63 review). Requests against
/// non-conforming models or unsupported configs are rejected at submit
/// (`CBv2MultimodalError.unsupportedModel`), so the trapping guards below
/// are unreachable in a correctly gated engine.
extension CBv2SteppableLanguageModelAdapter: CBv2MultimodalSteppableModel {
    public var causalPositionRequirement: CBv2CausalPositionRequirement {
        (model as? any CBv2CausalPositionRequirementProviding)?.cbv2CausalPositionRequirement
            ?? .requestOwned
    }

    public var supportsMultimodalPrefill: Bool {
        guard let model = model as? CBv2EmbeddingForwardable else { return false }
        return model.supportsVisionSpanPrefill || model.supportsCausalVisionPrefill
    }

    public func supportsMultimodalPrefill(attention: CBv2MultimodalAttention) -> Bool {
        guard let model = model as? CBv2EmbeddingForwardable else { return false }
        switch attention {
        case .bidirectionalSpans: return model.supportsVisionSpanPrefill
        case .causal: return model.supportsCausalVisionPrefill
        }
    }

    public func embedPromptTokens(_ tokens: MLXArray) -> MLXArray {
        guard let embeddable = model as? CBv2EmbeddingForwardable else {
            preconditionFailure(
                "CBv2 multimodal: \(type(of: model)) is not CBv2EmbeddingForwardable — submit gating failed"
            )
        }
        return embeddable.scaledInputEmbeddings(tokens)
    }

    public func forward(
        tokens: MLXArray, inputEmbeddings: MLXArray, caches: [CBv2AttendingLayerCache]
    ) -> MLXArray {
        guard let embeddable = model as? CBv2EmbeddingForwardable else {
            preconditionFailure(
                "CBv2 multimodal: \(type(of: model)) is not CBv2EmbeddingForwardable — submit gating failed"
            )
        }
        return embeddable.embeddingForward(
            tokens, inputEmbedding: inputEmbeddings, cache: asKVCaches(caches))
    }
}
extension CBv2SteppableLanguageModelAdapter: CBv2DeepstackMultimodalSteppableModel {
    public var deepstackLayerCount: Int {
        (model as? CBv2DeepstackEmbeddingForwardable)?.deepstackLayerCount ?? 0
    }

    public func forward(
        tokens: MLXArray,
        inputEmbeddings: MLXArray,
        deepstackEmbeddings: [MLXArray],
        caches: [CBv2AttendingLayerCache],
        positionIds: MLXArray?
    ) -> MLXArray {
        guard let deepstack = model as? CBv2DeepstackEmbeddingForwardable else {
            preconditionFailure(
                "CBv2 DeepStack forward reached a model without DeepStack support")
        }
        return deepstack.embeddingForward(
            tokens,
            inputEmbedding: inputEmbeddings,
            deepstackEmbeddings: deepstackEmbeddings,
            cache: asKVCaches(caches),
            positionIds: positionIds)
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2PositionedEmbeddingSteppableModel {
    public func forward(
        tokens: MLXArray,
        inputEmbeddings: MLXArray,
        caches: [CBv2AttendingLayerCache],
        positionIds: MLXArray?
    ) -> MLXArray {
        guard let positioned = model as? CBv2PositionedEmbeddingForwardable else {
            preconditionFailure(
                "CBv2 positioned embedding capability invariant violated after request validation")
        }
        return positioned.embeddingForward(
            tokens,
            inputEmbedding: inputEmbeddings,
            cache: asKVCaches(caches),
            positionIds: positionIds)
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2PositionedMultimodalSteppableModel {
    public func forward(
        tokens: MLXArray,
        inputEmbeddings: MLXArray,
        caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?
    ) -> MLXArray {
        guard let positioned = model as? any CBv2PositionedRecurrentEmbeddingForwardable else {
            preconditionFailure(
                "CBv2 positioned multimodal capability invariant violated after request validation")
        }
        return positioned.embeddingForward(
            tokens,
            inputEmbedding: inputEmbeddings,
            cache: asKVCaches(caches),
            recurrentState: recurrentState,
            positionIds: positionIds)
    }
}

// MARK: - MTP (speculative decoding)

/// Answered at RUNTIME like the multimodal capability: the adapter wraps any
/// `LanguageModel`, and only `CBv2MTPForwardable` conformers (Gemma4TextModel)
/// can drive MTP rounds. The engine gates speculation on
/// `mtpCaptureLayers != nil` before ever calling `forwardWithHidden`, so the
/// trapping guard below is unreachable in a correctly gated engine.
extension CBv2SteppableLanguageModelAdapter: CBv2MTPSteppableModel {

    public var mtpCaptureLayers: CBv2MTPCaptureLayers? {
        if let forwardable = model as? CBv2MTPForwardable {
            return forwardable.cbv2MTPCaptureLayers
        }
        return (model as? any CBv2RecurrentMTPForwardable) != nil
            ? CBv2MTPCaptureLayers(full: 0, sliding: 0) : nil
    }

    public var mtpTargetIdentity: ObjectIdentifier? {
        if let target = model as? any CBv2MTPForwardable {
            return target.cbv2MTPTargetIdentity
        }
        return (model as? any CBv2RecurrentMTPForwardable)?.cbv2MTPTargetIdentity
    }

    public var supportsRequestStatefulMTP: Bool {
        model is any CBv2RecurrentMTPForwardable
    }

    public func forwardWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache]
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        guard let forwardable = model as? CBv2MTPForwardable else {
            preconditionFailure(
                "CBv2 MTP: \(type(of: model)) is not CBv2MTPForwardable — engine gating failed")
        }
        return forwardable.cbv2ForwardWithHidden(tokens, caches: asKVCaches(caches))
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2MTPPolicyTopTwoProviding {
    public func cbv2MTPTopTwo(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray) {
        guard let provider = model as? any CBv2MTPPolicyTopTwoProviding else {
            preconditionFailure(
                "CBv2 MTP top-two reached a target without the additive provider")
        }
        return provider.cbv2MTPTopTwo(logits)
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2MTPPolicyTopTwoNonFiniteProviding {
    public var cbv2MTPTopTwoNonFiniteAvailable: Bool {
        (model as? any CBv2MTPPolicyTopTwoNonFiniteProviding)?.cbv2MTPTopTwoNonFiniteAvailable
            ?? false
    }

    public func cbv2WithDeferredLogitsMask<R>(_ body: () throws -> R) rethrows -> R {
        guard let provider = model as? any CBv2MTPPolicyTopTwoNonFiniteProviding else {
            return try body()
        }
        return try provider.cbv2WithDeferredLogitsMask(body)
    }

    public func cbv2MTPTopTwoAndNonFinite(
        _ logits: MLXArray
    ) -> (ids: MLXArray, values: MLXArray, nonFinite: MLXArray) {
        guard let provider = model as? any CBv2MTPPolicyTopTwoNonFiniteProviding else {
            preconditionFailure(
                "CBv2 MTP fused top-two reached a target without the additive provider")
        }
        return provider.cbv2MTPTopTwoAndNonFinite(logits)
    }
}

extension CBv2SteppableLanguageModelAdapter:
    CBv2MTPPolicyTopTwoCapabilityProviding
{
    public var cbv2MTPPolicyTopTwoAvailable: Bool {
        model is any CBv2MTPPolicyTopTwoProviding
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2RecurrentMTPSteppableModel {
    public func forwardWithHiddenForPrefill(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        if let forwardable = model as? any CBv2RecurrentPrefillHiddenForwardable {
            return forwardable.cbv2ForwardWithHiddenForPrefill(
                tokens, caches: asKVCaches(caches), recurrentState: recurrentState,
                positionIds: positionIds, requirement: requirement)
        }
        return forwardWithHidden(
            tokens: tokens, caches: caches, recurrentState: recurrentState,
            positionIds: positionIds)
    }

    public func forwardWithHidden(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        guard let forwardable = model as? any CBv2RecurrentMTPForwardable else {
            preconditionFailure(
                "CBv2 recurrent MTP: \(type(of: model)) lacks hidden capture")
        }
        return forwardable.cbv2ForwardWithHidden(
            tokens, caches: asKVCaches(caches), recurrentState: recurrentState,
            positionIds: positionIds)
    }

    public var supportsCapturedVerifyWindow: Bool {
        model is any CBv2RecurrentCaptureMTPForwardable
    }

    public func forwardWithHiddenCaptured(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        guard let forwardable = model as? any CBv2RecurrentCaptureMTPForwardable else {
            preconditionFailure(
                "CBv2 capture-verify: \(type(of: model)) lacks captured-window support")
        }
        return forwardable.cbv2ForwardWithHiddenCaptured(
            tokens, caches: asKVCaches(caches), recurrentState: recurrentState,
            positionIds: positionIds)
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2RecurrentMTPRequestScopedMediaFallbackProviding {
    var supportsRecurrentRequestScopedMediaFallback: Bool {
        model is any CBv2RecurrentMTPRequestScopedMediaFallback
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2TargetAuxiliaryAllocationProviding {
    public var cbv2TargetAuxiliaryAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? {
        guard let owner = model as? any CBv2TargetAuxiliaryAllocationProviding else { return [] }
        return owner.cbv2TargetAuxiliaryAllocationSpecs
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2HistoricalAttentionCheckpointProviding {
    public var cbv2RequiresHistoricalPrefillGrid: Bool {
        (model as? any CBv2HistoricalAttentionCheckpointProviding)?
            .cbv2RequiresHistoricalPrefillGrid == true
    }

    public var cbv2SupportsHistoricalAttentionCheckpoint: Bool {
        (model as? any CBv2HistoricalAttentionCheckpointProviding)?
            .cbv2SupportsHistoricalAttentionCheckpoint == true
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2PromptLayerSubmissionModel {
    public var cbv2SubmitsPromptLayersEarly: Bool {
        (model as? any CBv2PromptLayerSubmissionModel)?.cbv2SubmitsPromptLayersEarly ?? false
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2IdleWakeModel {
    public var cbv2WakesIdleEngine: Bool {
        (model as? any CBv2IdleWakeModel)?.cbv2WakesIdleEngine ?? false
    }
    public var cbv2IdleWakeLongBackoff: Bool {
        (model as? any CBv2IdleWakeModel)?.cbv2IdleWakeLongBackoff ?? false
    }
    public var cbv2IdleWakeCoalesce: Bool {
        (model as? any CBv2IdleWakeModel)?.cbv2IdleWakeCoalesce ?? false
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2MTPCopyPrefixTargetProviding {
    package var cbv2MTPCopyPrefixEnabled: Bool {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPCopyPrefixEnabled ?? false
    }

    package var cbv2MTPCopyPrefixStateIndices: [Int] {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPCopyPrefixStateIndices ?? [0, 1]
    }

    package var cbv2MTPCopyPrefixAttends: Bool {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPCopyPrefixAttends ?? false
    }

    package func cbv2BuildMTPCopyVerifyPrefix(
        requestID: CBv2RequestID,
        tokens: [Int],
        expectedPosition: Int,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        after: MLXArray?,
        caches: [any CBv2AttendingLayerCache]
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        guard let provider = model as? any CBv2MTPCopyPrefixTargetProviding else { return nil }
        return provider.cbv2BuildMTPCopyVerifyPrefix(
            requestID: requestID,
            tokens: tokens,
            expectedPosition: expectedPosition,
            detachedEvaluation: detachedEvaluation,
            sortMinimumAssignments: sortMinimumAssignments, after: after, caches: caches)
    }

    package var cbv2MTPPairLeadLayers: Int { (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPPairLeadLayers ?? 0 }

    package func cbv2FinishMTPPairLead(
        _ lead: any CBv2MTPSpeculativeVerifyPrefix, after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2FinishMTPPairLead(lead, after: after)
    }

    package func cbv2BuildMTPPairLead(
        requestID: CBv2RequestID,
        first: [Int],
        second: [Int],
        source: any CBv2MTPSpeculativeVerifyPrefix,
        sortMinimumAssignments: Int?,
        after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2BuildMTPPairLead(
            requestID: requestID, first: first, second: second, source: source,
            sortMinimumAssignments: sortMinimumAssignments, after: after)
    }

    package var cbv2MTPWideLeadLayers: Int {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPWideLeadLayers ?? 0
    }

    package var cbv2MTPWideLeadStateIndices: [Int] {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPWideLeadStateIndices ?? []
    }

    package func cbv2BuildMTPWideLead(
        requestID: CBv2RequestID,
        tokens: [Int],
        expectedPosition: Int,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2BuildMTPWideLead(
            requestID: requestID, tokens: tokens, expectedPosition: expectedPosition,
            detachedEvaluation: detachedEvaluation,
            sortMinimumAssignments: sortMinimumAssignments, after: after)
    }

    package var cbv2MTPOpeningLeadChoices: Int {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPOpeningLeadChoices ?? 0
    }

    package func cbv2BuildMTPOpeningLead(
        requestID: CBv2RequestID,
        windows: [[Int]],
        expectedPosition: Int,
        detachedEvaluation: CBv2RecurrentStateEvaluation,
        sortMinimumAssignments: Int?,
        after: MLXArray
    ) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        (model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2BuildMTPOpeningLead(
            requestID: requestID, windows: windows, expectedPosition: expectedPosition,
            detachedEvaluation: detachedEvaluation,
            sortMinimumAssignments: sortMinimumAssignments, after: after)
    }
}

extension CBv2SteppableLanguageModelAdapter: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        (model as? any CBv2MTPWideVerifyServing)?.cbv2ServesWideVerify(
            width: width, position: position) ?? false
    }

    package func cbv2PrewarmWideVerify(width: Int, while busy: () -> Bool) {
        (model as? any CBv2MTPWideVerifyServing)?.cbv2PrewarmWideVerify(width: width, while: busy)
    }
}
