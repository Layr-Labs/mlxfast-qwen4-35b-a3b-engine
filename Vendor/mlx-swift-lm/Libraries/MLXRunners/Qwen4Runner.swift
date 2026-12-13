// SPDX-License-Identifier: Apache-2.0
//
// MLXRunners — Qwen 4 35B-A3B (`qwen4_moe`, `qwen4_moe_text`).
//
// Hybrid GDN + QSA sparse MoE tower (40 layers: 30 linear_attention GDN + 10
// full_attention QSA, 256 routed experts, top-8, 20.5B Per-Layer N-gram
// Embedding [PLE], vocab 248,320 with reserved-token mask 248,077..248,319)
// backed by Dark Bloom v0.10.23's native `Qwen4ExpModel` / `Qwen4ExpTextModel`
// and embedded 1-layer native Lightning MTP drafter (`76` `mtp.*` tensors
// across pinned shards `model-00003`, `model-00004`, `model-00007`, maxDraft=3,
// exact verification).
//
// Tokenizer-free by design: `benchd` supplies raw token IDs on timed and
// conformance legs, so `RawTokenIDTokenizerLoader` loads the checkpoint
// directly without requiring `tokenizer.json` (enabling the public ungated
// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053` checkpoint directly).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon

/// Minimal raw-token-ID tokenizer so `LLMModelFactory.shared.load` never
/// requires `tokenizer.json` for `benchd`'s raw-token-ID protocol.
public struct RawTokenIDTokenizer: MLXLMCommon.Tokenizer, Sendable {
    public let bosToken: String? = nil
    public let eosToken: String? = nil
    public let unknownToken: String? = nil

    public init() {}

    public func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    public func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    public func convertTokenToId(_ token: String) -> Int? { nil }
    public func convertIdToToken(_ id: Int) -> String? { nil }

    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw TokenizerError.missingChatTemplate
    }
}

public struct RawTokenIDTokenizerLoader: TokenizerLoader, Sendable {
    public static let shared = RawTokenIDTokenizerLoader()

    public init() {}

    public func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        RawTokenIDTokenizer()
    }
}

public final class Qwen4Runner: Runner, @unchecked Sendable {

    public static let modelTypes = ["qwen4_moe", "qwen4_moe_text"]

    /// Native 1-layer Lightning MTP default max draft depth for `qwen4_moe`.
    public static let maximumDrafterTokens = 3

    /// Multirow cohort ceiling matching `Qwen4ExpMultirow.maximumRows`.
    public static let speculativeRows = 8

    /// Default prefill chunk size matching Dark Bloom's Qwen 4 profile (<= 4K timed prompts).
    public static let defaultPrefillChunkSize = 512

    /// Locked default decode-step interleave between prefill chunks (`DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS`).
    public static let defaultDecodeStepsBetweenChunks = 2
    public static let decodeStepsBetweenChunksEnvKey = "DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS"

    /// EOS token IDs declared in Qwen 4 35B-A3B `config.json` / `generation_config.json`.
    public static let defaultEOSTokenIDs: Set<Int> = [248_046, 248_044]

    public static let manifest = RunnerManifest(
        runnerID: "layr/qwen4-35b-a3b",
        modelTypes: modelTypes,
        engine: CBv2ModelCapabilities(
            supportsPrefixReuse: false,
            supportsRecurrentCheckpointReuse: true,
            supportsPagedKV: true,
            requiresNativePagedKV: true,
            supportsCompiledDecode: false,
            supportsPackedPrefill: false,
            supportsMTP: true,
            supportsCompactRecurrentMTPReplay: false,
            alignsRecurrentCheckpointsToPrefillChunks: false,
            requiresFixedPrefillChunkGrid: false),
        kvBackends: [.paged],
        decoders: [
            DecoderDeclaration(
                mode: DecoderID.serial.rawValue,
                drafter: .none,
                state: .stateless,
                depth: nil),
            DecoderDeclaration(
                mode: DecoderID.mtp.rawValue,
                drafter: .embeddedHead,
                state: .requestStateful,
                depth: 1 ... min(maximumDrafterTokens, CBv2MTPConfig.testedMaxDraftTokens)),
        ],
        regimes: [
            RegimeDeclaration(batch: .single, timing: .freeRun, perStreamTiming: false),
            RegimeDeclaration(
                batch: .upTo(speculativeRows), timing: .freeRun, perStreamTiming: false),
            RegimeDeclaration(batch: .single, timing: .teacherForced, perStreamTiming: false),
        ],
        multimodal: false,
        recurrentLayers: true,
        requiresKeepMask: false)

    public let servingModel: any LanguageModel
    public let tokenizer: any MLXLMCommon.Tokenizer
    public let eosTokenIDs: Set<Int>
    public let layerKinds: [CBv2LayerKind]
    public let loadedDecoders: [DecoderID]
    public let headProvenance: HeadProvenance?
    public let loadedModelType: String

    public let textTarget: Qwen4ExpTextModel
    private let drafter: (any CBv2MTPDrafter)?
    private let kvBytesCapacity: Int
    private let maxSequenceLength: Int
    private let loadEnvironment: [String: String]

    /// Vocabulary size for Qwen 4 35B-A3B (bounds-checked in teacher-forced stepper).
    public static let vocabSize = 248_320

    private init(
        servingModel: any LanguageModel,
        textTarget: Qwen4ExpTextModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        eosTokenIDs: Set<Int>,
        loadedModelType: String,
        drafter: (any CBv2MTPDrafter)?,
        headProvenance: HeadProvenance?,
        kvBytesCapacity: Int,
        maxSequenceLength: Int,
        loadEnvironment: [String: String]
    ) {
        self.servingModel = servingModel
        self.textTarget = textTarget
        self.tokenizer = tokenizer
        self.eosTokenIDs = eosTokenIDs
        self.loadedModelType = loadedModelType
        self.layerKinds = textTarget.cbv2LayerKinds
        self.drafter = drafter
        self.headProvenance = headProvenance
        self.kvBytesCapacity = kvBytesCapacity
        self.maxSequenceLength = maxSequenceLength
        self.loadEnvironment = loadEnvironment
        self.loadedDecoders = drafter == nil ? [.serial] : [.serial, .mtp]
    }

    // MARK: - Load & Adopt

    public static func resolvedDecodeStepsBetweenChunks(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        guard let raw = environment[decodeStepsBetweenChunksEnvKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty,
            let parsed = Int(raw),
            parsed >= 0
        else {
            return defaultDecodeStepsBetweenChunks
        }
        return parsed
    }

    public static func load(
        _ directory: URL, options: RunnerLoadOptions
    ) async throws -> Qwen4Runner {
        // Validate packaged Qwen4 Metal header preambles upfront before weight load.
        try Qwen4ExpMetalHeaders.validateResources()

        let effectiveEnv = options.environment
        let modelType = try RunnerCheckpoint.modelType(at: directory)
        let pleMode = Qwen4ExpPLEResidency.resolveMode(
            modelType: modelType,
            requested: nil,
            environment: effectiveEnv)

        let context = try await Qwen4ExpPLEResidency.$requestedMode.withValue(pleMode) {
            try await LLMModelFactory.shared.load(
                from: directory, using: RawTokenIDTokenizerLoader.shared)
        }
        var adoptOptions = options
        adoptOptions.preloadedDrafter = try await loadDrafter(
            options: options, directory: directory, target: context.model)
        return try adopt(
            model: context.model,
            tokenizer: context.tokenizer,
            configuration: context.configuration,
            directory: directory,
            options: adoptOptions)
    }

    public static func adopt(
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        configuration: ModelConfiguration,
        directory: URL,
        options: RunnerLoadOptions
    ) throws -> Qwen4Runner {
        guard let targeting = model as? any Qwen4ExpMTPTargeting else {
            throw RunnerError.unexpectedModel(
                "\(type(of: model)) — Qwen4Runner requires native Qwen4ExpModel or Qwen4ExpTextModel"
            )
        }
        let textTarget = targeting.qwen4ExpTextTarget
        let modelType = try RunnerCheckpoint.modelType(at: directory)
        var eos = RunnerCheckpoint.eosTokenIDs(at: directory, tokenizer: tokenizer)
        eos.formUnion(defaultEOSTokenIDs)

        let drafter = options.preloadedDrafter
        var provenance: HeadProvenance?
        if drafter != nil {
            let drafterDir = options.drafterDirectory ?? directory
            provenance = try RunnerCheckpoint.provenance(ofEmbeddedHeadAt: drafterDir)
        }
        let effectiveEnv = options.environment

        return Qwen4Runner(
            servingModel: model,
            textTarget: textTarget,
            tokenizer: tokenizer,
            eosTokenIDs: eos,
            loadedModelType: modelType,
            drafter: drafter,
            headProvenance: provenance,
            kvBytesCapacity: options.kvBytesCapacity,
            maxSequenceLength: options.maxSequenceLength,
            loadEnvironment: effectiveEnv)
    }

    public static func loadDrafter(
        options: RunnerLoadOptions,
        directory: URL,
        target: any LanguageModel
    ) async throws -> (any CBv2MTPDrafter)? {
        if let preloaded = options.preloadedDrafter {
            return preloaded
        }
        guard target is any Qwen4ExpMTPTargeting else {
            throw RunnerError.unexpectedModel(
                "\(type(of: target)) — Qwen4ExpInlineMTPAssistant requires native Qwen4ExpModel or Qwen4ExpTextModel"
            )
        }
        let drafterDir = options.drafterDirectory ?? directory
        guard try RunnerCheckpoint.hasEmbeddedHead(at: drafterDir) else {
            if options.drafterDirectory != nil {
                throw RunnerError.drafterUnavailable(
                    "no embedded mtp.* tensors found at \(drafterDir.path)")
            }
            return nil
        }
        do {
            return try Qwen4ExpInlineMTPAssistant.load(from: drafterDir, target: target)
        } catch {
            throw RunnerError.drafterUnavailable("\(error)")
        }
    }

    // MARK: - Serving

    private var activationDType: DType {
        textTarget.cbv2RecurrentStateSpec.layers.first?.convDType ?? .bfloat16
    }

    public func loadSummary(
        weights: URL, options: RunnerLoadOptions
    ) -> RunnerLoadSummary {
        var summary = genericLoadSummary(weights: weights, options: options)
        summary.add("activation_dtype", "\(activationDType)")
        summary.add("ple_residency", textTarget.pleResidency.rawValue)
        summary.add(
            "decode_steps_between_chunks",
            Self.resolvedDecodeStepsBetweenChunks(environment: loadEnvironment))
        if let drafter {
            summary.add(
                "draft_max_tokens",
                drafter.maximumDraftTokens.map(String.init) ?? "\(Self.maximumDrafterTokens)")
            summary.add(
                "draft_verification",
                drafter.requiredVerificationMode?.rawValue ?? CBv2MTPVerificationMode.automatic.rawValue)
        }
        return summary
    }

    private func layerDTypes() -> [DType] {
        Array(repeating: activationDType, count: layerKinds.count)
    }

    private func newCaches(
        _ make: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws -> any CBv2AttendingLayerCache
    ) throws -> [any CBv2AttendingLayerCache] {
        try textTarget.newCacheV2(makeLayerCache: make)
    }

    public func makeEngine(_ build: EngineBuild) throws -> any CBv2Engine {
        var configuredBuild = build
        configuredBuild.schedulerConfig.decodeStepsBetweenPrefillChunks =
            Self.resolvedDecodeStepsBetweenChunks(environment: loadEnvironment)
        if configuredBuild.decoder == .mtp, let required = drafter?.requiredVerificationMode {
            configuredBuild.mtpConfig = configuredBuild.mtpConfig.requiring(required)
        }
        return try RunnerEngineAssembly.makeEngine(
            manifest: Self.manifest,
            loadedDecoders: loadedDecoders,
            model: servingModel,
            tokenizer: tokenizer,
            layerKinds: layerKinds,
            newCaches: newCaches,
            nativePaged: NativePagedPlan(layerDTypes: layerDTypes()),
            steppable: nil,
            mtpDrafter: drafter,
            build: configuredBuild)
    }

    public func makeStepper() throws -> any TeacherForcedStepper {
        Qwen4PagedStepper(
            servingModel: servingModel,
            textTarget: textTarget,
            layerKinds: layerKinds,
            layerDTypes: layerDTypes(),
            kvBytesCapacity: max(kvBytesCapacity, 1 << 30),
            maxLength: maxSequenceLength)
    }
}

/// Single-row teacher-forced stepper driving native `Qwen4ExpModel` /
/// `Qwen4ExpTextModel` over its native segmented paged KV backend and GDN/PLE
/// recurrent state.
final class Qwen4PagedStepper: TeacherForcedStepper {
    private let textTarget: Qwen4ExpTextModel
    private let adapter: CBv2SteppableLanguageModelAdapter
    private let layerKinds: [CBv2LayerKind]
    private let layerDTypes: [DType]
    private let kvBytesCapacity: Int
    private let maxLength: Int

    private var backend: PagedKVBackend?
    private var bank: CBv2LayerCacheBank?
    private var rowState: [CBv2SequenceKV?] = []
    private var recurrentState: CBv2RecurrentRequestState?
    public private(set) var forwards = 0

    init(
        servingModel: any LanguageModel,
        textTarget: Qwen4ExpTextModel,
        layerKinds: [CBv2LayerKind],
        layerDTypes: [DType],
        kvBytesCapacity: Int,
        maxLength: Int
    ) {
        self.textTarget = textTarget
        self.adapter = CBv2SteppableLanguageModelAdapter(servingModel)
        self.layerKinds = layerKinds
        self.layerDTypes = layerDTypes
        self.kvBytesCapacity = kvBytesCapacity
        self.maxLength = maxLength
    }

    deinit {
        try? releaseSession()
    }

    func begin() throws {
        try releaseSession()
        let maxBuffer = MLX.GPU.deviceInfo().maxBufferSize
        let paged = try PagedKVBackend.segmented(
            admittedGrantBytes: kvBytesCapacity,
            layerKinds: layerKinds,
            layerDTypes: layerDTypes,
            maxPrefillChunk: Qwen4Runner.defaultPrefillChunkSize,
            nominalMaxSequenceLength: maxLength,
            maxBufferLength: maxBuffer)
        let pagedCaches = paged.makeLayerCaches()
        var storageForModelIndex: [Int: Int] = [:]
        for (storage, kind) in layerKinds.enumerated() {
            storageForModelIndex[kind.modelLayerIndex ?? storage] = storage
        }
        let caches = textTarget.newCacheV2 { index, _ in
            guard let slot = storageForModelIndex[index], slot < pagedCaches.count else {
                preconditionFailure(
                    "paged cache storage mapping missing model layer \(index) "
                        + "(\(pagedCaches.count) storage slots)")
            }
            return pagedCaches[slot]
        }
        self.backend = paged
        self.bank = CBv2LayerCacheBank(caches: caches)
        self.rowState = try paged.makeSequenceState(
            layerKinds: layerKinds, promptLength: 0, maxLength: maxLength)
        self.recurrentState = try CBv2RecurrentRequestState(spec: textTarget.cbv2RecurrentStateSpec)
        self.forwards = 0
    }

    func forward(_ tokens: [Int]) throws -> StepOutput {
        guard let bank, let recurrentState else { throw StepperError.notBegun }
        guard !tokens.isEmpty else { throw StepperError.emptyForward }
        for token in tokens {
            guard token >= 0 && token < Qwen4Runner.vocabSize else {
                throw StepperError.invalidTokenID(token, vocabSize: Qwen4Runner.vocabSize)
            }
        }
        let input = MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count])
        let caches = bank.layerCaches(rowStates: [rowState])
        let evaluation = try recurrentState.bind()
        let full = adapter.forward(tokens: input, caches: caches, recurrentState: [evaluation])
        let roots = try evaluation.evaluate()
        let logits = full[0..., -1, 0...]
        let cacheState = caches.flatMap { ($0 as? KVCache)?.innerState() ?? [] }
        asyncEval([logits] + roots + cacheState)
        try evaluation.commit()
        forwards += 1
        return CBv2SingleRowStepper.stepOutput(lastPositionLogits: logits)
    }

    private func releaseSession() throws {
        if let recurrentState, !recurrentState.isReleased {
            do { try recurrentState.release() } catch {
                throw StepperError.recurrentLifecycle("\(error)")
            }
        }
        recurrentState = nil
        bank?.releaseBoundRows()
        if let backend, !rowState.isEmpty {
            backend.release(rowState)
        }
        rowState = []
        bank = nil
        backend = nil
    }
}
