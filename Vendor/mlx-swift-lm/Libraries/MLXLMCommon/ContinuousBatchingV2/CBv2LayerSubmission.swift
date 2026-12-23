// CBv2LayerSubmission.swift
//
// Early layer submission for step graphs that are built while the GPU idles.

import Foundation
import MLX

/// Submits a step's graph a few layers at a time while the engine builds it,
/// so the GPU can run the first layers while the host builds the rest.
///
/// Only the engine opens a scope, around steps that do not chain: MTP rounds
/// and `executeMixed`. Chained decode already builds while its predecessor
/// runs. Layer caches call `layerBoundary` before they attend; consecutive
/// calls for one layer count once. The design premise is that only the points
/// where command buffers are committed move: kernels, their inputs and the
/// order of every paged slab access are fixed by graph edges (the group write
/// fence chain), as with Qwen4's own layer submission
/// (`Qwen4ExpLayerSubmission`).
///
/// The stride is per engine (`CBv2EngineLoopConfig.layerSubmissionStride`);
/// nil takes `DARKBLOOM_CBV2_LAYER_SUBMIT` (unset or `0`: off).
///
/// Decode-only by default: unless `CBv2EngineLoopConfig.layerSubmissionIncludesPrefill`
/// is true (nil takes `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL`; only `1`, `true`,
/// `yes` or `on` is true), every step that carries prompt work keeps
/// whole-graph submission, so only decode work (MTP rounds, decode-only
/// unchained steps) submits early.
public final class CBv2LayerSubmission {
    static let flag = "DARKBLOOM_CBV2_LAYER_SUBMIT"
    static let prefillFlag = "DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL"
    private static let threadKey = "darkbloom.cbv2.layerSubmission"

    static let configuredStride = CBv2LayerSubmission.stride(
        ProcessInfo.processInfo.environment[flag])
    static let configuredIncludesPrefill = CBv2LayerSubmission.includesPrefill(
        ProcessInfo.processInfo.environment[prefillFlag])

    static func stride(_ raw: String?) -> Int {
        guard let raw, let value = Int(raw.trimmingCharacters(in: .whitespaces)), value > 0
        else { return 0 }
        return min(value, 1 << 16)
    }

    /// `1`, `true`, `yes` or `on` (trimmed, any case) also submits early in
    /// steps that carry prompt work; unset or anything else keeps layer
    /// submission to decode work.
    static func includesPrefill(_ raw: String?) -> Bool {
        guard let raw else { return false }
        return ["1", "true", "yes", "on"].contains(
            raw.trimmingCharacters(in: .whitespaces).lowercased())
    }

    static var current: CBv2LayerSubmission? {
        Thread.current.threadDictionary[threadKey] as? CBv2LayerSubmission
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var openScopes = 0
    nonisolated(unsafe) private static var submittedTotal = 0

    /// Partial submissions issued by every scope in this process.
    public static func submissionCount() -> Int { lock.withLock { submittedTotal } }

    let stride: Int
    private let mayEvaluate: () -> Bool
    /// Arrays that every layer boundary but the first submits ahead of its own, in an evaluation of their own.
    private let ahead: (() -> [MLXArray])?
    /// Operations a command buffer of the scope's first two submissions; nil: the caller's limit.
    private let firstOperations: Int?
    /// Submissions the host stays ahead of the GPU; 0: never wait. A block is free again only once its command buffer is done:
    /// near the GPU, the next layers get the memory of the finished ones and not fresh memory of the system.
    private let pace: Int
    /// One array of each submission not yet waited for, oldest first.
    private var inFlight: [MLXArray] = []
    /// The same for the submission just made.
    private var newest: MLXArray?
    private var layers = 0
    private var lastLayer: Int?
    /// Partial submissions issued in this scope.
    private(set) var submissions = 0
    /// Partial submissions attempted in this scope, failed ones included.
    private(set) var attempts = 0
    /// A partial submission failed. Later layers no longer submit, and the
    /// step's own evaluation reports the error where it did before.
    private(set) var failed = false

    /// Operations a command buffer from the scope's third submission on, nil: the caller's limit.
    private let operations: Int?

    private init(
        stride: Int, mayEvaluate: @escaping () -> Bool, ahead: (() -> [MLXArray])?, operations: Int?,
        firstOperations: Int?, pace: Int
    ) {
        self.stride = stride
        self.mayEvaluate = mayEvaluate
        self.ahead = ahead
        self.operations = operations
        self.firstOperations = firstOperations
        self.pace = pace
    }

    /// Runs `body` with a scope open on this thread. Without a positive
    /// stride, or inside an open scope, `body` runs unchanged.
    /// `mayEvaluate` is checked before every partial submission.
    /// `afterFailedSubmission` runs when `body` throws after at least one
    /// attempted partial submission, before the error propagates.
    static func withScope<R>(
        stride: Int, mayEvaluate: @escaping () -> Bool,
        ahead: (() -> [MLXArray])? = nil, operations: Int? = nil,
        firstOperations: Int? = nil, pace: Int = 0,
        afterFailedSubmission: () -> Void,
        _ body: () throws -> R
    ) rethrows -> R {
        guard stride > 0, current == nil else { return try body() }
        let scope = CBv2LayerSubmission(
            stride: stride, mayEvaluate: mayEvaluate, ahead: ahead, operations: operations,
            firstOperations: firstOperations, pace: pace)
        Thread.current.threadDictionary[threadKey] = scope
        lock.withLock { openScopes += 1 }
        defer {
            lock.withLock { openScopes -= 1 }
            Thread.current.threadDictionary.removeObject(forKey: threadKey)
        }
        do {
            return try body()
        } catch {
            if scope.attempts > 0 { afterFailedSubmission() }
            throw error
        }
    }

    /// Layer caches call this before they attend, with the arrays the layer
    /// is about to consume.
    static func layerBoundary(layer: Int, _ arrays: @autoclosure () -> [MLXArray]) {
        guard lock.withLock({ openScopes > 0 }), let scope = current else { return }
        scope.boundary(layer: layer, arrays())
    }

    /// The open scope stays near the GPU (`pace`): the model then submits every layer by itself.
    public static var isPaced: Bool {
        guard lock.withLock({ openScopes > 0 }), let scope = current else { return false }
        return scope.pace > 0
    }

    /// A model's own submission point inside a prompt step (before its first
    /// attention layer has reached `layerBoundary`): the same partial
    /// submission, outside the per-attention-layer stride count. Evaluation
    /// order only. A no-op without an open scope.
    public static func modelBoundary(_ arrays: @autoclosure () -> [MLXArray]) {
        guard lock.withLock({ openScopes > 0 }), let scope = current else { return }
        guard !scope.failed, scope.mayEvaluate() else { return }
        scope.enqueue(arrays())
        scope.stayNear()
    }

    /// Waits until the submission `pace` places before the last one is done. It is submitted already: nothing is evaluated here.
    /// Form of `977dcc56`, without its error scope.
    private func stayNear() {
        guard pace > 0, !failed, let last = newest else { return }
        newest = nil
        inFlight.append(last)
        guard inFlight.count > pace else { return }
        // A scope here would take a failed buffer's error and clear it; the step's own evaluation could then pass over it.
        eval(inFlight.removeFirst())
    }

    private func boundary(layer: Int, _ arrays: [MLXArray]) {
        guard layer != lastLayer else { return }
        lastLayer = layer
        defer { layers += 1 }
        guard !failed, layers % stride == 0, mayEvaluate() else { return }
        if layers > 0, let first = ahead?(), !first.isEmpty {
            enqueue(first)
            guard !failed else { return }
        }
        enqueue(arrays)
        stayNear()
    }

    private func enqueue(_ arrays: [MLXArray]) {
        // A model may hold host-backed inputs that are not filled yet.
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        guard mayEvaluate() else { return }
        let start = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        attempts += 1
        do {
            try withError { error in
                if let operations, submissions >= 2 {
                    let limits = GPU.CommandBufferLimits(operations: operations, megabytes: 1 << 20)
                    GPU.withCommandBufferLimits(limits) { asyncEval(arrays) }
                } else if let firstOperations, submissions < 2 {
                    let limits = GPU.CommandBufferLimits(operations: firstOperations, megabytes: 1 << 20)
                    GPU.withCommandBufferLimits(limits) { asyncEval(arrays) }
                } else {
                    asyncEval(arrays)
                }
                try error.check()
            }
            submissions += 1
            if pace > 0 { newest = arrays.last }
            Self.lock.withLock { Self.submittedTotal += 1 }
        } catch {
            failed = true
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.layer.submit", seconds: CFAbsoluteTimeGetCurrent() - start)
        }
    }
}

extension EngineLoopV2 {
    /// Opens a layer-submission scope around one unchained step's graph
    /// construction and submission. Native-tracked engines, step-owned paged
    /// attention, native paged bindings and attention capture keep whole-graph
    /// submission. `promptWork` is read only for decode-only submission.
    func withLayerSubmission<R>(
        promptWork: @autoclosure () -> Bool = false, _ body: () throws -> R
    ) rethrows -> R {
        if submitsPromptLayersEarly, config.layerSubmissionStride == nil,
            CBv2LayerSubmission.configuredStride == 0
        {
            return try withPromptLayerSubmission(promptWork: promptWork(), body)
        }
        let stride = config.layerSubmissionStride ?? CBv2LayerSubmission.configuredStride
        guard stride > 0 else { return try body() }
        let pool = (backend as? PagedKVBackend)?.pool
        guard nativeShutdownState == nil, attentionMetadata == nil, attentionPacket == nil,
            pool?.usesStepOwnedAttention != true, pool?.nativeModelBinding == nil
        else { return try body() }
        guard
            config.layerSubmissionIncludesPrefill ?? CBv2LayerSubmission.configuredIncludesPrefill
                || !promptWork()
        else {
            layerSubmissionPromptStepsKept += 1
            return try body()
        }
        layerSubmissionScopeSteps += 1
        return try CBv2LayerSubmission.withScope(
            stride: stride,
            mayEvaluate: { !(pool?.writeValidation.isFaulted ?? false) },
            afterFailedSubmission: { Stream.gpu.synchronize() },
            body)
    }

    /// True when any row of `plan` feeds prompt (or recomputed) tokens: more
    /// than one token of its planned range was already known, the
    /// scheduler's own prefill-row test before its optimistic advance. A row
    /// without a record counts as prompt work. The answer only chooses
    /// whether the step submits early, never what it runs.
    func planCarriesPromptWork(_ plan: CBv2StepPlan) -> Bool {
        plan.assignments.contains { assignment in
            guard let rec = scheduler.record(for: assignment.id) else { return true }
            let start = rec.numComputedTokens - assignment.numTokens
            return rec.effectiveTokenCount - start > 1
        }
    }
}

// MARK: - Prompt-step layer submission (`CBv2PromptLayerSubmissionModel`)

extension EngineLoopV2 {
    /// `withLayerSubmission` for a model that submits its prompt steps early: the
    /// same exclusions (native tracking, metadata / packet observers, step-owned
    /// attention, native bindings), stride 1, prompt steps only. Decode-only
    /// steps run their body as today (the model's own scheduling).
    fileprivate func withPromptLayerSubmission<R>(
        promptWork: Bool, _ body: () throws -> R
    ) rethrows -> R {
        let pool = (backend as? PagedKVBackend)?.pool
        guard promptWork, nativeShutdownState == nil, attentionMetadata == nil,
            attentionPacket == nil, pool?.usesStepOwnedAttention != true,
            pool?.nativeModelBinding == nil
        else { return try body() }
        layerSubmissionScopeSteps += 1
        return try CBv2LayerSubmission.withScope(
            stride: 1,
            mayEvaluate: { !(pool?.writeValidation.isFaulted ?? false) },
            afterFailedSubmission: { Stream.gpu.synchronize() },
            body)
    }
}
