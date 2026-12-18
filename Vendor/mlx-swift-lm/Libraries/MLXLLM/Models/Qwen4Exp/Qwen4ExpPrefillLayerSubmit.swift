// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// Qwen4 A3B prompt-step layer submission: the engine submits a prompt step's
/// graph at every layer boundary as it builds it (`CBv2PromptLayerSubmissionModel`,
/// `CBv2LayerSubmission` at stride 1 in steps carrying prompt work), so the GPU
/// runs the first layers while the host builds the rest. QUAL's served A/B
/// (f17-lsp, the shared env switches on the wr bin): the prefill step 35.4 ->
/// 31.3 ms hot and 58.7 -> 47.5 / 66.2 -> 54.7 ms after 0.5 / 2 s idle, tokens
/// identical. Evaluation order only: BIT-IDENTICAL. Decode-only steps keep
/// Qwen4's own submission. `qwen4_moe` by default; an on word extends it to
/// Flash-Next; `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT=0` (also `false/no/off`, read
/// once) keeps whole-graph prompt steps. An explicit engine config stride or
/// `DARKBLOOM_CBV2_LAYER_SUBMIT` still wins.
enum Qwen4ExpPrefillLayerSubmit {
    static let environmentKey = "DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT"

    /// Layers at the start of a prompt window that also submit at their own end
    /// (`CBv2LayerSubmission.modelBoundary`), ahead of the first attention
    /// layer's boundary. Evaluation order only: the same kernels in the same
    /// graph order. `DARKBLOOM_QWEN4_PREFILL_EARLY_LAYERS=0` keeps the engine's
    /// boundaries alone.
    static let earlyLayers: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_EARLY_LAYERS"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 0
        else { return 3 }
        return min(value, 40)
    }()

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride && modelType.hasPrefix("qwen4_moe") }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }

    // MARK: Unscoped prompt submission (outside engine steps)

    /// UNSCOPED_PROMPT_SUBMIT: a one-request prompt window built OUTSIDE any
    /// engine step (`CBv2LayerSubmission.insideEngineStep` false, no scope
    /// open; e.g. a teacher-forced stepper's `forward`) is otherwise built
    /// whole on the host while the GPU idles, then submitted once. Here each
    /// layer's pending branch is submitted (`asyncEval`) as the layer is
    /// built, every `unscopedEvery` layers, exactly what the engine's prompt
    /// scope does at its boundaries: evaluation order only, the same graph,
    /// kernels and inputs, so the same bits (the premise of
    /// `CBv2LayerSubmission`). Never inside an engine step, so served steps are
    /// unchanged. The first time it fires in a process it logs one line, which
    /// identifies the timed path. A failed submission stops it for the process
    /// (the caller's own final evaluation reports the error as before).
    /// Kill: `DARKBLOOM_QWEN4_UNSCOPED_PROMPT_SUBMIT=0`;
    /// stride: `DARKBLOOM_QWEN4_UNSCOPED_PROMPT_SUBMIT_EVERY=<n>` (default 1).
    static let unscopedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_UNSCOPED_PROMPT_SUBMIT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    static let unscopedEvery: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_UNSCOPED_PROMPT_SUBMIT_EVERY"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 1
        else { return 1 }
        return min(value, 40)
    }()
    private static let unscopedLock = NSLock()
    nonisolated(unsafe) private static var unscopedFailed = false
    nonisolated(unsafe) private static var unscopedLogged = false

    /// The window is a one-request prompt chunk of `cbv2ForwardResidual`'s
    /// per-layer loop (the same test as its `earlyPromptLayers`).
    static func unscopedApplies(
        inputs: MLXArray, hasLayerPlan: Bool, hasEmbeddings: Bool, hasPositions: Bool,
        captureRecurrentWindow: Bool
    ) -> Bool {
        unscopedEnabled && !hasLayerPlan && inputs.ndim == 2 && inputs.dim(0) == 1
            && inputs.dim(1) >= Qwen4ExpGDNPrefill.minimumTokens && !hasEmbeddings
            && !hasPositions && !captureRecurrentWindow
            && !CBv2LayerSubmission.insideEngineStep && !CBv2LayerSubmission.hasOpenScope
            && Device.defaultDevice().deviceType == .gpu
            && !unscopedLock.withLock({ unscopedFailed })
    }

    /// Submit `branch` after layer `layer` (every `unscopedEvery`-th layer,
    /// counted from layer 0). Call only where `unscopedApplies` holds.
    static func unscopedBoundary(_ branch: MLXArray, layer: Int) {
        guard layer % unscopedEvery == 0 else { return }
        // A model may hold host-backed inputs that are not filled yet.
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        do {
            try withError { error in
                asyncEval([branch])
                try error.check()
            }
        } catch {
            unscopedLock.withLock { unscopedFailed = true }
            FileHandle.standardError.write(
                Data("[qwen4-unscoped-prompt-submit] submission failed, off: \(error)\n".utf8))
            return
        }
        let first = unscopedLock.withLock { () -> Bool in
            defer { unscopedLogged = true }
            return !unscopedLogged
        }
        if first {
            FileHandle.standardError.write(
                Data(("[qwen4-unscoped-prompt-submit] active: a prompt window outside any engine "
                    + "step (width \(branch.dim(1))), every \(unscopedEvery) layer(s)\n").utf8))
        }
    }

    // MARK: MTP prefill final mix over the kept tail

    /// MTP_PREFILL_MIX_TAIL: `cbv2ForwardWithHiddenForPrefill` reads one row of
    /// the final mixer's output (its head input) but mixes every row. Mix only
    /// the last `Qwen4ExpLastLayerTail.tailRows` rows instead, as
    /// `Qwen4ExpTextModel.cbv2Forward` already does for the stepper: the same
    /// rows' bits, checked at load by `Qwen4ExpLastLayerTail.preCheckMixer`
    /// (`mixVerified`: the tail's mix against the same rows of the full mix,
    /// bit for bit). The residual handed to the assistant is unchanged.
    /// Kill: `DARKBLOOM_QWEN4_MTP_PREFILL_MIX_TAIL=0`.
    static let mtpPrefillMixTailEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PREFILL_MIX_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// The rows the final mixer needs for the head input of a prefill window
    /// `[1, T, hc·H]`, or nil (mix every row).
    static func mtpPrefillMixRows(_ residual: MLXArray) -> Int? {
        guard mtpPrefillMixTailEnabled, Qwen4ExpLastLayerTail.mixVerified,
            Qwen4ExpPromptTailHead.enabledInProcess, residual.ndim == 3, residual.dim(0) == 1,
            residual.dim(1) > Qwen4ExpLastLayerTail.tailRows
        else { return nil }
        return Qwen4ExpLastLayerTail.tailRows
    }
}

extension Qwen4ExpTextModel: CBv2PromptLayerSubmissionModel {
    public var cbv2SubmitsPromptLayersEarly: Bool { submitsPromptLayersEarly }
}

extension Qwen4ExpModel: CBv2PromptLayerSubmissionModel {
    public var cbv2SubmitsPromptLayersEarly: Bool { languageModel.cbv2SubmitsPromptLayersEarly }
}
