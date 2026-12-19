import MLX

/// A model that evaluates plain decode steps (every row one token, no
/// speculative round) with larger Metal command buffers than MLX's per-device
/// defaults, so the CPU encodes further ahead of the GPU. Such steps keep few
/// and small temporaries alive per buffer; prefill chunks (which may decode
/// weight tiles) and speculative rounds keep MLX's defaults and their memory
/// unless the model also declares `speculativeCommandBufferLimits`.
public protocol CBv2DecodeCommandBufferLimitsProviding: AnyObject {
    var decodeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for speculative (MTP) rounds whose rows each carry at most
    /// `EngineLoopV2.speculativeCommandBufferRowTokens` tokens (decode and
    /// verification rows, or a prompt chunk that short); rounds with a longer
    /// row keep MLX's defaults unless covered by the wider limits below.
    var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { get }
    /// Limits for single-row wide copied-verify rounds (`CBv2CopiedWide.widths`,
    /// e.g. 32 tokens) whose small activations would otherwise trip MLX's
    /// default 40-50 MB input cap on every MoE expert bank.
    var wideSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? { get }
}

extension CBv2DecodeCommandBufferLimitsProviding {
    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
    public var wideSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? { nil }
}

extension EngineLoopV2 {
    /// Longest row of a speculative round that takes the speculative limits.
    static let speculativeCommandBufferRowTokens = 8

    /// Runs one step's graph construction and evaluation with the model's
    /// decode command-buffer limits when `plan` is a plain decode step, its
    /// speculative limits for narrow or single-row wide copied-verify MTP
    /// rounds. Prompt chunks keep MLX's defaults.
    func withDecodeCommandBuffers<R>(
        _ plan: CBv2StepPlan, speculative: Bool = false, _ body: () throws -> R
    ) rethrows -> R {
        guard let provider = model as? CBv2DecodeCommandBufferLimitsProviding,
            !plan.assignments.isEmpty
        else { return try body() }
        let limits: GPU.CommandBufferLimits?
        if speculative {
            if plan.assignments.allSatisfy({
                $0.numTokens <= Self.speculativeCommandBufferRowTokens
            }) {
                limits = provider.speculativeCommandBufferLimits
            } else if plan.assignments.count == 1,
                CBv2CopiedWide.widths.contains(plan.assignments[0].numTokens)
            {
                limits = provider.wideSpeculativeCommandBufferLimits
            } else {
                limits = nil
            }
        } else {
            limits =
                plan.assignments.allSatisfy({ $0.numTokens == 1 })
                ? provider.decodeCommandBufferLimits : nil
        }
        guard let limits else { return try body() }
        return try GPU.withCommandBufferLimits(limits, body)
    }
}
