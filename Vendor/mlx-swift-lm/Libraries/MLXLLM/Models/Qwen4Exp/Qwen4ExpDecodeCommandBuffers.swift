// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Command-buffer limits for the native Qwen4 stack's plain decode steps and
/// short MTP rounds (see `MLXLMCommon.CBv2DecodeCommandBufferLimitsProviding`).
///
/// MLX's defaults commit after 40-50 kernel dispatches or 40-50 MB of distinct
/// inputs. A Qwen4 layer's routed expert banks exceed that on every MoE
/// projection (the 35B-A3B fused 4-bit gate/up bank alone is about 270 MB; the
/// Flash-Next banks are larger), so a decode step committed after almost every
/// expert projection and waited on MLX's ten command buffers in flight instead
/// of encoding ahead of the GPU. These steps commit by dispatch count only:
/// weights and KV segments add no memory. Prefill chunks keep MLX's defaults.
/// Results do not depend on the partitioning (each dispatch encodes the same
/// kernel with the same inputs; only the commit boundaries move).
enum Qwen4ExpDecodeCommandBuffers {
    static let decodeKey = "DARKBLOOM_QWEN4_DECODE_CB_OPS"
    static let mtpKey = "DARKBLOOM_QWEN4_MTP_CB_OPS"
    static let wideMTPKey = "DARKBLOOM_QWEN4_WIDE_MTP_CB_OPS"

    /// Dispatches per command buffer unless overridden: Inkling2's measured
    /// value for a hybrid model whose expert banks pass MLX's input bound.
    static let defaultOperations = 400
    /// Wide copied-verify rounds are shorter than plain decode; a smaller
    /// buffer lets the CPU encode further ahead of the GPU.
    static let wideDefaultOperations = 128

    /// A whole number of operations; 0 or less is nil (MLX's defaults); unset
    /// or anything else is `fallback`.
    static func operations(_ raw: String?, fallback: Int = defaultOperations) -> Int? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw)
        else { return fallback }
        return value > 0 ? value : nil
    }

    static func limits(_ raw: String?, fallback: Int = defaultOperations) -> GPU.CommandBufferLimits? {
        operations(raw, fallback: fallback).map { GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20) }
    }

    /// Read once per process. `DARKBLOOM_QWEN4_DECODE_CB_OPS=0` restores MLX's
    /// defaults for plain decode; `DARKBLOOM_QWEN4_MTP_CB_OPS=0` for narrow MTP;
    /// `DARKBLOOM_QWEN4_WIDE_MTP_CB_OPS=0` for single-row wide copied-verify
    /// rounds (their 270 MB expert banks otherwise cut a buffer after almost
    /// every MoE projection). Wide MTP defaults to 128 operations; `=400`
    /// restores the previous default.
    static let decode = limits(ProcessInfo.processInfo.environment[decodeKey])
    static let mtp = limits(ProcessInfo.processInfo.environment[mtpKey])
    static let wideMTP = limits(ProcessInfo.processInfo.environment[wideMTPKey], fallback: wideDefaultOperations)

    /// Tests only: replaces the environment's choice for both kinds of step
    /// (`.some(nil)` keeps MLX's defaults). Set it only from a serialized test
    /// while no engine runs.
    nonisolated(unsafe) static var overrideForTesting: GPU.CommandBufferLimits??

    static var currentDecode: GPU.CommandBufferLimits? { overrideForTesting ?? decode }
    static var currentMTP: GPU.CommandBufferLimits? { overrideForTesting ?? mtp }
    static var currentWideMTP: GPU.CommandBufferLimits? { overrideForTesting ?? wideMTP }
}

extension Qwen4ExpTextModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        Qwen4ExpDecodeCommandBuffers.currentDecode
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        Qwen4ExpDecodeCommandBuffers.currentMTP
    }

    public var wideSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        Qwen4ExpDecodeCommandBuffers.currentWideMTP
    }
}

extension Qwen4ExpModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        languageModel.decodeCommandBufferLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        languageModel.speculativeCommandBufferLimits
    }

    public var wideSpeculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        languageModel.wideSpeculativeCommandBufferLimits
    }
}
