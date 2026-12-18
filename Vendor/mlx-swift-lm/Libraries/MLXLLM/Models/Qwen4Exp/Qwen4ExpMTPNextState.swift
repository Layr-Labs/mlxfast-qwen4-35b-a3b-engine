// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The hidden state that drafts a head round's second token.
//
// The MTP head is trained on the target's residual (4 streams of 2048 before
// the final mixer). Its second step used to read the head's own residual,
// which lies in the head's space: over 1,142 rounds of ten local prompts its
// mean cosine with the target's next residual was 0.48. The target's last
// residual, unchanged, reaches 0.65. Adding the change the head predicts in
// the mixed output, the one space both models share, reaches 0.68:
//
//     next = last + strength * (headMix(headResidual) - targetMix(last))
//
// Drafts only: the target still verifies every token. The estimate joins the
// fold behind the verification, so the host waits for nothing new.
// `DARKBLOOM_QWEN4_MTP_NEXT_STATE`: 0/off keeps the head's residual, a
// positive number sets the strength.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpMTPNextState {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_NEXT_STATE"
    static let defaultStrength: Float = 0.5

    static func strength(_ raw: String?) -> Float? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return defaultStrength }
        if ["0", "false", "no", "off"].contains(raw) { return nil }
        guard let value = Float(raw), value.isFinite, value > 0 else { return defaultStrength }
        return value
    }
    static let strength = strength(Qwen4ExpEnvironment.snapshot[envFlag])

    static let reuseTargetMixedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_REUSE_TARGET_MIXED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return !["0", "false", "no", "off"].contains(raw)
    }()

    private static let mixedLock = NSLock()
    nonisolated(unsafe) private static var cachedResidualPtr: UnsafeMutableRawPointer?
    nonisolated(unsafe) private static var cachedMixed: MLXArray?

    static func recordTargetMixed(residual: MLXArray, mixed: MLXArray) {
        guard strength != nil, reuseTargetMixedEnabled else { return }
        if residual.ndim == 3, residual.dim(0) == 1, residual.dim(1) <= 16 {
            mixedLock.withLock {
                cachedResidualPtr = residual.ctx.ctx
                cachedMixed = mixed
            }
        } else {
            clearCachedTargetMixed()
        }
    }

    static func clearCachedTargetMixed() {
        mixedLock.withLock {
            cachedResidualPtr = nil
            cachedMixed = nil
        }
    }

    private static func takeTargetMixed(for window: MLXArray) -> MLXArray? {
        mixedLock.withLock {
            guard let m = cachedMixed, cachedResidualPtr == window.ctx.ctx else {
                cachedResidualPtr = nil
                cachedMixed = nil
                return nil
            }
            cachedResidualPtr = nil
            cachedMixed = nil
            return m
        }
    }

    /// - Parameters:
    ///   - window: the target's residual rows `[1, W, 4 * D]`.
    ///   - row: the accepted row, an int32 `[1]`.
    ///   - headMixed: the head's mixed output at that row `[1, 1, D]`.
    /// - Returns: `[1, 1, 4 * D]`, or nil where the estimate does not apply.
    static func estimate(
        window: MLXArray, row: MLXArray, headMixed: MLXArray, targetMixer: Qwen4ExpGatedResidual
    ) -> MLXArray? {
        let reused = reuseTargetMixedEnabled ? takeTargetMixed(for: window) : nil
        guard strength != nil, window.ndim == 3, window.dim(0) == 1, window.dtype == .bfloat16,
            headMixed.dtype == .bfloat16, headMixed.shape == [1, 1, targetMixer.hiddenSize],
            window.dim(2) == targetMixer.hcCount * targetMixer.hiddenSize
        else { return nil }
        let last = window.dim(1) == 1 ? window : take(window, row, axis: 1)
        let baseMixed: MLXArray
        if let reused, reused.dtype == .bfloat16,
            reused.shape == [1, window.dim(1), targetMixer.hiddenSize]
        {
            baseMixed = reused.dim(1) == 1 ? reused : take(reused, row, axis: 1)
        } else {
            baseMixed = targetMixer.mix(last)
        }
        let streams = [1, targetMixer.hcCount, targetMixer.hiddenSize]
        return combine([last.reshaped(streams), headMixed, baseMixed])[0]
            .reshaped(last.shape)
    }

    private static let combine: @Sendable ([MLXArray]) -> [MLXArray] = {
        let scale = strength ?? 0
        return compile { args in
            let change = args[1].asType(.float32) - args[2].asType(.float32)
            return [(args[0].asType(.float32) + scale * change).asType(.bfloat16)]
        }
    }()
}
