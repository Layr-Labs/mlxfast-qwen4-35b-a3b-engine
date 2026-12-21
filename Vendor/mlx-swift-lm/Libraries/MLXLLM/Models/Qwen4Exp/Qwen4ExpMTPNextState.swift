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

    private static let statsLock = NSLock()
    nonisolated(unsafe) private static var reuseHits = 0
    nonisolated(unsafe) private static var reuseMisses = 0

    static func reuseSnapshot() -> (hits: Int, misses: Int) {
        statsLock.withLock { (reuseHits, reuseMisses) }
    }

    private static func recordReuse(hit: Bool) {
        statsLock.withLock {
            if hit { reuseHits += 1 } else { reuseMisses += 1 }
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
        guard strength != nil, window.ndim == 3, window.dim(0) == 1, window.dtype == .bfloat16,
            headMixed.dtype == .bfloat16, headMixed.shape == [1, 1, targetMixer.hiddenSize],
            window.dim(2) == targetMixer.hcCount * targetMixer.hiddenSize
        else { return nil }
        let last = window.dim(1) == 1 ? window : take(window, row, axis: 1)
        let targetMixed: MLXArray
        if let cached = Qwen4ExpFinalHCFused.cachedMixed(for: targetMixer, hyper: window),
            cached.dtype == .bfloat16, cached.shape == [1, window.dim(1), targetMixer.hiddenSize]
        {
            recordReuse(hit: true)
            targetMixed = window.dim(1) == 1 ? cached : take(cached, row, axis: 1)
        } else {
            recordReuse(hit: false)
            targetMixed = targetMixer.mix(last)
        }
        let streams = [1, targetMixer.hcCount, targetMixer.hiddenSize]
        return combine([last.reshaped(streams), headMixed, targetMixed])[0]
            .reshaped(last.shape)
    }

    private static let combine: @Sendable ([MLXArray]) -> [MLXArray] = {
        let scale = strength ?? 0
        return compile { args in
            let change = args[1].asType(.float32) - args[2].asType(.float32)
            return [(args[0].asType(.float32) + scale * change).asType(.bfloat16)]
        }
    }()

    /// Load-time warm of the compiled expression on the shapes `estimate`
    /// passes (target residual streams, head mixed, target mixed). The result
    /// is dropped; only the compiled pipeline is kept. Called from
    /// `Qwen4ExpFirstUse` (`DARKBLOOM_QWEN4_FIRST_USE_LATE=0` skips it).
    static func warm(
        streams: [Int] = [1, 4, 2048], hiddenSize: Int = 2048
    ) -> [MLXArray] {
        guard strength != nil else { return [] }
        let last = MLXArray.zeros(streams, dtype: .bfloat16)
        let headMixed = MLXArray.zeros([1, 1, hiddenSize], dtype: .bfloat16)
        let targetMixed = MLXArray.zeros([1, 1, hiddenSize], dtype: .bfloat16)
        return combine([last, headMixed, targetMixed])
    }
}
