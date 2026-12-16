// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// The n-gram PLE layer's elementwise tails as compiled kernels:
///
/// - the gate after its row sum: `g / sqrt(H)`, then
///   `sign(g) * sqrt(max(|g|, 1e-6))`, `sigmoid`, times the value row
///   (eight launches become one);
/// - the residual `hidden + (gated + conv)` (two launches become one).
///
/// `compile` fuses each chain into one kernel and keeps every op at its traced
/// dtype and in its order, so every element is the unfused chain's. The two
/// scalars the gate uses (`sqrt(H)` and `1e-6` in the gate's dtype) are made
/// once per dtype by the same conversions the unfused chain runs on every
/// forward. A load-time check compares both kernels with the unfused ops bit
/// for bit; a mismatch keeps the unfused ops.
/// Kill switch: `DARKBLOOM_QWEN4_PLE_FUSED_TAIL=0`.
enum Qwen4ExpPLEFusedTail {
    static let environmentKey = "DARKBLOOM_QWEN4_PLE_FUSED_TAIL"

    static let enabledByEnvironment: Bool = {
        guard Qwen4ExpFusions.isEnabled else { return false }
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    nonisolated(unsafe) private static var constants: [String: (divisor: MLXArray, floor: MLXArray)] =
        [:]

    /// Tests only (nil: the load-time check's verdict).
    @TaskLocal static var enabledOverride: Bool?

    static var isEnabled: Bool {
        enabledOverride ?? (enabledByEnvironment && lock.withLock { verified })
    }

    /// On, and every operand at the checked dtype (bf16).
    static func applies(_ operands: MLXArray...) -> Bool {
        isEnabled && operands.allSatisfy { $0.dtype == .bfloat16 }
    }

    /// `sqrt(hiddenSize)` and `1e-6` as the unfused chain makes them: the
    /// first through the scalar operand conversion of `gate / Float`, the
    /// second through `MLXArray(Float).asType(dtype)`.
    static func scalars(hiddenSize: Int, dtype: DType) -> (divisor: MLXArray, floor: MLXArray) {
        lock.lock()
        defer { lock.unlock() }
        let key = "\(hiddenSize)-\(dtype)"
        if let cached = constants[key] { return cached }
        let made = (
            divisor: sqrt(Float(hiddenSize)).asMLXArray(dtype: dtype),
            floor: MLXArray(Float(1e-6)).asType(dtype)
        )
        eval(made.divisor, made.floor)
        constants[key] = made
        return made
    }

    /// The unfused gate tail (`Qwen4ExpPLELayer.mix`): `rowSum` is
    /// `[..., hc, 1]`, `values` `[..., H]`; returns `[..., hc, H]`.
    static func unfusedGate(rowSum: MLXArray, values: MLXArray, hiddenSize: Int) -> MLXArray {
        var gate = rowSum / sqrt(Float(hiddenSize))
        // Fusion `mx.maximum(mx.abs(gate), 1e-6)`: the Python scalar is weak
        // and takes the gate's dtype. A bare `MLXArray(Float(1e-6))` is a
        // strong float32 scalar that promoted the whole PLE output — and the
        // residual entering the next hyper-connection — to float32, so that
        // layer computed at a different precision than the qwen4 reference
        // and the HC hybrid kernel declined its bf16-only shape there.
        let floor = MLXArray(Float(1e-6)).asType(gate.dtype)
        gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), floor))
        return sigmoid(gate) * values.expandedDimensions(axis: -2)
    }

    /// The gate tail as one kernel (`unfusedGate`'s ops on the cached scalars).
    static func gate(rowSum: MLXArray, values: MLXArray, hiddenSize: Int) -> MLXArray {
        let s = scalars(hiddenSize: hiddenSize, dtype: rowSum.dtype)
        return gateCompiled([rowSum, values, s.divisor, s.floor])[0]
    }

    private static let gateCompiled: @Sendable ([MLXArray]) -> [MLXArray] = compile { args in
        var gate = args[0] / args[2]
        gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), args[3]))
        return [sigmoid(gate) * args[1].expandedDimensions(axis: -2)]
    }

    /// `hidden + (gated + conv)` as one kernel.
    static func residual(hidden: MLXArray, gated: MLXArray, conv: MLXArray) -> MLXArray {
        residualCompiled([hidden, gated, conv])[0]
    }

    private static let residualCompiled: @Sendable ([MLXArray]) -> [MLXArray] = compile { args in
        [args[0] + (args[1] + args[2])]
    }

    private static func bitEqual(_ x: MLXArray, _ y: MLXArray) -> Bool {
        guard x.shape == y.shape, x.dtype == y.dtype else { return false }
        let word: DType = x.dtype.size == 4 ? .uint32 : .uint16
        return arrayEqual(x.view(dtype: word), y.view(dtype: word)).item(Bool.self)
    }

    /// Compares both kernels with the unfused ops on random windows of the
    /// verify and decode widths (and one prompt-sized window), bit for bit.
    /// Sets the verdict `isEnabled` reads.
    static func selfCheck(hcCount: Int, hiddenSize: Int, dtype: DType = .bfloat16) -> (
        checked: Int, failed: Int
    ) {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu else {
            return (0, 0)
        }
        var checked = 0
        var failed = 0
        for (index, width) in [1, 2, 4, 8, 64].enumerated() {
            let base = UInt64(4242 + 16 * index)
            func rnd(_ shape: [Int], _ k: UInt64, _ mul: Float) -> MLXArray {
                (MLXRandom.normal(shape, key: MLXRandom.key(base &+ k)) * mul).asType(dtype)
            }
            // Row sums span the floor, small and large magnitudes, both signs
            // and exact zeros.
            let slots = MLXArray.arange(0, width * hcCount, dtype: .int32)
                .reshaped([1, width, hcCount, 1])
            var rowSum = rnd([1, width, hcCount, 1], 1, 40)
            rowSum = MLX.where(
                slots % 3 .== 0, rowSum * MLXArray(Float(1e-7)).asType(dtype), rowSum)
            rowSum = MLX.where(slots .== 1, MLXArray.zeros(like: rowSum), rowSum)
            let values = rnd([1, width, hiddenSize], 2, 1)
            let hidden = rnd([1, width, hcCount * hiddenSize], 3, 2)
            let conv = rnd([1, width, hcCount * hiddenSize], 4, 0.5)
            eval(rowSum, values, hidden, conv)
            let reference = unfusedGate(rowSum: rowSum, values: values, hiddenSize: hiddenSize)
            let fused = gate(rowSum: rowSum, values: values, hiddenSize: hiddenSize)
            checked += 1
            if !bitEqual(reference, fused) { failed += 1 }
            let gated = reference.reshaped(hidden.shape)
            let sumReference = hidden + (gated + conv)
            let sumFused = residual(hidden: hidden, gated: gated, conv: conv)
            checked += 1
            if !bitEqual(sumReference, sumFused) { failed += 1 }
        }
        lock.withLock { verified = failed == 0 && checked > 0 }
        return (checked, failed)
    }
}

extension Qwen4ExpTextModel {
    /// The PLE fused tails' load-time self-check (`Qwen4ExpPLEFusedTail`).
    func preparePLEFusedTailSelfCheck() {
        guard Qwen4ExpPLEFusedTail.enabledByEnvironment,
            model.layers.contains(where: { $0.ple != nil })
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = Qwen4ExpPLEFusedTail.selfCheck(
            hcCount: configuration.hcCount, hiddenSize: configuration.hiddenSize)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-ple-fused-tail] load-time self-check: \(result.checked) probes, "
            + "\(result.checked - result.failed) ok, \(result.failed) mismatched "
            + "(any mismatch keeps the unfused ops), active=\(Qwen4ExpPLEFusedTail.isEnabled), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}
