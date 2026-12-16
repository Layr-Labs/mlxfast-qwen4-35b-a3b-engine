// Copyright © 2026 Eigen Labs.
//
// The prompt MoE's slot-order weighted unsort and the gated shared-expert add
// (`combined + sigmoid(gate) * shared`) in one launch, so the `[T, 2048]`
// combined rows are not written and read back. The same per-element ops in the
// same order and types: the unsort's bf16 multiply-then-add loop, then MLX's
// Sigmoid, Multiply and Add functors on bf16 values, as the compiled combine
// runs them. Checked bit for bit at load (`selfCheck`); used only after it
// passes. Source: FRIEND 3 / friend 2 lit-pre-002, ported on top of main's own
// counting sort. Kill DARKBLOOM_QWEN4_MOE_SHARED_FOLD=0.

import Foundation
import MLX
import MLXLMCommon
import MLXRandom

enum Qwen4ExpMoESharedFold {
    static let envFlag = "DARKBLOOM_QWEN4_MOE_SHARED_FOLD"
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        // Default off: regressed hosted M5 Max prefill (1.254-1.268x vs 1.277x).
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()
    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedFlag = false
    /// On only after the load-time check passed (`selfCheck`).
    static var enabled: Bool { enabledByEnvironment && lock.withLock { verifiedFlag } }

    /// The fold against the two launches it replaces (`weightedExpertUnsort`, then
    /// `Qwen4ExpFusions.sharedExpertCombine`) on synthetic windows, bit for bit.
    static func selfCheck() -> (checked: Int, failed: Int) {
        guard enabledByEnvironment else { return (0, 0) }
        var checked = 0
        var failed = 0
        for (index, tokens) in [512, 128, 200].enumerated() {
            let hidden = 2048
            let keys = MLXRandom.split(key: MLXRandom.key(UInt64(55_000 + index)), into: 5)
            let rows = tokens * 8
            let sorted = (MLXRandom.normal([rows, hidden], key: keys[0]) * 2).asType(.bfloat16)
            let inverse = argSort(MLXRandom.uniform(0 ..< 1, [rows], key: keys[1])).asType(.uint32)
            let weights = MLXRandom.uniform(0 ..< 1, [tokens, 8], key: keys[2]).asType(.bfloat16)
            let gate = (MLXRandom.normal([1, tokens, 1], key: keys[3]) * 2).asType(.bfloat16)
            let shared = MLXRandom.normal([1, tokens, hidden], key: keys[4]).asType(.bfloat16)
            let combined = weightedExpertUnsort(
                sortedOutputs: sorted, inverseOrder: inverse, weights: weights
            ).reshaped([1, tokens, hidden])
            let want = Qwen4ExpFusions.sharedExpertCombine(combined, gate, shared)
            let got = kernelApply(
                sortedOutputs: sorted, inverseOrder: inverse, weights: weights,
                sharedGate: gate, sharedY: shared
            ).reshaped([1, tokens, hidden])
            eval(want, got)
            checked += 1
            let same =
                got.shape == want.shape && got.dtype == want.dtype
                && arrayEqual(got.view(dtype: .uint16), want.view(dtype: .uint16)).item(Bool.self)
            if !same { failed += 1 }
        }
        lock.withLock { verifiedFlag = checked > 0 && failed == 0 }
        return (checked, failed)
    }

    /// The operands `weightedExpertUnsort` and the compiled shared combine take
    /// on this path: bf16 sorted rows `[R, H]`, uint32 inverse `[R]`, bf16
    /// weights `[T, K]`, bf16 gate with T elements, bf16 shared rows `[.., H]`.
    static func supports(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> Bool {
        guard enabled, sortedOutputs.ndim == 2, sortedOutputs.dtype == .bfloat16,
            sortedOutputs.dim(1) % 64 == 0, inverseOrder.ndim == 1,
            inverseOrder.dtype == .uint32, weights.ndim == 2, weights.dtype == .bfloat16,
            sortedOutputs.dim(0) == weights.size, inverseOrder.size == weights.size,
            sharedGate.dtype == .bfloat16, sharedGate.size == weights.dim(0),
            sharedY.dtype == .bfloat16, sharedY.size == weights.dim(0) * sortedOutputs.dim(1)
        else { return false }
        return true
    }

    /// `combined + sigmoid(gate) * shared` as `[T, H]`.
    static func apply(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> MLXArray {
        kernelApply(
            sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: weights,
            sharedGate: sharedGate, sharedY: sharedY)
    }

    static func kernelApply(
        sortedOutputs: MLXArray, inverseOrder: MLXArray, weights: MLXArray,
        sharedGate: MLXArray, sharedY: MLXArray
    ) -> MLXArray {
        let hidden = sortedOutputs.dim(1)
        let tokens = weights.dim(0)
        return kernel(
            [
                sortedOutputs, inverseOrder, weights, sharedGate.reshaped([tokens]),
                sharedY.reshaped([tokens, hidden]),
            ],
            template: [("T", sortedOutputs.dtype), ("K", weights.dim(1))],
            grid: (hidden, tokens, 1), threadGroup: (64, 4, 1),
            outputShapes: [[tokens, hidden]], outputDTypes: [.bfloat16])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_moe_unsort_shared",
        inputNames: ["sorted_outputs", "inverse_order", "weights", "shared_gate", "shared_y"],
        outputNames: ["output"],
        source: """
            uint feature = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y;

            T accumulator = (T)0;
            const uint assignment_base = token * (uint)K;
            for (uint slot = 0; slot < (uint)K; ++slot) {
                const uint assignment = assignment_base + slot;
                const uint sorted_row = (uint)inverse_order[assignment];
                // weighted_expert_unsort's bf16 multiply-then-reduce rounding.
                const T weighted = (T)(
                    (float)sorted_outputs[sorted_row * threads_per_grid.x + feature]
                    * (float)weights[assignment]);
                accumulator = accumulator + weighted;
            }
            // The compiled combine: each op rounded to T.
            const T gate = shared_gate[token];
            const T sig = Qwen4FoldSigmoid()(gate);
            const T prod = Qwen4FoldMultiply()(sig, (T)shared_y[token * threads_per_grid.x + feature]);
            output[token * threads_per_grid.x + feature] = Qwen4FoldAdd()(accumulator, prod);
            """,
        header: """
            // MLX's unary_ops.h Sigmoid and binary_ops.h Multiply / Add, renamed.
            struct Qwen4FoldSigmoid {
              template <typename T>
              T operator()(T x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            struct Qwen4FoldMultiply {
              template <typename T>
              T operator()(T x, T y) thread {
                return x * y;
              }
            };
            struct Qwen4FoldAdd {
              template <typename T>
              T operator()(T x, T y) thread {
                return x + y;
              }
            };
            """,
        ensureRowContiguous: true)
}
