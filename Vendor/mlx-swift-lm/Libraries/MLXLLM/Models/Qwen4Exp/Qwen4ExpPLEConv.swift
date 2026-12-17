// Copyright © 2026 Eigen Labs.
//
// The PLE layer's depthwise causal conv (kernel 4, dilation 3, one channel
// per group) of a prompt window in one launch. MLX runs this conv as an
// implicit GEMM (`implicit_gemm_conv_2d`: dilation != 1 misses its depthwise
// fast path). Here each output is the same expression: the taps'
// `float(x) * float(w)` products (exact in FP32 for BF16 operands) added in
// tap order from zero and rounded once to BF16. The
// first window of a process is also run through `conv1d` and compared bit
// for bit; a mismatch keeps `conv1d` for the process.
// Kill: DARKBLOOM_QWEN4_PLE_DWCONV=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEConv {
    static let envFlag = "DARKBLOOM_QWEN4_PLE_DWCONV"
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Prompt windows only; decode and verify rows keep `conv1d`.
    static let minimumRows = 64

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdict: Bool?

    /// `conv(convInput)` for `convInput [B, L, C]` (BF16, row contiguous),
    /// or nil where it does not apply.
    static func apply(_ conv: Conv1d, _ convInput: MLXArray, dilation: Int) -> MLXArray? {
        guard enabled, lock.withLock({ verdict }) != false, conv.bias == nil,
            convInput.ndim == 3, convInput.dtype == .bfloat16
        else { return nil }
        let weight = conv.weight
        let channels = convInput.dim(2)
        guard weight.ndim == 3, weight.dim(0) == channels, weight.dim(2) == 1,
            weight.dtype == .bfloat16, dilation >= 1, conv.dilation == dilation,
            conv.groups == channels, conv.stride == 1, conv.padding == 0
        else { return nil }
        let taps = weight.dim(1)
        let rows = convInput.dim(1) - (taps - 1) * dilation
        guard rows >= minimumRows else { return nil }
        let batch = convInput.dim(0)
        let out = kernel(
            [convInput, weight],
            template: [
                ("C", channels), ("KS", taps), ("DIL", dilation), ("ROWS", rows),
                ("L", convInput.dim(1)),
            ],
            grid: (channels, rows, batch), threadGroup: (256, 1, 1),
            outputShapes: [[batch, rows, channels]], outputDTypes: [.bfloat16])[0]
        if lock.withLock({ verdict }) == true { return out }
        // First window: compare with the module's conv bit for bit.
        let reference = conv(convInput)
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(out, reference)
        var differing = -1
        if out.shape == reference.shape, out.dtype == reference.dtype {
            differing = notEqual(out.view(dtype: .uint16), reference.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
        }
        lock.withLock { verdict = differing == 0 }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-ple-dwconv] self-check "
                    + (differing == 0 ? "ok" : "MISMATCH \(differing); off") + "\n").utf8))
        return reference
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_dwconv",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: """
            const uint c = thread_position_in_grid.x;
            const uint t = thread_position_in_grid.y;
            const uint b = thread_position_in_grid.z;
            if (c >= uint(C) || t >= uint(ROWS)) { return; }
            const device bfloat16_t* xb = x + size_t(b) * size_t(L) * size_t(C);
            float acc = 0.0f;
            for (int j = 0; j < KS; ++j) {
              acc += static_cast<float>(xb[(size_t(t) + size_t(j * DIL)) * size_t(C) + c])
                  * static_cast<float>(w[c * KS + j]);
            }
            y[(size_t(b) * size_t(ROWS) + t) * size_t(C) + c] = static_cast<bfloat16_t>(acc);
            """)
}
