// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The n-gram PLE layer's tail at prompt widths in one launch:
/// `hidden + (gated + silu(conv1d([state; normed])))`. MLX runs the depthwise
/// convolution (8,192 channels, four taps, dilation 3) as one small GEMM per
/// channel and 32 positions, 131,072 threadgroups for a 512-token window, after
/// a copy that joins the state and the window; SiLU and the two sums follow as
/// launches of their own.
///
/// Same bits: the four taps in fp32 in ascending order and one rounding (as
/// `Qwen4ExpGDNPrefillPrework` does for the DeltaNet convolution), then each
/// elementwise op at the activation dtype in the graph's order. Checked at load
/// on the real weights against that graph. Kill:
/// DARKBLOOM_QWEN4_PLE_PROMPT_TAIL=0.
enum Qwen4ExpPLEPromptTail {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_PROMPT_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var verified = false
    static let minimumWidth = 64
    static var active: Bool { enabled && verified }

    static func apply(
        hidden: MLXArray, gated: MLXArray, normed: MLXArray, state: MLXArray, conv: Conv1d,
        dilation: Int
    ) -> MLXArray? {
        guard active else { return nil }
        return launch(
            hidden: hidden, gated: gated, normed: normed, state: state, weight: conv.weight,
            dilation: dilation)
    }

    private static func launch(
        hidden: MLXArray, gated: MLXArray, normed: MLXArray, state: MLXArray, weight: MLXArray,
        dilation: Int
    ) -> MLXArray? {
        guard normed.ndim == 3, normed.dim(0) == 1, normed.dim(1) >= minimumWidth else {
            return nil
        }
        let (width, channels) = (normed.dim(1), normed.dim(2))
        guard channels % 4 == 0, weight.shape == [channels, 4, 1],
            state.shape == [1, 3 * dilation, channels], hidden.shape == normed.shape,
            gated.shape == normed.shape,
            [hidden, gated, normed, state, weight].allSatisfy({ $0.dtype == .bfloat16 })
        else { return nil }
        return kernel(
            [hidden, gated, normed, state, weight],
            template: [("T", DType.bfloat16), ("C", channels), ("D", dilation)],
            grid: (channels / 4, width, 1), threadGroup: (256, 1, 1),
            outputShapes: [normed.shape], outputDTypes: [.bfloat16])[0]
    }

    static func preCheck(conv: Conv1d, channels: Int, dilation: Int) {
        guard enabled, Device.defaultDevice().deviceType == .gpu else { return }
        verified = qwen4PromptLaunchMatches("qwen4-ple-prompt-tail") {
            var differing = -1
            for (index, scale) in [Float(0.05), 1, 20].enumerated() {
                func noise(_ rows: Int, _ k: Int) -> MLXArray {
                    (MLXRandom.normal(
                        [1, rows, channels], key: MLXRandom.key(UInt64(6_100 + 10 * index + k)))
                        * scale).asType(.bfloat16)
                }
                let (hidden, gated, normed) = (noise(512, 0), noise(512, 1), noise(512, 2))
                let state = noise(3 * dilation, 3)
                guard
                    let got = launch(
                        hidden: hidden, gated: gated, normed: normed, state: state,
                        weight: conv.weight, dilation: dilation)
                else { break }
                let want = hidden + (gated + silu(conv(concatenated([state, normed], axis: 1))))
                differing =
                    max(0, differing)
                    + notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16)).asType(.int32)
                    .sum().item(Int.self)
            }
            return differing
        }
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_prompt_tail",
        inputNames: ["hidden", "gated", "xn", "st", "w"], outputNames: ["y"],
        source: """
            const int c0 = int(thread_position_in_grid.x) * 4;
            const int t = int(thread_position_in_grid.y);
            constexpr int KEPT = 3 * D;
            vec<T, 4> x[4];
            for (int j = 0; j < 4; ++j) {
                const int r = t + j * D;
                x[j] = r < KEPT
                    ? *(const device vec<T, 4>*)(st + size_t(r) * C + c0)
                    : *(const device vec<T, 4>*)(xn + size_t(r - KEPT) * C + c0);
            }
            const size_t at = size_t(t) * C + c0;
            for (int i = 0; i < 4; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    acc += static_cast<float>(x[j][i])
                        * static_cast<float>(w[(c0 + i) * 4 + j]);
                }
                const T conv = static_cast<T>(acc);
                const T act = conv * PLETailSigmoid()(conv);
                const T inner = gated[at + i] + act;
                y[at + i] = hidden[at + i] + inner;
            }
            """,
        header: """
            struct PLETailSigmoid {
              template <typename U>
              U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            """,
        ensureRowContiguous: true)
}
