// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Weight warm-up for decode and verify windows: while a launch that leaves GPU
// cores idle runs, a second small launch reads the first bytes of the weight
// bank the NEXT projection streams, so that projection can find them in the
// system-level cache instead of DRAM.
//
// No arithmetic. The launch XORs one word per 128-byte line into a small
// output nobody reads. `depends` orders it before the projection without
// making the projection read that output, and its only other input is an input
// of the launch it runs beside, so MLX's hazard tracking adds no barrier
// between the two. Every value the model computes is unchanged.
//
// The pattern is dadon's `slcTouchKernel` from the Inkling2 challenge
// (3b2d3c45, extended in 10446747 and d07cb223), applied to this model.
//
// Windows, by the launch they run beside:
//   1 DeltaNet in-projection / attention q projection, beside the HC launch
//   2 DeltaNet out-projection, beside the window step
//   4 shared expert gate/up, beside the HC launch
//   8 attention out-projection, beside the attention
// `DARKBLOOM_QWEN4_WEIGHT_WARM`: their mask for windows of up to three rows
// (`0`: off at every width). `DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR`: the mask for
// four rows, where the attention already fills the cores.
// `DARKBLOOM_QWEN4_WEIGHT_WARM_KB`: bytes read per window.

import Foundation
import MLX
import MLXFast
import MLXLMCommon

enum Qwen4ExpWeightWarm {
    struct Window: OptionSet {
        let rawValue: Int
        static let inProjection = Window(rawValue: 1)
        static let recurrentOut = Window(rawValue: 2)
        static let sharedExpert = Window(rawValue: 4)
        static let attentionOut = Window(rawValue: 8)
    }

    private static func mask(_ key: String, _ fallback: Int) -> Window {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["off", "false", "no"].contains(raw) { return [] }
        return Window(rawValue: Int(raw) ?? fallback)
    }

    /// Windows of one to three rows, and of four. Read once.
    static let windows = mask("DARKBLOOM_QWEN4_WEIGHT_WARM", 11)
    static let fourRowWindows: Window =
        windows.isEmpty ? [] : mask("DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR", 7)

    static let maximumBytes: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WEIGHT_WARM_KB"]
        return max(128, raw.flatMap { Int($0.trimmingCharacters(in: .whitespaces)) } ?? 4096) << 10
    }()

    static let lineBytes = 128
    /// Threadgroups per window, shared by its banks (the size the Inkling2
    /// entries found best on an M5 Max).
    static let groups = 16
    static let threadsPerGroup = 256

    /// `input`, ordered after a read of the first bytes of `weights` that may
    /// start as soon as `anchor` exists. `input` itself where not covered.
    static func before(
        _ input: MLXArray, _ window: Window, weights: [MLXArray], anchor: MLXArray
    ) -> MLXArray {
        guard input.ndim == 3, input.dim(0) == 1, input.dim(1) <= 4,
            (input.dim(1) < 4 ? windows : fourRowWindows).contains(window),
            Device.defaultDevice().deviceType == .gpu
        else { return input }
        let threads = groups * threadsPerGroup
        let bytes = weights.map { min(maximumBytes / weights.count, $0.nbytes) }
        guard (1 ... 2).contains(weights.count), weights.allSatisfy({ $0.dtype == .uint32 }),
            bytes.allSatisfy({ $0 / lineBytes >= threads })
        else { return input }
        let touch = (weights.count == 2 ? pairKernel : kernel)(
            weights + [anchor],
            template: zip(["LINES0", "LINES1"], bytes).map { ($0, $1 / lineBytes as any KernelTemplateArg) },
            grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
            outputShapes: [[threads / 32]], outputDTypes: [.uint32])[0]
        return depends(input: input, dependencies: [touch])
    }

    private static func source(banks: Int) -> String {
        """
        const uint threads = threads_per_grid.x;
        const uint tid = thread_position_in_grid.x;
        uint folded = 0;
        """
            + (0 ..< banks).map { bank in
                """

                const device uint* words\(bank) = (const device uint*)weight\(bank);
                for (uint line = tid; line < uint(LINES\(bank)); line += threads) {
                  folded ^= words\(bank)[line * 32u];
                }
                """
            }.joined()
            + """

            folded = simd_xor(folded);
            if (simd_is_first()) {
              sink[tid / 32u] = folded;
            }
            """
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm", inputNames: ["weight0", "anchor"], outputNames: ["sink"],
        source: source(banks: 1), ensureRowContiguous: false)
    private static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm_pair", inputNames: ["weight0", "weight1", "anchor"],
        outputNames: ["sink"], source: source(banks: 2), ensureRowContiguous: false)
}
