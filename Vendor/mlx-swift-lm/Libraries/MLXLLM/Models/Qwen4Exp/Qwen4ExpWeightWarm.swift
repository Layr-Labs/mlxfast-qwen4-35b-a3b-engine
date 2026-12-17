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
//  16 MLP mixer up-projection, beside its down projection (captured verify)
// Four rows combine the mixer with the existing shared-expert touch. For
// two and three rows keep the previous window mask to avoid another launch.
// `DARKBLOOM_QWEN4_WEIGHT_WARM`: their mask for windows of up to three rows
// (`0`: off at every width). `DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR`: the mask for
// four rows, where the attention already fills the cores.
// `DARKBLOOM_QWEN4_WEIGHT_WARM_KB`: bytes read per window.

import Cmlx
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
        static let mixerUp = Window(rawValue: 16)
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
        windows.isEmpty ? [] : mask("DARKBLOOM_QWEN4_WEIGHT_WARM_FOUR", 23)

    static let maximumBytes: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WEIGHT_WARM_KB"]
        return max(128, raw.flatMap { Int($0.trimmingCharacters(in: .whitespaces)) } ?? 4096) << 10
    }()

    static let lineBytes = 128
    /// Threadgroups per window, shared by its banks (the size the Inkling2
    /// entries found best on an M5 Max).
    static let groups = 16
    static let threadsPerGroup = 256

    // The configuration depends on the number of lines, never on a buffer,
    // a request, or the execution stream. The launch resolves its stream
    // when it is called. Retain only the small number of active geometries.
    private struct Span: Hashable {
        let first: Int
        let second: Int
        let checkLayoutOnDevice: Bool
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var launches: [Span: MLXFast.MLXFastKernel.Launch] = [:]

    private static func launch(_ span: Span) -> MLXFast.MLXFastKernel.Launch {
        lock.withLock {
            if let hit = launches[span] { return hit }
            var template: [(String, any KernelTemplateArg)] = [("LINES0", span.first)]
            if span.second > 0 { template.append(("LINES1", span.second)) }
            let threads = groups * threadsPerGroup
            let source = span.checkLayoutOnDevice ? viewKernel : (span.second > 0 ? pairKernel : kernel)
            let built = source.prepare(
                template: template, grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
                outputShapes: [[threads / 32]], outputDTypes: [.uint32])
            if launches.count < 8 { launches[span] = built }
            return built
        }
    }

    private static func lines(_ bank: MLXArray, budget: Int, checkedByKernel: Bool = false) -> Int {
        guard bank.dtype == .uint32 else { return 0 }
        if !checkedByKernel {
            var ready = false
            var contiguous = false
            guard _mlx_array_is_available(&ready, bank.ctx) == 0, ready,
                _mlx_array_is_row_contiguous(&contiguous, bank.ctx) == 0, contiguous
            else { return 0 }
        }
        // The Metal address is line * 32u in uint32 words.
        return min(budget / lineBytes, bank.nbytes / lineBytes, Int(UInt32.max) / 32)
    }

    // At A3B geometry the entire HC up bank fits in 2 MiB. Share a single
    // 4 MiB read with the two 1 MiB shared banks when that window is active.
    // A smaller budget keeps the previous schedule, including its byte cap.
    static func beforeMLP(
        _ input: MLXArray, mixerUp: MLXArray?, weights: [MLXArray], anchor: MLXArray
    ) -> MLXArray {
        func original() -> MLXArray {
            before(input, .sharedExpert, weights: weights, anchor: anchor)
        }
        guard let mixerUp, input.ndim == 3, input.dim(0) == 1, input.dim(2) == 2048,
            (2 ... 4).contains(input.dim(1)), input.dtype == .bfloat16,
            anchor.ndim == 3, anchor.shape3 == input.shape3, anchor.dtype == input.dtype
        else { return original() }
        let mask = input.dim(1) == 4 ? fourRowWindows : windows
        let shared = mask.contains(.sharedExpert)
        guard mask.contains(.mixerUp), maximumBytes >= (shared ? 4 : 2) * 1_048_576,
            Device.defaultDevice().deviceType == .gpu, ready(mixerUp, 8192, 64),
            !shared || (weights.count == 2 && weights.allSatisfy { ready($0, 512, 512) })
        else { return original() }
        let args = shared ? [mixerUp, weights[0], weights[1], anchor] : [mixerUp, anchor]
        guard let touch = (shared ? jointMixer : soloMixer)(args).first else { return original() }
        return depends(input: input, dependencies: [touch])
    }

    // Never force an eval or a contiguous copy for a speculative read.
    private static func ready(_ weight: MLXArray, _ rows: Int, _ cols: Int) -> Bool {
        var available = false
        var contiguous = false
        return weight.dtype == .uint32 && weight.ndim == 2 && weight.shape2 == (rows, cols)
            && _mlx_array_is_available(&available, weight.ctx) == 0 && available
            && _mlx_array_is_row_contiguous(&contiguous, weight.ctx) == 0 && contiguous
    }

    private static let soloMixer = mixerLaunch(shared: false)
    private static let jointMixer = mixerLaunch(shared: true)

    private static func mixerLaunch(shared: Bool) -> MLXFast.MLXFastKernel.Launch {
        let lines = shared ? [16384, 8192, 8192] : [16384]
        let threads = groups * threadsPerGroup
        return MLXFast.metalKernel(
            name: shared ? "qwen4_weight_warm_hc_up_shared" : "qwen4_weight_warm_hc_up",
            inputNames: lines.indices.map { "weight\($0)" } + ["anchor"],
            outputNames: ["sink"], source: source(banks: lines.count), ensureRowContiguous: false
        ).prepare(
            template: lines.enumerated().map { ("LINES\($0)", $1 as any KernelTemplateArg) },
            grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
            outputShapes: [[threads / 32]], outputDTypes: [.uint32])
    }

    /// `input`, ordered after a read of the first bytes of `weights` that may
    /// start as soon as `anchor` exists. `input` itself where not covered.
    static func before(
        _ input: MLXArray, _ window: Window, weights: [MLXArray], anchor: MLXArray
    ) -> MLXArray {
        guard input.ndim == 3, input.dim(0) == 1,
            let plan = plan(window, rows: input.dim(1), weights: weights)
        else { return input }
        let outputs = weights.count == 1
            ? plan([weights[0], anchor]) : plan([weights[0], weights[1], anchor])
        guard outputs.count == 1 else { return input }
        return depends(input: input, dependencies: outputs)
    }

    // Resolve readiness and physical layout on actual weights. A compiler
    // placeholder has neither. The launch itself carries no weight reference.
    static func plan(_ window: Window, rows: Int, weights: [MLXArray])
        -> MLXFast.MLXFastKernel.Launch?
    {
        guard (1 ... 4).contains(rows),
            (rows < 4 ? windows : fourRowWindows).contains(window),
            (1 ... 2).contains(weights.count), Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let threads = groups * threadsPerGroup
        let budget = maximumBytes / weights.count
        // The named QKV bank is a lazy leading view of the fused allocation.
        // Let MLX check its final strides when encoding the launch. This also
        // avoids forcing or copying a 16 MiB slice merely to inspect its flags.
        let view = weights.count == 1 && window == .inProjection
        let first = lines(weights[0], budget: budget, checkedByKernel: view)
        let second = weights.count == 2 ? lines(weights[1], budget: budget) : 0
        guard first >= threads, weights.count == 1 || second >= threads else { return nil }
        return launch(Span(first: first, second: second, checkLayoutOnDevice: view))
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

    private static let viewKernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm_projection", inputNames: ["weight0", "anchor"],
        outputNames: ["sink"], source: source(banks: 1), ensureRowContiguous: true)
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm", inputNames: ["weight0", "anchor"], outputNames: ["sink"],
        source: source(banks: 1), ensureRowContiguous: false)
    private static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_weight_warm_pair", inputNames: ["weight0", "weight1", "anchor"],
        outputNames: ["sink"], source: source(banks: 2), ensureRowContiguous: false)
}
