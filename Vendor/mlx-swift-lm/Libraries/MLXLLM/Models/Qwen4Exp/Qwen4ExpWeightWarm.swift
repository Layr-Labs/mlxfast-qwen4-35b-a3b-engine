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
    struct Span: Hashable, Sendable {
        let first: Int
        let second: Int
        let checkLayoutOnDevice: Bool
        var mixer = false

        var counts: [Int] {
            if second == 0 { return [first] }
            return mixer ? [first, second, second] : [first, second]
        }
    }

    /// The descriptor is reusable. The actual views and anchor are bound
    /// on each call, both for the sibling HC read and the separate launch.
    struct Read {
        let span: Span
        let banks: [MLXArray]

        func touch(_ anchor: MLXArray) -> [MLXArray] {
            guard let plan = launch(span) else { return [] }
            switch banks.count {
            case 1: return plan([banks[0], anchor])
            case 2: return plan([banks[0], banks[1], anchor])
            case 3: return plan([banks[0], banks[1], banks[2], anchor])
            default: return []
            }
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var launches: [Span: MLXFast.MLXFastKernel.Launch] = [:]

    private static func launch(_ span: Span) -> MLXFast.MLXFastKernel.Launch? {
        lock.withLock {
            if let hit = launches[span] { return hit }
            // Calibration can be the first call. A failed descriptor must
            // never poison the ordinary serving path or its next attempt.
            let built = try? withError { fault in
                let name: String
                if span.mixer {
                    name = span.second > 0 ? "qwen4_weight_warm_hc_up_shared" : "qwen4_weight_warm_hc_up"
                } else if span.checkLayoutOnDevice {
                    name = "qwen4_weight_warm_projection"
                } else {
                    name = span.second > 0 ? "qwen4_weight_warm_pair" : "qwen4_weight_warm"
                }
                let lines = span.counts
                let threads = groups * threadsPerGroup
                let kernel = MLXFast.metalKernel(
                    name: name, inputNames: lines.indices.map { "weight\($0)" } + ["anchor"],
                    outputNames: ["sink"], source: source(banks: lines.count),
                    ensureRowContiguous: span.checkLayoutOnDevice)
                try fault.check()
                return kernel.prepare(
                    template: lines.enumerated().map { ("LINES\($0)", $1 as any KernelTemplateArg) },
                    grid: (threads, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
                    outputShapes: [[threads / 32]], outputDTypes: [.uint32])
            }
            if let built, launches.count < 8 { launches[span] = built }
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
        guard let read = mixerRead(input, mixerUp: mixerUp, weights: weights, anchor: anchor),
            let touch = read.touch(anchor).first
        else { return before(input, .sharedExpert, weights: weights, anchor: anchor) }
        return depends(input: input, dependencies: [touch])
    }

    static func mixerRead(
        _ input: MLXArray, mixerUp: MLXArray?, weights: [MLXArray], anchor: MLXArray
    ) -> Read? {
        guard let mixerUp, input.ndim == 3, input.dim(0) == 1, input.dim(2) == 2048,
            (2 ... 4).contains(input.dim(1)), input.dtype == .bfloat16,
            anchor.ndim == 3, anchor.shape3 == input.shape3, anchor.dtype == input.dtype
        else { return nil }
        let mask = input.dim(1) == 4 ? fourRowWindows : windows
        let shared = mask.contains(.sharedExpert)
        guard mask.contains(.mixerUp), maximumBytes >= (shared ? 4 : 2) * 1_048_576,
            Device.defaultDevice().deviceType == .gpu, ready(mixerUp, 8192, 64),
            !shared || (weights.count == 2 && weights.allSatisfy { ready($0, 512, 512) })
        else { return nil }
        return Read(span: mixerSpan(shared), banks: shared ? [mixerUp] + weights : [mixerUp])
    }

    private static func mixerSpan(_ shared: Bool) -> Span {
        Span(first: 16384, second: shared ? 8192 : 0, checkLayoutOnDevice: false, mixer: true)
    }

    // Never force an eval or a contiguous copy for a speculative read.
    private static func ready(_ weight: MLXArray, _ rows: Int, _ cols: Int) -> Bool {
        var available = false
        var contiguous = false
        return weight.dtype == .uint32 && weight.ndim == 2 && weight.shape2 == (rows, cols)
            && _mlx_array_is_available(&available, weight.ctx) == 0 && available
            && _mlx_array_is_row_contiguous(&contiguous, weight.ctx) == 0 && contiguous
    }

    /// `input`, ordered after a read of the first bytes of `weights` that may
    /// start as soon as `anchor` exists. `input` itself where not covered.
    static func before(
        _ input: MLXArray, _ window: Window, weights: [MLXArray], anchor: MLXArray
    ) -> MLXArray {
        guard let read = read(input, window, weights: weights) else { return input }
        let outputs = read.touch(anchor)
        guard outputs.count == 1 else { return input }
        return depends(input: input, dependencies: outputs)
    }

    // Resolve layout and readiness on the live weights. Tracers cannot
    // provide these. Compiled GDN retains only the selected launch.
    static func plan(_ window: Window, rows: Int, weights: [MLXArray])
        -> MLXFast.MLXFastKernel.Launch?
    {
        read(window, rows: rows, weights: weights).flatMap { launch($0.span) }
    }

    static func read(_ input: MLXArray, _ window: Window, weights: [MLXArray]) -> Read? {
        guard input.ndim == 3, input.dim(0) == 1 else { return nil }
        return read(window, rows: input.dim(1), weights: weights)
    }

    private static func read(_ window: Window, rows: Int, weights: [MLXArray]) -> Read? {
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
        return Read(
            span: Span(first: first, second: second, checkLayoutOnDevice: view), banks: weights)
    }

    private static func source(banks: Int) -> String {
        """
        const uint threads = threads_per_grid.x;
        const uint tid = thread_position_in_grid.x;

        """ + checksum(banks: banks)
    }

    static func checksum(banks: Int) -> String {
        """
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
}
