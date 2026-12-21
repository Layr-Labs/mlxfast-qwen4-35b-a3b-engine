// Copyright © 2026 Eigen Labs / Darkbloom.
// SPDX-License-Identifier: Apache-2.0
//
// Prompt pass: pull the first bytes the routed gate/up launch will stream
// into the system-level cache while the MLP mixer's two tensor-unit launches
// run (HC down, then HC up + tail). Those launches are compute bound and read
// little from DRAM; the routed gate/up that follows them (behind the router
// and the sort) is DRAM bound and streams the layer's whole expert panel bank.
//
// No arithmetic. Each touch XORs one word per 128-byte line of the panel bank
// into a small output nobody reads (the decode `Qwen4ExpWeightWarm` pattern).
// `depends` puts it in the graph right after the mixer launch it runs beside;
// its other input (`anchor`, the layer's input streams) was produced several
// barriers earlier, so MLX adds no barrier before it and it runs concurrently
// with that launch. The next dependent launch waits for both. Every value the
// model computes is unchanged (`depends` returns its input), and the load-time
// check compares the mixer and MoE outputs with and without the touches bit
// for bit.
//
// Read order. The served panel launch (`Qwen4ExpPrefillMoEAhead.Panel`) walks
// `gx` expert tiles for one column block, then the next column block, then
// the next `gx` tiles. A column block of one expert is contiguous in the panel
// layout (stripes of 32 rows, each with its K/64 panels). The touches follow
// that order with one tile per expert (512 rows x top-8 / 256 experts is about
// one 32-row tile each): touch A (beside HC down) takes the first
// `PFMOE_WARM_A_KB`, touch B (beside HC up + tail) the next `PFMOE_WARM_B_KB`,
// so the bytes read first are also the ones the gate/up meets first.
//
// Kill: `DARKBLOOM_QWEN4_PFMOE_WARM=0`. Sizes: `DARKBLOOM_QWEN4_PFMOE_WARM_A_KB`,
// `DARKBLOOM_QWEN4_PFMOE_WARM_B_KB` (default 16384 each; 0 drops that touch).

import Foundation
import MLX
import MLXFast
import MLXLMCommon

enum Qwen4ExpPrefillExpertWarm {
    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_WARM")

    private static func kilobytes(_ key: String, _ fallback: Int) -> Int {
        let raw = Qwen4ExpEnvironment.snapshot[key]?.trimmingCharacters(in: .whitespaces)
        guard let raw, let value = Int(raw), value >= 0 else { return fallback }
        return min(value, 262_144)
    }
    static let budgetA = kilobytes("DARKBLOOM_QWEN4_PFMOE_WARM_A_KB", 16384) << 10
    static let budgetB = kilobytes("DARKBLOOM_QWEN4_PFMOE_WARM_B_KB", 16384) << 10

    static let groups = 32
    static let threadsPerGroup = 256
    static let minimumTokens = 256

    private static let lock = NSLock()
    nonisolated(unsafe) private static var qualified = false

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-warm] \(message)\n".utf8))
    }

    /// The panel bank's read order, in 32-bit words.
    struct Order: Equatable {
        let segmentWords: Int
        let expertWords: Int
        let columnBlocks: Int
        let expertsPerGroup: Int
        let experts: Int
        var totalWords: Int { experts * expertWords }

        init?(_ panel: Qwen4ExpPrefillMoEAhead.Panel) {
            let w = panel.bank.weight
            guard panel.gateUp, w.ndim == 3, panel.data.dtype == .uint32 else { return nil }
            let experts = w.dim(0), n = w.dim(1), k = w.dim(2) * 8
            let bn = panel.bn256 ? 256 : 64
            let panelWords = panel.sb20 ? 276 : 288
            guard experts == 256, n % bn == 0, k % 64 == 0, panel.gx > 0,
                panel.data.size == experts * (n / 32) * (k / 64) * panelWords
            else { return nil }
            segmentWords = (bn / 32) * (k / 64) * panelWords
            expertWords = (n / 32) * (k / 64) * panelWords
            columnBlocks = n / bn
            self.experts = experts
            // One tile per expert; a group past the expert count walks them all.
            var perGroup = min(panel.gx, experts)
            while experts % perGroup != 0 { perGroup -= 1 }
            expertsPerGroup = perGroup
            guard segmentWords % 32 == 0, Int(UInt32.max) / 2 > totalWords else { return nil }
        }
    }

    /// The two touches of one layer's prompt pass.
    final class Pending: @unchecked Sendable {
        let data: MLXArray
        let order: Order
        let anchor: MLXArray

        init(data: MLXArray, order: Order, anchor: MLXArray) {
            self.data = data
            self.order = order
            self.anchor = anchor
        }

        /// Beside the MLP mixer's HC down launch: the first `budgetA` bytes.
        func afterDown(_ input: MLXArray) -> MLXArray {
            touch(input, firstLine: 0, bytes: budgetA)
        }

        /// Beside the HC up + tail launch: the next `budgetB` bytes.
        func afterUp(_ input: MLXArray) -> MLXArray {
            touch(input, firstLine: budgetA / 128, bytes: budgetB)
        }

        private func touch(_ input: MLXArray, firstLine: Int, bytes: Int) -> MLXArray {
            let total = order.totalWords / 32
            let lines = min(bytes / 128, max(0, total - firstLine))
            guard lines >= groups * threadsPerGroup else { return input }
            let outputs = kernel(
                [data, anchor],
                template: [
                    ("FIRST", firstLine), ("LINES", lines), ("SEG_W", order.segmentWords),
                    ("EXPERT_W", order.expertWords), ("CB", order.columnBlocks),
                    ("GXE", order.expertsPerGroup), ("EXPERTS", order.experts),
                ],
                grid: (groups * threadsPerGroup, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
                outputShapes: [[groups * threadsPerGroup / 32]], outputDTypes: [.uint32])
            guard outputs.count == 1 else { return input }
            return depends(input: input, dependencies: outputs)
        }
    }

    /// Set around the MLP mixer of a prompt layer (`afterDown` is applied in
    /// `Qwen4ExpGatedResidual.prefillLowRankAndTail`).
    @TaskLocal static var current: Pending?

    /// The touches for this layer's prompt window, or nil.
    static func pending(
        panels: Qwen4ExpPrefillMoEAhead.Panels, tokens: Int, anchor: MLXArray
    ) -> Pending? {
        guard enabled, budgetA + budgetB > 0, tokens >= minimumTokens,
            lock.withLock({ qualified }),
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpPrefillMoERegFast.applies(tokens: tokens),
            let panel = panels.up, let order = Order(panel)
        else { return nil }
        return Pending(data: panel.data, order: order, anchor: anchor)
    }

    /// Load time: run the touch once on a real panel bank (compiles the
    /// kernel) and check that the MLP mixer and the routed MoE give the same
    /// bits with and without the touches on a 512-row window. Off otherwise.
    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        lock.withLock { qualified = false }
        guard enabled, budgetA + budgetB > 0, Device.defaultDevice().deviceType == .gpu,
            let layer = layers.first(where: { $0.promptPanels.up.flatMap(Order.init) != nil }),
            let panel = layer.promptPanels.up, let order = Order(panel)
        else {
            log("off (switch \(enabled ? "on" : "off"), no panel bank)")
            return
        }
        let start = DispatchTime.now().uptimeNanoseconds
        let same = (try? withError { fault -> Bool in
            let tokens = 512
            let branch = (MLXRandom.normal([1, tokens, 2048], key: MLXRandom.key(0x5057_0001)) * 0.5)
                .asType(.bfloat16)
            let hyper = (MLXRandom.normal([1, tokens, 8192], key: MLXRandom.key(0x5057_0002)) * 0.5)
                .asType(.bfloat16)
            let injection = (MLXRandom.normal([1, tokens, 4], key: MLXRandom.key(0x5057_0003)) * 0.5)
                .asType(.bfloat16)
            try checkedEval([branch, hyper, injection])
            let hc = layer.mlpHyperConnection
            guard hc.canInjectThenProject(branch: branch, hyper: hyper, injection: injection)
            else { return false }
            func run(_ warm: Pending?) -> [MLXArray] {
                let (h, mixed, inj) = $current.withValue(warm) {
                    hc.injectThenProject(branch: branch, hyper: hyper, injection: injection)
                }
                let moeInput = warm?.afterUp(mixed) ?? mixed
                return [h, mixed, inj, layer.routedMLP(moeInput)]
            }
            let want = run(nil)
            try fault.check()
            try checkedEval(want)
            let warm = Pending(data: panel.data, order: order, anchor: hyper)
            let got = run(warm)
            try fault.check()
            try checkedEval(got)
            guard want.count == got.count else { return false }
            for (a, b) in zip(want, got) where a.shape != b.shape || !Qwen4ExpPrefillMoE.sameBits(a, b) {
                return false
            }
            return true
        }) ?? false
        lock.withLock { qualified = same }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        log(
            "load-time check (mixer + MoE, 512 rows, with and without touches): "
                + (same ? "same, used" : "DIFFERENT or failed, off")
                + "; A \(budgetA >> 10) KB, B \(budgetB >> 10) KB; gx \(panel.gx) "
                + "bn\(panel.bn256 ? 256 : 64) experts/group \(order.expertsPerGroup)"
                + String(format: "; %.0f ms", ms))
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_warm",
        inputNames: ["panels", "anchor"], outputNames: ["sink"],
        source: """
            const uint threads = threads_per_grid.x;
            const uint tid = thread_position_in_grid.x;
            const device uint* words = (const device uint*)panels;
            uint folded = 0;
            for (uint line = tid; line < uint(LINES); line += threads) {
              const uint w = (uint(FIRST) + line) * 32u;
              const uint s = w / uint(SEG_W);
              const uint off = w - s * uint(SEG_W);
              const uint grp = s / uint(CB * GXE);
              const uint r = s - grp * uint(CB * GXE);
              const uint c = r / uint(GXE);
              const uint e = grp * uint(GXE) + (r - c * uint(GXE));
              if (e < uint(EXPERTS)) {
                folded ^= words[e * uint(EXPERT_W) + c * uint(SEG_W) + off];
              }
            }
            folded = simd_xor(folded);
            if (simd_is_first()) {
              sink[tid / 32u] = folded;
            }
            """,
        ensureRowContiguous: false)
}
