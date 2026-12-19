import Cmlx
import Foundation
import MLX
import MLXLMCommon
import os

/// Default native layer scheduling, adapted from the oMLX
/// Qwen4 decoder loop's early layer submission. No model arithmetic changes.
/// The initial proof scope is singleton text decode/verify on native paged KV;
/// unknown caches, media/position payloads and wider prefill retain old scheduling.
enum Qwen4ExpLayerSubmission {
    static let flag = "DARKBLOOM_QWEN4_LAYER_ASYNC"

    /// Exact multirow steps (`Qwen4ExpMultirow`) submit their layers the
    /// same way; `DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC=0` keeps them on one
    /// final evaluation.
    static let multirowFlag = "DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        environment[flag, default: "1"] == "1"
    }

    /// `DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY=<n>`: submit after every n-th layer
    /// instead of every layer (default 1). Each submission is one MLX
    /// evaluation with its own fixed host cost (events, commit, graph walk);
    /// evaluation order only, never the arithmetic.
    static let everyFlag = "DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY"

    static func every(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Int {
        guard let raw = environment[everyFlag]?.trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value >= 1
        else { return 1 }
        return value
    }

    /// Group up to three layers only when the GPU is still behind. An explicit
    /// layer stride (including 1) or `DARKBLOOM_QWEN4_VERIFY_COALESCE=0`
    /// keeps the fixed cadence.
    static let coalesceFlag = "DARKBLOOM_QWEN4_VERIFY_COALESCE"

    /// `DARKBLOOM_QWEN4_LAYER_ASYNC_PAIRS` (default on, `0` off): in a
    /// coalescing verify plan, after the first `pairsAfter` submissions (which
    /// start the GPU as before), submit every second layer even when the GPU
    /// has caught up, and keep the final layer's submission. Each submission
    /// is one MLX evaluation with a fixed host cost (graph walk, encoder end,
    /// command-buffer commit, completion handler); where the host builds the
    /// round more slowly than the GPU runs it (M5 Max), that cost is on the
    /// critical path about twenty times a round. The GPU-behind rule below
    /// still groups up to three layers. Evaluation order only: the same graph,
    /// the same kernels and inputs, never the arithmetic.
    static let pairsFlag = "DARKBLOOM_QWEN4_LAYER_ASYNC_PAIRS"
    static let pairsAfter = 4

    /// The flags of `plan` read once: every Qwen4 flag is fixed at launch
    /// (`Qwen4ExpEnvironment`), and `plan` runs once per forward. Only the
    /// default `environment:` argument takes this path; an explicit
    /// environment (tests) is read as before.
    private struct Flags {
        let enabled: Bool
        let multirowOff: Bool
        let every: Int
        let everySet: Bool
        let coalesce: Bool
        let pairs: Bool

        init(_ environment: [String: String]) {
            enabled = Qwen4ExpLayerSubmission.enabled(environment: environment)
            multirowOff = environment[multirowFlag, default: "1"] == "0"
            every = Qwen4ExpLayerSubmission.every(environment: environment)
            everySet = environment[everyFlag] != nil
            coalesce = environment[coalesceFlag, default: "1"] == "1"
            pairs = environment[pairsFlag, default: "1"] != "0"
        }
    }
    private static let launchFlags = Flags(Qwen4ExpEnvironment.snapshot)

    /// `maximumRows` is 1 except on exact multirow targets, whose decode and
    /// cohort verify rows keep their one-request arithmetic: only the
    /// enqueue points move.
    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        caches: [any CBv2AttendingLayerCache], maximumRows: Int = 1, verifyLayers: Int = 0,
        environment: [String: String]? = nil
    ) -> Plan? {
        let flags = environment.map(Flags.init) ?? launchFlags
        let rowLimit = flags.multirowOff ? 1 : maximumRows
        let wide = batchSize == 1 && sequenceWidth >= 16 && Qwen4ExpWideWindow.layerAsync
            && sequenceWidth == Qwen4ExpWideWindow.rows
        guard flags.enabled, (1 ... max(1, rowLimit)).contains(batchSize),
            (1 ... 6).contains(sequenceWidth) || wide, !hasEmbeddings, !hasPositions, !caches.isEmpty
        else { return nil }
        let native = caches.compactMap { $0 as? PagedLayerCache }
        guard native.count == caches.count,
            native.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault })
        else { return nil }
        let coalesce = verifyLayers > 4 && batchSize == 1 && (2 ... 4).contains(sequenceWidth)
            && !flags.everySet && flags.coalesce
            && CBv2DeferredHostFill.current == nil && Device.defaultDevice().deviceType == .gpu
        return Plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, caches: native,
            every: flags.every, verifyLayers: coalesce ? verifyLayers : 0,
            pairs: coalesce && flags.pairs)
    }

    final class Plan {
        let batchSize: Int
        let sequenceWidth: Int
        let caches: [PagedLayerCache]
        let every: Int
        private var layersSinceSubmit = 0

        private var failed = false
        private var verifyLayersLeft: Int
        private var recent: (MLXArray?, MLXArray?, MLXArray?, MLXArray?) = (nil, nil, nil, nil)
        private let sharedFaultCache: PagedLayerCache?
        /// `DARKBLOOM_QWEN4_LAYER_ASYNC_PAIRS` for this plan.
        private let pairs: Bool
        private var submissions = 0

        init(
            batchSize: Int = 1, sequenceWidth: Int, caches: [PagedLayerCache], every: Int = 1,
            verifyLayers: Int = 0, pairs: Bool = false
        ) {
            self.batchSize = batchSize
            self.sequenceWidth = sequenceWidth
            self.caches = caches
            self.every = max(1, every)
            self.verifyLayersLeft = verifyLayers
            self.pairs = pairs && verifyLayers > 0
            // Pool identity is fixed. Each pool shares a single write-fault latch.
            if verifyLayers > 0, let first = caches.first,
                caches.allSatisfy({ $0.poolIdentity == first.poolIdentity })
            {
                sharedFaultCache = first
            } else {
                sharedFaultCache = nil
            }
        }

        private var healthy: Bool {
            if let sharedFaultCache { return !sharedFaultCache.qwen4HasWriteFault }
            return caches.allSatisfy { !$0.qwen4HasWriteFault }
        }

        /// Enqueue the current valid layer or let the next one consume it. The
        /// engine continues to own final evaluation roots, recurrent commit,
        /// page fences and retirement.
        @discardableResult
        func submit(_ hidden: MLXArray, paired: MLXArray? = nil) -> Bool {
            guard !failed else { return false }
            layersSinceSubmit += 1
            guard layersSinceSubmit >= every else { return false }
            if verifyLayersLeft > 0 {
                verifyLayersLeft -= 1
                // Keep the first four submissions and the final one. If even
                // the oldest of four submitted branches is unfinished, three
                // newer submissions are queued behind it. Check once per
                // boundary, never wait. A ready branch or probe error submits.
                if verifyLayersLeft > 0, layersSinceSubmit < 3, let oldest = recent.0 {
                    var ready = false
                    if _mlx_array_is_available(&ready, oldest.ctx) == 0 && !ready { return false }
                }
                // Past the first submissions, two layers a submission even with
                // the GPU caught up; the final layer always submits.
                if pairs, verifyLayersLeft > 0, submissions >= Qwen4ExpLayerSubmission.pairsAfter,
                    layersSinceSubmit < 2
                {
                    return false
                }
            }
            layersSinceSubmit = 0
            guard hidden.ndim == 3, hidden.dim(0) == batchSize,
                hidden.dim(1) == sequenceWidth, healthy
            else { return false }
            // Chained decode can reference unfilled host-backed PLE inputs.
            // Drain registered fills, but leave the engine's scope OPEN so
            // later layers can register more. Never submit a stale placeholder.
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            guard healthy else { return false }
            do {
                try withError { error in
                    if let paired, paired.ndim == 3, paired.shape3 == hidden.shape3,
                        paired.dtype == hidden.dtype
                    {
                        // Both independent four-row MoEs enter the same command buffer.
                        asyncEval([hidden, paired])
                    } else {
                        asyncEval([hidden])
                    }
                    try error.check()
                }
            } catch {
                // Stop early submissions on this plan. The engine retains the
                // original roots for its final checked evaluation.
                failed = true
                return false
            }
            if verifyLayersLeft > 0 {
                recent = (recent.1, recent.2, recent.3, hidden)
            }
            submissions += 1
            Qwen4ExpLayerSubmissionInvocation.record(width: sequenceWidth)
            return true
        }
    }
}

/// Numeric path witness. It contains no prompt, token, tensor or user content.
public enum Qwen4ExpLayerSubmissionInvocation {
    private static let lock = NSLock()
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4LayerSubmission")
    private static let diagnoseFirst =
        Qwen4ExpEnvironment.snapshot[
            "DARKBLOOM_QWEN4_LAYER_ASYNC_DIAGNOSTICS"] == "1"
    nonisolated(unsafe) private static var calls = 0
    static func record(width: Int) {
        let first = lock.withLock {
            calls += 1
            return calls == 1
        }
        if first && diagnoseFirst {
            // Numeric enqueue witness only. Completed output/state and request
            // semantics still require their independent qualification gates.
            logger.info(
                "qwen4_layer_async first_submitted_layer=1 width=\(width, privacy: .public)")
        }
    }
    public static func snapshot() -> Int { lock.withLock { calls } }
}
