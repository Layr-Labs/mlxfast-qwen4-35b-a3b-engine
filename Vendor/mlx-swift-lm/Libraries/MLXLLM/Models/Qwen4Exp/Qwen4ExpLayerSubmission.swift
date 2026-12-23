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

    /// `maximumRows` is 1 except on exact multirow targets, whose decode and
    /// cohort verify rows keep their one-request arithmetic: only the
    /// enqueue points move.
    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        caches: [any CBv2AttendingLayerCache], maximumRows: Int = 1, verifyLayers: Int = 0,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Plan? {
        let rowLimit = environment[multirowFlag, default: "1"] == "0" ? 1 : maximumRows
        let wide = batchSize == 1 && sequenceWidth >= 16 && Qwen4ExpWideWindow.layerAsync
            && sequenceWidth == Qwen4ExpWideWindow.rows
        guard enabled(environment: environment), (1 ... max(1, rowLimit)).contains(batchSize),
            (1 ... 6).contains(sequenceWidth) || wide, !hasEmbeddings, !hasPositions, !caches.isEmpty
        else { return nil }
        let native = caches.compactMap { $0 as? PagedLayerCache }
        guard native.count == caches.count,
            native.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault })
        else { return nil }
        // The 32-row copied verify (`wide`) is far behind the host for every
        // layer: group up to three layers there too
        // (`DARKBLOOM_QWEN4_WIDE_VERIFY_COALESCE=0` keeps one per layer).
        let pace = Plan.widePace > 0 && batchSize == 1
            && (sequenceWidth == 24 || sequenceWidth == 104 || sequenceWidth == 128)
            && environment[everyFlag] == nil && CBv2DeferredHostFill.current == nil
            && Device.defaultDevice().deviceType == .gpu
        let coalesce = !pace && verifyLayers > 4 && batchSize == 1
            && ((2 ... 4).contains(sequenceWidth)
                || (wide && environment["DARKBLOOM_QWEN4_WIDE_VERIFY_COALESCE", default: "1"] == "1"))
            && environment[everyFlag] == nil && environment[coalesceFlag, default: "1"] == "1"
            && CBv2DeferredHostFill.current == nil && Device.defaultDevice().deviceType == .gpu
        return Plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, caches: native,
            every: every(environment: environment), verifyLayers: coalesce ? verifyLayers : 0,
            pacedTotalLayers: pace ? verifyLayers : 0)
    }

    final class Plan {
        let batchSize: Int
        let sequenceWidth: Int
        let caches: [PagedLayerCache]
        let every: Int
        private var layersSinceSubmit = 0

        // Encode the first wide layers in small commands, so the GPU starts on
        // their heads while the host still encodes. The second layer is one of
        // them: 104 rows of layer 0 are done before the host has encoded all of
        // layer 1. Later layers overlap the packets already in flight.
        // `DARKBLOOM_QWEN4_WIDE_FIRST_FOUR=<layers>` (default 2, 0: none).
        private static let shortLayers =
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FIRST_FOUR"].flatMap { Int($0) } ?? 2
        /// Pace wide rounds (`DARKBLOOM_QWEN4_WIDE_PACE`, default 2; 0: off) so finished layer buffers return to MLX's pool.
        static let widePace: Int = {
            guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PACE"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty
            else { return 2 }
            return max(0, Int(raw) ?? 0)
        }()
        private static let widePaceFree: Int = {
            guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PACE_FREE"]?
                .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty
            else { return 0 }
            return max(0, Int(raw) ?? 0)
        }()
        private var shortSubmissions = 0
        private var failed = false
        private var verifyLayersLeft: Int
        private var pacedLayersLeft: Int
        private var paceQueue: [MLXArray] = []
        private var recent: (MLXArray?, MLXArray?, MLXArray?, MLXArray?) = (nil, nil, nil, nil)
        private let sharedFaultCache: PagedLayerCache?

        init(
            batchSize: Int = 1, sequenceWidth: Int, caches: [PagedLayerCache], every: Int = 1,
            verifyLayers: Int = 0, pacedTotalLayers: Int = 0
        ) {
            self.batchSize = batchSize
            self.sequenceWidth = sequenceWidth
            self.caches = caches
            self.every = max(1, every)
            self.verifyLayersLeft = verifyLayers
            self.pacedLayersLeft = pacedTotalLayers
            // Pool identity is fixed. Each pool shares a single write-fault latch.
            if (verifyLayers > 0 || pacedTotalLayers > 0), let first = caches.first,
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
            var isLast = false
            if verifyLayersLeft > 0 {
                verifyLayersLeft -= 1
                isLast = verifyLayersLeft == 0
                // Keep the first four submissions and the final one. If even
                // the oldest of four submitted branches is unfinished, three
                // newer submissions are queued behind it. Check once per
                // boundary, never wait. A ready branch or probe error submits.
                if verifyLayersLeft > 0, layersSinceSubmit < 3, let oldest = recent.0 {
                    var ready = false
                    if _mlx_array_is_available(&ready, oldest.ctx) == 0 && !ready { return false }
                }
            } else if pacedLayersLeft > 0 {
                pacedLayersLeft -= 1
                isLast = pacedLayersLeft == 0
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
                    } else if shortSubmissions < Self.shortLayers, sequenceWidth >= 24,
                        Device.defaultDevice().deviceType == .gpu,
                        sequenceWidth == 24 || sequenceWidth == 104 || sequenceWidth == 128
                    {
                        shortSubmissions += 1
                        GPU.withCommandBufferLimits(.init(operations: 4, megabytes: 1 << 20)) {
                            asyncEval([hidden])
                        }
                    } else {
                        asyncEval([hidden])
                    }
                    try error.check()
                }
                if isLast, paired == nil, sequenceWidth >= 24, CBv2EdgeCuts.wake {
                    CBv2MTPCopyPrefixScope.adjacent?.lastLayer = hidden
                }
            } catch {
                // Stop early submissions on this plan. The engine retains the
                // original roots for its final checked evaluation.
                failed = true
                return false
            }
            if verifyLayersLeft > 0 {
                recent = (recent.1, recent.2, recent.3, hidden)
            } else if Self.widePace > 0, paired == nil,
                (sequenceWidth == 24 || sequenceWidth == 104 || sequenceWidth == 128)
            {
                paceQueue.append(hidden)
                if paceQueue.count > Self.widePace, pacedLayersLeft >= Self.widePaceFree {
                    let oldest = paceQueue.removeFirst()
                    oldest.eval()
                }
            }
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
