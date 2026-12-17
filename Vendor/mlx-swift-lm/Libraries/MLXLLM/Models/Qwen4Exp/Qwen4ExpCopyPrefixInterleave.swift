import Foundation
import MLX
import MLXLMCommon

/// The next copied window's early layers, built BETWEEN the layers of the
/// verify pass in flight instead of after all of them.
///
/// `buildSpeculativeCopyVerifyPrefix` starts once the host has built the whole
/// pass, so early layers run beside that pass's last layers only. Twelve fit
/// there; with sixteen the last of them still run when the pass reaches its
/// output head, one launch over 413 MB that a second stream can only slow
/// down. Here early layer `i` is built right after layer `layers - count + i`
/// of the pass. With twenty early layers an adopted pass also has twenty left,
/// so the two streams run side by side from its first layer, and the early one
/// is two layers ahead when the head starts. As before, the last two early
/// layers wait for the end of the pass and fill the host's readback gap.
///
/// Only the order of building and submitting changes. Each layer runs the same
/// launches on the same inputs as in the late build, and the result is adopted
/// under the same checks or dropped (`Qwen4ExpSpeculativeVerifyPrefix`). At
/// most half of the layers run early, for one window, before it is verified.
///
/// `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_INTERLEAVE=0` keeps the late build.
/// `..._INTERLEAVE_LAYERS=8`, `12`, `16` or `20` (default) sets the count.
/// `DARKBLOOM_QWEN4_MTP_COPY_PREFIX_CHECK=1` compares, as for the late build.
final class Qwen4ExpCopyPrefixInterleave: CBv2MTPInterleavedVerifyPrefix, @unchecked Sendable {
    /// Runs its argument with the pass's window kernels for tokens of this shape.
    typealias Scope = (_ ids: MLXArray, _ body: () -> Void) -> Void

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_INTERLEAVE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// A multiple of four ends with an attention layer, whose fence makes the
    /// last submission wait for the pass.
    static let layerCount: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_INTERLEAVE_LAYERS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.flatMap { [8, 12, 16, 20].contains($0) ? $0 : nil } ?? 20
    }()
    /// Layers of the last submission, which waits for the pass.
    static let tailLayers = 2
    /// Layers per submission, as `Qwen4ExpCopyPrefix.submitStride`'s default.
    static let stride = 2

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    static var active: Bool { enabledByEnvironment && lock.withLock { verified } }

    let owner: Qwen4ExpTextModelInner
    let requestID: CBv2RequestID
    let width: Int
    private let tokens: [Int]
    private let inputIds: MLXArray
    private let expectedPosition: Int
    private let sortMinimumAssignments: Int?
    private let scope: Scope
    private let count: Int
    private let stateIndices: [Int]
    private let detached: CBv2RecurrentStateEvaluation

    // Engine queue only, within one round.
    private var current: Qwen4ExpDecoderLayer.Residual?
    private var built = 0
    private var attentionViews: [PagedLayerCache] = []
    private var failed = false
    private var closed = false
    private var stream: MLX.Stream?
    private var hcWindowActive = false
    private var verifyTile8Active = false
    private var pass: (evaluation: CBv2RecurrentStateEvaluation, caches: [any CBv2AttendingLayerCache])?

    var hasStarted: Bool { current != nil }

    init?(
        owner: Qwen4ExpTextModelInner, requestID: CBv2RequestID, tokens: [Int],
        expectedPosition: Int, sortMinimumAssignments: Int?, scope: @escaping Scope
    ) {
        let count = Self.layerCount
        guard Self.active, Qwen4ExpCopyPrefix.enabledByEnvironment,
            count <= owner.layers.count / 2, !owner.layers[count - 1].isLinear,
            Device.defaultDevice().deviceType == .gpu,
            (2 ... 4).contains(tokens.count),
            Qwen4ExpGDNDeferred.active(positions: tokens.count),
            CBv2DeferredHostFill.current == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed,
            !Qwen4ExpDecodeProfile.coarseEnabled(),
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            Qwen4ExpStageRepeat.spec == nil
        else { return nil }
        var ids: [Int32] = []
        ids.reserveCapacity(tokens.count)
        for token in tokens {
            guard let id = Int32(exactly: token), id >= 0 else { return nil }
            ids.append(id)
        }
        if Qwen4ExpCopyPrefix.checkFault == "token" { ids[ids.count - 1] ^= 1 }
        self.owner = owner
        self.requestID = requestID
        self.tokens = tokens
        self.width = tokens.count
        self.inputIds = MLXArray(ids).reshaped([1, ids.count])
        self.expectedPosition = expectedPosition
        self.sortMinimumAssignments = sortMinimumAssignments
        self.scope = scope
        self.count = count
        let states = owner.copyPrefixStateIndices(Array(0 ..< count))
        self.stateIndices = states
        self.detached = CBv2RecurrentStateEvaluation.detachedPrefix(layerIndices: states)
    }

    /// The pass has built and submitted `layer`: build the early layers due now.
    func verifyBuilt(
        layer: Int, evaluation: CBv2RecurrentStateEvaluation,
        caches: [any CBv2AttendingLayerCache]
    ) {
        let due = min(count - Self.tailLayers, layer - (owner.layers.count - count) + 1)
        guard !failed, !closed, built < due else { return }
        pass = (evaluation, caches)
        run { while !self.failed, self.built < due { self.buildNext(after: nil) } }
    }

    func finish(after: MLXArray) -> (any CBv2MTPSpeculativeVerifyPrefix)? {
        guard !closed, pass != nil else { return nil }
        run { while !self.failed, self.built < self.count { self.buildNext(after: after) } }
        // Whatever was built stays ordered before later writes, used or not.
        closed = true
        let attentionChain = PagedLayerCache.finishAheadWindows(attentionViews)
        pass = nil
        guard !failed, let residual = current, let stream,
            let stagedRoots = detached.detachedStagedEvaluationRoots(for: stateIndices)
        else {
            Qwen4ExpCopyPrefix.recordAbandoned()
            return nil
        }
        let residualRoots: [MLXArray] =
            switch residual {
            case .hidden(let h): [h]
            case .pending(let branch, let hyper, let injection): [branch, hyper, injection]
            }
        Qwen4ExpCopyPrefix.recordBuilt(layers: count, attentionLayers: attentionViews.count)
        return Qwen4ExpSpeculativeVerifyPrefix(
            owner: owner, requestID: requestID, expectedTokens: tokens,
            expectedPosition: expectedPosition, layerIndices: Array(0 ..< count),
            stateIndices: stateIndices, residual: residual, detachedEvaluation: detached,
            sortMinimumAssignments: sortMinimumAssignments, hcWindowActive: hcWindowActive,
            verifyTile8Active: verifyTile8Active, stream: stream,
            evaluationRoots: residualRoots + stagedRoots, attentionViews: attentionViews,
            attentionChain: attentionChain)
    }

    func abandon() {
        guard !closed else { return }
        closed = true
        pass = nil
        _ = PagedLayerCache.finishAheadWindows(attentionViews)
        if hasStarted { Qwen4ExpCopyPrefix.recordAbandoned() }
    }

    private func run(_ body: () -> Void) {
        scope(inputIds) {
            SwitchGLUSortScope.$minimumAssignments.withValue(self.sortMinimumAssignments) {
                let hc = Qwen4ExpHCWindow.current != nil
                let tile = Qwen4ExpVerifyTile8.window != nil
                let now = MLX.Stream.defaultStream
                if let stream = self.stream {
                    // The kernels chosen for the first layers must hold for the last.
                    if stream != now || hc != self.hcWindowActive || tile != self.verifyTile8Active {
                        self.failed = true
                    }
                } else {
                    self.stream = now
                    self.hcWindowActive = hc
                    self.verifyTile8Active = tile
                }
                body()
            }
        }
    }

    /// One more early layer. The pass has built the same layer of its own
    /// window before, so that layer's state and K/V frontier are known.
    private func buildNext(after: MLXArray?) {
        let index = built
        guard let pass else {
            failed = true
            return
        }
        for state in owner.copyPrefixStateIndices([index]) {
            guard detached.seedDetachedInput(from: pass.evaluation, layerIndex: state) else {
                failed = true
                return
            }
        }
        let layer = owner.layers[index]
        var view: PagedLayerCache?
        if !layer.isLinear {
            guard attentionViews.count < pass.caches.count,
                let cache = pass.caches[attentionViews.count] as? PagedLayerCache,
                cache.kind.modelLayerIndex == nil || cache.kind.modelLayerIndex == index,
                cache.offset == expectedPosition, let attention = layer.selfAttn,
                attention.supportsAheadWindow(offset: expectedPosition, length: width),
                let made = cache.speculativeWindowView(width: width)
            else {
                failed = true
                return
            }
            if let after, index == count - 1, Qwen4ExpCopyPrefix.tailAfterVerify {
                made.delayAheadWindow(until: after)
            }
            attentionViews.append(made)
            view = made
        }
        let next = layer.cbv2ForwardDeferred(
            current ?? .hidden(owner.embedAndTile(inputIds)),
            inputIds: inputIds, modelLayerIndex: index, attentionCache: view,
            recurrentState: [detached], positionIds: nil, captureRecurrentWindow: true,
            moeTailRows: 0, decodePLE: false)
        current = next
        built += 1
        if let window = view?.aheadWindow, window.failed || !window.isComplete {
            failed = true
            return
        }
        // Own command buffers: a barrier in one stream does not stop the other.
        // The last submission is the engine's, with every root of the prefix.
        // Each submission carries its layers' recurrent states as well, as the late
        // build does (`Qwen4ExpCopyPrefix.earlyStates`): layer 1's PLE state feeds
        // nothing else in this window and would otherwise wait for the last one.
        if built % Self.stride == 0, built < count, case .pending(let branch, _, _) = next {
            let states = Qwen4ExpCopyPrefix.earlyStates
                ? detached.detachedStagedEvaluationRoots(
                    for: owner.copyPrefixStateIndices(Array((built - Self.stride) ..< built)))
                : nil
            do {
                try withError { fault in
                    asyncEval([branch] + (states ?? []))
                    try fault.check()
                }
            } catch { failed = true }
        }
    }

    // MARK: Load-time check

    /// Two pairs of whole DeltaNet layers on real weights, four rows: each pair
    /// alone, then both submitted layer by layer in turns as above. Every
    /// output and state must have the same bits. It covers what is new here,
    /// two unrelated chains in flight at once on one queue; the attention
    /// layers' page writes are covered by `..._COPY_PREFIX_CHECK=1` only.
    static func preCheck(_ model: Qwen4ExpTextModelInner, scope: Scope) {
        guard enabledByEnvironment, Qwen4ExpGDNDeferred.active(positions: 4),
            Device.defaultDevice().deviceType == .gpu
        else { return }
        var ok = false
        let ids = MLXArray([Int32](repeating: 0, count: 4)).reshaped([1, 4])
        scope(ids) { ok = (try? matches(model, ids: ids)) ?? false }
        lock.withLock { verified = ok }
        FileHandle.standardError.write(
            Data(
                "[qwen4-copy-interleave] load-time self-check: \(ok ? "ok" : "failed (late build kept)"), layers=\(layerCount)\n"
                    .utf8))
    }

    private static func matches(_ model: Qwen4ExpTextModelInner, ids: MLXArray) throws -> Bool {
        let plain = model.layers.indices.filter {
            model.layers[$0].isLinear && model.layers[$0].ple == nil
        }
        guard plain.count >= 4 else { return false }
        let pairs = [Array(plain.prefix(2)), Array(plain.suffix(2))]
        struct Chain {
            let layers: [Int]
            let input: MLXArray
            let states: [(conv: MLXArray, ssm: MLXArray)]
        }
        return try withError { error -> Bool in
            var chains: [Chain] = []
            for (c, layers) in pairs.enumerated() {
                func noise(_ shape: [Int], _ salt: Int) -> MLXArray {
                    MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x4950_0000 + c * 64 + salt)))
                }
                let states = layers.enumerated().map { i, layer in
                    let gdn = model.layers[layer].linearAttn!
                    return (
                        conv: noise([1, gdn.convKernelSize - 1, gdn.convDim], 2 * i + 1)
                            .asType(.bfloat16),
                        ssm: noise([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], 2 * i + 2) * 0.1
                    )
                }
                let width = model.configuration.hiddenSize * model.configuration.hcCount
                chains.append(
                    Chain(
                        layers: layers, input: noise([1, 4, width], 0).asType(.bfloat16),
                        states: states))
            }
            try error.check()
            try checkedEval(chains.flatMap { [$0.input] + $0.states.flatMap { [$0.conv, $0.ssm] } })

            /// One chain's layers, one call each; `roots` collects all arrays.
            func runner(_ chain: Chain) throws -> (step: (Int) throws -> MLXArray, roots: () -> [MLXArray]?) {
                let detached = CBv2RecurrentStateEvaluation.detachedPrefix(layerIndices: chain.layers)
                for (layer, state) in zip(chain.layers, chain.states) {
                    guard detached.seedDetachedInput(layerIndex: layer, conv: state.conv, ssm: state.ssm)
                    else { throw MLXError.caught("interleave probe state refused") }
                }
                var residual = Qwen4ExpDecoderLayer.Residual.hidden(chain.input)
                return (
                    { i in
                        residual = model.layers[chain.layers[i]].cbv2ForwardDeferred(
                            residual, inputIds: ids, modelLayerIndex: chain.layers[i],
                            attentionCache: nil, recurrentState: [detached], positionIds: nil,
                            captureRecurrentWindow: true)
                        guard case .pending(let branch, _, _) = residual else {
                            throw MLXError.caught("interleave probe layer kept no branch")
                        }
                        return branch
                    },
                    {
                        guard case .pending(let branch, let hyper, let injection) = residual,
                            let staged = detached.detachedStagedEvaluationRoots(for: chain.layers)
                        else { return nil }
                        return [branch, hyper, injection] + staged
                    }
                )
            }
            var alone: [MLXArray] = []
            for chain in chains {
                let run = try runner(chain)
                for i in chain.layers.indices { _ = try run.step(i) }
                guard let roots = run.roots() else { return false }
                try error.check()
                try checkedEval(roots)
                alone += roots
            }
            let runs = try chains.map(runner)
            for i in 0 ..< 2 {
                for run in runs {
                    let branch = try run.step(i)
                    asyncEval([branch])
                    try error.check()
                }
            }
            var together: [MLXArray] = []
            for run in runs {
                guard let roots = run.roots() else { return false }
                together += roots
            }
            try checkedEval(together)
            guard alone.count == together.count else { return false }
            var same: [MLXArray] = []
            for (a, b) in zip(alone, together) {
                guard a.shape == b.shape, a.dtype == b.dtype else { return false }
                let bits: DType = a.dtype == .float32 ? .uint32 : .uint16
                same.append(all(a.view(dtype: bits) .== b.view(dtype: bits)))
            }
            try error.check()
            try checkedEval(same)
            return same.allSatisfy { $0.item(Bool.self) }
        }
    }
}
