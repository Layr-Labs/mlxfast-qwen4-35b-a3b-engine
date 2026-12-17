// Copyright © 2026 Eigen Labs / Darkbloom.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Recheck the independently qualified front and tail on dependent verify blocks.
/// Only the current winners and their original fallbacks participate. Keep the
/// regular sparse block's compiled trace and its choices entirely separate.
final class Qwen4ExpExpertBlocks {
    fileprivate typealias Front = Qwen4ExpExpertFront
    fileprivate typealias Tail = Qwen4ExpExpertTail
    private typealias Folds = Qwen4ExpMoEDecodeFolds
    private typealias Run = ([MLXArray]) -> [MLXArray]

    private static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_BLOCK_CHECK")
    private static var eligible: Bool {
        enabled && Device.defaultDevice().deviceType == .gpu
            && Qwen4ExpFusions.isEnabled && Qwen4ExpCompiledMoE.isEnabled
            && Qwen4ExpEnvironment.snapshot["MLX_DISABLE_COMPILE"] == nil
            && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_SHARED_GATE"] != "0"
            && Qwen4ExpRowOwnedRouter.enabled() && Qwen4ExpFusedRouter.isEnabled
            && Qwen4ExpFusedRouter.enabledOverride == nil && Qwen4ExpRouterGEMV.isEnabled
            && Qwen4ExpAffineQMV.isEnabled() && Front.standardWindow
            && Folds.isEnabled && Folds.frontEnabled && Folds.routedEnabled
            && Folds.routerFoldEnabled && Folds.tailEnabled && Folds.combineEnabled
            && Folds.moeRowsAdjacent(multirow: false) && Folds.enabledOverride == nil
            && Folds.routedOverride == nil && Folds.routerFoldOverride == nil
            && Folds.windowRowsAdjacentOverride == nil && Qwen4ExpStageRepeat.spec == nil
            && Qwen4ExpDecodeProfile.fineMode() == nil && !Qwen4ExpDecodeProfile.coarseEnabled()
            && Qwen4ExpDecodeProfile.dumpDirectory == nil
    }

    private let lock = NSLock()
    private var generation: UInt = 0
    private var windows = [Int: Window]()

    private struct Window {
        let stream: StreamOrDevice
        let limits: GPU.CommandBufferLimits
        let layers: [Layer]
    }

    func window(_ tokens: MLXArray, count: Int) -> [Layer]? {
        guard tokens.ndim == 2, tokens.dim(0) == 1, (2 ... 4).contains(tokens.dim(1)),
            let plan = lock.withLock({ windows[tokens.dim(1)] }), plan.layers.count == count,
            plan.stream == .default, plan.limits == Qwen4ExpDecodeCommandBuffers.currentMTP,
            plan.limits == CBv2SpeculativeCommandBuffers.current, Self.eligible
        else { return nil }
        return plan.layers
    }

    fileprivate struct Choice {
        let front: Front.Method
        let tail: Tail.Winner?
        func differs(from other: Self) -> Bool {
            front != other.front || (tail == nil) != (other.tail == nil)
        }
        var name: String { "\(front.rawValue)/\(tail?.name ?? "stock")" }
    }

    private struct Banks {
        let router: Linear
        let gate: Folds.Packed
        let up: Folds.Packed
        let logit: Folds.Packed
        let routed: Folds.Packed
        let tail: Tail

        init?(_ block: Qwen35SparseMoeBlock, rows: Int, indices: MLXArray) {
            guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                type(of: block.gate) == Linear.self, block.gate.bias == nil,
                block.gate.weight.shape == [256, 2048], block.gate.weight.dtype == .bfloat16,
                let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: rows),
                let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: rows),
                let l = Folds.qmvPacking(block.sharedExpertGate, rows: rows),
                let s = Folds.qmvPacking(block.sharedExpert.downProj, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(indices),
                g.bits == 8, u.bits == 8, l.bits == 8, s.bits == 8, banks.gateUp.bits == 4,
                banks.down.bits == 4, g.groupSize == 128, u.groupSize == 128, s.groupSize == 128,
                l.groupSize == 64, banks.gateUp.groupSize == 64, banks.down.groupSize == 64
            else { return nil }
            router = block.gate
            gate = g
            up = u
            logit = l
            routed = banks.gateUp
            tail = Tail(shared: s, routed: banks.down, rows: rows)
        }

        // Validate every layer before publication, including banks outside both samples.
        var valid: Bool {
            func matches(_ p: Folds.Packed, _ shape: [Int]) -> Bool {
                let affine = Array(shape.dropLast()) + [2048 / p.groupSize]
                return p.weight.dtype == .uint32
                    && p.weight.shape == shape && p.scales.dtype == .bfloat16
                    && p.biases.dtype == .bfloat16 && p.scales.shape == affine
                    && p.biases.shape == affine
            }
            return matches(gate, [512, 512]) && matches(up, [512, 512])
                && matches(logit, [1, 512]) && matches(routed, [256, 1024, 256])
                && tail.validBanks
        }

        var parameters: [MLXArray] {
            [
                router.weight, gate.weight, gate.scales, gate.biases, up.weight, up.scales,
                up.biases,
                logit.weight, logit.scales, logit.biases, routed.weight, routed.scales,
                routed.biases,
                tail.shared.weight, tail.shared.scales, tail.shared.biases,
                tail.routed.weight, tail.routed.scales, tail.routed.biases,
            ]
        }

        func runner(_ choice: Choice) -> Run {
            let run: Run = { args in
                guard args.count == 1, let x = args.first,
                    let logits = Qwen4ExpRouterGEMV.apply(router, x)
                else { return [] }
                let problem = Front(
                    gate: gate, up: up, gateLogit: logit, routed: routed, logits: logits,
                    adjacent: true)
                guard problem.eligible(x), let f = problem.run(choice.front, x),
                    tail.accepts(f.swiglu, front: f)
                else { return [] }
                let y: MLXArray?
                if let winner = choice.tail {
                    y = winner.run(tail, f)
                } else {
                    y = Qwen4ExpAffineQMV.tryMoETail(
                        sharedX: f.swiglu, shared: tail.shared, routedX: f.routed, indices: f.ids,
                        routed: tail.routed, scores: f.scores, gate: f.gateLogit, rows: tail.rows,
                        topK: 8, rowsAdjacent: true)
                }
                guard let y, y.shape == [tail.rows, 2048], y.dtype == .bfloat16 else { return [] }
                return [y.reshaped(x.shape)]
            }
            return compile(inputs: [], outputs: [], run)
        }
    }

    /// The trace captures final parameters just like Qwen35SparseMoeBlock.
    /// Pin descriptors, not just mutable wrappers, to detect replacement and
    /// address reuse. No parameter payload is copied.
    struct Layer {
        private weak var owner: Qwen35SparseMoeBlock?
        private let indices: MLXArray
        private let pins: [MLXArray]
        private let identities: [UInt]
        private let run: Run

        private static func identity(_ x: MLXArray) -> UInt? {
            var id: UInt = 0
            var constant = false
            guard _mlx_array_constant_cache_identity(&id, &constant, x.ctx) == 0, constant
            else { return nil }
            return id
        }

        fileprivate init?(_ block: Qwen35SparseMoeBlock, indices: MLXArray, choice: Choice) {
            guard let banks = Banks(block, rows: indices.dim(0), indices: indices),
                banks.valid
            else { return nil }
            var pinned = [MLXArray]()
            var ids = [UInt]()
            for array in banks.parameters {
                var ctx = mlx_array_new()
                guard mlx_array_set(&ctx, array.ctx) == 0 else {
                    mlx_array_free(ctx)
                    return nil
                }
                let pin = MLXArray(ctx)
                guard let id = Self.identity(pin) else { return nil }
                pinned.append(pin)
                ids.append(id)
            }
            owner = block
            self.indices = indices
            pins = pinned
            identities = ids
            run = banks.runner(choice)
        }

        func apply(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> MLXArray? {
            replay(x, checking: block)
        }

        fileprivate func replay(_ x: MLXArray, checking block: Qwen35SparseMoeBlock?) -> MLXArray? {
            guard x.dtype == .bfloat16, x.shape == [1, indices.dim(0), 2048] else { return nil }
            return try? withError { fault -> MLXArray? in
                if let block {
                    guard owner === block,
                        let banks = Banks(block, rows: indices.dim(0), indices: indices),
                        banks.parameters.compactMap(Self.identity) == identities
                    else { return nil }
                }
                let output = run([x])
                try fault.check()
                guard output.count == 1, output[0].shape == x.shape, output[0].dtype == .bfloat16
                else { return nil }
                return output[0]
            }
        }
    }

    func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        var retired = [Int: Window]()
        let current = lock.withLock {
            generation &+= 1
            swap(&windows, &retired)
            return generation
        }
        // Releasing a compiled closure can acquire MLX's evaluation lock.
        retired.removeAll()
        guard layers.count >= 6, Self.eligible, CBv2DeferredHostFill.current == nil,
            let limits = Qwen4ExpDecodeCommandBuffers.currentMTP
        else { return }
        let stream = StreamOrDevice.default
        var checked = [Int: Window]()
        let active = (2 ... 4).compactMap { rows -> (Int, Choice)? in
            guard let method = Front.preparedMethod(rows) else { return nil }
            let original = Choice(front: method, tail: Tail.winner(rows))
            return method == .folded && original.tail == nil ? nil : (rows, original)
        }
        guard !active.isEmpty else { return }
        // Match the engine's thread-local policy through checkedEval, including
        // the chooser's evaluations. Never change the existing component trials.
        GPU.withCommandBufferLimits(limits) {
            for (rows, original) in active.reversed() {
                guard lock.withLock({ current == generation }), stream == .default else { break }
                // Independent soft budgets for every width. Three challengers
                // and an independent holdout fit even when both parts differ.
                let start = DispatchTime.now().uptimeNanoseconds
                var remaining = 4
                let prefix = "[qwen4-expert-block] rows=\(rows) original \(original.name) "
                let message: String
                do {
                    let result = try withError { fault in
                        try Self.select(
                            layers, rows: rows, original: original,
                            remaining: &remaining, start: start, fault: fault)
                    }
                    if let result {
                        checked[rows] = Window(stream: stream, limits: limits, layers: result.layers)
                        message = prefix + "selected \(result.choice.name)\n"
                    } else {
                        message = prefix + "kept original\n"
                    }
                } catch Decline.budget {
                    message = prefix + "kept original after trial budget\n"
                } catch {
                    message = prefix + "kept original after invalid trial\n"
                }
                FileHandle.standardError.write(Data(message.utf8))
            }
        }
        lock.withLock {
            if current == generation { windows = checked }
        }
    }

    private enum Decline: Error { case invalid, budget }

    private static func select(
        _ layers: [Qwen4ExpDecoderLayer], rows: Int, original: Choice,
        remaining: inout Int, start: UInt64, fault: ErrorBox
    ) throws -> (choice: Choice, layers: [Layer])? {
        // Soft load budget. Never truncate a paired comparison or select
        // without an independent holdout. At most four comparisons per width.
        func budget() throws {
            try fault.check()
            if DispatchTime.now().uptimeNanoseconds &- start >= 100_000_000 {
                throw Decline.budget
            }
        }
        try budget()
        let n = layers.count
        let indices = try withError { MLXArray.zeros([rows, 8], dtype: .uint32) }
        guard indices.shape == [rows, 8], indices.dtype == .uint32 else { throw Decline.invalid }
        func sample(_ holdout: Bool) throws -> [MLXArray] {
            let xs = try withError {
                (0 ..< 3).map { i in
                    let seed = UInt64(0x4D4F_4500 + 8 * rows + (holdout ? 4 : 0) + i)
                    return MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(seed)).asType(
                        .bfloat16)
                }
            }
            guard xs.allSatisfy({ $0.shape == [1, rows, 2048] && $0.dtype == .bfloat16 })
            else { throw Decline.invalid }
            try checkedEval(xs)
            return xs
        }
        func wins(_ candidate: Choice, over incumbent: Choice, holdout: Bool) throws -> Bool {
            try budget()
            guard remaining > 0 else { throw Decline.invalid }
            remaining -= 1
            let ids = holdout ? [1, n / 2 - 1, n - 2] : [0, n / 2, n - 1]
            let blocks = ids.map { layers[$0].mlp }
            let xs = try sample(holdout)
            let runs = try [incumbent, candidate].map { choice in
                try blocks.map { block in
                    guard let layer = Layer(block, indices: indices, choice: choice)
                    else { throw Decline.invalid }
                    return layer
                }
            }
            // A depends() view only constrains tape order. The addition reads
            // the actual previous output on device and refreshes the activation.
            let replacing = incumbent.differs(from: original)
            var prior: MLXArray?
            var next = 0
            var side = false
            var balance = 0
            func step(_ alternative: Bool, _ i: Int) throws -> [MLXArray] {
                if next == 0 { side = alternative }
                guard i == next, side == alternative else { throw Decline.invalid }
                let x = prior.map { $0 + xs[i] } ?? xs[i]
                try fault.check()
                let layer = runs[alternative ? 1 : 0][i]
                // The ordinary warmed block replays without our new parameter checks.
                // Charge that extra host cost only to paths that would actually pay it.
                let check = alternative || replacing ? blocks[i] : nil
                guard let y = layer.replay(x, checking: check) else { throw Decline.invalid }
                next = (i + 1) % 3
                prior = next == 0 ? nil : y
                if next == 0 { balance += alternative ? 1 : -1 }
                return [y]
            }
            let a = try (0 ..< 3).flatMap { try step(false, $0) }
            let b = try (0 ..< 3).flatMap { try step(true, $0) }
            try checkedEval(a + b)
            guard try Front.matches(a, b) else { throw Decline.invalid }
            try budget()
            let label =
                "expert block \(candidate.name) vs \(incumbent.name) rows=\(rows)"
                + (holdout ? " holdout" : "")
            let faster = try Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1, run: step)
            guard next == 0, balance == 0 else { throw Decline.invalid }
            return faster
        }

        var best = original
        if original.front != .folded {
            let folded = Choice(front: .folded, tail: original.tail)
            if try wins(folded, over: best, holdout: false) { best = folded }
        }
        if original.tail != nil {
            let stock = Choice(front: original.front, tail: nil)
            if try wins(stock, over: best, holdout: false) { best = stock }
            if original.front != .folded {
                let both = Choice(front: .folded, tail: nil)
                if try wins(both, over: best, holdout: false) { best = both }
            }
        }
        guard best.differs(from: original), try wins(best, over: original, holdout: true)
        else { return nil }
        try budget()
        var programs = [Layer]()
        for layer in layers {
            guard let program = Layer(layer.mlp, indices: indices, choice: best) else { return nil }
            programs.append(program)
        }
        return (best, programs)
    }
}
