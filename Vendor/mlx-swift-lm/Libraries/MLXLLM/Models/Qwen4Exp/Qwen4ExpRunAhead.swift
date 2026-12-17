// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The target side of `CBv2MTPRunAhead`: the leading pure-DeltaNet layers of a
// predicted verify window, built with the same calls, scopes and inputs as the
// verify forward builds them, and adopted by that forward only when its inputs
// are the run-ahead's own. Idea after dadon's public entry 0e8c97c1.

import Foundation
import MLX
import MLXLMCommon

final class Qwen4ExpRunAheadPrefix: CBv2MTPRunAheadPrefix {
    let owner: ObjectIdentifier
    let tokens: [Int]
    let residual: Qwen4ExpDecoderLayer.Residual
    let recurrent: CBv2RecurrentRunAheadInput
    let sortMinimumAssignments: Int?
    let hcWindow: Bool
    let verifyTile8: Bool
    let stream: StreamOrDevice
    let roots: [MLXArray]

    init(
        owner: ObjectIdentifier, tokens: [Int], residual: Qwen4ExpDecoderLayer.Residual,
        recurrent: CBv2RecurrentRunAheadInput, sortMinimumAssignments: Int?,
        hcWindow: Bool, verifyTile8: Bool, stream: StreamOrDevice, roots: [MLXArray]
    ) {
        self.owner = owner
        self.tokens = tokens
        self.residual = residual
        self.recurrent = recurrent
        self.sortMinimumAssignments = sortMinimumAssignments
        self.hcWindow = hcWindow
        self.verifyTile8 = verifyTile8
        self.stream = stream
        self.roots = roots
    }
}

extension Qwen4ExpTextModelInner {
    /// Profiling and stage diagnostics change how layers are built.
    private static var runAheadDiagnosticsOff: Bool {
        Qwen4ExpDecodeProfile.dumpDirectory == nil
            && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
            && !Qwen4ExpDecodeProfile.evaluatingHooksArmed
            && !Qwen4ExpDecodeProfile.coarseEnabled() && !Qwen4ExpDecodeProfile.fineEnabled()
            && Qwen4ExpStageRepeat.spec == nil
    }

    /// Leading DeltaNet layers (no KV), at most `limit`, and the recurrent
    /// states they stage. A layer with PLE is taken only with `includesPLE`,
    /// adding its PLE state (`Qwen4ExpNGramGeometry.recurrentLayerIndex`, as in
    /// dadon's f85ddfab).
    func runAheadPlan(limit: Int, includesPLE: Bool) -> (layers: [Int], states: [Int]) {
        var plan: (layers: [Int], states: [Int]) = ([], [])
        for (index, layer) in layers.enumerated() {
            guard plan.layers.count < limit, layer.isLinear, layer.linearAttn != nil,
                layer.hasPLE == (layer.ple != nil), includesPLE || !layer.hasPLE
            else { break }
            plan.layers.append(index)
            plan.states.append(index)
            if layer.hasPLE {
                plan.states.append(Qwen4ExpNGramGeometry.recurrentLayerIndex(index))
            }
        }
        return plan
    }

    /// The plan `recurrent` was made from, recomputed for these layers.
    private func matchesRunAheadPlan(_ recurrent: CBv2RecurrentRunAheadInput) -> Bool {
        let plan = runAheadPlan(
            limit: recurrent.layers.count,
            includesPLE: recurrent.states.count > recurrent.layers.count)
        return plan.layers == recurrent.layers && plan.states == recurrent.states
            && recurrent.layers == Array(0 ..< recurrent.layers.count)
    }

    /// Run ahead under the scopes the caller set (HC window, tile window,
    /// sort scope), exactly as `cbv2ForwardResidual` runs these layers.
    func runAhead(
        ids: MLXArray, tokens: [Int], recurrent: CBv2RecurrentRunAheadInput,
        sortMinimumAssignments: Int?
    ) -> Qwen4ExpRunAheadPrefix? {
        let indices = recurrent.layers
        guard let evaluation = recurrent.evaluation, Self.runAheadDiagnosticsOff,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpGDNDeferred.active(positions: ids.dim(1)),
            CBv2DeferredHostFill.current == nil, matchesRunAheadPlan(recurrent)
        else { return nil }
        var residual = Qwen4ExpDecoderLayer.Residual.hidden(embedAndTile(ids))
        for index in indices {
            residual = layers[index].cbv2ForwardDeferred(
                residual,
                inputIds: ids,
                modelLayerIndex: index,
                attentionCache: nil,
                recurrentState: [evaluation],
                positionIds: nil,
                captureRecurrentWindow: true,
                moeTailRows: 0,
                promptTail: false,
                decodePLE: false,
                submitFirstMixer: nil)
        }
        guard case .pending(let branch, let hyper, let injection) = residual,
            let staged = recurrent.stagedRoots
        else { return nil }
        return Qwen4ExpRunAheadPrefix(
            owner: ObjectIdentifier(self), tokens: tokens, residual: residual,
            recurrent: recurrent, sortMinimumAssignments: sortMinimumAssignments,
            hcWindow: Qwen4ExpHCWindow.current != nil,
            verifyTile8: Qwen4ExpVerifyTile8.window != nil,
            stream: StreamOrDevice.default,
            roots: [branch, hyper, injection] + staged)
    }

    /// The residual after the run-ahead layers and their count, when the
    /// offered run-ahead is this forward's own; it then stages them into
    /// `recurrentState`. Nil leaves everything untouched.
    func adoptRunAhead(
        _ inputs: MLXArray, inputEmbeddings: MLXArray?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        captureRecurrentWindow: Bool, deferInjection: Bool, lastLayerTailRows: Int,
        decodePLE: Bool
    ) -> (residual: Qwen4ExpDecoderLayer.Residual, layers: Int)? {
        guard let offer = CBv2MTPRunAhead.offer,
            let prefix = offer.prefix as? Qwen4ExpRunAheadPrefix,
            prefix.owner == ObjectIdentifier(self),
            captureRecurrentWindow, deferInjection, inputEmbeddings == nil, positionIds == nil,
            lastLayerTailRows == 0, !decodePLE, Self.runAheadDiagnosticsOff,
            inputs.ndim == 2, inputs.dim(0) == 1, inputs.dim(1) == prefix.tokens.count,
            inputs.dtype == .int32, offer.tokens == prefix.tokens,
            recurrentState.count == 1,
            SwitchGLUSortScope.minimumAssignments == prefix.sortMinimumAssignments,
            (Qwen4ExpHCWindow.current != nil) == prefix.hcWindow,
            (Qwen4ExpVerifyTile8.window != nil) == prefix.verifyTile8,
            StreamOrDevice.default == prefix.stream,
            Qwen4ExpGDNDeferred.active(positions: inputs.dim(1)),
            CBv2DeferredHostFill.current == nil, matchesRunAheadPlan(prefix.recurrent)
        else { return nil }
        if CBv2MTPRunAhead.checksAdoption { checkRunAhead(prefix, inputs, recurrentState[0]) }
        guard recurrentState[0].adoptRunAhead(prefix.recurrent) else { return nil }
        offer.adopted = true
        return (prefix.residual, prefix.recurrent.layers.count)
    }

    /// Lab check: the same layers built the ordinary way from the live
    /// transaction's inputs, compared bit for bit with the run-ahead.
    private func checkRunAhead(
        _ prefix: Qwen4ExpRunAheadPrefix, _ inputs: MLXArray,
        _ live: CBv2RecurrentStateEvaluation
    ) {
        guard
            let reference = live.runAheadReference(
                layers: prefix.recurrent.layers, states: prefix.recurrent.states),
            let built = runAhead(
                ids: inputs, tokens: prefix.tokens, recurrent: reference,
                sortMinimumAssignments: prefix.sortMinimumAssignments),
            built.roots.count == prefix.roots.count
        else {
            CBv2MTPRunAhead.recordCheck(equal: false)
            return
        }
        eval(built.roots + prefix.roots)
        let equal = zip(built.roots, prefix.roots).allSatisfy { a, b in
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let word: DType = a.dtype.size == 4 ? .uint32 : a.dtype.size == 2 ? .uint16 : .uint8
            return arrayEqual(a.view(dtype: word), b.view(dtype: word)).item(Bool.self)
        }
        CBv2MTPRunAhead.recordCheck(equal: equal)
    }
}
