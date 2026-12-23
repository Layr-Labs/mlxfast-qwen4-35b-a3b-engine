// EngineLoopV2+MTP.swift
//
// Orchestrates one MTP engine step. Eligibility and planning, graph
// construction, finalize-time acceptance, and controller measurement live in
// focused sibling extensions. MTP steps never use compiled decode or chain.

import Foundation
import MLX

extension EngineLoopV2 {

    /// Whether a one-request round's window may be folded into the head
    /// ahead of finalize: an unconstrained row, or a row inside a free span.
    static func mtpPrefoldsRow(constrained: Bool, freeSpan: Bool) -> Bool {
        !constrained || freeSpan
    }

    /// Execute a plan containing MTP work. Graph construction includes seed
    /// decodes, frozen-KV drafting, target-authoritative verification, ordinary
    /// decode neighbors, and per-request prefill chunks.
    func executeMTPRound(_ plan: CBv2StepPlan) throws -> CBv2InFlightStep? {
        try requireNativeWork()
        let nativeMark = nativeShutdownState?.rootMark ?? 0
        guard let mtp else { return try executeMixed(plan) }
        let shapes = beginForwardShapeStep()
        defer { endForwardShapeStep(shapes) }
        let wallStartedNanos = DispatchTime.now().uptimeNanoseconds
        launchClockNanos = wallStartedNanos
        defer { launchClockNanos = 0 }

        // A per-row reserve retry can demote a round after the step-global
        // preflight. Demote all round rows so the target still sees one L=1
        // batch, and refund every speculative suffix before graph build.
        let demoteAllRounds = plan.assignments.contains { assignment in
            guard let k = mtp.roundMark(for: assignment.id) else { return false }
            return assignment.numTokens != 1 + k
        }
        if demoteAllRounds {
            mtpRecordSchedulerDemotions(plan)
        }

        let buildStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        let work = mtpPrepareRoundWork(
            plan, driver: mtp, demoteAllRounds: demoteAllRounds,
            launchNanos: wallStartedNanos)
        guard !work.isEmpty else {
            // Undo optimistic scheduler advances before pending samples can
            // block waiting admission.
            _ = nativeCommit { scheduler.rollback(plan) }
            return nil
        }
        let pagedMTPWork: CBv2NativePagedMTPWork?
        do {
            pagedMTPWork = try CBv2NativePagedMTPWork.make(
                backend: backend, states: kvStates, work: work, driver: mtp)
        } catch let refusal as CBv2StepScratchRefusal {
            // Nothing was built: hand every consumed carry back so the
            // deferred rows resume exactly where they stood.
            _ = nativeCommit {
                for row in work {
                    if let carry = row.carry { mtp.restoreConsumedCarry(carry, for: row.rec.id) }
                }
            }
            throw refusal
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.prepare", seconds: CFAbsoluteTimeGetCurrent() - buildStart)
        }
        do {
            // Timing stamps mirror `executeMixed`: admission was stamped in
            // `mtpPrepareRoundWork` (before `ensureKVState`); solo prefill
            // chunks are stamped inside `mtpBuildRoundGraph`, where each row's
            // multimodal input is already bound (MTP rounds never pack). Only
            // the decode-shaped one-token prompt chunk is stamped here: one
            // compare per decode row, no lookup, no allocation.
            for row in work where row.isDecode && row.start < row.rec.request.promptTokens.count {
                row.rec.stampPrefillChunkLaunch(
                    tokens: 1, packed: false, vision: false, stripe: false,
                    launchNanos: wallStartedNanos)
            }

            let graphStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            let adjacent = CBv2MTPCopyPrefixScope.Adjacent()
            // A consumed prefix (including a miss) leaves the next round free
            // to pair again. Untouched models retain their normal prefetch.
            let consumingPair = pendingMTPCopyPrefix?.isAdjacent == true
            let graph = try CBv2MTPCopyPrefixScope.$adjacent.withValue(adjacent) {
                try CBv2NativePagedMTPWork.withConstruction(pagedMTPWork) {
                    try mtpBuildRoundGraph(work, driver: mtp, launchNanos: wallStartedNanos)
                }
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.build", seconds: CFAbsoluteTimeGetCurrent() - graphStart)
            }
            scheduler.markPendingSamples(ids: graph.sampledRows)
            if let verify = graph.verify {
                scheduler.markPendingSamples(
                    counts: verify.rows.map { (id: $0.id, count: 1 + verify.k) })
            }
            mtp.recordSeedSteps(graph.seedRows.count)

            let step = CBv2InFlightStep(
                assignments: work.map { (id: $0.rec.id, numTokens: $0.count) },
                participants: Set(work.map(\.rec.id)),
                sampledRows: graph.sampledRows,
                sampledTokens: graph.sampledTokens,
                sampledReadback: graph.sampledReadback,
                evalTargets: graph.prefillEvalTargets,
                computedRanges: Dictionary(
                    uniqueKeysWithValues: work.map {
                        ($0.rec.id, $0.start ..< ($0.start + $0.count))
                    }),
                wallStartedNanos: wallStartedNanos)
            step.logprobSegments = graph.logprobSegments
            step.logitDiagnostics = graph.diagnostics
            step.recurrentEvaluations = graph.recurrentEvaluations
            if hybridPrefixCache != nil || completeCheckpointCapture != nil {
                step.recurrentCheckpointChunkSizes = Dictionary(
                    uniqueKeysWithValues: work.map { ($0.rec.id, $0.rec.plannedPrefillChunkSize) })
            }
            if graph.verify != nil || !graph.seedRows.isEmpty
                || !graph.committedObservationRows.isEmpty
            {
                step.mtpRound = CBv2MTPRoundInFlight(
                    verify: graph.verify,
                    seedRows: graph.seedRows,
                    seedHidden: graph.seedHidden,
                    seedPolicyTopTwoValues: graph.seedPolicyTopTwoValues,
                    committedObservationRows: graph.committedObservationRows,
                    committedObservationArrays: graph.committedObservationArrays,
                    prefillCarries: graph.prefillCarries,
                    prefillCarryTopTwoValues: graph.prefillCarryTopTwoValues)
            }
            step.forwardShapes = shapes
            step.nativePagedMTPWork = pagedMTPWork
            step.lastLayer = adjacent.lastLayer
            adjacent.lastLayer = nil
            // Capture historical target windows before any later step can mutate
            // their rings. The settled assistant is attached after its real
            // observation fence; this boundary never snapshots speculative state.
            let historicalRoots = try prepareHistoricalCheckpoints(step)
            var evaluationTargets =
                graph.asyncEvalTargets + historicalRoots + (pagedMTPWork?.evaluationTargets ?? [])
            var owners: [AnyObject] = [step]
            if adjacent.started {
                owners.append(adjacent)
                evaluationTargets.append(contentsOf: adjacent.extraRoots)
                if let prefix = adjacent.prefix {
                    evaluationTargets.append(contentsOf: prefix.evaluationRoots)
                }
            }
            retainNativeWork(
                evaluationTargets,
                owners: owners
                    + graph.committedObservationRows.map { $0.assistantState as AnyObject }
                    + (graph.verify?.rows.compactMap { $0.assistantState.map { $0 as AnyObject } }
                        ?? []))
            try requireNativeWork()
            let submitStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            try withError { fault in
                asyncEval(evaluationTargets)
                try fault.check()
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.asyncEval.submit", seconds: CFAbsoluteTimeGetCurrent() - submitStart)
            }
            pagedMTPWork?.publish()
            try nativeWorkSubmitted()
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.launch.total", seconds: CFAbsoluteTimeGetCurrent() - buildStart)
            }
            step.nativeRootIDs = nativeShutdownState?.rootIDs(since: nativeMark) ?? []
            if graph.verify == nil {
                pendingMTPCopyPrefix = nil
            } else if let prefix = adjacent.prefix, let prediction = adjacent.prediction,
                let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                !verify.hasAcceptMask, verify.constraintLogits == nil, verify.logprobs == nil,
                verify.diagnostics.isEmpty, verify.rows[0].id == prediction.id,
                prefix.requestID == prediction.id, prefix.expectedTokens == prediction.tokens,
                prefix.expectedPosition == prediction.position,
                let kvState = kvStates[prediction.id],
                Self.positionOffset(kvState) == prediction.position
            {
                pendingMTPCopyPrefix = prefix
            }
            // The round that adopted a paired window hands on the lead behind it.
            if let lead = adjacent.adoptedLead, graph.verify != nil, pendingMTPCopyPrefix == nil {
                pendingMTPCopyPrefix = lead
            }
            adjacent.adoptedLead = nil
            // After the round's own submission and root set: the next round's
            // head fold runs on the GPU behind this verification while the
            // host reads the acceptance back. The head state owns its arrays.
            // Only where the committed tokens are the window's target tokens
            // (`verify.targetTokens`): not under typical acceptance (accepted
            // drafts need not be the target's) nor for a grammar-verified row
            // (its committed prefix is re-sampled under the grammar); a free
            // span's targets are already masked.
            if let verify = graph.verify, verify.rows.count == 1, !verify.hasAcceptMask,
                let record = scheduler.record(for: verify.rows[0].id),
                record.generatedTokenCount + 1 < record.request.maxTokens,
                Self.mtpPrefoldsRow(
                    constrained: record.request.tokenConstraint != nil,
                    freeSpan: verify.rows[0].freeSpan != nil),
                let state = verify.rows[0].assistantState,
                let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
            {
                let prefoldStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
                let targets: [MLXArray]?
                if let selection = verify.prefoldSelection,
                    let prepared = stateful as? any CBv2MTPSelectedPrefolding
                {
                    targets = prepared.prefoldSelectedVerifyWindow(
                        targetHidden: verify.lastHidden, targetTokens: verify.targetTokens,
                        draftTokens: verify.draftIDs, requestState: state, selection: selection)
                } else {
                    targets = stateful.prefoldVerifyWindow(
                        targetHidden: verify.lastHidden, targetTokens: verify.targetTokens,
                        draftTokens: verify.draftIDs, requestState: state)
                }
                if let targets {
                    // The round is already submitted: never unwind it from
                    // here. Unsubmitted, the fold runs with the next round.
                    if (try? requireNativeWork()) != nil {
                        asyncEval(targets)
                        _ = try? nativeWorkSubmitted()
                    }
                    mtp.recordPrefoldWindow()
                }
                if CBv2StepProfiler.enabled {
                    CBv2StepProfiler.record(
                        "v2.mtp.prefold", seconds: CFAbsoluteTimeGetCurrent() - prefoldStart)
                }
            }
            // The paired window's last layer runs behind this round's result, in
            // the time the host needs to read it back, not beside the round. It
            // is the same window, so nothing further ahead is started.
            let pairTail = adjacent.tail
            adjacent.tail = nil
            // What the pair lead below waits for: this round's result, or the
            // paired window's last layer where that runs in the same gap.
            var leadAfter = graph.verify?.targetTokens
            if let pairTail, let prediction = adjacent.prediction,
                let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                !verify.hasAcceptMask, verify.constraintLogits == nil, verify.logprobs == nil,
                verify.diagnostics.isEmpty, verify.rows[0].id == prediction.id,
                let kvState = kvStates[prediction.id],
                Self.positionOffset(kvState) == prediction.position,
                (try? requireNativeWork()) != nil,
                let built = pairTail(verify.targetTokens),
                built.prefix.requestID == prediction.id,
                built.prefix.expectedTokens == prediction.tokens,
                built.prefix.expectedPosition == prediction.position
            {
                if let handle = retainNativeWork(built.roots, owners: [built.prefix]) {
                    step.nativeRootIDs.append(handle)
                }
                do {
                    try withError { fault in
                        asyncEval(built.roots)
                        try fault.check()
                    }
                    _ = try? nativeWorkSubmitted()
                    pendingMTPCopyPrefix = built.prefix
                    leadAfter = built.roots.first ?? leadAfter
                } catch {
                    // Not adopted: the next round runs the whole window itself.
                }
            }
            // A lead handed on above may still lack its last layers
            // (`DARKBLOOM_QWEN4_MTP_PAIR_LEAD_LATE`). Only now is it known that
            // the window before it was adopted, so a lead that was dropped never
            // gets here. They run behind this round's result. Without them the
            // lead is dropped: nothing is staged, so the next round pairs from
            // layer 0 and no miss is counted.
            if let lead = pendingMTPCopyPrefix, lead.awaitsLateLayers {
                pendingMTPCopyPrefix = nil
                if let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                    !verify.hasAcceptMask, verify.rows[0].id == lead.requestID,
                    let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                    (try? requireNativeWork()) != nil,
                    let whole = targetProvider.cbv2FinishMTPPairLead(
                        lead, after: verify.targetTokens)
                {
                    if let handle = retainNativeWork(whole.evaluationRoots, owners: [whole]) {
                        step.nativeRootIDs.append(handle)
                    }
                    do {
                        try withError { fault in
                            asyncEval(whole.evaluationRoots)
                            try fault.check()
                        }
                        _ = try? nativeWorkSubmitted()
                        pendingMTPCopyPrefix = whole
                    } catch {
                        // Dropped, as above.
                    }
                }
            }
            // Pair lead (ArthurOstapenko, 948da374 and 2e3b1fe9): the first
            // recurrent layers of the two copied windows after the paired one, for
            // the pass after next, which then starts behind them with both
            // windows. They read the paired window's states only, write no K/V,
            // and never run a last layer or a head. The next round needs the
            // paired window's layer 38 first, so the lead waits for it here.
            let pairLeadLayers =
                (mtp.model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPPairLeadLayers ?? 0
            if pairLeadLayers > 0, adjacent.started, !adjacent.skipPairLead, let source = pendingMTPCopyPrefix,
                source.isAdjacent, let leadAfter,
                let prediction = adjacent.prediction, source.requestID == prediction.id,
                let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                verify.rows[0].id == prediction.id,
                let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                let assistantState = verify.rows[0].assistantState,
                let record = scheduler.record(for: prediction.id),
                // This round's four tokens, the paired window's and the lead's eight.
                record.generatedTokenCount + 16 <= record.request.maxTokens,
                let first = predictor.predictCopyVerifyWindow(
                    requestState: assistantState, depth: 3, ahead: 2),
                let second = predictor.predictCopyVerifyWindow(
                    requestState: assistantState, depth: 3, ahead: 3),
                first.count == 4, second.count == 4,
                !(source.expectedTokens + first + second).contains(where: {
                    record.request.stopTokens.contains($0)
                }),
                (try? requireNativeWork()) != nil,
                let lead = targetProvider.cbv2BuildMTPPairLead(
                    requestID: prediction.id, first: first, second: second, source: source,
                    sortMinimumAssignments: mtp.drafter.verifySortMinimumAssignments,
                    after: leadAfter)
            {
                if let handle = retainNativeWork(lead.evaluationRoots, owners: [lead]) {
                    step.nativeRootIDs.append(handle)
                }
                do {
                    try withError { fault in
                        asyncEval(lead.evaluationRoots)
                        try fault.check()
                    }
                    _ = try? nativeWorkSubmitted()
                    source.pairLead = lead
                } catch {
                    // Not handed on: the pass after next starts at layer 0.
                }
            }
            // If the next round is expected to pair, start only its first
            // recurrent layers: it can adopt those and still pair. Nothing is
            // started in a round that computed a paired window itself, so at most
            // one window is ever ahead of the one being verified.
            let pairFill: Int? = {
                // The pair lead takes the filler's place.
                guard pairLeadLayers == 0,
                    !adjacent.started, CBv2MTPCopyPrefixScope.pairFillLayers > 0,
                    let verify = graph.verify, verify.rows.count == 1, verify.k == 3,
                    let state = verify.rows[0].assistantState,
                    let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                    predictor.copyPairingArmsNext(requestState: state),
                    let record = scheduler.record(for: verify.rows[0].id),
                    // This round's four tokens, then the paired round's eight.
                    record.generatedTokenCount + 12 <= record.request.maxTokens
                else { return nil }
                return CBv2MTPCopyPrefixScope.pairFillLayers
            }()
            // Speculatively pre-run target leading recurrent layers (0..1,
            // including layer 1's resident PLE recurrent state) of the
            // predicted next long-match copy window while the host reads
            // acceptance back and plans. With more than three layers
            // (`DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LAYERS`) attention layers are
            // included: they write K/V past the frontier of the window in
            // flight, through views that leave every row cursor where it is.
            // On any mismatch the next round discards it with zero rollback.
            if let verify = graph.verify, verify.rows.count == 1, !verify.hasAcceptMask,
                !adjacent.started, pairFill != nil || !consumingPair,
                verify.constraintLogits == nil, verify.logprobs == nil,
                verify.diagnostics.isEmpty,
                CBv2DeferredHostFill.current == nil,
                mtp.config.acceptance == .exact,
                mtp.config.verificationMode != .serialTarget,
                logitDiagnostic == nil,
                let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                targetProvider.cbv2MTPCopyPrefixEnabled,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                let assistantState = verify.rows[0].assistantState,
                // A staged single prefix would keep the next round from pairing,
                // except the short one (`pairFill`).
                pairFill != nil || !predictor.copyPairingArmsNext(requestState: assistantState),
                let record = scheduler.record(for: verify.rows[0].id),
                record.generatedTokenCount + 1 + verify.k < record.request.maxTokens,
                record.request.tokenConstraint == nil,
                record.request.multimodal == nil,
                record.request.positionState == nil,
                record.request.sampling.temperature == 0,
                record.request.sampling.topLogprobs == 0,
                record.request.sampling.logitBias.isEmpty,
                !CBv2MTPVerifyPenalties.appliesAny(record.request.sampling),
                let nextTokens = predictor.predictNextCopyVerifyWindow(
                    requestState: assistantState, depth: verify.k),
                nextTokens.count == 1 + verify.k,
                !record.request.stopTokens.contains(nextTokens[0]),
                let kvState = kvStates[verify.rows[0].id],
                let recurrentState = recurrentStates[verify.rows[0].id],
                let stateIndices = Optional(
                    CBv2MTPCopyPrefixScope.$fillLayers.withValue(pairFill) {
                        targetProvider.cbv2MTPCopyPrefixStateIndices
                    }),
                !stateIndices.isEmpty,
                let detachedEvaluation = recurrentState.makeDetachedFullAcceptPrefixEvaluation(
                    layerIndices: stateIndices)
            {
                let expectedPosition = Self.positionOffset(kvState)
                // The bank is still bound to this round's rows.
                let prefixCaches: [any CBv2AttendingLayerCache] =
                    pairFill == nil && targetProvider.cbv2MTPCopyPrefixAttends
                        && !eagerCompositionStale && (try? requireNativeWork()) != nil
                    ? eagerCaches(rowStates: [kvState]) : []
                let built = CBv2MTPCopyPrefixScope.$fillLayers.withValue(pairFill) {
                    targetProvider.cbv2BuildMTPCopyVerifyPrefix(
                        requestID: verify.rows[0].id,
                        tokens: nextTokens,
                        expectedPosition: expectedPosition,
                        detachedEvaluation: detachedEvaluation,
                        sortMinimumAssignments: mtp.drafter.verifySortMinimumAssignments,
                        after: verify.targetTokens,
                        caches: prefixCaches)
                }
                if let prefix = built {
                    if (try? requireNativeWork()) != nil {
                        if let handle = retainNativeWork(
                            prefix.evaluationRoots, owners: [prefix])
                        {
                            step.nativeRootIDs.append(handle)
                        }
                        var submitted = false
                        do {
                            try withError { fault in
                                asyncEval(prefix.evaluationRoots)
                                try fault.check()
                            }
                            submitted = true
                        } catch {
                            submitted = false
                        }
                        if submitted {
                            _ = try? nativeWorkSubmitted()
                            pendingMTPCopyPrefix = prefix
                        }
                    }
                }
            }
            // Prompt lead: the opening's first layer behind the prompt's last step, on the first token the
            // prompt's own copy names. It is a command buffer of its own behind the one that makes the first
            // token, so that token waits for nothing. Another first token: the round finds other tokens than
            // the lead's and runs from layer 0.
            if graph.verify == nil, pendingMTPCopyPrefix == nil, work.count == 1,
                graph.sampledRows.count == 1, let id = graph.sampledRows.first,
                let first = graph.sampledTokens, first.size == 1,
                CBv2PromptLead.enabled,
                CBv2DeferredHostFill.current == nil,
                mtp.config.acceptance == .exact,
                mtp.config.verificationMode != .serialTarget,
                logitDiagnostic == nil, !CBv2StepProfiler.enabled,
                scheduler.runningCount == 1, scheduler.waitingCount == 0,
                let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                targetProvider.cbv2MTPCopyPrefixEnabled,
                targetProvider.cbv2MTPWideLeadLayers == 1,
                let server = mtp.model as? any CBv2MTPWideVerifyServing,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                let assistantState = graph.committedObservationRows.last(where: { $0.id == id })?
                    .assistantState,
                let record = scheduler.record(for: id),
                record.generatedTokenCount == 0, !record.cancelRequested, !record.isPaused,
                record.request.tokenConstraint == nil,
                record.request.multimodal == nil,
                record.request.positionState == nil,
                record.request.sampling.temperature == 0,
                record.request.sampling.topLogprobs == 0,
                record.request.sampling.logitBias.isEmpty,
                !CBv2MTPVerifyPenalties.appliesAny(record.request.sampling),
                let kvState = kvStates[id],
                let recurrentState = recurrentStates[id],
                let window = predictor.predictPromptLeadWindow(
                    requestState: assistantState, stopTokens: record.request.stopTokens),
                CBv2CopiedWide.fits(
                    width: window.count, generated: 1, remaining: record.request.maxTokens - 1),
                server.cbv2ServesWideVerify(
                    width: window.count, position: Self.positionOffset(kvState)),
                let detachedEvaluation = recurrentState.makeDetachedEvaluationBehindLatest(
                    layerIndices: targetProvider.cbv2MTPWideLeadStateIndices),
                (try? requireNativeWork()) != nil,
                let prefix = targetProvider.cbv2BuildMTPWideLead(
                    requestID: id,
                    tokens: window,
                    expectedPosition: Self.positionOffset(kvState),
                    detachedEvaluation: detachedEvaluation,
                    sortMinimumAssignments: CBv2CopiedWide.sortMinimumAssignments(
                        rows: 1, width: window.count,
                        drafter: mtp.drafter.verifySortMinimumAssignments),
                    after: first)
            {
                if let handle = retainNativeWork(prefix.evaluationRoots, owners: [prefix]) {
                    step.nativeRootIDs.append(handle)
                }
                do {
                    try withError { fault in
                        asyncEval(prefix.evaluationRoots)
                        try fault.check()
                    }
                    _ = try? nativeWorkSubmitted()
                    // Not counted as a wide lead: a wrong first token says nothing about the copy.
                    pendingMTPCopyPrefix = prefix
                } catch {
                    // Not staged: the opening runs from layer 0.
                }
            }
            // Wide lead: when the next round will be a wide copied window, its
            // first recurrent layers run behind this round's result, in the gap
            // the GPU otherwise idles. `DARKBLOOM_QWEN4_MTP_WIDE_LEAD=0`: off.
            if pendingMTPCopyPrefix == nil, let verify = graph.verify, verify.rows.count == 1,
                !adjacent.started, CBv2CopiedWide.widths.contains(verify.k + 1) || verify.k == 3,
                !verify.hasAcceptMask, verify.constraintLogits == nil, verify.logprobs == nil,
                verify.diagnostics.isEmpty,
                CBv2DeferredHostFill.current == nil,
                mtp.config.acceptance == .exact,
                mtp.config.verificationMode != .serialTarget,
                logitDiagnostic == nil, !CBv2StepProfiler.enabled,
                scheduler.runningCount == 1, scheduler.waitingCount == 0,
                let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                targetProvider.cbv2MTPCopyPrefixEnabled,
                targetProvider.cbv2MTPWideLeadLayers > 0,
                let server = mtp.model as? any CBv2MTPWideVerifyServing,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                let assistantState = verify.rows[0].assistantState,
                let record = scheduler.record(for: verify.rows[0].id),
                !record.cancelRequested, !record.isPaused,
                record.request.tokenConstraint == nil,
                record.request.multimodal == nil,
                record.request.positionState == nil,
                record.request.sampling.temperature == 0,
                record.request.sampling.topLogprobs == 0,
                record.request.sampling.logitBias.isEmpty,
                !CBv2MTPVerifyPenalties.appliesAny(record.request.sampling),
                let kvState = kvStates[verify.rows[0].id],
                let recurrentState = recurrentStates[verify.rows[0].id],
                // Widest first, as the planner tries them.
                case let (width, nextTokens)? = CBv2CopiedWide.widths.lazy.compactMap({ width in
                    CBv2CopiedWide.fits(
                        width: width, generated: record.generatedTokenCount + verify.k + 1,
                        remaining: record.request.maxTokens - record.generatedTokenCount
                            - (verify.k + 1))
                        && server.cbv2ServesWideVerify(width: width, position: Self.positionOffset(kvState))
                        ? predictor.predictWideLeadWindow(
                            requestState: assistantState, width: width,
                            remaining: record.request.maxTokens - record.generatedTokenCount
                                - (verify.k + 1),
                            stopTokens: record.request.stopTokens).map { (width, $0) } : nil
                }).first,
                nextTokens.count == width,
                case let opening = verify.k + 1 == CBv2CopiedWide.opening && width == 104
                    && targetProvider.cbv2MTPWideLeadLayers == 1,
                let detachedEvaluation = recurrentState.makeDetachedFullAcceptPrefixEvaluation(
                    layerIndices: CBv2MTPCopyPrefixScope.$opensWide.withValue(opening) {
                        targetProvider.cbv2MTPWideLeadStateIndices
                    }),
                (try? requireNativeWork()) != nil,
                let prefix = CBv2MTPCopyPrefixScope.$opensWide.withValue(opening, operation: {
                    targetProvider.cbv2BuildMTPWideLead(
                        requestID: verify.rows[0].id,
                        tokens: nextTokens,
                        expectedPosition: Self.positionOffset(kvState),
                        detachedEvaluation: detachedEvaluation,
                        sortMinimumAssignments: CBv2CopiedWide.sortMinimumAssignments(
                            rows: 1, width: width,
                            drafter: mtp.drafter.verifySortMinimumAssignments),
                        after: verify.targetTokens)
                })
            {
                if opening {
                    // The next input starts at the bonus. A correct draft
                    // prefix alone does not imply this token will match.
                    step.openingLead = prefix
                    if !prefix.aheadRoots.isEmpty {
                        // It fills the time in which the host reads the opening back; nothing of it is adopted before that.
                        if let handle = retainNativeWork(prefix.aheadRoots, owners: [prefix]) {
                            step.nativeRootIDs.append(handle)
                        }
                        do {
                            try withError { fault in
                                asyncEval(prefix.aheadRoots)
                                try fault.check()
                            }
                            _ = try? nativeWorkSubmitted()
                        } catch {
                            step.openingLead = nil
                        }
                    }
                } else {
                    if let handle = retainNativeWork(prefix.evaluationRoots, owners: [prefix]) {
                        step.nativeRootIDs.append(handle)
                    }
                    do {
                        try withError { fault in
                            asyncEval(prefix.evaluationRoots)
                            try fault.check()
                        }
                        _ = try? nativeWorkSubmitted()
                        pendingMTPCopyPrefix = prefix
                        predictor.noteWideLeadStaged(requestState: assistantState)
                    } catch {
                        // Not staged: the next round runs from layer 0.
                    }
                }
            }
            if CBv2LateOpeningLead.enabled || ((mtp.model as? any CBv2MTPCopyPrefixTargetProviding)?.cbv2MTPOpeningLeadChoices ?? 0) > 0,
                step.openingLead == nil, pendingMTPCopyPrefix == nil,
                let verify = graph.verify, verify.rows.count == 1, !adjacent.started,
                let opening = CBv2CopiedWide.opening, verify.k + 1 == opening,
                !verify.hasAcceptMask, verify.constraintLogits == nil, verify.logprobs == nil,
                verify.diagnostics.isEmpty,
                CBv2DeferredHostFill.current == nil,
                mtp.config.acceptance == .exact,
                mtp.config.verificationMode != .serialTarget,
                logitDiagnostic == nil, !CBv2StepProfiler.enabled,
                scheduler.runningCount == 1, scheduler.waitingCount == 0,
                let targetProvider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                targetProvider.cbv2MTPCopyPrefixEnabled,
                targetProvider.cbv2MTPWideLeadLayers == 1,
                let server = mtp.model as? any CBv2MTPWideVerifyServing,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                let assistantState = verify.rows[0].assistantState,
                let record = scheduler.record(for: verify.rows[0].id),
                !record.cancelRequested, !record.isPaused,
                record.request.tokenConstraint == nil,
                record.request.multimodal == nil,
                record.request.positionState == nil,
                record.request.sampling.temperature == 0,
                record.request.sampling.topLogprobs == 0,
                record.request.sampling.logitBias.isEmpty,
                !CBv2MTPVerifyPenalties.appliesAny(record.request.sampling),
                let kvState = kvStates[verify.rows[0].id],
                let recurrentState = recurrentStates[verify.rows[0].id],
                // The widest width that fits after the opening, as the planner tries them: 104 only.
                CBv2CopiedWide.widths.first(where: { width in
                    CBv2CopiedWide.fits(
                        width: width, generated: record.generatedTokenCount + verify.k + 1,
                        remaining: record.request.maxTokens - record.generatedTokenCount
                            - (verify.k + 1))
                        && server.cbv2ServesWideVerify(width: width, position: Self.positionOffset(kvState))
                }) == 104
            {
                let sortMinimumAssignments = CBv2CopiedWide.sortMinimumAssignments(
                    rows: 1, width: 104, drafter: mtp.drafter.verifySortMinimumAssignments)
                // The sources part at the bonus or behind it. Its first layer runs right behind the opening all the same, for the
                // window that starts with the bonus the GPU finds; nothing of it is adopted before the host has read that bonus.
                let choices = targetProvider.cbv2MTPOpeningLeadChoices
                let windows = choices > 0
                    ? predictor.predictOpeningLeadWindows(
                        requestState: assistantState, width: 104,
                        remaining: record.request.maxTokens - record.generatedTokenCount - (verify.k + 1),
                        stopTokens: record.request.stopTokens, most: choices) : []
                if !windows.isEmpty,
                    let detachedEvaluation = recurrentState.makeDetachedFullAcceptPrefixEvaluation(
                        layerIndices: CBv2MTPCopyPrefixScope.$opensWide.withValue(true) {
                            targetProvider.cbv2MTPWideLeadStateIndices
                        }),
                    (try? requireNativeWork()) != nil,
                    let prefix = CBv2MTPCopyPrefixScope.$opensWide.withValue(true, operation: {
                        targetProvider.cbv2BuildMTPOpeningLead(
                            requestID: verify.rows[0].id, windows: windows,
                            expectedPosition: Self.positionOffset(kvState),
                            detachedEvaluation: detachedEvaluation,
                            sortMinimumAssignments: sortMinimumAssignments, after: verify.targetTokens)
                    })
                {
                    if let handle = retainNativeWork(prefix.aheadRoots, owners: [prefix]) {
                        step.nativeRootIDs.append(handle)
                    }
                    do {
                        try withError { fault in
                            asyncEval(prefix.aheadRoots)
                            try fault.check()
                        }
                        _ = try? nativeWorkSubmitted()
                        step.openingLead = prefix
                    } catch {
                        // Not started: the next round runs from layer 0.
                    }
                } else if CBv2LateOpeningLead.enabled {
                    step.lateOpening = CBv2LateOpeningLead(
                        requestID: verify.rows[0].id, width: 104,
                        expectedPosition: Self.positionOffset(kvState),
                        sortMinimumAssignments: sortMinimumAssignments,
                        after: verify.targetTokens)
                }
            }
            shapes?.attach()
            return step
        } catch {
            // The graph-build/submission scope has unwound. Retire only after
            // actual drain; a failed required fence keeps all native owners.
            pagedMTPWork?.discardAfterBuildFailure()
            throw error
        }
    }
}
