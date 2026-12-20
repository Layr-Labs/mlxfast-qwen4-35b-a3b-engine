// EngineLoopV2+MTPTargetVerification.swift
//
// Target-authoritative scoring strategies for one known MTP draft chain.

import MLX

/// A packed verification round already has every token. A serial fallback
/// still receives a genuine one-column view at each index. Keep the existing
/// arrays available unchanged in all other modes.
enum CBv2VerificationColumns: RandomAccessCollection {
    case arrays([MLXArray])
    case packed(MLXArray)

    var startIndex: Int { 0 }
    var endIndex: Int {
        switch self {
        case .arrays(let a): return a.count
        case .packed(let x): return x.dim(1)
        }
    }
    subscript(position: Int) -> MLXArray {
        switch self {
        case .arrays(let a): return a[position]
        case .packed(let x): return x[0..., position ..< (position + 1)]
        }
    }
    var unpacked: [MLXArray] {
        switch self {
        case .arrays(let a): return a
        case .packed(let x): return x.split(parts: x.dim(1), axis: 1)
        }
    }
}

extension EngineLoopV2 {

    /// Serial mode is the chip-independent authority path: every column
    /// executes the same `[B, 1]` eager forward used by ordinary decode,
    /// while one surrounding speculative KV transaction defers commit until
    /// the accept walk. Rectangular mode is an explicit optimized strategy.
    ///
    /// Attention-only production targets select rectangular verification:
    /// `CBv2MTPRoundDriver.maximumAutomaticDepth` pre-clamps depth so
    /// `(1 + k) * B <= maxAutomaticRectangularTokens`. Recurrent targets take
    /// the rectangular path only through CAPTURE-VERIFY (the MTPLX GDN
    /// pattern): one `[B, 1+k]` forward whose recurrent layers stage
    /// per-position captured conv/SSM stacks, so finalize can commit the
    /// state at the accepted position on device and rollback stays a
    /// snapshot restore. Serial remains the safety oracle everywhere else.
    ///
    /// Scoring: `scores` is the per-position token the accept walk compares
    /// drafts against AND emits. Historically that was the target argmax
    /// (greedy-exact). When the drafter opted into target-prefix acceptance
    /// and the sampler supports verify pre-sampling, non-greedy rows score
    /// with genuine target samples drawn with the request's real sampler
    /// and per-request RNG stream — exact for the output distribution at
    /// any temperature. All-greedy batches keep the bit-identical argmax.
    ///
    /// `accept` is non-nil only under `CBv2MTPAcceptance.typical` with a
    /// target-prefix batch: a lazy `[B, k]` bool mask, true where the draft
    /// is kept (`CBv2StepSampler.mtpVerifyTypical`). Finalize walks the mask
    /// instead of comparing drafts to `scores`; the committed correction and
    /// bonus token remain `scores`.
    ///
    /// A window position whose target logits hold NaN or infinity scores
    /// `CBv2NonFiniteLogits.invalidTarget`, so finalize can refuse to commit it.
    func mtpBuildTargetVerification(
        columns: CBv2VerificationColumns, rows: [CBv2MTPRowWork], driver mtp: CBv2MTPRoundDriver,
        packedTokens: MLXArray? = nil,
        hostVerifyTokens: [Int]? = nil,
        copyPrefixAssistantState: (any CBv2MTPRequestState)? = nil
    ) throws -> (
        scores: MLXArray, accept: MLXArray?, hidden: MLXArray, constraintLogits: MLXArray?,
        shortlist: (ids: MLXArray, massScaled: MLXArray)?,
        policyTopTwo: (ids: MLXArray, values: MLXArray)?,
        cacheInnerState: [MLXArray],
        diagnostics: [CBv2LogitDiagnosticPacket],
        recurrent: [CBv2RequestID: [CBv2RecurrentStateEvaluation]],
        logprobs: CBv2Logprobs.Gathered?,
        joined: CBv2ParallelArgMax.Window?
    ) {
        precondition(!columns.isEmpty, "CBv2 MTP: target verification requires a seed column")
        let wideRound = CBv2CopiedWide.widths.contains(columns.count)
        // A wide round adopts only a wide lead of its width, a narrow round only a
        // narrow prefix. A wide lead's outcome touches no copy gate.
        let wideLead = (pendingMTPCopyPrefix?.wideRows ?? 0) > 0
        let stagedCopyPrefix =
            (wideRound ? pendingMTPCopyPrefix?.wideRows == columns.count : !wideLead)
            ? pendingMTPCopyPrefix : nil
        pendingMTPCopyPrefix = nil
        var copyPrefixAdoption: CBv2MTPCopyPrefixScope.Adoption?
        defer {
            // The pair lead goes on only behind an adopted paired window. If that
            // window broke, the lead starts at a position that never comes: it
            // is dropped with it and not counted as a second break.
            if copyPrefixAdoption?.adopted == true, let lead = stagedCopyPrefix?.pairLead {
                CBv2MTPCopyPrefixScope.adjacent?.adoptedLead = lead
            }
            if wideLead, copyPrefixAdoption?.adopted == true,
                let state = copyPrefixAssistantState,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting
            {
                predictor.noteWideLeadAdopted(requestState: state)
            }
            if stagedCopyPrefix != nil, !wideLead,
                let state = copyPrefixAssistantState,
                let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting
            {
                let adopted: Bool = copyPrefixAdoption?.adopted == true
                predictor.recordCopyPrefixOutcome(requestState: state, hit: adopted)
                // A dropped filler cost two layers, a dropped pair lead at most
                // six: it counts as a break but does not hold back the next pair.
                if !adopted, stagedCopyPrefix?.isFiller == true {
                    predictor.releaseCopyPrefixHold(requestState: state)
                }
                if stagedCopyPrefix?.isAdjacent == true {
                    predictor.recordCopyPairOutcome(requestState: state, hit: adopted)
                }
            }
        }
        let caches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
        // Raw logits are retained only for grammar-verified rows; rows in an
        // opted-in free span are scored on the masked window below.
        let hasConstraints = rows.contains {
            $0.rec.request.tokenConstraint != nil && mtpFreeSpan($0.rec) == nil
        }
        var constraintColumns: [MLXArray] = []
        var constraintLogits: MLXArray?
        // Rows that request logprobs (admitted by `mtpLogprobRowEligible`)
        // gather them from the raw window logits below.
        let logprobK = rows.reduce(0) { max($0, $1.rec.request.sampling.topLogprobs) }
        var logprobColumns: [MLXArray] = []
        var windowLogits: MLXArray?
        var scores: MLXArray
        var accept: MLXArray?
        let nonFinite: MLXArray?
        var joined: CBv2ParallelArgMax.Window?
        let hidden: MLXArray
        var shortlist: (ids: MLXArray, massScaled: MLXArray)?
        var policyTopTwo: (ids: MLXArray, values: MLXArray)?
        var recurrent: [CBv2RequestID: [CBv2RecurrentStateEvaluation]] = [:]
        var capturedInnerState: [MLXArray] = []
        var diagnostics: [CBv2LogitDiagnosticPacket] = []
        let diagnosticOffsets =
            logitDiagnostic == nil
            ? nil
            : rows.map {
                Self.positionOffset(kvStates[$0.rec.id]!)
            }

        let recurrentModel =
            (mtp.model as? any CBv2RecurrentMTPSteppableModel).flatMap { model in
                model.recurrentStateSpec != nil ? model : nil
            }

        // Target-prefix pre-sampling activates only for batches containing a
        // stochastic row; all-greedy batches keep the historical argmax
        // packet bit for bit.
        // Presence/frequency and repetition penalty rows (greedy or not) are
        // scored with the penalties re-derived per window position, which
        // needs the target-prefix path as well.
        let penaltyVerification = rows.contains {
            let sampling = $0.rec.request.sampling
            return
                (sampler.supportsMTPPenaltyVerification
                && CBv2MTPVerifyPenalties.applies(sampling))
                || (sampler.supportsMTPRepetitionPenaltyVerification
                    && CBv2MTPVerifyPenalties.appliesRepetition(sampling))
        }
        // Bias rows (greedy or not) are scored with the bias added at every
        // window position, which also needs the target-prefix path.
        let biasVerification = sampler.supportsMTPLogitBiasVerification
        let useTargetPrefix =
            mtp.targetPrefixAcceptance && sampler.supportsMTPTargetPrefix
            && rows.contains {
                $0.rec.request.sampling.temperature >= LogitsPipelineV2.greedyEpsilon
                    || (penaltyVerification
                        && CBv2MTPVerifyPenalties.appliesAny($0.rec.request.sampling))
                    || (biasVerification && !$0.rec.request.sampling.logitBias.isEmpty)
            }
        let penaltyOutputs: [ArraySlice<Int>]? =
            useTargetPrefix && penaltyVerification
            ? rows.map { $0.rec.tokens[$0.rec.request.promptTokens.count...] } : nil
        // The sampler row's prompt (`EngineLoopV2.samplerRow`): the start of
        // the repetition window's history.
        let penaltyPrompts: [ArraySlice<Int>] =
            penaltyOutputs != nil
                && rows.contains {
                    CBv2MTPVerifyPenalties.appliesRepetition($0.rec.request.sampling)
                }
            ? rows.map { $0.rec.request.promptTokens[...] } : []
        let penaltyDrafts: MLXArray? =
            penaltyOutputs != nil && columns.count > 1
            ? concatenated(Array(columns.dropFirst()), axis: 1) : nil
        let verifyParams = rows.map(\.rec.request.sampling)
        let verifyIDs = rows.map(\.rec.id)
        let spanSampler =
            rows.contains { mtpFreeSpan($0.rec) != nil }
            ? sampler as? any CBv2FreeSpanSampler : nil
        // Per-request output-step index of window position 0: the seed token
        // (already confirmed output) was drawn at index base-1, so position j
        // of the window is output index base + j.
        let verifyStepBases = rows.map(\.rec.generatedTokenCount)
        // Typical acceptance rides the target-prefix path only: an all-greedy
        // batch keeps the argmax packet, and rounds without drafts have no
        // position to decide.
        let typicalDelta: Float? = {
            guard useTargetPrefix, columns.count > 1,
                case .typical(let delta) = mtp.config.acceptance
            else { return nil }
            return delta
        }()
        var typicalUnsupported = false

        /// `drafts` is `[B, D]` (the draft proposed at each of the first `D`
        /// columns of `logits`) when typical acceptance needs a decision for
        /// this call; nil otherwise.
        func scoreColumns(
            _ rawLogits: MLXArray, columnOffset: Int, drafts: MLXArray?
        ) -> (scores: MLXArray, accept: MLXArray?) {
            let logits =
                spanSampler?.maskFreeSpanVerification(rawLogits, requestIDs: verifyIDs)
                ?? rawLogits
            guard useTargetPrefix else {
                return (argMax(logits, axis: -1).asType(.int32), nil)
            }
            let stepBases = verifyStepBases.map { $0 + columnOffset }
            let penalties = penaltyOutputs.map {
                CBv2MTPVerifyPenalties(
                    outputTokens: $0, drafts: penaltyDrafts, columnOffset: columnOffset,
                    promptTokens: penaltyPrompts)
            }
            if let typicalDelta, let drafts {
                if let scored = sampler.mtpVerifyTypical(
                    logits: logits, draftIDs: drafts, delta: typicalDelta,
                    params: verifyParams, requestIDs: verifyIDs, stepBases: stepBases,
                    penalties: penalties)
                {
                    return (scored.tokens, scored.accept)
                }
                typicalUnsupported = true
            }
            guard
                let sampled = sampler.mtpVerifySample(
                    logits: logits, params: verifyParams, requestIDs: verifyIDs,
                    stepBases: stepBases, penalties: penalties)
            else {
                preconditionFailure(
                    "CBv2 MTP: sampler advertised target-prefix support but returned nil")
            }
            return (sampled, nil)
        }

        func captureDiagnostics(
            _ logits: MLXArray, columnOffset: Int, phase: String,
            topTwo: (ids: MLXArray, values: MLXArray)? = nil
        ) {
            guard let diagnosticOffsets, let diagnostic = logitDiagnostic else { return }
            for (batchIndex, row) in rows.enumerated()
            where row.rec.id.raw == diagnostic.configuration.requestID {
                let column = diagnostic.configuration.outputIndex - verifyStepBases[batchIndex]
                let localColumn = column - columnOffset
                guard localColumn >= 0, localColumn < logits.dim(1) else { continue }
                let retainedTopTwo = topTwo.map {
                    (
                        ids: $0.ids[batchIndex, localColumn],
                        values: $0.values[batchIndex, localColumn]
                    )
                }
                if let packet = makeLogitDiagnostic(
                    logits: logits[batchIndex, localColumn], requestID: row.rec.id,
                    outputIndex: verifyStepBases[batchIndex] + column, phase: phase,
                    batchIndex: batchIndex, batchSize: rows.count, column: column,
                    verificationWidth: columns.count, draftDepth: columns.count - 1,
                    seedToken: row.carry?.token, cacheOffset: diagnosticOffsets[batchIndex],
                    policyTopTwo: retainedTopTwo)
                {
                    diagnostics.append(packet)
                }
            }
        }

        var useRectangular =
            switch mtp.config.verificationMode {
            case .serialTarget: false
            case .rectangular, .rectangularExact: true
            case .automatic:
                columns.count * columns[0].dim(0) <= mtp.config.maxAutomaticRectangularTokens
            }

        // A recurrent target may only verify rectangularly through the
        // captured-window seam. Stateful production never falls back to
        // serial after draft construction: that would add target forwards.
        if useRectangular, recurrentModel != nil,
            recurrentModel?.supportsCapturedVerifyWindow != true
        {
            if mtp.usesRequestStatefulDrafter {
                preconditionFailure(
                    "CBv2 production request-stateful MTP requires captured rectangular verification"
                )
            }
            mtp.recordControllerFallback("captured_verify_unsupported")
            useRectangular = false
        }

        // Rectangular verification obliges every layer cache in the bank to
        // serialise its attention one query position at a time for the
        // duration of the round. That capability is the opt-in marker
        // `CBv2MTPRectangularSerializing` (Paged/PagedSeamContract.swift),
        // NOT a concrete type: `CBv2LayerCache` conforms by extension, and a
        // paged bank conforms only once `PagedLayerCache.updateAndAttend`
        // grows the per-column loop (WS-3.4).
        //
        // This was `as? CBv2LayerCache` behind a `preconditionFailure`.
        // `CBv2LayerCache` is `final` and `PagedLayerCache` is a SIBLING
        // conformer of `CBv2AttendingLayerCache`, never a subclass, so that
        // cast could not succeed for a paged bank — and `preconditionFailure`
        // is a `fatalError`: daemon death, every co-resident model's
        // in-flight requests lost, and not one line of telemetry. A bank that
        // cannot serialise MUST degrade to the serial oracle above and MUST
        // NOT trap (PagedSeamContract: "Callers MUST degrade to serial
        // verification for a cache that does not conform, and MUST NOT trap").
        var serializingCaches: [CBv2MTPRectangularSerializing] = []
        if useRectangular {
            serializingCaches = caches.compactMap { $0 as? CBv2MTPRectangularSerializing }
            if serializingCaches.count != caches.count {
                if mtp.usesRequestStatefulDrafter, recurrentModel != nil {
                    preconditionFailure(
                        "CBv2 production request-stateful MTP cache lacks rectangular serialization"
                    )
                }
                mtp.recordControllerFallback("rectangular_cache_unsupported")
                useRectangular = false
            }
        }
        mtp.recordVerificationStrategy(rectangular: useRectangular)

        if !useRectangular {
            var scoreColumnsAccum: [MLXArray] = []
            var acceptColumnsAccum: [MLXArray] = []
            var nonFiniteColumns: [MLXArray] = []
            var hiddenColumns: [MLXArray] = []
            scoreColumnsAccum.reserveCapacity(columns.count)
            hiddenColumns.reserveCapacity(columns.count)
            for (columnIndex, column) in columns.enumerated() {
                let nativePagedWork = CBv2NativePagedMTPWork.current
                let columnWork = try nativePagedWork?.prepareColumn(columnIndex)
                precondition(column.dim(1) == 1, "CBv2 MTP: serial target column must have L=1")
                let output: (logits: MLXArray, lastHidden: MLXArray)
                var recurrentArrays: [MLXArray] = []
                if let recurrentModel {
                    flushDeferredRecurrentCommits()
                    let evaluations = rows.map { row -> CBv2RecurrentStateEvaluation in
                        guard let state = recurrentStates[row.rec.id] else {
                            preconditionFailure(
                                "CBv2 recurrent MTP state missing for \(row.rec.id)")
                        }
                        do { return try state.bind() } catch {
                            preconditionFailure(
                                "CBv2 recurrent MTP bind failed for \(row.rec.id): \(error)")
                        }
                    }
                    let positionIds = CBv2PositionState.decodePositionIds(
                        states: rows.map(\.rec.request.positionState),
                        cacheOffsets: rows.map { Self.positionOffset(kvStates[$0.rec.id]!) })
                    output = try withQwen4PositionScope(
                        ids: rows.map(\.rec.id), positionIds: positionIds
                    ) {
                        try checkedModelForward(phase: .mtpVerification) {
                            recurrentModel.forwardWithHidden(
                                tokens: column, caches: caches, recurrentState: evaluations,
                                positionIds: positionIds)
                        }
                    }
                    for (row, evaluation) in zip(rows, evaluations) {
                        do { recurrentArrays.append(contentsOf: try evaluation.evaluate()) } catch {
                            preconditionFailure(
                                "CBv2 recurrent MTP evaluation failed for \(row.rec.id): \(error)")
                        }
                        recurrent[row.rec.id, default: []].append(evaluation)
                    }
                } else {
                    output = try checkedModelForward(phase: .mtpVerification) {
                        mtp.model.forwardWithHidden(tokens: column, caches: caches)
                    }
                }
                if hasConstraints { constraintColumns.append(output.logits) }
                if logprobK > 0 { logprobColumns.append(output.logits) }
                captureDiagnostics(
                    output.logits, columnOffset: columnIndex, phase: "serial_verify")
                // Flag the model's logits before a host sampler sees them.
                let columnNonFinite = stepNonFiniteFlags(output.logits, keptAxes: 2)
                // Column c scores the draft at column c + 1; the bonus column
                // has no draft to decide.
                let columnDrafts: MLXArray? =
                    typicalDelta != nil && columnIndex + 1 < columns.count
                    ? columns[columnIndex + 1] : nil
                let scored = scoreColumns(
                    output.logits, columnOffset: columnIndex, drafts: columnDrafts)
                let columnScores = scored.scores
                if let columnAccept = scored.accept {
                    acceptColumnsAccum.append(columnAccept)
                }
                // Building several eager decode calls in one lazy graph can
                // let mutable KV buffers observe a later version. Complete
                // each canonical target step before constructing the next.
                var evaluationTargets =
                    [columnScores, columnNonFinite, output.lastHidden]
                    + (scored.accept.map { [$0] } ?? [])
                    + eagerCacheInnerState(caches) + recurrentArrays
                for packet in diagnostics where packet.column == columnIndex {
                    evaluationTargets.append(contentsOf: packet.evaluationTargets)
                }
                retainNativeWork(evaluationTargets)
                try requireNativeWork()
                eval(evaluationTargets)
                try nativeWorkSubmitted()
                if let nativePagedWork, let columnWork {
                    try nativePagedWork.completeColumn(columnWork)
                }
                // One blocking evaluation per serial verify column, counted.
                CBv2CoreInstrumentation.recordHostSync()
                scoreColumnsAccum.append(columnScores)
                nonFiniteColumns.append(columnNonFinite)
                hiddenColumns.append(output.lastHidden)
            }
            scores = concatenated(scoreColumnsAccum, axis: 1)
            nonFinite = concatenated(nonFiniteColumns, axis: 1)
            if !acceptColumnsAccum.isEmpty {
                accept = concatenated(acceptColumnsAccum, axis: 1)
            }
            hidden = concatenated(hiddenColumns, axis: 1)
            if hasConstraints { constraintLogits = concatenated(constraintColumns, axis: 1) }
            if logprobK > 0 { windowLogits = concatenated(logprobColumns, axis: 1) }

        } else {
            for cache in serializingCaches {
                cache.mtpSerializesRectangularAttention = true
                cache.mtpBatchesRectangularAttention =
                    mtp.drafter.prefersBatchedRectangularAttention
                cache.mtpBatchesRectangularColumnsAsRows =
                    mtp.drafter.batchesVerifyColumnsAsDecodeRows
            }
            defer {
                for cache in serializingCaches {
                    cache.mtpSerializesRectangularAttention = false
                    cache.mtpBatchesRectangularAttention = false
                    cache.mtpBatchesRectangularColumnsAsRows = false
                }
            }
            let tokens = packedTokens ?? concatenated(columns.unpacked, axis: 1)
            // A native paged rectangular step plans the whole window as one
            // attention owner; its reads must finish construction before sealing.
            let nativePagedWork = CBv2NativePagedMTPWork.current
            let windowWork = try nativePagedWork?.prepareWindow()
            let needsPolicyTopTwo =
                mtp.usesRequestStatefulDrafter
                && (mtp.config.fixedDraftTokens == nil || logitDiagnostic != nil)
            let shortlistSize = (mtp.drafter as? any CBv2MTPRequestStatefulDrafter)?
                .draftShortlistSize
            let useParallelArgMax = (sampler as? CBv2DefaultSampler)?.parallelArgMax == true
            // When logits stay strictly internal to single-pass greedy argmax +
            // non-finite checking, models with a reserved tail mask can skip the
            // full-vocab copy and let `CBv2ParallelArgMax.pick` bound its scan.
            let deferredTailMask: CBv2ParallelArgMax.DeferredValidVocab? =
                (!hasConstraints && logprobK == 0 && !useTargetPrefix && spanSampler == nil
                    && logitDiagnostic == nil && !needsPolicyTopTwo && shortlistSize == nil
                    && useParallelArgMax && Device.defaultDevice().deviceType == .gpu)
                ? CBv2ParallelArgMax.DeferredValidVocab() : nil
            let fusedTopTwoProvider: (any CBv2MTPPolicyTopTwoNonFiniteProviding)? =
                (deferredTailMask == nil && needsPolicyTopTwo
                    && !hasConstraints && logprobK == 0 && !useTargetPrefix && spanSampler == nil
                    && logitDiagnostic == nil && shortlistSize == nil)
                ? (mtp.model as? any CBv2MTPPolicyTopTwoNonFiniteProviding)
                    .flatMap { $0.cbv2MTPTopTwoNonFiniteAvailable ? $0 : nil }
                : nil
            let output: (logits: MLXArray, lastHidden: MLXArray)
            if let recurrentModel {
                // Capture-verify: ONE transaction per row spans the whole
                // window; the model stages [1+k, ...] captured stacks per
                // recurrent layer. Finalize commits the accepted position
                // (device-side slice) or rolls the transaction back — no
                // repair forward on either path.
                flushDeferredRecurrentCommits()
                let evaluations = rows.map { row -> CBv2RecurrentStateEvaluation in
                    guard let state = recurrentStates[row.rec.id] else {
                        preconditionFailure(
                            "CBv2 recurrent MTP state missing for \(row.rec.id)")
                    }
                    do { return try state.bind() } catch {
                        preconditionFailure(
                            "CBv2 recurrent MTP bind failed for \(row.rec.id): \(error)")
                    }
                }
                let positionIds = CBv2PositionState.decodePositionIds(
                    states: rows.map(\.rec.request.positionState),
                    cacheOffsets: rows.map { Self.positionOffset(kvStates[$0.rec.id]!) },
                    length: tokens.dim(1))
                if let stagedCopyPrefix, rows.count == 1,
                    stagedCopyPrefix.requestID == rows[0].rec.id,
                    positionIds == nil,
                    rows[0].rec.request.multimodal == nil,
                    let hostVerifyTokens,
                    hostVerifyTokens.count == tokens.dim(1),
                    hostVerifyTokens == stagedCopyPrefix.expectedTokens
                {
                    let actualPosition = Self.positionOffset(kvStates[rows[0].rec.id]!)
                    if actualPosition == stagedCopyPrefix.expectedPosition {
                        copyPrefixAdoption = CBv2MTPCopyPrefixScope.Adoption(
                            prefix: stagedCopyPrefix,
                            actualTokens: hostVerifyTokens,
                            actualPosition: actualPosition)
                    }
                }
                if let adjacent = CBv2MTPCopyPrefixScope.adjacent,
                    stagedCopyPrefix == nil
                        || (copyPrefixAdoption != nil && stagedCopyPrefix?.opensPair == true)
                        // A pair lead that does not fit leaves this round free to pair.
                        || (stagedCopyPrefix?.carriesPairLead == true
                            && stagedCopyPrefix?.isFiller == true),
                    rows.count == 1, columns.count == 4,
                    hostVerifyTokens?.count == 4, tokens.dim(1) == 4,
                    !useTargetPrefix, !hasConstraints, spanSampler == nil,
                    logprobK == 0, logitDiagnostic == nil, positionIds == nil,
                    CBv2DeferredHostFill.current == nil, !eagerCompositionStale,
                    mtp.config.acceptance == .exact, mtp.config.verificationMode != .serialTarget,
                    let provider = mtp.model as? any CBv2MTPCopyPrefixTargetProviding,
                    provider.cbv2MTPCopyPrefixAttends, provider.cbv2MTPCopyPrefixEnabled,
                    let state = copyPrefixAssistantState,
                    let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
                    predictor.copyPairingArmed(requestState: state),
                    rows[0].rec.request.tokenConstraint == nil,
                    rows[0].rec.request.multimodal == nil,
                    rows[0].rec.request.positionState == nil,
                    rows[0].rec.request.sampling.temperature == 0,
                    rows[0].rec.request.sampling.topLogprobs == 0,
                    rows[0].rec.request.sampling.logitBias.isEmpty,
                    !CBv2MTPVerifyPenalties.appliesAny(rows[0].rec.request.sampling),
                    rows[0].rec.generatedTokenCount + 8 <= rows[0].rec.request.maxTokens,
                    let next = predictor.predictNextCopyVerifyWindow(requestState: state, depth: 3),
                    next.count == 4, !rows[0].rec.request.stopTokens.contains(next[0]),
                    let kv = kvStates[rows[0].rec.id]
                {
                    adjacent.prediction = (rows[0].rec.id, next, Self.positionOffset(kv) + 4)
                    // A wide round cannot adopt a narrow lead. Decide once for
                    // both the woven work and the follow-up launch after submission.
                    let rec = rows[0].rec
                    adjacent.skipPairLead = predictor.expectsWideCopyAfterPair(
                        requestState: state,
                        remaining: rec.request.maxTokens - rec.generatedTokenCount - 8,
                        stopTokens: rec.request.stopTokens)
                    if !adjacent.skipPairLead, CBv2MTPCopyPrefixScope.pairLeadWeave,
                        rows[0].rec.generatedTokenCount + 16 <= rows[0].rec.request.maxTokens,
                        let first = predictor.predictCopyVerifyWindow(
                            requestState: state, depth: 3, ahead: 2),
                        let second = predictor.predictCopyVerifyWindow(
                            requestState: state, depth: 3, ahead: 3),
                        first.count == 4, second.count == 4,
                        !(next + first + second).contains(where: {
                            rows[0].rec.request.stopTokens.contains($0)
                        })
                    {
                        adjacent.leadWindows = (first, second)
                    }
                }
                let activeCopyPrefixAdoption = copyPrefixAdoption
                let runRecurrentForward: () throws -> (logits: MLXArray, lastHidden: MLXArray) = {
                    try CBv2ParallelArgMax.$deferredValidVocab.withValue(deferredTailMask) {
                        try SwitchGLUSortScope.$minimumAssignments.withValue(
                            CBv2CopiedWide.sortMinimumAssignments(
                                rows: rows.count, width: tokens.dim(1),
                                drafter: mtp.drafter.verifySortMinimumAssignments)
                        ) {
                            try self.withQwen4PositionScope(
                                ids: rows.map(\.rec.id), positionIds: positionIds
                            ) {
                                try CBv2MTPCopyPrefixScope.$current.withValue(
                                    activeCopyPrefixAdoption
                                ) {
                                    try self.checkedModelForward(phase: .mtpVerification) {
                                        recurrentModel.forwardWithHiddenCaptured(
                                            tokens: tokens, caches: caches,
                                            recurrentState: evaluations,
                                            positionIds: positionIds)
                                    }
                                }
                            }
                        }
                    }
                }
                output =
                    if let fusedTopTwoProvider {
                        try fusedTopTwoProvider.cbv2WithDeferredLogitsMask(runRecurrentForward)
                    } else {
                        try runRecurrentForward()
                    }
                for (row, evaluation) in zip(rows, evaluations) {
                    precondition(
                        evaluation.isCaptured,
                        "CBv2 capture-verify forward did not stage captured stacks")
                    do {
                        capturedInnerState.append(contentsOf: try evaluation.evaluate())
                    } catch {
                        preconditionFailure(
                            "CBv2 recurrent MTP evaluation failed for \(row.rec.id): \(error)")
                    }
                    recurrent[row.rec.id] = [evaluation]
                }
            } else {
                let runForward: () throws -> (logits: MLXArray, lastHidden: MLXArray) = {
                    try CBv2ParallelArgMax.$deferredValidVocab.withValue(deferredTailMask) {
                        try SwitchGLUSortScope.$minimumAssignments.withValue(
                            CBv2CopiedWide.sortMinimumAssignments(
                                rows: rows.count, width: tokens.dim(1),
                                drafter: mtp.drafter.verifySortMinimumAssignments)
                        ) {
                            try self.checkedModelForward(phase: .mtpVerification) {
                                mtp.model.forwardWithHidden(tokens: tokens, caches: caches)
                            }
                        }
                    }
                }
                output =
                    if let fusedTopTwoProvider {
                        try fusedTopTwoProvider.cbv2WithDeferredLogitsMask(runForward)
                    } else {
                        try runForward()
                    }
            }
            if let nativePagedWork, let windowWork {
                try nativePagedWork.closeWindow(windowWork)
            }
            if hasConstraints { constraintLogits = output.logits }
            if logprobK > 0 { windowLogits = output.logits }
            if let picked = deferredTailMask?.picked {
                scores = picked.tokens.reshaped([rows.count, columns.count])
                nonFinite = picked.nonFinite.reshaped([rows.count, columns.count])
            } else if let fusedTopTwoProvider {
                let batch = output.logits.dim(0)
                let width = output.logits.dim(1)
                let vocabulary = output.logits.dim(2)
                let flat = output.logits.reshaped([1, batch * width, vocabulary])
                let fused = fusedTopTwoProvider.cbv2MTPTopTwoAndNonFinite(flat)
                nonFinite = fused.nonFinite.reshaped([batch, width])
                policyTopTwo = (
                    fused.ids.reshaped([batch, width, 2]).asType(.int32),
                    fused.values.reshaped([batch, width, 2]).asType(.float32)
                )
                scores = policyTopTwo!.ids[0..., 0..., 0]
            } else if let deferredTailMask, let packedTokens,
                mtp.config.acceptance == .exact, mtp.drafter is any CBv2MTPSelectedPrefolding,
                rows.count == 1, columns.count == packedTokens.size,
                let picked = CBv2ParallelArgMax.greedyWindow(
                    output.logits, packed: packedTokens, validVocab: deferredTailMask.limit)
            {
                // Same per-column maxima and invalid sentinel. The final
                // reduction also emits the usual packet and assistant inputs.
                scores = picked.targets
                nonFinite = nil
                joined = picked
            } else if !needsPolicyTopTwo && !useTargetPrefix && spanSampler == nil,
                useParallelArgMax, output.logits.ndim == 3,
                let picked = CBv2ParallelArgMax.pick(
                    output.logits.reshaped([
                        output.logits.dim(0) * output.logits.dim(1), output.logits.dim(2),
                    ]),
                    validVocab: deferredTailMask?.limit)
            {
                let batch = output.logits.dim(0)
                let width = output.logits.dim(1)
                scores = picked.tokens.reshaped([batch, width])
                nonFinite = picked.nonFinite.reshaped([batch, width])
            } else {
                let effectiveLogits: MLXArray =
                    if let limit = deferredTailMask?.limit {
                        output.logits[0..., 0..., 0 ..< limit]
                    } else {
                        output.logits
                    }
                // Flag the model's logits before a host sampler sees them.
                nonFinite = stepNonFiniteFlags(effectiveLogits, keptAxes: 2)
                if needsPolicyTopTwo {
                    guard let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding else {
                        preconditionFailure(
                            "CBv2 request-stateful rectangular MTP target lacks top-two provider")
                    }
                    let batch = effectiveLogits.dim(0)
                    let width = effectiveLogits.dim(1)
                    let vocabulary = effectiveLogits.dim(2)
                    let flat = effectiveLogits.reshaped([1, batch * width, vocabulary])
                    let topTwo = provider.cbv2MTPTopTwo(flat)
                    policyTopTwo = (
                        topTwo.ids.reshaped([batch, width, 2]).asType(.int32),
                        topTwo.values.reshaped([batch, width, 2]).asType(.float32)
                    )
                }
                if useTargetPrefix || spanSampler != nil {
                    let drafts: MLXArray? =
                        typicalDelta != nil
                        ? concatenated(Array(columns.dropFirst()), axis: 1) : nil
                    let scored = scoreColumns(effectiveLogits, columnOffset: 0, drafts: drafts)
                    scores = scored.scores
                    accept = scored.accept
                } else if let policyTopTwo {
                    scores = policyTopTwo.ids[0..., 0..., 0]
                } else {
                    scores = argMax(effectiveLogits, axis: -1).asType(.int32)
                }
            }
            captureDiagnostics(
                output.logits, columnOffset: 0, phase: "rectangular_verify", topTwo: policyTopTwo)
            hidden = output.lastHidden
            // Draft-head shortlist (rectangular only; the serial oracle stays
            // byte-identical to the shipped path): each verify position's
            // target top-K ids feed the NEXT round's shortlisted draft, and
            // the captured probability mass rides the acceptance packet so
            // finalize can gate coverage without an extra host sync.
            if let size = shortlistSize {
                shortlist = Self.mtpDraftShortlist(logits: output.logits, size: size)
            }
        }

        if typicalUnsupported {
            mtp.recordControllerFallback("typical_acceptance_unsupported")
        }

        let logprobs = windowLogits.map {
            Self.mtpWindowLogprobs(logits: $0, tokens: scores, k: logprobK)
        }
        if let nonFinite {
            scores = CBv2NonFiniteLogits.invalidatingTargets(scores, flags: nonFinite)
        }
        return (
            scores, accept, hidden, constraintLogits, shortlist, policyTopTwo,
            eagerCacheInnerState(caches) + capturedInnerState, diagnostics, recurrent,
            logprobs, joined
        )
    }

    /// The logprob gather of ordinary decode (`LogitsPipelineV2.process`
    /// stage 0, then `CBv2Logprobs.gather`) over every verify position: raw
    /// window logits `[B, W, vocab]` flattened to `[B * W, vocab]`, each row
    /// scored at the target's own token there (`tokens` `[B, W]`). On a
    /// `.rectangularExact` target each row equals the logits of the one-token
    /// decode step at that position, so the values are drafter-off's.
    static func mtpWindowLogprobs(
        logits: MLXArray, tokens: MLXArray, k: Int
    ) -> CBv2Logprobs.Gathered {
        let raw = logits.reshaped([-1, logits.dim(-1)]).asType(.float32)
        return CBv2Logprobs.gather(
            rawLogprobs: raw - logSumExp(raw, axis: -1, keepDims: true),
            sampledTokens: tokens.reshaped([-1]), k: k)
    }

    /// Top-`size` token ids per verify position plus their probability mass
    /// scaled to int32 parts-per-million. nil when the shortlist would not
    /// actually narrow the head.
    static func mtpDraftShortlist(
        logits: MLXArray, size: Int
    ) -> (ids: MLXArray, massScaled: MLXArray)? {
        let vocabulary = logits.dim(-1)
        guard size > 0, size < vocabulary else { return nil }
        // argPartition guarantees positions kth... hold the largest values
        // (unsorted — argmax over the gathered rows doesn't need order).
        let ids = argPartition(logits, kth: vocabulary - size, axis: -1)[
            .ellipsis, (vocabulary - size)...]
        let values = takeAlong(logits, ids, axis: -1).asType(.float32)
        let mass = sum(
            exp(values - logSumExp(logits.asType(.float32), axis: -1, keepDims: true)),
            axis: -1)
        return (ids.asType(.int32), (mass * 1_000_000).asType(.int32))
    }
}
