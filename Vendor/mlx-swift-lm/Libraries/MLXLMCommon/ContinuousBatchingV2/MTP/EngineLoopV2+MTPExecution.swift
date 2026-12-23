// EngineLoopV2+MTPExecution.swift
//
// MTP row classification and lazy MLX graph construction.

import Cmlx
import Foundation
import MLX

/// An assistant may omit a chain hidden only when every planned step copies.
/// The engine supplies the actual bound for a single greedy text row. Nil
/// keeps the ordinary chain, including when a request joins a cohort.
package protocol CBv2MTPCopyWindowState: CBv2MTPRequestState {
    var singleRequestCopyDepth: Int? { get set }

    /// Commit only after the entire copied window was built and its first draft
    /// was checked against the round's concrete seed step. A nil result leaves
    /// the ordinary loop at the same step and with the same roots.
    func packRemainingDrafts(
        depth: Int, _ build: ([Int]) throws -> MLXArray?
    ) rethrows -> MLXArray?

    /// Optional opening prewarm width hinted at the end of prompt prefill:
    /// `nil` falls back to default opening width, `0` skips opening prewarm,
    /// and a positive width prewarms that specific round width (e.g. 128 or 24).
    var preferredOpeningPrewarmWidth: Int? { get }
}

extension CBv2MTPCopyWindowState {
    package var preferredOpeningPrewarmWidth: Int? { nil }
}

/// Only the exact, already-built singleton window can opt into an earlier
/// first layer. No token, request or MLX object survives the synchronous call.
package enum CBv2CopiedVerify {
    static let packedSuffix = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PACKED_SUFFIX"] != "0"

    // Read the already available token from the real first step. Never force
    // evaluation to qualify a window. The seed and every draft fit Int32.
    static func checkedWindow(
        _ drafts: [Int], seed: Int32, first: MLXArray
    ) throws -> MLXArray? {
        try withError { fault -> MLXArray? in
            guard let head = drafts.first, first.dtype == .int32,
                first.ndim == 1, first.dim(0) == 1,
                let info = try first.evaluatedBufferInfo(), info.isRowContiguous,
                info.dataOffset == 0, info.dataElements == 1, info.allocatedBytes >= 4,
                let data = mlx_array_data_int32(first.ctx),
                withExtendedLifetime(first, { Int(data.pointee) }) == head
            else { return nil }
            var words: [Int32] = []
            words.reserveCapacity(drafts.count + 1)
            words.append(seed)
            for value in drafts {
                guard let exact = Int32(exactly: value) else { return nil }
                words.append(exact)
            }
            let window = MLXArray(words, [1, words.count])
            try fault.check()
            guard window.dtype == .int32, window.shape == [1, words.count] else { return nil }
            return window
        }
    }

    static let enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_PACK", default: "1"] == "1"
    private static let earlyMixer =
        ProcessInfo.processInfo.environment[
            "DARKBLOOM_QWEN4_VERIFY_FIRST_MIXER_SUBMIT", default: "1"] == "1"
    @TaskLocal private static var window: ObjectIdentifier?

    package static func matches(_ tokens: MLXArray) -> Bool {
        window == ObjectIdentifier(tokens)
    }

    static func withWindow<R>(
        _ tokens: MLXArray?, roots: [MLXArray], _ body: () throws -> R
    ) throws -> R {
        // A missing or pending K buffer keeps the ordinary schedule.
        // A thrown error may consume a failed GPU event, so propagate it.
        guard let tokens, earlyMixer, let prior = roots.first(where: { $0.ndim == 4 }),
            try prior.evaluatedBufferInfo() != nil
        else { return try body() }
        return try $window.withValue(ObjectIdentifier(tokens), operation: body)
    }

    /// Direct-copy draft steps already returned one host-created Int32 each.
    /// Read only available backing, never evaluate a lazy view or wait on a
    /// proposal. A miss keeps the original concatenation and submission order.
    static func pack(seed: Int32, drafts: [MLXArray]) throws -> MLXArray? {
        guard (1 ... max(3, CBv2CopiedWide.depth)).contains(drafts.count) else { return nil }
        return try withError { fault -> MLXArray? in
            var ids = [seed]
            ids.reserveCapacity(1 + drafts.count)
            for token in drafts {
                guard token.dtype == .int32, token.ndim == 1, token.dim(0) == 1,
                    let info = try token.evaluatedBufferInfo(), info.isRowContiguous,
                    info.dataOffset == 0, info.dataElements == 1, info.allocatedBytes >= 4,
                    let data = mlx_array_data_int32(token.ctx)
                else { return nil }
                ids.append(withExtendedLifetime(token) { data.pointee })
            }
            let packed = MLXArray(ids, [1, ids.count])
            try fault.check()
            guard packed.ndim == 2, packed.dim(0) == 1, packed.dim(1) == ids.count,
                packed.dtype == .int32 else { return nil }
            return packed
        }
    }
}

/// Off by default, `DARKBLOOM_QWEN4_MTP_LATE_OPENING_LEAD=1`: on. Alternating inside one load, the first decode of a copy that
/// parts at the bonus took 0.29 ms more with it than without. When the copied opening's
/// sources part exactly at its bonus, the 104-row window after it cannot be
/// named while the opening is built (no opening lead). Finalize reads the
/// bonus anyway; once all drafts and that bonus hold and every source agrees
/// on the window after it, the window's first layer is built and submitted
/// there, before the host plans the round, instead of after. The adopting
/// round checks every token, position, width and state as for any lead.
package struct CBv2LateOpeningLead {
    package static let enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_LATE_OPENING_LEAD"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) == "1"
    let requestID: CBv2RequestID
    let width: Int
    let expectedPosition: Int
    let sortMinimumAssignments: Int?
    let after: MLXArray
}

package enum CBv2CopiedWide {
    package static let defaultWindows = 8
    package static let windows: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_WIDE_COPY_WINDOWS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, !raw.isEmpty else { return defaultWindows }
        guard let value = Int(raw), value == 8 else { return 0 }
        return value
    }()
    /// `DARKBLOOM_QWEN4_MTP_WIDE_MAX` (default 128: the 128/104/96/64/32 ladder; 32 the single
    /// 32-row width, 64 the 64/32 ladder, 96 the 96/64/32 ladder): the widest copied-verify round.
    /// Wider rounds form a ladder down to 32 (`widths`, widest first). Read once.
    package static let maximumWidth: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_WIDE_MAX"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let value = Int(raw), [32, 64, 96, 104, 128].contains(value) else { return 128 }
        return value
    }()
    package static let depth: Int = windows == 0 ? 0 : max(4 * windows, maximumWidth) - 1
    // 32 and up only: never hijack W=8 pair-lead or trigger W=16 P2 regressions.
    package static let widths: [Int] = {
        guard depth >= 31 else { return [] }
        return [128, 104, 96, 64, 32].filter { $0 <= maximumWidth } + (opening.map { [$0] } ?? [])
    }()
    /// `DARKBLOOM_QWEN4_MTP_WIDE_OPENING` (default 24; `0/32/off`: none): the round that opens a
    /// seam-backed copy, in place of 32 rows. Its 24 tokens leave room for 104 in a 128-token
    /// block. Opening only: no other round takes this width. Read once.
    package static let opening: Int? = {
        guard maximumWidth >= 104 else { return nil }
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_WIDE_OPENING"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == nil || raw == "24" ? 24 : nil
    }()
    /// `DARKBLOOM_QWEN4_MTP_WIDE_ALIGN` (default 128; 0 off): a round wider than
    /// 32 never runs past the end of the current block of this many tokens
    /// (counting the first, seeded token), so it does not straddle a block
    /// end the client may stop at. Width only; tokens are unchanged. Read once.
    package static let alignBlock: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_WIDE_ALIGN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let value = Int(raw), value >= 0 else { return 128 }
        return value
    }()
    /// Whether a round of `width` rows fits after `generated` committed tokens
    /// with `remaining` tokens left to the request's limit.
    package static func fits(width: Int, generated: Int, remaining: Int) -> Bool {
        guard width <= remaining else { return false }
        guard width > 32, alignBlock > 0 else { return true }
        let end = alignBlock * ((max(generated, 1) - 1) / alignBlock + 1) + 1
        return generated + width <= end
    }
    package static func sortMinimumAssignments(rows: Int, width: Int, drafter: Int?) -> Int? {
        depth > 0 && rows == 1 && width > 4 ? Int.max : drafter
    }
}

package protocol CBv2MTPWideVerifyServing {
    func cbv2ServesWideVerify(width: Int, position: Int) -> Bool
    /// Allocates and releases, while `busy()`, the buffers a `width` round's first layers take, so
    /// they wait in MLX's buffer cache. Host only: no GPU work, no values.
    func cbv2PrewarmWideVerify(width: Int, while busy: () -> Bool)
}

extension CBv2MTPWideVerifyServing {
    package func cbv2PrewarmWideVerify(width: Int, while busy: () -> Bool) {}
}

/// `DARKBLOOM_QWEN4_WIDE_PREWARM=0`: off. Once per request and width, for the widest round that
/// fits after a wide round's full acceptance.
enum CBv2WidePrewarm {
    static let enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_WIDE_PREWARM"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) != "0"
    /// Ids repeat across requests: a claim whose generated count did not grow starts a new set.
    nonisolated(unsafe) private static var done: (id: CBv2RequestID, generated: Int, widths: Set<Int>)?

    /// Also warm the buffers of the wide round after the copied opening while
    /// the opening runs: the host waits there for 12 ms, and that round's
    /// first submission otherwise creates its 104-row buffers (0.16 ms on
    /// the critical path). `DARKBLOOM_QWEN4_WIDE_PREWARM_DURING_OPENING=0`: off.
    static let warmDuringOpening =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_WIDE_PREWARM_DURING_OPENING"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) != "0"

    static func claim(id: CBv2RequestID, after width: Int, generated: Int, maxTokens: Int) -> Int? {
        let next = generated + width
        guard enabled,
            let target = CBv2CopiedWide.widths.first(where: {
                CBv2CopiedWide.fits(width: $0, generated: next, remaining: maxTokens - next)
            })
        else { return nil }
        // Preserve the request's width history, including reused ids.
        let selected = claim(id: id, width: target, generated: generated)
        if width == CBv2CopiedWide.opening, !warmDuringOpening { return nil }
        return selected
    }

    /// `DARKBLOOM_QWEN4_WIDE_PREWARM_OPENING=0`: no pre-warm for the opening round.
    static let opening =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_WIDE_PREWARM_OPENING"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) != "0"

    /// The opening round after a seed: uses `preferredWidth` when supplied (`0` skips),
    /// else `opening` rows or the narrowest wide round.
    static func claimOpening(
        id: CBv2RequestID, generated: Int, maxTokens: Int, preferredWidth: Int? = nil
    ) -> Int? {
        let next = generated + 1
        guard enabled, opening else { return nil }
        if let preferredWidth {
            guard preferredWidth > 0,
                CBv2CopiedWide.fits(
                    width: preferredWidth, generated: next, remaining: maxTokens - next)
            else { return nil }
            return claim(id: id, width: preferredWidth, generated: generated)
        }
        guard let target = CBv2CopiedWide.opening ?? CBv2CopiedWide.widths.last,
            CBv2CopiedWide.fits(width: target, generated: next, remaining: maxTokens - next)
        else { return nil }
        return claim(id: id, width: target, generated: generated)
    }

    private static func claim(id: CBv2RequestID, width target: Int, generated: Int) -> Int? {
        var widths: Set<Int> = []
        if let done, done.id == id, generated > done.generated { widths = done.widths }
        guard widths.insert(target).inserted else { return nil }
        done = (id, generated, widths)
        return target
    }
}

/// The first layer of a copied opening runs behind the prompt's last step, while the host reads the first
/// token and builds the rest of the round. `DARKBLOOM_QWEN4_MTP_PROMPT_LEAD=0`: it waits for that token.
enum CBv2PromptLead {
    static let enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PROMPT_LEAD"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) != "0"
}

struct CBv2MTPRowWork {
    let rec: CBv2ScheduledRequest
    let start: Int
    let count: Int
    let samples: Bool
    let isDecode: Bool
    let isSeed: Bool
    /// Non-nil for verify rows: the consumed carry.
    let carry: CBv2MTPCarry?
    /// Verify-produced carry transition that must prime assistant history
    /// before this target-only row processes the carry token.
    let historyCarry: CBv2MTPCarry?
}

struct CBv2MTPGraphBuild {
    let sampledRows: [CBv2RequestID]
    let sampledTokens: MLXArray?
    /// `sampledTokens` plus their non-finite flags (`CBv2NonFiniteLogits`).
    let sampledReadback: MLXArray?
    /// Non-sampling prefill handles retained by the in-flight step.
    let prefillEvalTargets: [MLXArray]
    let asyncEvalTargets: [MLXArray]
    let diagnostics: [CBv2LogitDiagnosticPacket]
    let logprobSegments: [CBv2StepLogprobs]
    let verify: CBv2MTPRoundInFlight.Verify?
    let seedRows: [(id: CBv2RequestID, decodeIndex: Int)]
    let seedHidden: MLXArray?
    let seedPolicyTopTwoValues: MLXArray?
    let recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation]
    let committedObservationRows: [CBv2MTPRoundInFlight.CommittedObservationRow]
    /// The observed token and hidden arrays (and carries), all evaluation
    /// targets of this step.
    let committedObservationArrays: [MLXArray]
    let prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)]
    let prefillCarryTopTwoValues: MLXArray?
}

extension EngineLoopV2 {

    /// Record only the assignments the scheduler demoted. Known capacity
    /// reasons retain their provenance; an unclassified width mismatch means
    /// the reservation changed after MTP planning and is one step-level race.
    func mtpRecordSchedulerDemotions(_ plan: CBv2StepPlan) {
        guard let mtp else { return }
        var sawReservationRace = false
        for assignment in plan.assignments {
            guard let k = mtp.roundMark(for: assignment.id),
                assignment.numTokens != 1 + k
            else { continue }
            switch plan.speculationFallbacks[assignment.id] {
            case .tokenBudget: mtp.recordSkip("token_budget")
            case .kvHeadroom: mtp.recordSkip("kv_headroom")
            case nil: sawReservationRace = true
            }
        }
        if sawReservationRace {
            mtp.recordControllerFallback("step_reservation_race")
        }
    }

    func mtpPrepareRoundWork(
        _ plan: CBv2StepPlan,
        driver mtp: CBv2MTPRoundDriver,
        demoteAllRounds: Bool,
        launchNanos: UInt64
    ) -> [CBv2MTPRowWork] {
        // Native page growth evaluates real buffers. Resolve it BEFORE the
        // metadata commit, then classify only successful rows under that lock.
        var preparedNativeRows: Set<CBv2RequestID>?
        if (backend as? PagedKVBackend)?.nativeModelBinding != nil {
            var ready = Set<CBv2RequestID>()
            for (id, _) in plan.assignments {
                guard let rec = scheduler.record(for: id) else { continue }
                rec.stampAdmission(launchNanos: launchNanos)
                if ensureKVState(rec) != nil { ready.insert(id) }
            }
            preparedNativeRows = ready
        }
        if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return [] } }
        defer { nativeShutdownState?.endCommit() }
        var work: [CBv2MTPRowWork] = []
        work.reserveCapacity(plan.assignments.count)

        for (id, assignedTokens) in plan.assignments {
            if let preparedNativeRows, !preparedNativeRows.contains(id) { continue }
            guard let rec = scheduler.record(for: id) else { continue }
            mtp.registerTargetOnlyMedia(rec.request)
            // Admission stamp BEFORE `ensureKVState`, mirroring
            // `executeMixed`: a capacity-requeued row is then already
            // stamped, so its next waiting→running crossing counts as a
            // re-admission on both launch paths (same `readmissions`).
            rec.stampAdmission(launchNanos: launchNanos)
            guard CBv2StepProfiler.time("v2.mtp.prepare.kv", { ensureKVState(rec) }) != nil
            else { continue }
            var count = assignedTokens
            var preserveHistorySeed = false

            if let k = mtp.roundMark(for: id) {
                if demoteAllRounds {
                    if count == 1 + k { scheduler.rollbackComputed(id: id, tokens: k) }
                    count = 1
                    if mtp.tracksPersistentHistory {
                        preserveHistorySeed = true
                    } else {
                        mtp.invalidateCarry(id)
                    }
                } else if count == 1 + k, let carry = mtp.consumeCarry(for: id) {
                    work.append(
                        CBv2MTPRowWork(
                            rec: rec, start: rec.numComputedTokens - count, count: count,
                            samples: true, isDecode: false, isSeed: false,
                            carry: carry, historyCarry: nil))
                    continue
                } else if count == 1 + k {
                    // A marked assignment without a consumable carry demotes
                    // exactly like the scheduler's headroom retry.
                    scheduler.rollbackComputed(id: id, tokens: k)
                    count = 1
                    preserveHistorySeed = mtp.tracksPersistentHistory
                }
            }

            // Mirror executeMixed's row classification. MTP decode-shaped
            // work stays eager; final-token image spans remain prefill work.
            let start = rec.numComputedTokens - count
            let samples = rec.numComputedTokens == rec.effectiveTokenCount
            let finalTokenIsImageSpan =
                multimodalByID[id]?.containsSpan(at: rec.tokens.count - 1) ?? false
            let isDecode =
                count == 1 && samples && start == rec.tokens.count - 1 && !finalTokenIsImageSpan
            work.append(
                CBv2MTPRowWork(
                    rec: rec, start: start, count: count, samples: samples,
                    isDecode: isDecode,
                    isSeed:
                        isDecode && (mtp.isSeedMarked(id) || preserveHistorySeed),
                    carry: nil,
                    historyCarry: mtp.pendingHistoryCarry(for: id)))
        }
        return work
    }

    func mtpBuildRoundGraph(
        _ work: [CBv2MTPRowWork], driver mtp: CBv2MTPRoundDriver, launchNanos: UInt64
    ) throws -> CBv2MTPGraphBuild {
        var cacheInnerState: [MLXArray] = []
        var logprobSegments: [CBv2StepLogprobs] = []
        var diagnostics: [CBv2LogitDiagnosticPacket] = []

        // Plain and seed rows share one eager [B, 1] target batch. Seed rows
        // retain the pre-norm hidden; logits remain identical to plain eager.
        let decodeRows = work.filter(\.isDecode)
        var decodeSampled: MLXArray?
        var decodeNonFinite: MLXArray?
        var seedRows: [(id: CBv2RequestID, decodeIndex: Int)] = []
        var seedHidden: MLXArray?
        var seedPolicyTopTwoValues: MLXArray?
        var recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation] = [:]
        var committedObservationRows: [CBv2MTPRoundInFlight.CommittedObservationRow] = []
        var committedObservationEvalTargets: [MLXArray] = []
        var observationsTransferred = false
        defer {
            if !observationsTransferred {
                // Keep detached owners alive until the engine fences already
                // submitted work, then retires the failed cohort explicitly.
                _ = nativeCommit {
                    for observation in committedObservationRows {
                        mtp.restoreAssistantState(observation.assistantState, for: observation.id)
                    }
                }
            }
        }

        @discardableResult
        func observeCommittedTarget(
            row: CBv2MTPRowWork, tokens: MLXArray, hidden: MLXArray
        ) throws -> Bool {
            guard
                let state = try mtpTakeHistoryState(
                    for: row.rec, range: row.start ..< row.start + row.count)
            else { return false }
            retainNativeWork([], owners: [state])
            let observationDrafter = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
            func retainObservationFence() {
                if let observationDrafter,
                    observationDrafter.requiresCommittedObservationFence
                {
                    committedObservationEvalTargets.append(
                        contentsOf: observationDrafter.evaluationTargets(for: state))
                }
            }
            if let carry = row.historyCarry {
                // The carry's hidden row is the position before this row's first.
                mtp.observeCommittedTarget(
                    id: row.rec.id,
                    observation: CBv2MTPCommittedTargetObservation(
                        tokens: MLXArray([Int32(carry.token)]).reshaped([1, 1]),
                        hidden: carry.hidden),
                    startingAt: row.start - 1,
                    detachedState: state)
                retainObservationFence()
                committedObservationEvalTargets.append(carry.hidden)
            }
            mtp.observeCommittedTarget(
                id: row.rec.id,
                observation: CBv2MTPCommittedTargetObservation(
                    tokens: tokens, hidden: hidden),
                startingAt: row.start,
                detachedState: state)
            observationDrafter?.observeCommittedHostTokens(
                row.rec.tokens[row.start ..< row.start + row.count], startingAt: row.start,
                requestState: state)
            retainObservationFence()
            committedObservationRows.append(
                .init(id: row.rec.id, assistantState: state))
            // Both arrays are evaluated with this step, so history's views of
            // them drop the step's Metal event at finalize.
            committedObservationEvalTargets.append(contentsOf: [tokens, hidden])
            return true
        }
        if !decodeRows.isEmpty {
            let inputs = MLXArray(decodeRows.map { Int32($0.rec.tokens[$0.start]) })
                .reshaped([decodeRows.count, 1])
            var caches = eagerCaches(rowStates: decodeRows.map { kvStates[$0.rec.id]! })
            let diagnosticOffsets =
                logitDiagnostic == nil
                ? nil
                : decodeRows.map {
                    Self.positionOffset(kvStates[$0.rec.id]!)
                }
            var diagnosticTopTwo: (ids: MLXArray, values: MLXArray)?
            let logits: MLXArray
            let hidden: MLXArray?
            // Real hidden rows only. In the opt-in mixed path media uses the
            // ordinary target forward, then logits return to ORIGINAL sampler
            // row order. No zero/duplicate media hidden-state placeholders.
            let hiddenSourceIndices = decodeRows.indices.filter {
                !mtp.requiresTargetOnlyMedia(decodeRows[$0].rec.request)
            }
            let hiddenIndex = Dictionary(
                uniqueKeysWithValues:
                    hiddenSourceIndices.enumerated().map { ($0.element, $0.offset) })
            let recurrentTarget = (mtp.model as? any CBv2RecurrentMTPSteppableModel).flatMap {
                $0.recurrentStateSpec == nil ? nil : $0
            }
            if hiddenSourceIndices.count != decodeRows.count {
                var rowLogits = [MLXArray?](repeating: nil, count: decodeRows.count)
                if !hiddenSourceIndices.isEmpty {
                    let rows = hiddenSourceIndices.map { decodeRows[$0] }
                    let selected = inputs[MLXArray(hiddenSourceIndices.map(Int32.init))]
                    let groupCaches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
                    let output: (logits: MLXArray, lastHidden: MLXArray)
                    if let recurrentTarget {
                        output = try mtpRecurrentForwardWithHidden(
                            rows: rows, tokens: selected, caches: groupCaches,
                            model: recurrentTarget, cacheInnerState: &cacheInnerState,
                            recurrentEvaluations: &recurrentEvaluations)
                    } else {
                        output = try checkedModelForward(phase: Self.mtpDecodePhase(rows)) {
                            mtp.model.forwardWithHidden(tokens: selected, caches: groupCaches)
                        }
                    }
                    hidden = output.lastHidden
                    for (index, source) in hiddenSourceIndices.enumerated() {
                        rowLogits[source] = output.logits[index ..< index + 1, 0..., 0...]
                    }
                    cacheInnerState.append(contentsOf: eagerCacheInnerState(groupCaches))
                } else {
                    hidden = nil
                }
                let mediaIndices = decodeRows.indices.filter { hiddenIndex[$0] == nil }
                let rows = mediaIndices.map { decodeRows[$0] }
                let selected = inputs[MLXArray(mediaIndices.map(Int32.init))]
                let groupCaches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
                let output =
                    recurrentTarget == nil
                    ? try checkedModelForward(phase: Self.mtpDecodePhase(rows)) {
                        model.forward(tokens: selected, caches: groupCaches)
                    }
                    : try mtpRecurrentTargetOnlyDecode(
                        rows: rows, tokens: selected, caches: groupCaches,
                        cacheInnerState: &cacheInnerState,
                        recurrentEvaluations: &recurrentEvaluations)
                for (index, source) in mediaIndices.enumerated() {
                    rowLogits[source] = output[index ..< index + 1, 0..., 0...]
                }
                cacheInnerState.append(contentsOf: eagerCacheInnerState(groupCaches))
                let ordered = rowLogits.map { value -> MLXArray in
                    guard let value else {
                        preconditionFailure("missing target-only media sampler row")
                    }
                    return value
                }
                logits = ordered.count == 1 ? ordered[0] : concatenated(ordered, axis: 0)
                // Providers may vend different views per call. Rebind the full
                // cohort only after retaining both groups' actual state roots.
                caches = eagerCaches(rowStates: decodeRows.map { kvStates[$0.rec.id]! })
            } else if let recurrentTarget {
                let output = try mtpRecurrentForwardWithHidden(
                    rows: decodeRows, tokens: inputs, caches: caches, model: recurrentTarget,
                    cacheInnerState: &cacheInnerState,
                    recurrentEvaluations: &recurrentEvaluations)
                logits = output.logits
                hidden = output.lastHidden
            } else {
                let output = try checkedModelForward(phase: Self.mtpDecodePhase(decodeRows)) {
                    mtp.model.forwardWithHidden(tokens: inputs, caches: caches)
                }
                logits = output.logits
                hidden = output.lastHidden
            }
            cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
            if let capture = prefillFrontierCapture() {
                for (index, row) in decodeRows.enumerated()
                where row.start < row.rec.request.promptTokens.count {
                    capture(row.rec.id, logits[index, -1])
                }
            }
            let lastLogits = logits[0..., -1, 0...]
            // Flag the model's logits before a host sampler can mask them in place.
            decodeNonFinite = stepNonFiniteFlags(lastLogits)
            decodeSampled = sampler.sample(
                logits: lastLogits,
                params: decodeRows.map(\.rec.request.sampling),
                requestIDs: decodeRows.map(\.rec.id),
                stepIndex: stepCount,
                pendingSampledTokens: nil,
                rowContext: { decodeRows.map { Self.samplerRow($0.rec) } })
            if let stepLogprobs = sampler.takeStepLogprobs() {
                logprobSegments.append(stepLogprobs)
            }
            for (index, row) in decodeRows.enumerated() where row.isSeed {
                guard let source = hiddenIndex[index] else {
                    preconditionFailure("target-only media was incorrectly seed-marked")
                }
                seedRows.append((id: row.rec.id, decodeIndex: source))
            }
            if !seedRows.isEmpty { seedHidden = hidden }
            // The policy margin informs only a round that this plan's rows
            // could run; a batch-gated seed keeps its carry margin-free.
            if mtp.usesMarginalPolicy, !seedRows.isEmpty,
                mtp.planCanSpeculate || !mtpFeedsHistoryFromOrdinaryDecode
            {
                guard let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding else {
                    preconditionFailure("CBv2 adaptive seed target lacks top-two provider")
                }
                let vocabulary = logits.dim(-1)
                let topTwo = provider.cbv2MTPTopTwo(
                    logits.reshaped([1, decodeRows.count, vocabulary]))
                if logitDiagnostic != nil {
                    diagnosticTopTwo = (
                        topTwo.ids.reshaped([decodeRows.count, 2]),
                        topTwo.values.reshaped([decodeRows.count, 2])
                    )
                }
                let values = topTwo.values.reshaped([decodeRows.count, 1, 2]).asType(.float32)
                seedPolicyTopTwoValues =
                    hiddenSourceIndices.count == decodeRows.count
                    ? values : values[MLXArray(hiddenSourceIndices.map(Int32.init))]
            }
            if let diagnosticOffsets, let diagnostic = logitDiagnostic {
                for (index, row) in decodeRows.enumerated()
                where row.rec.id.raw == diagnostic.configuration.requestID
                    && row.rec.generatedTokenCount == diagnostic.configuration.outputIndex
                {
                    let retainedTopTwo = diagnosticTopTwo.map {
                        (ids: $0.ids[index], values: $0.values[index])
                    }
                    if let packet = makeLogitDiagnostic(
                        logits: logits[index, -1], requestID: row.rec.id,
                        outputIndex: row.rec.generatedTokenCount,
                        phase: row.start < row.rec.request.promptTokens.count
                            ? "prefill"
                            : row.isSeed ? "seed" : "plain",
                        batchIndex: index, batchSize: decodeRows.count,
                        seedToken: row.rec.tokens[row.start], cacheOffset: diagnosticOffsets[index],
                        policyTopTwo: retainedTopTwo)
                    {
                        diagnostics.append(packet)
                    }
                }
            }
            // A drafter that opts in (`stepHistoryRequiresSpeculativeStorage`)
            // takes decode rows' history only where it would take it from
            // ordinary decode (`mtpOrdinaryHistoryRows`): KV that takes
            // speculative writes, so a row that can never draft queues none.
            let storageGated =
                (mtp.drafter as? any CBv2MTPRequestStatefulDrafter)?
                .stepHistoryRequiresSpeculativeStorage == true
            for (index, row) in decodeRows.enumerated() {
                guard let hidden, let source = hiddenIndex[index] else { continue }
                if storageGated, let state = kvStates[row.rec.id],
                    !Self.mtpStorageEligible(state)
                {
                    continue
                }
                try observeCommittedTarget(
                    row: row,
                    tokens: inputs[index ..< index + 1, 0...],
                    hidden: hidden[source ..< source + 1, 0..., 0...])
            }
        }

        // Chunked prefills remain per-request [1, chunk], matching executeMixed.
        var prefillSampled: [CBv2RequestID: MLXArray] = [:]
        var prefillNonFinite: [CBv2RequestID: MLXArray] = [:]
        var prefillEvalTargets: [MLXArray] = []
        let recurrentPrefill =
            (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil
        var prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)] = []
        var prefillCarryTopTwo: [MLXArray] = []
        // A prompt finishing with no other row decoding decodes alone next
        // plan, where its first round's depth policy reads this margin.
        let prefillCarryMargins =
            mtp.usesMarginalPolicy && decodeRows.isEmpty
            && work.filter { !$0.isDecode && $0.samples }.count == 1
        for row in work where !row.isDecode && row.carry == nil {
            let rec = row.rec
            let slice = rec.tokens[row.start ..< row.start + row.count]
            let inputs = MLXArray(slice.map(Int32.init)).reshaped([1, row.count])
            let caches = eagerCaches(rowStates: [kvStates[rec.id]!])
            let diagnosticOffset =
                logitDiagnostic == nil ? 0 : Self.positionOffset(kvStates[rec.id]!)
            let requirement: CBv2PrefillRequirement =
                row.samples ? .lastPositionLogits : .evaluationOnly
            let output: MLXArray
            var observedHidden: MLXArray?
            // ONE `multimodalByID` lookup per prefill row; the span test
            // iterates spans without allocating and runs only for rows that
            // carry multimodal input. The row's prefill-chunk timing stamp
            // rides the same binding (mirrors `executeMixed`).
            let multimodal = multimodalByID[rec.id]
            let visionChunk = multimodal?.hasSpans(start: row.start, count: row.count) ?? false
            rec.stampPrefillChunkLaunch(
                tokens: row.count, packed: false, vision: visionChunk,
                stripe: !visionChunk && row.count > scheduler.config.prefillChunkSize,
                launchNanos: launchNanos)
            if visionChunk, let multimodal {
                let forward = try multimodalChunkForward(
                    tokens: inputs, start: row.start, count: row.count,
                    id: rec.id, multimodal: multimodal, caches: caches,
                    requirement: requirement)
                output = forward.output
                cacheInnerState.append(contentsOf: forward.innerState)
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
            } else if mtp.requiresTargetOnlyMedia(rec.request) {
                // Text chunks/tails of a media request are ordinary target
                // work too; they cannot start a partial assistant history.
                if recurrentPrefill {
                    // Exactly `executeMixed`'s recurrent prompt chunk.
                    let forward = try targetForward(
                        tokens: inputs, caches: caches, ids: [rec.id],
                        positionIds: rec.request.positionState?.promptSlice(
                            row.start ..< row.start + row.count),
                        requirement: requirement)
                    output = forward.logits
                    cacheInnerState.append(contentsOf: forward.innerState)
                    recurrentEvaluations.merge(forward.recurrent) { _, _ in
                        preconditionFailure("duplicate recurrent evaluation")
                    }
                } else {
                    output = try prefillOutput(
                        tokens: inputs, inputEmbeddings: nil, caches: caches,
                        requirement: requirement)
                }
            } else if mtp.tracksPersistentHistory,
                let recurrentModel = mtp.model as? any CBv2RecurrentMTPSteppableModel,
                recurrentModel.recurrentStateSpec != nil
            {
                flushDeferredRecurrentCommits()
                guard let recurrentState = recurrentStates[rec.id] else {
                    preconditionFailure("CBv2 recurrent MTP prefill state missing")
                }
                let evaluation: CBv2RecurrentStateEvaluation
                do { evaluation = try recurrentState.bind() } catch {
                    preconditionFailure("CBv2 recurrent MTP prefill bind failed: \(error)")
                }
                let positions = rec.request.positionState?.promptSlice(
                    row.start ..< row.start + row.count)
                let forward = try withQwen4PositionScope(ids: [rec.id], positionIds: positions) {
                    try checkedModelForward(phase: .prefill) {
                        recurrentModel.forwardWithHiddenForPrefill(
                            tokens: inputs, caches: caches, recurrentState: [evaluation],
                            positionIds: positions, requirement: requirement)
                    }
                }
                output = narrowPrefillOutput(forward.logits, requirement: requirement)
                observedHidden = forward.lastHidden
                do {
                    cacheInnerState.append(contentsOf: try evaluation.evaluate())
                } catch {
                    preconditionFailure(
                        "CBv2 recurrent MTP prefill evaluation failed: \(error)")
                }
                recurrentEvaluations[rec.id] = evaluation
            } else if recurrentPrefill {
                let positions = rec.request.positionState?.promptSlice(
                    row.start ..< row.start + row.count)
                let forward = try targetForward(
                    tokens: inputs, caches: caches, ids: [rec.id],
                    positionIds: positions, phase: .prefill)
                output = narrowPrefillOutput(forward.logits, requirement: requirement)
                cacheInnerState.append(contentsOf: forward.innerState)
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
            } else if mtp.tracksPersistentHistory {
                let prefill = mtp.model as? any CBv2MTPPrefillSteppableModel
                let forward = try checkedModelForward(phase: .prefill) {
                    if let prefill {
                        return prefill.forwardWithHiddenForPrefill(
                            tokens: inputs, caches: caches, requirement: requirement)
                    }
                    return mtp.model.forwardWithHidden(tokens: inputs, caches: caches)
                }
                // The opt-in seam projects only the required rows already.
                // Legacy targets still return full [B,L,vocab] logits.
                output =
                    prefill == nil
                    ? narrowPrefillOutput(forward.logits, requirement: requirement)
                    : forward.logits
                observedHidden = forward.lastHidden
            } else {
                output = try prefillOutput(
                    tokens: inputs, inputEmbeddings: nil, caches: caches,
                    requirement: requirement)
            }
            let observedPrompt =
                try observedHidden.map {
                    try observeCommittedTarget(row: row, tokens: inputs, hidden: $0)
                } ?? false
            if observedPrompt, row.samples,
                let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter,
                let observed = committedObservationRows.last(where: { $0.id == rec.id })
            {
                // The final prompt chunk: let the drafter fold the prompt
                // history now, inside this step's evaluation (before the first
                // token is read back) rather than in the first draft round.
                committedObservationEvalTargets.append(
                    contentsOf: stateful.primeObservedPromptHistory(
                        requestState: observed.assistantState))
            }
            if let observedHidden, observedPrompt,
                row.samples, mtpSeedsCarryFromPrefill, mtpHistoryEligible(rec)
            {
                // The final prompt row's hidden produced the first token: the
                // exact pair a seed step would otherwise recompute.
                let last = observedHidden.dim(1) - 1
                prefillCarries.append(
                    (id: rec.id, hidden: observedHidden[0..., last ..< last + 1, 0...]))
                if prefillCarryMargins,
                    let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding
                {
                    prefillCarryTopTwo.append(
                        provider.cbv2MTPTopTwo(output.reshaped([1, 1, output.dim(-1)]))
                            .values.asType(.float32))
                }
            }
            cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
            if row.samples {
                if logitDiagnostic != nil,
                    let packet = makeLogitDiagnostic(
                        logits: output[0], requestID: rec.id, outputIndex: rec.generatedTokenCount,
                        phase: "prefill", batchIndex: 0, batchSize: 1,
                        seedToken: slice.last, cacheOffset: diagnosticOffset)
                {
                    diagnostics.append(packet)
                }
                if let capture = prefillFrontierCapture() {
                    capture(rec.id, output[0])
                }
                prefillNonFinite[rec.id] = CBv2NonFiniteLogits.flags(output)
                prefillSampled[rec.id] = sampler.sample(
                    logits: output,
                    params: [rec.request.sampling],
                    requestIDs: [rec.id],
                    stepIndex: stepCount,
                    pendingSampledTokens: nil,
                    rowContext: { [Self.samplerRow(rec)] })
                if let stepLogprobs = sampler.takeStepLogprobs() {
                    logprobSegments.append(stepLogprobs)
                }
            } else {
                prefillEvalTargets.append(output)
            }
        }

        try CBv2NativePagedMTPWork.current?.finishOrdinaryConstruction()
        let verifyRows = work.filter { $0.carry != nil }
        let verify = try mtpBuildVerifyGraph(
            verifyRows, driver: mtp, singleton: work.count == 1, cacheInnerState: &cacheInnerState)

        // Plain sampled tokens stay in plan order. Verify rows are finalized
        // from the target-authoritative acceptance packet instead.
        var pieces: [MLXArray] = []
        var flagPieces: [MLXArray] = []
        var sampledRows: [CBv2RequestID] = []
        var decodeIndex = 0
        for row in work {
            if row.isDecode {
                pieces.append(decodeSampled![decodeIndex ..< decodeIndex + 1])
                flagPieces.append(decodeNonFinite![decodeIndex ..< decodeIndex + 1])
                decodeIndex += 1
                sampledRows.append(row.rec.id)
            } else if let sampled = prefillSampled[row.rec.id] {
                pieces.append(sampled)
                flagPieces.append(prefillNonFinite[row.rec.id]!)
                sampledRows.append(row.rec.id)
            }
        }
        let sampledTokens: MLXArray? =
            pieces.isEmpty ? nil : (pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0))
        let sampledReadback = sampledTokens.map {
            CBv2NonFiniteLogits.readback(
                tokens: $0,
                flags: flagPieces.count == 1 ? flagPieces[0] : concatenated(flagPieces, axis: 0))
        }

        if let verify { diagnostics.append(contentsOf: verify.diagnostics) }
        var asyncEvalTargets = prefillEvalTargets
        for packet in diagnostics { asyncEvalTargets.append(contentsOf: packet.evaluationTargets) }
        if let sampledTokens { asyncEvalTargets.append(sampledTokens) }
        if let sampledReadback { asyncEvalTargets.append(sampledReadback) }
        for segment in logprobSegments {
            asyncEvalTargets.append(contentsOf: segment.evalTargets)
        }
        if let verify {
            asyncEvalTargets.append(verify.acceptancePacket)
            // The joined kernel reads the parent directly. Schedule its
            // draft view too, so it cannot retain the parent's event.
            if verify.prefoldSelection != nil { asyncEvalTargets.append(verify.draftIDs) }
            asyncEvalTargets.append(verify.lastHidden)
            if let logits = verify.constraintLogits { asyncEvalTargets.append(logits) }
            if let logprobs = verify.logprobs {
                asyncEvalTargets.append(
                    contentsOf: [logprobs.chosen, logprobs.topValues, logprobs.topIndices])
            }
            if let shortlistIDs = verify.shortlistIDs {
                asyncEvalTargets.append(shortlistIDs)
            }
            if let policyTopTwoValues = verify.policyTopTwoValues {
                asyncEvalTargets.append(policyTopTwoValues)
            }
        }
        if let seedHidden { asyncEvalTargets.append(seedHidden) }
        if let seedPolicyTopTwoValues {
            asyncEvalTargets.append(seedPolicyTopTwoValues)
        }
        let prefillCarryTopTwoValues =
            prefillCarryTopTwo.isEmpty ? nil : concatenated(prefillCarryTopTwo, axis: 0)
        if let prefillCarryTopTwoValues { asyncEvalTargets.append(prefillCarryTopTwoValues) }
        asyncEvalTargets.append(contentsOf: committedObservationEvalTargets)
        if !cacheInnerState.isEmpty {
            asyncEvalTargets.append(contentsOf: cacheInnerState)
            offsetChainEvalSteps += 1
        }

        observationsTransferred = true
        return CBv2MTPGraphBuild(
            sampledRows: sampledRows,
            sampledTokens: sampledTokens,
            sampledReadback: sampledReadback,
            prefillEvalTargets: prefillEvalTargets,
            asyncEvalTargets: asyncEvalTargets,
            diagnostics: diagnostics,
            logprobSegments: logprobSegments,
            verify: verify,
            seedRows: seedRows,
            seedHidden: seedHidden,
            seedPolicyTopTwoValues: seedPolicyTopTwoValues,
            recurrentEvaluations: recurrentEvaluations,
            committedObservationRows: committedObservationRows,
            committedObservationArrays: committedObservationEvalTargets,
            prefillCarries: prefillCarries,
            prefillCarryTopTwoValues: prefillCarryTopTwoValues)
    }

    /// Detach (or create) the request's persistent assistant state for one
    /// committed target observation; nil when the row owns no history. A row
    /// temporarily in a protected span retains its history. Other ineligible
    /// rows only record a prompt `range` that can leave a prefix checkpoint.
    func mtpTakeHistoryState(
        for rec: CBv2ScheduledRequest, range: Range<Int>? = nil
    ) throws -> (any CBv2MTPRequestState)? {
        guard let mtp, mtp.tracksPersistentHistory,
            mtpHistoryEligible(rec)
                || range.map({ mtpRecordsPromptHistory(rec, range: $0) }) == true
        else { return nil }
        return try mtp.takeOrMakeAssistantState(
            for: rec.id,
            maximumSequenceLength: rec.request.promptTokens.count
                + max(rec.request.maxTokens, 1),
            historicalPrefixPromptTokens: rec.request.prefixCacheEnabled
                && completeCheckpointCapture?.codec.assistant
                    is any CBv2HistoricalMTPPrefixCheckpointCoding
                ? rec.request.promptTokens : nil)
    }

    /// Whether a row's block proposals may be coupled: a sampled row outside
    /// any grammar. The round must also use exact target-prefix acceptance
    /// (`mtpCoupledBlockSelection`), where the emitted token is the target's
    /// draw whatever is proposed.
    static func mtpCouplesProposals(
        _ params: CBv2SamplingParams, freeSpan: Bool, constrained: Bool
    ) -> Bool {
        params.temperature >= LogitsPipelineV2.greedyEpsilon && !freeSpan && !constrained
    }

    /// The round's coupled proposals, or nil to keep the drafter's own rule
    /// (coupling off, typical acceptance, no target-prefix verify, or no row
    /// that couples). Draft index j of row r is verified against the target's
    /// draw at output index `generatedTokenCount + j`, the verify path's own
    /// step base, so the race uses exactly that draw's noise. Rows that do
    /// not couple race as greedy rows: their argmax.
    func mtpCoupledBlockSelection(
        _ rows: [CBv2MTPRowWork], rowMetadata: [CBv2MTPRoundInFlight.VerifyRow],
        driver mtp: CBv2MTPRoundDriver
    ) -> CBv2MTPBlockProposalSelection? {
        guard mtp.config.coupledProposals, mtp.targetPrefixAcceptance,
            sampler.supportsMTPTargetPrefix, mtp.config.acceptance == .exact
        else { return nil }
        var params: [CBv2SamplingParams] = []
        params.reserveCapacity(rows.count)
        var anyCoupled = false
        for (index, row) in rows.enumerated() {
            var rowParams = row.rec.request.sampling
            if Self.mtpCouplesProposals(
                rowParams, freeSpan: rowMetadata[index].freeSpan != nil,
                constrained: row.rec.request.tokenConstraint != nil)
            {
                anyCoupled = true
            } else {
                rowParams.temperature = 0
            }
            params.append(rowParams)
        }
        guard anyCoupled else { return nil }
        let sampler = self.sampler
        let requestIDs = rows.map(\.rec.id)
        let bases = rows.map(\.rec.generatedTokenCount)
        return CBv2MTPBlockProposalSelection { logits, step in
            guard logits.ndim == 2, logits.dim(0) == requestIDs.count else { return nil }
            let n = logits.dim(0)
            return sampler.mtpCoupledDraftProposal(
                logits: logits.reshaped([n, 1, logits.dim(1)]), params: params,
                requestIDs: requestIDs, stepBases: bases.map { $0 + step }
            )?.reshaped([n])
        }
    }

    private func mtpBuildVerifyGraph(
        _ verifyRows: [CBv2MTPRowWork],
        driver mtp: CBv2MTPRoundDriver,
        singleton: Bool,
        cacheInnerState: inout [MLXArray]
    ) throws -> CBv2MTPRoundInFlight.Verify? {
        guard !verifyRows.isEmpty else { return nil }
        let draftStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        let depths = Set(verifyRows.compactMap { mtp.roundMark(for: $0.rec.id) })
        precondition(depths.count == 1, "CBv2 MTP: one plan must use one uniform depth")
        var k = depths.first!
        let plannedDepth = k
        let batch = verifyRows.count
        var captures: [CBv2MTPRowCapture] = []
        var rowMetadata: [CBv2MTPRoundInFlight.VerifyRow] = []
        var assistantOwnersTransferred = false
        defer {
            if !assistantOwnersTransferred {
                // Draft column zero may already be evaluating. Restore its
                // owner before unwinding; request retirement synchronizes and
                // calls releaseRequestState before returning capacity.
                _ = nativeCommit {
                    for row in rowMetadata {
                        if let state = row.assistantState {
                            mtp.restoreAssistantState(state, for: row.id)
                        }
                    }
                }
            }
        }
        var seedTokens: [Int32] = []
        var carryHiddens: [MLXArray] = []
        // Each capture paired with the row it was gathered from, so
        // `mtpFreezeCaptures` can fence it against that row's own storage.
        var captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)] = []
        captures.reserveCapacity(batch)
        captured.reserveCapacity(2 * batch)

        for row in verifyRows {
            let state = kvStates[row.rec.id]!
            let carry = row.carry!
            if let captureLayers = mtp.captureLayers, !mtp.usesRequestStatefulDrafter {
                // Capture before target verification writes the speculative
                // columns; paged storage is fenced below before those writes.
                let fullRow = state[captureLayers.full]!
                let slidingRow = state[captureLayers.sliding]!
                precondition(
                    fullRow.absoluteOffset == carry.kvOffset,
                    "CBv2 MTP: verify row anchor \(fullRow.absoluteOffset) != carry \(carry.kvOffset)"
                )
                let fullSnapshot = fullRow.snapshot()
                let slidingSnapshot = slidingRow.snapshot()
                captures.append(
                    CBv2MTPRowCapture(
                        fullKeys: fullSnapshot.keys,
                        fullValues: fullSnapshot.values,
                        slidingKeys: slidingSnapshot.keys,
                        slidingValues: slidingSnapshot.values,
                        slidingStart: slidingRow.absoluteOffset - slidingRow.retainedCount,
                        anchor: fullRow.absoluteOffset))
                captured.append((fullRow, fullSnapshot.keys, fullSnapshot.values))
                captured.append((slidingRow, slidingSnapshot.keys, slidingSnapshot.values))
            } else {
                precondition(
                    state.compactMap { $0 }.allSatisfy { $0.absoluteOffset == carry.kvOffset },
                    "CBv2 request-stateful MTP target KV is not aligned with its carry")
            }
            rowMetadata.append(
                CBv2MTPRoundInFlight.VerifyRow(
                    id: row.rec.id, storageRows: state.compactMap { $0 },
                    assistantState:
                        mtp.usesRequestStatefulDrafter
                        ? mtp.takeAssistantState(for: row.rec.id) : nil,
                    freeSpan: mtpFreeSpan(row.rec)))
            if let assistantState = rowMetadata.last?.assistantState,
                let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
            {
                retainNativeWork([], owners: [assistantState])
                try mtp.configureAssistantState(
                    assistantState, id: row.rec.id,
                    maximumSequenceLength: row.rec.request.promptTokens.count
                        + max(row.rec.request.maxTokens, 1))
                stateful.observeCommittedHostTokens(
                    [carry.token][...], startingAt: carry.kvOffset, requestState: assistantState)
            }
            seedTokens.append(Int32(carry.token))
            carryHiddens.append(carry.hidden)
        }

        let includesAssistantPrefill = rowMetadata.contains {
            $0.assistantState?.hasPendingPrefillForCostAccounting == true
        }
        try mtpFreezeCaptures(captured)
        let seedColumn = MLXArray(seedTokens).reshaped([batch, 1])
        var draftSteps: [MLXArray] = []
        draftSteps.reserveCapacity(k)
        var copiedWindow: MLXArray?
        var hostSuffix = false
        var assistantEvalTargets: [MLXArray] = []
        if let blockDrafter = mtp.drafter as? any CBv2MTPBatchedBlockDrafter {
            let states = rowMetadata.map { row -> any CBv2MTPRequestState in
                guard let state = row.assistantState else {
                    preconditionFailure("CBv2 block MTP assistant state missing for \(row.id)")
                }
                return state
            }
            let seeds = (0 ..< batch).map { seedColumn[$0 ..< $0 + 1, 0...] }
            let ids: MLXArray
            if let coupled = blockDrafter as? any CBv2MTPCoupledBlockDrafter,
                let selection = mtpCoupledBlockSelection(
                    verifyRows, rowMetadata: rowMetadata, driver: mtp)
            {
                ids = coupled.draftBlock(
                    tokens: seeds, hidden: carryHiddens, requestStates: states, depth: k,
                    selection: selection)
            } else {
                ids = blockDrafter.draftBlock(
                    tokens: seeds, hidden: carryHiddens, requestStates: states, depth: k)
            }
            let evalTargets =
                [ids] + states.flatMap { blockDrafter.evaluationTargets(for: $0) }
            retainNativeWork(evalTargets, owners: states.map { $0 as AnyObject })
            try requireNativeWork()
            asyncEval(evalTargets)
            try nativeWorkSubmitted()
            mtp.recordEarlyDraftSubmission()
            assistantEvalTargets.append(contentsOf: evalTargets)
            for column in 0 ..< k { draftSteps.append(ids[0..., column]) }
        } else if let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter {
            var currentTokens = (0 ..< batch).map {
                seedColumn[$0 ..< $0 + 1, 0...]
            }
            var currentHidden = carryHiddens
            var allDirect = singleton && batch == 1
            func packingState() -> (any CBv2MTPCopyWindowState)? {
                guard CBv2CopiedVerify.enabled,
                    let state = rowMetadata[0].assistantState as? any CBv2MTPCopyWindowState,
                    state.singleRequestCopyDepth == plannedDepth, stateful.roundUsesCopiedDrafts(state),
                    !verifyRows[0].rec.cancelRequested, !verifyRows[0].rec.isPaused,
                    scheduler.runningCount == 1, scheduler.waitingCount == 0,
                    nativeShutdownState == nil, CBv2NativePagedMTPWork.current == nil,
                    attentionPacket == nil, attentionMetadata == nil, buildingForwardShapes == nil,
                    CBv2DeferredHostFill.current == nil, let pool = (backend as? PagedKVBackend)?.pool,
                    !pool.usesStepOwnedAttention, pool.nativeModelBinding == nil,
                    !pool.writeValidation.isFaulted, Device.defaultDevice().deviceType == .gpu
                else { return nil }
                return state
            }
            for draftIndex in 0 ..< k {
                var nextRows: [MLXArray] = []
                var nextHiddens: [MLXArray] = []
                var stepEvalTargets: [MLXArray] = []
                nextRows.reserveCapacity(batch)
                nextHiddens.reserveCapacity(batch)
                let requestStates = verifyRows.enumerated().map {
                    index, row -> any CBv2MTPRequestState in
                    guard let requestState = rowMetadata[index].assistantState else {
                        preconditionFailure(
                            "CBv2 request-stateful MTP assistant state missing for \(row.rec.id)")
                    }
                    return requestState
                }
                let shortlists = verifyRows.map { draftIndex == 0 ? $0.carry!.shortlist : nil }
                // A cohort drafts its rows together when the drafter batches
                // them (shared launches); otherwise, and for one row, per row.
                let rowsStep =
                    batch > 1
                    ? stateful.draftRowsStep(
                        tokens: currentTokens, hiddens: currentHidden,
                        shortlists: shortlists, requestStates: requestStates)
                    : nil
                for index in 0 ..< batch {
                    let result: (tokens: MLXArray, hidden: MLXArray)
                    if let rowsStep {
                        result = (rowsStep.tokens[index], rowsStep.hiddens[index])
                    } else {
                        if draftIndex == 0,
                            let copyState = requestStates[index] as? any CBv2MTPCopyWindowState
                        {
                            let request = verifyRows[index].rec.request
                            copyState.singleRequestCopyDepth =
                                batch == 1 && mtp.config.acceptance == .exact
                                && mtp.config.verificationMode != .serialTarget
                                && request.tokenConstraint == nil && request.multimodal == nil
                                && request.positionState == nil
                                && request.sampling.temperature == 0
                                && request.sampling.topLogprobs == 0
                                && request.sampling.logitBias.isEmpty
                                && !CBv2MTPVerifyPenalties.appliesAny(request.sampling)
                                && logitDiagnostic == nil && !CBv2StepProfiler.enabled
                                ? plannedDepth : nil
                        }
                        result = stateful.draftStep(
                            tokens: currentTokens[index],
                            hidden: currentHidden[index],
                            shortlist: shortlists[index],
                            requestState: requestStates[index])
                    }
                    let next = result.tokens.reshaped([1])
                    nextRows.append(next)
                    nextHiddens.append(result.hidden)
                    stepEvalTargets.append(next)
                    stepEvalTargets.append(result.hidden)
                    stepEvalTargets.append(
                        contentsOf: stateful.evaluationTargets(for: requestStates[index]))
                }
                if rowsStep != nil { mtp.recordBatchedDraftStep() }
                // Publish the first mutable head-cache generation before
                // constructing a deeper generation, and every generation for a
                // drafter that opts in, so its steps run while the target graph
                // is built. This is nonblocking and joins the round's sole
                // finalize fence.
                let submitsStep =
                    batch > 1
                    || !stateful.draftStepHasNoDeviceWork(requestStates[0], planned: plannedDepth)
                if submitsStep { allDirect = false }
                if submitsStep, draftIndex == 0 || stateful.submitsEveryDraftStepEarly {
                    retainNativeWork(
                        stepEvalTargets,
                        owners: rowMetadata.compactMap { $0.assistantState.map { $0 as AnyObject } }
                    )
                    try requireNativeWork()
                    asyncEval(stepEvalTargets)
                    try nativeWorkSubmitted()
                    mtp.recordEarlyDraftSubmission()
                    if batch == 1, draftIndex == 1, CBv2MTPGapReorder.earlyCommitFlush {
                        flushDeferredRecurrentCommits()
                    }
                }
                assistantEvalTargets.append(contentsOf: stepEvalTargets)
                if draftIndex == 0, allDirect, CBv2CopiedVerify.packedSuffix,
                    CBv2CopiedWide.widths.contains(plannedDepth + 1),
                    seedColumn.dtype == .int32, seedColumn.shape == [1, 1],
                    let first = nextRows.first, let state = packingState()
                {
                    let seed = seedTokens[0]
                    if let full = try state.packRemainingDrafts(depth: plannedDepth, { ids in
                        try CBv2CopiedVerify.checkedWindow(ids, seed: seed, first: first)
                    }) {
                        copiedWindow = full
                        hostSuffix = true
                        break
                    }
                }
                let stepTokens = nextRows.count == 1 ? nextRows[0] : concatenated(nextRows, axis: 0)
                draftSteps.append(stepTokens)
                currentTokens = nextRows.map { $0.reshaped([1, 1]) }
                currentHidden = nextHiddens
                if batch == 1,
                    let narrowed = stateful.narrowedDraftDepth(
                        requestState: requestStates[0], drafted: draftIndex + 1,
                        planned: plannedDepth),
                    narrowed <= draftIndex + 1
                {
                    draftSteps.removeLast(draftIndex + 1 - max(narrowed, 1))
                    break
                }
            }
            if copiedWindow == nil, allDirect, draftSteps.count == plannedDepth,
                packingState() != nil
            {
                copiedWindow = try CBv2CopiedVerify.pack(seed: seedTokens[0], drafts: draftSteps)
            }
        } else {
            let prepared = mtp.drafter.prepare(rows: captures)
            let coupled = (mtp.drafter as? any CBv2MTPCoupledStepDrafter).flatMap { drafter in
                mtpCoupledBlockSelection(verifyRows, rowMetadata: rowMetadata, driver: mtp)
                    .map { (drafter, $0) }
            }
            var draftInput = seedColumn
            var draftHidden = concatenated(carryHiddens, axis: 0)
            for draftIndex in 0 ..< k {
                let (next, nextHidden) =
                    coupled.map { drafter, selection in
                        drafter.draftStep(
                            tokens: draftInput, hidden: draftHidden, prepared: prepared,
                            step: draftIndex, selection: selection)
                    }
                    ?? mtp.drafter.draftStep(
                        tokens: draftInput, hidden: draftHidden, prepared: prepared)
                // Captures are already fenced. Overlap the read-only draft
                // with target graph construction; finalization still joins
                // this token through the acceptance packet. At depth one,
                // nextHidden is unused and need not be materialized.
                if draftIndex == 0 && mtp.drafter.supportsEarlyDraftSubmission {
                    retainNativeWork([next, nextHidden])
                    try requireNativeWork()
                    asyncEval(next)
                    try nativeWorkSubmitted()
                    mtp.recordEarlyDraftSubmission()
                }
                draftSteps.append(next)
                draftInput = next.reshaped([batch, 1])
                draftHidden = nextHidden
            }
        }
        if !hostSuffix && draftSteps.count < plannedDepth {
            // A narrowed round: return the unused speculative tokens and keep
            // the round mark equal to the window's depth.
            k = draftSteps.count
            for row in verifyRows {
                scheduler.rollbackComputed(id: row.rec.id, tokens: plannedDepth - k)
                mtp.markRound(row.rec.id, k: k)
            }
        }
        let targetColumns: CBv2VerificationColumns
        if hostSuffix, let copiedWindow {
            targetColumns = .packed(copiedWindow)
        } else {
            targetColumns = .arrays([seedColumn] + draftSteps.map { $0.reshaped([batch, 1]) })
        }
        let canPackTokens =
            batch == 1 && !draftSteps.isEmpty && seedColumn.ndim == 2
            && seedColumn.dim(0) == 1 && seedColumn.dim(1) == 1
            && seedColumn.dtype == .int32 && draftSteps.allSatisfy { $0.dtype == .int32 }
        let packedTokens: MLXArray?
        let draftIDs: MLXArray
        if hostSuffix || canPackTokens {
            let packed = copiedWindow ?? concatenated(targetColumns.unpacked, axis: 1)
            packedTokens = packed
            draftIDs = packed[0..., 1...]
        } else {
            packedTokens = nil
            draftIDs = stacked(draftSteps, axis: 1)
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.draft.build", seconds: CFAbsoluteTimeGetCurrent() - draftStart)
        }

        // Windowed rows stage provisional writes; other supported storage
        // backends implement the transaction hooks as exact no-ops/rollback.
        let verifyStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        try CBv2NativePagedMTPWork.current?.beginVerification(rowMetadata, depth: k)
        for metadata in rowMetadata {
            for sequence in metadata.storageRows { sequence.beginSpeculativeWrite() }
        }

        let copyPrefixAssistantState: (any CBv2MTPRequestState)? =
            batch == 1 ? rowMetadata[0].assistantState : nil
        var hostVerifyTokens: [Int]?
        if batch == 1, let state = copyPrefixAssistantState,
            let predictor = mtp.drafter as? any CBv2MTPCopyPrefixPredicting,
            let copiedDrafts = predictor.roundCopiedHostDrafts(requestState: state, depth: k),
            copiedDrafts.count == k
        {
            hostVerifyTokens = [verifyRows[0].carry!.token] + copiedDrafts
        }

        let target = try CBv2CopiedVerify.withWindow(copiedWindow, roots: assistantEvalTargets) {
            try mtpBuildTargetVerification(
                columns: targetColumns, rows: verifyRows, driver: mtp, packedTokens: packedTokens,
                hostVerifyTokens: hostVerifyTokens,
                copyPrefixAssistantState: copyPrefixAssistantState)
        }
        cacheInnerState.append(contentsOf: target.cacheInnerState)
        cacheInnerState.append(contentsOf: assistantEvalTargets)
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.verify.build", seconds: CFAbsoluteTimeGetCurrent() - verifyStart)
        }
        let acceptancePacket: MLXArray
        if let joined = target.joined {
            acceptancePacket = joined.packet
        } else {
            var packetParts = [draftIDs.reshaped([-1]), target.scores.reshaped([-1])]
            if let shortlist = target.shortlist {
                packetParts.append(shortlist.massScaled.reshaped([-1]))
            }
            if let accept = target.accept {
                packetParts.append(accept.asType(.int32).reshaped([-1]))
            }
            acceptancePacket = concatenated(packetParts, axis: 0)
        }
        assistantOwnersTransferred = true
        var result = CBv2MTPRoundInFlight.Verify(
            k: k,
            rows: rowMetadata,
            acceptancePacket: acceptancePacket,
            draftIDs: draftIDs,
            lastHidden: target.hidden,
            targetTokens: target.scores,
            shortlistIDs: target.shortlist?.ids,
            recurrentEvaluations: target.recurrent,
            policyTopTwoValues: target.policyTopTwo?.values,
            hasAcceptMask: target.accept != nil)
        if let joined = target.joined {
            result.prefoldSelection = CBv2MTPPrefoldSelection(
                targets: joined.targets, drafts: draftIDs,
                tokens: joined.tokens, position: joined.position)
        }
        result.constraintLogits = target.constraintLogits
        result.logprobs = target.logprobs
        result.diagnostics = target.diagnostics
        result.includesAssistantPrefill = includesAssistantPrefill
        return result
    }

    /// Freeze the round's pre-write KV captures against the in-place writes
    /// the very same graph is about to perform. See `CBv2MTPCaptureFence`
    /// for the hazard and the mechanism.
    private func mtpFreezeCaptures(
        _ captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)]
    ) throws {
        // Contiguous rows are ARC-owned by their views and need nothing.
        // `requiresMaterializedSnapshots` is the bit that already documents
        // exactly this recyclable-storage hazard: true for `PagedKVBackend`,
        // false everywhere else, so contiguous stays byte-identical.
        guard backend.requiresMaterializedSnapshots else { return }
        let unfenceable = CBv2MTPCaptureFence.publish(captured)
        if !unfenceable.isEmpty {
            // The fence contract's blunt fallback: one host sync, counted.
            retainNativeWork(unfenceable)
            try requireNativeWork()
            eval(unfenceable)
            try nativeWorkSubmitted()
            CBv2CoreInstrumentation.recordHostSync()
        }
    }

}
