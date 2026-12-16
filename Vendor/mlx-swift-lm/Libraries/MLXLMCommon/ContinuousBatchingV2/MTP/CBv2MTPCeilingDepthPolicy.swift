// CBv2MTPCeilingDepthPolicy.swift
//
// ContinuousBatchingV2 — per-request draft depth under the declared ceiling.
//
// A fixed-depth build (`CBv2MTPConfig.fixedDraftTokens`) treats the declared
// depth as a ceiling: each round of a request drafts d in 1 ... ceiling,
// chosen from that request's own acceptance history.
//
// Exactness: the depth only changes how many drafts the target verifies.
// Every verify column is the target's own argmax and every committed token
// is the target's, exactly as at the ceiling depth (the engine already
// lowers a plan's depth for the token tail and the step budgets). Target
// kernels, weights and reduction order are untouched.
//
// The depth is chosen at `beginMTPPlan`, after the previous round's finalize
// read its acceptance back (MTP round steps do not chain), from host values
// only: no extra readback. The floor is one draft, so every round consumes
// the first draft prefolded behind the previous verification.

import Foundation

/// Per-request conditional acceptance estimates for the ceiling policy.
/// `probabilities[i]` estimates P(draft i+1 accepted | drafts 1...i accepted).
struct CBv2MTPCeilingAcceptance: Equatable {
    /// EWMA weight of one observed position.
    static let alpha = CBv2MTPCeilingDepthPolicy.environmentDouble(
        "DARKBLOOM_CBV2_MTP_CEILING_ALPHA", default: 0.25)
    /// Share of the gap to the prior an unobserved position closes per round
    /// (positions past the round's depth or past its first rejection), so a
    /// request held below the ceiling offers the deeper positions again.
    static let relaxation = CBv2MTPCeilingDepthPolicy.environmentDouble(
        "DARKBLOOM_CBV2_MTP_CEILING_RELAX", default: 0.04)
    /// Estimates before a request's first round.
    static let prior: [Double] = {
        let fallback = [0.85, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60]
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_CEILING_PRIOR"]
        else { return fallback }
        let values = raw.split(separator: ",").compactMap {
            Double($0.trimmingCharacters(in: .whitespaces))
        }
        guard !values.isEmpty, values.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 1 }) else {
            return fallback
        }
        return (0 ..< fallback.count).map { $0 < values.count ? values[$0] : values[values.count - 1] }
    }()

    private(set) var probabilities: [Double] = CBv2MTPCeilingAcceptance.prior
    private(set) var rounds = 0

    mutating func observe(drafted: Int, accepted: Int, rejectionObserved: Bool) {
        let drafted = min(max(drafted, 0), probabilities.count)
        guard drafted > 0 else { return }
        let accepted = min(max(accepted, 0), drafted)
        rounds &+= 1
        var observedThrough = accepted
        for position in 0 ..< accepted {
            probabilities[position] += Self.alpha * (1 - probabilities[position])
        }
        if rejectionObserved, accepted < drafted {
            probabilities[accepted] += Self.alpha * (0 - probabilities[accepted])
            observedThrough = accepted + 1
        }
        for position in observedThrough ..< probabilities.count {
            probabilities[position] +=
                Self.relaxation * (Self.prior[position] - probabilities[position])
        }
    }
}

enum CBv2MTPCeilingDepthPolicy {
    /// `DARKBLOOM_CBV2_MTP_ADAPTIVE_CEILING=0/false/no/off` drafts the
    /// declared depth every round (the fixed behaviour). On otherwise. Read
    /// once; tokens are the target's either way.
    static let enabled: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_ADAPTIVE_CEILING"]
        else { return true }
        return !["0", "false", "no", "off"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }()

    /// Round wall cost at depth d relative to a depth-1 round, d = 1 ... 3
    /// (index 0 unused), for `qwen4_moe` at batch 1.
    /// `DARKBLOOM_CBV2_MTP_CEILING_COSTS=c2,c3` replaces c2, c3.
    static let defaultCostRatios: [Double] = [0, 1.0, 1.19, 1.44]
    static let costRatios: [Double] = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_CEILING_COSTS"]
        else { return defaultCostRatios }
        let values = raw.split(separator: ",").compactMap {
            Double($0.trimmingCharacters(in: .whitespaces))
        }
        guard !values.isEmpty, values.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            return defaultCostRatios
        }
        return [0, 1.0] + values
    }()

    static func environmentDouble(_ key: String, default fallback: Double) -> Double {
        guard let raw = ProcessInfo.processInfo.environment[key],
            let value = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value.isFinite, value >= 0, value <= 1
        else { return fallback }
        return value
    }

    /// Depths 1 ... ceiling with no finalized round in this process yet. A
    /// depth's first round builds its window kernels, so the first rounds a
    /// process serves draft each depth once and later requests find every
    /// depth's kernels built. Process-wide, because kernels are cached per
    /// process while engines are built per request.
    /// `DARKBLOOM_CBV2_MTP_CEILING_WARM=0` turns it off. Read once.
    private static let visitLock = NSLock()
    nonisolated(unsafe) private static var visitedDepths: Set<Int> = []
    static let visitsEveryDepth: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_CEILING_WARM"]
        else { return true }
        return !["0", "false", "no", "off"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }()

    static func unvisitedDepth(upTo ceiling: Int) -> Int? {
        guard visitsEveryDepth, ceiling > 1 else { return nil }
        return visitLock.withLock {
            (1 ... ceiling).first { !visitedDepths.contains($0) }
        }
    }

    static func noteFinalizedRound(depth: Int) {
        guard visitsEveryDepth, depth > 0 else { return }
        visitLock.withLock { _ = visitedDepths.insert(depth) }
    }

    /// argmax over d in 1 ... ceiling of (1 + E(d)) / cost(d), where E(d) is
    /// the expected number of accepted drafts among the first d. Ties prefer
    /// the deeper depth. A depth past the cost table extends it linearly.
    static func select(
        ceiling: Int, acceptance: CBv2MTPCeilingAcceptance,
        costRatios: [Double] = CBv2MTPCeilingDepthPolicy.costRatios
    ) -> Int {
        let cap = min(ceiling, acceptance.probabilities.count)
        guard cap > 1 else { return max(0, min(ceiling, 1)) }
        func cost(_ depth: Int) -> Double {
            if depth < costRatios.count { return costRatios[depth] }
            let last = costRatios.count - 1
            let slope = last >= 2 ? costRatios[last] - costRatios[last - 1] : 0.1
            return costRatios[last] + slope * Double(depth - last)
        }
        var reach = 1.0
        var expected = 0.0
        var best = 1
        var bestValue = -Double.infinity
        for depth in 1 ... cap {
            reach *= acceptance.probabilities[depth - 1]
            expected += reach
            let value = (1 + expected) / cost(depth)
            if value >= bestValue {
                best = depth
                bestValue = value
            }
        }
        return best
    }
}
