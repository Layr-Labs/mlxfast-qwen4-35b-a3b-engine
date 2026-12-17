// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Context-copy drafts for Lightning MTP (prompt lookup), after omlx
// `mlx_lm_mtp/context_copy.py` (Apache-2.0), itself after TensorFold's
// `SuffixLookupProposer` (MIT). When the newest committed tokens repeat an
// earlier stretch of the request (a quoted document, an edited file, a
// table), the tokens that followed the earlier occurrence are proposed as the
// round's drafts instead of the head's chain. The target verifies every draft
// exactly as before, so committed tokens are unchanged; only how many tokens a
// round accepts changes.
//
// Matching follows omlx: a 3-gram index over the request's committed tokens,
// the longest backward match up to 64 tokens over the 32 newest occurrences of
// the tail's 3-gram, a copy only after a 12-token match, at least two copied
// tokens, and a pause of 8 proposals after 4 rounds whose first copied token
// missed.
//
// A second, separate source (`proposeRound`) covers the ramp into a repeat:
// while the newest tokens start re-reading an earlier stretch, the backward
// match grows 3, 4, ... 11 tokens before the 12-token rule fires, and those
// rounds draft from the head even though the copy is already right. With
// `shortEnterMatch` (env `DARKBLOOM_QWEN4_MTP_COPY_SHORT_MATCH`, 0 = off) a
// round with no 12-token proposal copies after a shorter match, with its
// own, stricter pause (`shortMissesBeforeQuiet` first-token misses pause it
// for `shortQuietRounds` rounds) so text whose short matches do not continue
// falls back to the head. `propose` keeps the 12-token rule unchanged.

import Foundation

final class Qwen4ExpMTPContextCopy {
    static let maximumMatch = 64
    static let enterMatch = 12
    static let minimumCopy = 2
    static let candidates = 32
    static let missesBeforeQuiet = 4
    static let quietProposals = 8

    private(set) var tokens: [Int32] = []
    /// 3-gram key → end positions (index of the 3-gram's last token), ascending.
    private var index: [UInt64: [Int32]] = [:]
    private var misses = 0
    private var quiet = 0
    private var shortMisses = 0
    private var shortQuiet = 0

    static let shortMissesBeforeQuiet = 2
    static let shortQuietRounds = 16
    /// `DARKBLOOM_QWEN4_MTP_COPY_SHORT_MATCH`: the shorter backward match
    /// (3 ..< `enterMatch`) after which a round with no 12-token proposal
    /// copies; `0/off` disables the second source. Read once.
    static let shortEnterMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_SHORT_MATCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let raw else { return defaultShortEnterMatch }
        if ["0", "off", "false", "no"].contains(raw) { return 0 }
        guard let value = Int(raw), value >= 3, value < enterMatch else {
            return defaultShortEnterMatch
        }
        return value
    }()
    static let defaultShortEnterMatch = 6

    /// Short copies gated on the head (`proposeRound(limit:head:)`). Read per
    /// round, so a lab build may change them between requests.
    /// A short-match copy (`shortEnterMatch` ..< `enterMatch` tokens) only
    /// when the head's first draft equals the copy's first token (unknown
    /// head: as before). `DARKBLOOM_QWEN4_MTP_COPY_SHORT_AGREE=0` disables.
    nonisolated(unsafe) static var shortNeedsAgreement = !off("DARKBLOOM_QWEN4_MTP_COPY_SHORT_AGREE")
    /// `DARKBLOOM_QWEN4_MTP_COPY_TINY_MATCH=3..5` (default 3, 0 = off): also copy after a
    /// match this long and shorter than `shortEnterMatch`, when the head's first
    /// draft equals the copy's first token and its probability is at least
    /// `tinyConfidence` (`DARKBLOOM_QWEN4_MTP_COPY_TINY_CONFIDENCE`, default
    /// 0.5). Such a round never pauses a source (`observe` is not called).
    nonisolated(unsafe) static var tinyEnterMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_TINY_MATCH"]
        guard let raw else { return 3 }
        guard let value = Int(raw.trimmingCharacters(in: .whitespaces)), value >= 3 else { return 0 }
        return value
    }()
    nonisolated(unsafe) static var tinyConfidence: Float = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_TINY_CONFIDENCE"]
        return raw.flatMap { Float($0.trimmingCharacters(in: .whitespaces)) } ?? 0.5
    }()
    private static func off(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["0", "off", "false", "no"].contains(raw ?? "")
    }
    /// Whether a round's proposal must know the head's first draft.
    static var gatesOnHead: Bool {
        shortNeedsAgreement || (tinyEnterMatch >= 3 && tinyEnterMatch < shortEnterMatch)
    }

    var count: Int { tokens.count }

    private static func key(_ a: Int32, _ b: Int32, _ c: Int32) -> UInt64 {
        (UInt64(UInt32(bitPattern: a)) << 42) | (UInt64(UInt32(bitPattern: b)) << 21)
            | UInt64(UInt32(bitPattern: c))
    }

    /// Committed host tokens at absolute positions `start...`. Positions only
    /// grow; a repeated position with the same token is ignored, a different
    /// token at an indexed position (never expected: committed tokens are
    /// final) rebuilds the index from that position. A gap leaves the index
    /// unchanged until the missing positions arrive.
    func record<C: Collection>(_ values: C, startingAt start: Int) where C.Element == Int {
        guard start >= 0 else { return }
        var position = start
        for value in values {
            defer { position += 1 }
            guard let token = Int32(exactly: value), token >= 0 else { return }
            if position < tokens.count {
                if tokens[position] == token { continue }
                truncate(to: position)
            }
            guard position == tokens.count else { return }
            tokens.append(token)
            let end = tokens.count - 1
            if end >= 2 {
                index[Self.key(tokens[end - 2], tokens[end - 1], token), default: []]
                    .append(Int32(end))
            }
        }
    }

    private func truncate(to length: Int) {
        tokens.removeSubrange(length...)
        index.removeAll(keepingCapacity: true)
        guard tokens.count >= 3 else { return }
        for end in 2 ..< tokens.count {
            index[Self.key(tokens[end - 2], tokens[end - 1], tokens[end]), default: []]
                .append(Int32(end))
        }
    }

    /// Tokens that followed the longest earlier match of the newest tokens,
    /// at most `limit`; empty when no match reaches `enterMatch`, the copy is
    /// shorter than `minimumCopy`, or proposals are paused. Pure: the same
    /// state gives the same proposal.
    func propose(limit: Int) -> [Int] {
        guard quiet == 0 else { return [] }
        return proposal(limit: limit, enter: Self.enterMatch)
    }

    /// A round's copied drafts from either source: the 12-token proposal
    /// (`propose`), else, when that is empty, not paused and the short source
    /// is on and not paused, a proposal after `shortEnterMatch` tokens.
    /// `short` tells `observe` which source the round used. Pure.
    func proposeRound(limit: Int) -> (drafts: [Int], short: Bool) {
        let p = proposeRound(limit: limit, head: nil)
        return (p.drafts, p.short)
    }

    /// `proposeRound(limit:)` with the head gates: `head` gives the head's
    /// first draft and its probability, or nil when unknown; it is called
    /// only when a short or tiny match needs it. `tiny`: the copy came from
    /// a `tinyEnterMatch` match (`short` is true as well).
    func proposeRound(
        limit: Int, head: (() -> (token: Int, probability: Float)?)?
    ) -> (drafts: [Int], short: Bool, tiny: Bool) {
        guard quiet == 0 else { return ([], false, false) }
        let long = proposal(limit: limit, enter: Self.enterMatch)
        if !long.isEmpty { return (long, false, false) }
        guard Self.shortEnterMatch > 0, shortQuiet == 0 else { return ([], false, false) }
        let tinyEnter = Self.tinyEnterMatch
        let tinyOn = head != nil && tinyEnter >= 3 && tinyEnter < Self.shortEnterMatch
        let (drafts, length) = proposalWithLength(
            limit: limit, enter: tinyOn ? tinyEnter : Self.shortEnterMatch)
        guard let first = drafts.first else { return ([], false, false) }
        if length >= Self.shortEnterMatch {
            if Self.shortNeedsAgreement, let known = head?(), known.token != first {
                return ([], false, false)
            }
            return (drafts, true, false)
        }
        guard let known = head?(), known.token == first, known.probability >= Self.tinyConfidence
        else { return ([], false, false) }
        return (drafts, true, true)
    }

    /// A round began with no copied drafts while the short source was
    /// paused: one round of its pause has passed.
    func noteRoundWithoutCopy() {
        if shortQuiet > 0 { shortQuiet -= 1 }
    }

    private func proposal(limit: Int, enter: Int) -> [Int] {
        proposalWithLength(limit: limit, enter: enter).drafts
    }

    private func proposalWithLength(limit: Int, enter: Int) -> (drafts: [Int], length: Int) {
        guard limit >= Self.minimumCopy, tokens.count > enter else {
            return ([], 0)
        }
        let tail = tokens.count - 1
        guard let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return ([], 0) }
        var bestEnd = -1
        var bestLength = 0
        var examined = 0
        for rawEnd in ends.reversed() {
            let end = Int(rawEnd)
            if end >= tail { continue }
            examined += 1
            if examined > Self.candidates { break }
            var length = 3
            let cap = min(Self.maximumMatch, end + 1)
            while length < cap && tokens[end - length] == tokens[tail - length] {
                length += 1
            }
            if length > bestLength {
                bestEnd = end
                bestLength = length
                if length == Self.maximumMatch { break }
            }
        }
        guard bestLength >= enter else { return ([], 0) }
        let first = bestEnd + 1
        let last = min(tokens.count, first + limit)
        guard last - first >= Self.minimumCopy else { return ([], 0) }
        return (tokens[first ..< last].map(Int.init), bestLength)
    }

    /// Predict the next verify window `[bonus, d_0, ..., d_{depth-1}]` (length
    /// `1 + depth`) when the newest committed tokens have a high-confidence
    /// long match (`>= minimumMatch`, default `enterMatch = 12`), proposals are
    /// neither paused nor recovering from a recent long-copy miss, the current
    /// round's `depth` drafts match `tokens[bestEnd+1 ..< bestEnd+1+depth]`,
    /// and the matched source stretch extends through the entire next window.
    /// `ahead`: how many windows after the current one (1: the next).
    /// Pure: reads only the already-committed host token index.
    func predictNextLongCopyWindow(
        currentDrafts: [Int],
        depth: Int,
        ahead: Int = 1,
        minimumMatch: Int = Qwen4ExpMTPContextCopy.enterMatch
    ) -> [Int]? {
        guard ahead >= 1, quiet == 0, misses == 0, depth >= Self.minimumCopy,
            currentDrafts.count >= depth,
            tokens.count > minimumMatch
        else { return nil }
        let tail = tokens.count - 1
        guard tail >= 2,
            let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        var bestEnd = -1
        var bestLength = 0
        var examined = 0
        for rawEnd in ends.reversed() {
            let end = Int(rawEnd)
            if end >= tail { continue }
            examined += 1
            if examined > Self.candidates { break }
            var length = 3
            let cap = min(Self.maximumMatch, end + 1)
            while length < cap && tokens[end - length] == tokens[tail - length] {
                length += 1
            }
            if length > bestLength {
                bestEnd = end
                bestLength = length
                if length == Self.maximumMatch { break }
            }
        }
        guard bestLength >= minimumMatch else { return nil }
        let currentFirst = bestEnd + 1
        let nextFirst = currentFirst + depth + (ahead - 1) * (1 + depth)
        let nextLast = nextFirst + 1 + depth
        guard nextLast <= tokens.count else { return nil }
        for i in 0 ..< depth {
            if Int(tokens[currentFirst + i]) != currentDrafts[i] { return nil }
        }
        // A pair lead's windows: its depth may follow the match length.
        if ahead >= 2 { Qwen4ExpCopyPrefix.noteLeadMatch(bestLength) }
        return tokens[nextFirst ..< nextLast].map(Int.init)
    }

    /// A proposal was skipped because proposals are paused.
    func notePausedProposal() {
        if quiet > 0 { quiet -= 1 }
    }

    /// Outcome of a round that drafted a copy: `accepted` of its drafts.
    func observe(accepted: Int, short: Bool = false) {
        if short {
            if accepted > 0 {
                shortMisses = 0
                return
            }
            shortMisses += 1
            if shortMisses >= Self.shortMissesBeforeQuiet {
                shortMisses = 0
                shortQuiet = Self.shortQuietRounds
            }
            return
        }
        if accepted > 0 {
            misses = 0
            return
        }
        misses += 1
        if misses >= Self.missesBeforeQuiet {
            misses = 0
            quiet = Self.quietProposals
        }
    }

    var isPaused: Bool { quiet > 0 }
}
