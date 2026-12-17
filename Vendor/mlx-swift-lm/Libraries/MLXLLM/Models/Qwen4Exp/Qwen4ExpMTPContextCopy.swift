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
    /// 3-gram key → newest end positions, ascending. A search skips the
    /// current tail and reads at most candidates earlier ends, so keeping
    /// candidates + 1 suffices. Trim in chunks, not once per token.
    private var index: [UInt64: [Int32]] = [:]
    private static let reuseMatch = !off("DARKBLOOM_QWEN4_MTP_COPY_REUSE_MATCH")
    private static let endBucketLimit = 2 * candidates + 1
    var matchedSuffixLength: Int { cachedMatch?.length ?? 0 }
    private var cachedMatch: (end: Int, length: Int)?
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
        guard start >= 0, start <= tokens.count else { return }
        var position = start
        for value in values {
            defer { position += 1 }
            guard let token = Int32(exactly: value), token >= 0 else { return }
            if position < tokens.count {
                if tokens[position] == token { continue }
                truncate(to: position)
            }
            guard position == tokens.count else { return }
            cachedMatch = nil
            tokens.append(token)
            let end = tokens.count - 1
            if end >= 2 { indexEnd(end) }
        }
    }

    private func indexEnd(_ end: Int) {
        let key = Self.key(tokens[end - 2], tokens[end - 1], tokens[end])
        Self.appendRecentEnd(Int32(end), to: &index[key, default: []])
    }

    private static func appendRecentEnd(_ end: Int32, to ends: inout [Int32]) {
        ends.append(end)
        if reuseMatch, ends.count > endBucketLimit {
            ends.removeFirst(ends.count - (candidates + 1))
        }
    }

    private func truncate(to length: Int) {
        cachedMatch = nil
        tokens.removeSubrange(length...)
        index.removeAll(keepingCapacity: true)
        guard tokens.count >= 3 else { return }
        // A rewritten suffix can expose occurrences trimmed earlier.
        // Rebuild from the full retained token prefix as before.
        for end in 2 ..< tokens.count { indexEnd(end) }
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
        guard let best = longestSuffixMatch(), best.length >= enter else { return ([], 0) }
        let first = best.end + 1
        let count = min(tokens.count - first, limit)
        guard count >= Self.minimumCopy else { return ([], 0) }
        let chosen: [Int] = tokens[first ..< (first + count)].map { token -> Int in Int(token) }
        return (chosen, best.length)
    }

    /// The same match serves long, short and ahead proposals. Threshold,
    /// head agreement, pauses, and desired depth still belong to the caller.
    private func longestSuffixMatch() -> (end: Int, length: Int)? {
        if Self.reuseMatch, let cachedMatch { return cachedMatch }
        let tail = tokens.count - 1
        guard tail >= 2,
            let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        var best = (end: -1, length: 0)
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
            if length > best.length {
                best = (end, length)
                if length == Self.maximumMatch { break }
            }
        }
        cachedMatch = best
        return best
    }

    /// Predict the next verify window `[bonus, d_0, ..., d_{depth-1}]` (length
    /// `1 + depth`) when the newest committed tokens have a high-confidence
    /// long match (`>= minimumMatch`, default `enterMatch = 12`), proposals are
    /// neither paused nor recovering from a recent long-copy miss, the current
    /// round's `depth` drafts match `tokens[bestEnd+1 ..< bestEnd+1+depth]`,
    /// and the matched source stretch extends through the entire next window.
    /// `ahead`: how many windows after the current one (1: the next).
    /// Memoizes only the match over the committed host token index.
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
        guard let best = longestSuffixMatch(), best.length >= minimumMatch else { return nil }
        let currentFirst = best.end + 1
        let remaining = tokens.count - currentFirst
        guard depth < remaining else { return nil }
        let stride = depth + 1
        // Prove the window fits before multiplying the user-supplied lookahead.
        guard ahead <= (remaining - depth) / stride else { return nil }
        let nextFirst = currentFirst + depth + (ahead - 1) * stride
        let nextLast = nextFirst + stride
        for i in 0 ..< depth {
            if Int(tokens[currentFirst + i]) != currentDrafts[i] { return nil }
        }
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
