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
//
// A third source (`realignedProposal`) covers the rounds after a break: a
// substitution, insertion or deletion in a copied stretch leaves the source
// continuing a few positions on, but the backward match restarts at the edit
// and needs 3 to 12 new tokens before any rule above fires. After such a break
// the head's first draft chooses where the source resumes. See
// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN` (on by default; `=0` turns it off).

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
    /// `DARKBLOOM_QWEN4_MTP_COPY_TINY_MATCH=3..5` (default 0 = off): also copy after a
    /// match this long and shorter than `shortEnterMatch`, when the head's first
    /// draft equals the copy's first token and its probability is at least
    /// `tinyConfidence` (`DARKBLOOM_QWEN4_MTP_COPY_TINY_CONFIDENCE`, default
    /// 0.5). Such a round never pauses a source (`observe` is not called).
    nonisolated(unsafe) static var tinyEnterMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_TINY_MATCH"]
        guard let raw else { return 0 }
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
    /// Realigned copy after a break (`realignedProposal`), on by default.
    /// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN=0/off` keeps the proposals of the
    /// tree without it. Read once.
    nonisolated(unsafe) static var realignEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_REALIGN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "off", "false", "no"].contains(raw ?? "")
    }()
    /// A break is looked for in the newest `realignLookback + 1` tokens; the
    /// head's token is looked for `realignWindow` source positions either side
    /// of where a one-token substitution would put the source.
    static let realignLookback = 8
    static let realignWindow = 8
    /// Resumed match after a confirmed realignment (`Resume`), on by default
    /// (needs `realignEnabled`). `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_RESUME=0/off`
    /// counts the match from the break, as without it. Read once.
    nonisolated(unsafe) static var resumeEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_REALIGN_RESUME"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "off", "false", "no"].contains(raw ?? "")
    }()
    /// Full credit needs a 28-token match and sufficient distance or a fresh anchor.
    static let resumeMinimum = 28
    static let resumeSpacing = 64
    static let nearbyResumeEnabled = !off("DARKBLOOM_QWEN4_MTP_COPY_NEARBY_RESUME")

    /// Generalized resumed match after a break (`DARKBLOOM_QWEN4_MTP_COPY_GENERAL_RESUME`,
    /// on by default; `=0/off/false/no` restores the base single-token-realign-only rule).
    /// Needs `resumeEnabled`. Read once.
    nonisolated(unsafe) static var generalResumeEnabled: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_GENERAL_RESUME")
    /// Maximum non-matching target tokens between a verified `>= resumeMinimum`
    /// verbatim copy and the resumed match (`generalResumeEnabled`).
    static let generalResumeMaxTargetGap = 12
    /// A realigned copy after a tight break (a one-token edit, or a deletion or
    /// short edit within the tight bounds below) counts as a long copy at once:
    /// its round may pair and lead at the carried match, before any of its
    /// drafts is verified. A miss drops that window like any broken pair.
    /// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG=0/off` keeps the realigned round a
    /// tiny copy that waits for `confirm` verified tokens. Needs
    /// `generalResumeEnabled`. Drafts only. Read once.
    nonisolated(unsafe) static var realignLongEnabled: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG")
    /// `realignLongEnabled` only when the realignment rests on at least two
    /// tokens: the token before the resume point is the one the target put at
    /// the break (a deletion or skip), or tokens since the break already follow
    /// the source. A realignment on the head's first draft alone (a substitution,
    /// an insertion, or a chance match after a copy ends) keeps its `confirm`.
    /// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_EVIDENCE=0/off`: every tight
    /// realignment counts as long, as without it. Drafts only. Read once.
    nonisolated(unsafe) static var realignLongNeedsEvidence: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_EVIDENCE")
    /// Require contiguous 2-token evidence (`[tail, head] == [q-1, q]`) for
    /// immediate `confirm = 0` long realignment: when `since > 0 && bestBack == 0`,
    /// `tokens[tail]` disagrees with `tokens[q - 1]`, so a disconnected `fits`
    /// token `since + 1` earlier is not contiguous evidence. Default off restores
    /// the pre-19bcd1ef evidence test (`bestKey.1 == 0 || bestBack >= 1`).
    nonisolated(unsafe) static var realignLongContiguousEvidence: Bool = false
    /// Minimum verbatim match before a break for `realignLongEnabled` to grant
    /// `confirm = 0` (`DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_MIN`, default `resumeMinimum = 28`).
    nonisolated(unsafe) static var realignLongMinMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_MIN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let v = Int(raw), v >= resumeMinimum, v <= maximumMatch else { return resumeMinimum }
        return v
    }()
    /// Target- and source-gap bounds for local edit confirmation tiers; wider
    /// source jumps require `confirm = 7` consecutive verified tokens.
    static let generalResumeTightTargetGap = 4
    static let generalResumeTightSourceRange = -2 ... 16
    static let generalResumeLocalSourceRange = -4 ... 48

    /// The newest verified raw (un-carried) verbatim copy of at least
    /// `resumeMinimum` tokens: `targetEnd` matched `sourceEnd` over `length`
    /// consecutive tokens.
    private struct Anchor {
        let targetEnd: Int
        let sourceEnd: Int
        let length: Int
    }
    private var lastLongAnchor: Anchor?
    private var lastConfirmedResumeStart = Int.min / 2

    /// Master kill switch (`DARKBLOOM_QWEN4_MTP_SEAM_CROSS=0/off/false/no`):
    /// disables opening-window multi-token deletion crossing, restoring verbatim
    /// proposals. Proposals/width only; target verifies every committed token.
    nonisolated(unsafe) static var seamCrossEnabled: Bool = !off("DARKBLOOM_QWEN4_MTP_SEAM_CROSS")

    /// Default target deletion width (`0` = scan all `3...8`; `3...8` = pin single width `k`).
    /// Single-constant parameterisation for Reading-B `d in 3...8` opening-window crossing.
    static let defaultSeamDeleteWidth = 0

    /// Runtime override (`DARKBLOOM_QWEN4_MTP_SEAM_DELETE_WIDTH=0|3..8`).
    nonisolated(unsafe) static var seamDeleteWidth: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_SEAM_DELETE_WIDTH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let v = Int(raw), v == 0 || (3 ... 8).contains(v) else {
            return defaultSeamDeleteWidth
        }
        return v
    }()

    /// R1: Generalized observed prior `k`-token deletion (legacy `158f5b1` O1 +
    /// new shorter context, boundary slack, earlier prompt, and wider templates).
    /// Kill: `DARKBLOOM_QWEN4_MTP_SEAM_PRIOR_SKIP=0`.
    nonisolated(unsafe) static var seamPriorSkipEnabled: Bool =
        seamCrossEnabled && !off("DARKBLOOM_QWEN4_MTP_SEAM_PRIOR_SKIP")

    /// Legacy `158f5b1` framed-template toggle (`DARKBLOOM_QWEN4_MTP_SEAM_PRIOR_TEMPLATE=0` disables).
    nonisolated(unsafe) static var seamPriorTemplateEnabled: Bool =
        seamPriorSkipEnabled && !off("DARKBLOOM_QWEN4_MTP_SEAM_PRIOR_TEMPLATE")

    /// Legacy `158f5b1` BPE-impossible 2-token artifact pair toggle
    /// (`DARKBLOOM_QWEN4_MTP_SEAM_ARTIFACT_PAIR=0` disables).
    nonisolated(unsafe) static var seamArtifactPairEnabled: Bool =
        seamCrossEnabled && !off("DARKBLOOM_QWEN4_MTP_SEAM_ARTIFACT_PAIR")
    static let seamPriorMinContext = 6

    /// R2: Own-seam `k`-token boundary marker (`tokens[(tStart - shift - k)..<(tStart - shift)]`,
    /// exact or digit-incremented variant, absent from the copied prefix).
    /// Kill: `DARKBLOOM_QWEN4_MTP_SEAM_OWN_BOUNDARY=0`.
    nonisolated(unsafe) static var seamOwnBoundaryEnabled: Bool =
        seamCrossEnabled && !off("DARKBLOOM_QWEN4_MTP_SEAM_OWN_BOUNDARY")

    /// R3: Contiguous `k`-token source stutter (`S + S`, non-periodic, absent from copied prefix).
    /// Kill: `DARKBLOOM_QWEN4_MTP_SEAM_STUTTER=0`.
    nonisolated(unsafe) static var seamStutterEnabled: Bool =
        seamCrossEnabled && !off("DARKBLOOM_QWEN4_MTP_SEAM_STUTTER")

    /// R4: Pre-source delimited or recurring document tag (`S` in `tokens[0 ..< sStart]`).
    /// Opt-in only (`DARKBLOOM_QWEN4_MTP_SEAM_PRE_SPAN=1` enables): default OFF because
    /// structured documents (e.g., repeated JSON/code declarations) legitimately repeat
    /// field patterns across `tokens[0 ..< sStart]` and the copied stretch.
    nonisolated(unsafe) static var seamPreSpanEnabled: Bool = {
        guard seamCrossEnabled else { return false }
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_SEAM_PRE_SPAN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "on", "true", "yes"].contains(raw ?? "")
    }()

    /// Skip `consultedHead()` during wide post-break realignment when the newly committed
    /// break token (`hit.replaced`) uniquely identifies a tight resume point `q` inside
    /// `low ... high` (`tokens[q - 1] == hit.replaced`) with a full `limit`-token suffix.
    /// Proposals only; exact greedy target verification is unchanged.
    /// Kill: `DARKBLOOM_QWEN4_MTP_REALIGN_UNIQUE_BYPASS=0`.
    nonisolated(unsafe) static var realignUniqueBypassEnabled: Bool =
        !off("DARKBLOOM_QWEN4_MTP_REALIGN_UNIQUE_BYPASS")

    private static var targetDeleteWidths: [Int] {
        seamDeleteWidth == 0 ? [8, 7, 6, 5, 4, 3] : [seamDeleteWidth]
    }

    private struct SeamJumpPlan {
        let at: Int
        let skip: Int
        let ownSeam: Int
    }
    private var jumpTarget: Int?
    private var jumpOwnSeam: Int?
    /// Exclusive upper bound of the opening observed copy round's accepted prefix.
    /// Scopes `findSeamJump` strictly to the opening window and its accepted drafts,
    /// protecting subsequent rounds (`W=96`, post-break `W=104`) and correction tokens.
    private var openingAcceptedEnd: Int?
    /// Planned jump from the opening spliced proposal, reused inside `record()` only
    /// within the verified accepted prefix (`end < openingAcceptedEnd`).
    private var pendingJump: (targetPos: Int, expectedSource: Int, skip: Int, ownSeam: Int)?

    private static func isArtifactPair(_ a: Int32, _ b: Int32, next: Int32) -> Bool {
        let isDigit = next >= 15 && next <= 24
        let isNewline = next == 198 || next == 271
        guard !isDigit, !isNewline else { return false }
        if a == 220 && b == 220 { return true }
        if (a == 198 || a == 271) && b == 220 { return true }
        return false
    }

    private func tokensEqual(_ a: Int, _ b: Int, count: Int) -> Bool {
        guard count > 0, a >= 0, b >= 0, a + count <= tokens.count, b + count <= tokens.count
        else { return false }
        for o in 0 ..< count {
            if tokens[a + o] != tokens[b + o] { return false }
        }
        return true
    }

    private func isNonDegenerate(_ start: Int, count: Int) -> Bool {
        guard count >= 2, start >= 0, start + count <= tokens.count else { return false }
        let first = tokens[start]
        for o in 1 ..< count {
            if tokens[start + o] != first { return true }
        }
        return false
    }

    private func containsExactSpan(
        _ needleStart: Int, count: Int, in rangeStart: Int, through rangeEnd: Int
    ) -> Bool {
        guard count > 0, needleStart >= 0, needleStart + count <= tokens.count,
            rangeStart >= 0, rangeEnd < tokens.count, rangeEnd - count + 1 >= rangeStart
        else { return false }
        for j in rangeStart ... (rangeEnd - count + 1) {
            if tokensEqual(j, needleStart, count: count) { return true }
        }
        return false
    }

    private func overlapMatches(at: Int, end: Int, skip: Int) -> Bool {
        guard at < end + 1 else { return true }
        for p in at ..< (end + 1) {
            let shifted = p + skip
            if shifted < 0 || shifted >= tokens.count || tokens[p] != tokens[shifted] {
                return false
            }
        }
        return true
    }

    private func jumpedAnchor(tail: Int) -> (sourceEnd: Int, ownSeam: Int)? {
        guard Self.seamCrossEnabled, jumpTarget != nil, let own = jumpOwnSeam,
            let a = lastLongAnchor, a.targetEnd == tail, a.sourceEnd < own
        else { return nil }
        return (a.sourceEnd, own)
    }

    /// Exact `158f5b1` (`w20/seam-b-m3`) opening-window crossing logic, preserved
    /// verbatim as a fast path so every plan `158f5b1` returns is returned identically.
    private func findLegacySeamJump(
        tail: Int, end: Int, sStart: Int, tStart: Int, j0: Int, ownSeam: Int,
        horizon: Int, forRecord: Bool
    ) -> SeamJumpPlan? {
        if Self.seamPriorSkipEnabled {
            let minCtx = Self.seamPriorMinContext
            // 1a. Observed prior deletion (`d in 2...8`).
            for d in 2 ... 8 {
                guard sStart - d >= minCtx, tStart >= minCtx else { continue }
                var ctxOK = true
                for j in 0 ..< minCtx {
                    if tokens[sStart - d - 1 - j] != tokens[tStart - 1 - j] {
                        ctxOK = false
                        break
                    }
                }
                guard ctxOK else { continue }
                let sBase = sStart - d
                var seenInCopied = false
                if tail - d + 1 >= tStart {
                    for j in tStart ... (tail - d + 1) {
                        var eq = true
                        for o in 0 ..< d {
                            if tokens[j + o] != tokens[sBase + o] { eq = false; break }
                        }
                        if eq { seenInCopied = true; break }
                    }
                }
                guard !seenInCopied else { continue }
                let scanStart = forRecord ? max(sStart, end + 1 - (d - 1)) : (end + 1)
                let scanEnd = min(end + horizon, ownSeam - d)
                guard scanStart <= scanEnd else { continue }
                for at in scanStart ... scanEnd {
                    var eq = true
                    for o in 0 ..< d {
                        if tokens[at + o] != tokens[sBase + o] { eq = false; break }
                    }
                    guard eq else { continue }
                    if forRecord, at < end + 1 {
                        var overlapOK = true
                        for p in at ..< (end + 1) {
                            if p + d >= tokens.count || tokens[p] != tokens[p + d] {
                                overlapOK = false
                                break
                            }
                        }
                        guard overlapOK else { continue }
                    }
                    return SeamJumpPlan(at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                }
                if Self.seamPriorTemplateEnabled {
                    let prev = tokens[sBase - 1]
                    func matchesTemplate(_ pos: Int, requireNextDigit: Bool) -> Bool {
                        guard pos >= 1, pos + d <= tokens.count, tokens[pos - 1] == prev
                        else { return false }
                        var diffs = 0
                        var diffIdx = -1
                        for o in 0 ..< d where tokens[pos + o] != tokens[sBase + o] {
                            diffs += 1
                            diffIdx = o
                            if diffs > 1 { return false }
                        }
                        guard diffs == 1 else { return false }
                        if d == 2 {
                            let a = tokens[sBase + diffIdx]
                            let b = tokens[pos + diffIdx]
                            guard a >= 15, a <= 24, b >= 15, b <= 24 else { return false }
                            if requireNextDigit { return b == a + 1 }
                        }
                        return true
                    }
                    var templateSeen = false
                    if tail - d + 1 >= tStart + 1 {
                        for j in (tStart + 1) ... (tail - d + 1) {
                            if matchesTemplate(j, requireNextDigit: false) {
                                templateSeen = true
                                break
                            }
                        }
                    }
                    if !templateSeen {
                        for at in scanStart ... scanEnd {
                            guard matchesTemplate(at, requireNextDigit: true) else { continue }
                            if forRecord, at < end + 1 {
                                var overlapOK = true
                                for p in at ..< (end + 1) {
                                    if p + d >= tokens.count || tokens[p] != tokens[p + d] {
                                        overlapOK = false
                                        break
                                    }
                                }
                                guard overlapOK else { continue }
                            }
                            return SeamJumpPlan(
                                at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                        }
                    }
                }
            }
            // 1b. Observed prior repeat (`k in 2...3`, `skip = -k`).
            for k in 2 ... 3 {
                guard sStart >= minCtx, tStart >= minCtx + k, sStart + k <= end + 1 else { continue }
                var repOK = true
                for o in 0 ..< k {
                    if tokens[tStart - k + o] != tokens[sStart + o] { repOK = false; break }
                }
                guard repOK else { continue }
                var ctxOK = true
                for j in 0 ..< minCtx {
                    if tokens[sStart - 1 - j] != tokens[tStart - k - 1 - j] {
                        ctxOK = false
                        break
                    }
                }
                guard ctxOK else { continue }
                let rBase = sStart
                var unrepeated = false
                if tail - k >= tStart + k {
                    var j = tStart + k
                    while j <= tail - k {
                        var eq = true
                        for o in 0 ..< k {
                            if tokens[j + o] != tokens[rBase + o] { eq = false; break }
                        }
                        if eq {
                            var doubled = j + 2 * k - 1 <= tail
                            if doubled {
                                for o in 0 ..< k {
                                    if tokens[j + k + o] != tokens[rBase + o] {
                                        doubled = false
                                        break
                                    }
                                }
                            }
                            if !doubled { unrepeated = true; break }
                            j += 2 * k
                        } else {
                            j += 1
                        }
                    }
                }
                guard !unrepeated else { continue }
                let scanStart = forRecord ? max(k, end + 1 - (k - 1)) : max(k, end + 1)
                let scanEnd = min(end + horizon, ownSeam)
                guard scanStart <= scanEnd else { continue }
                for at in scanStart ... scanEnd {
                    guard at >= k, at < tokens.count else { continue }
                    var eq = true
                    for o in 0 ..< k {
                        if tokens[at - k + o] != tokens[rBase + o] { eq = false; break }
                    }
                    guard eq else { continue }
                    if at + k <= tokens.count {
                        var already = true
                        for o in 0 ..< k {
                            if tokens[at + o] != tokens[rBase + o] { already = false; break }
                        }
                        if already { continue }
                    }
                    if forRecord, at < end + 1 {
                        var overlapOK = true
                        for p in at ..< (end + 1) {
                            if p - k < 0 || tokens[p] != tokens[p - k] {
                                overlapOK = false
                                break
                            }
                        }
                        guard overlapOK else { continue }
                    }
                    return SeamJumpPlan(at: forRecord ? (end + 1) : at, skip: -k, ownSeam: ownSeam)
                }
            }
        }
        if Self.seamArtifactPairEnabled {
            var artifact: (Int32, Int32)?
            if j0 >= 1, j0 + 1 < tokens.count,
                Self.isArtifactPair(tokens[j0 - 1], tokens[j0], next: tokens[j0 + 1])
            {
                artifact = (tokens[j0 - 1], tokens[j0])
            } else if j0 >= 2, j0 < tokens.count,
                Self.isArtifactPair(tokens[j0 - 2], tokens[j0 - 1], next: tokens[j0])
            {
                artifact = (tokens[j0 - 2], tokens[j0 - 1])
            }
            if let (p0, p1) = artifact {
                var seenInCopied = false
                if tail >= j0 + 3 {
                    for j in (j0 + 1) ... (tail - 2) {
                        if tokens[j] == p0, tokens[j + 1] == p1,
                            Self.isArtifactPair(p0, p1, next: tokens[j + 2])
                        {
                            seenInCopied = true
                            break
                        }
                    }
                }
                if !seenInCopied {
                    let scanStart = forRecord ? max(sStart, end) : (end + 1)
                    let scanEnd = min(end + horizon, ownSeam - 2)
                    if scanStart <= scanEnd {
                        for at in scanStart ... scanEnd {
                            guard at + 2 < tokens.count, tokens[at] == p0, tokens[at + 1] == p1,
                                Self.isArtifactPair(p0, p1, next: tokens[at + 2])
                            else { continue }
                            if forRecord, at < end + 1 {
                                guard at + 2 < tokens.count, tokens[at] == tokens[at + 2]
                                else { continue }
                            }
                            return SeamJumpPlan(
                                at: forRecord ? (end + 1) : at, skip: 2, ownSeam: ownSeam)
                        }
                    }
                }
            }
        }
        return nil
    }

    /// Detect a general `k`-token forward deletion (`k in targetDeleteWidths`)
    /// inside the opening `W=32` horizon. Runs `158f5b1`'s exact logic first
    /// (`findLegacySeamJump`), then falls through on `nil` to the new R1-R4 rules.
    /// Scoped strictly to the opening copy round and its accepted prefix. Pure.
    private func findSeamJump(
        tail: Int, end: Int, depth: Int, forRecord: Bool = false
    ) -> SeamJumpPlan? {
        guard Self.seamCrossEnabled, depth > 0, end >= Self.maximumMatch - 1, end < tail
        else { return nil }
        if forRecord {
            guard let stop = openingAcceptedEnd, tail + 1 < stop else { return nil }
        } else if openingAcceptedEnd != nil {
            return nil
        }
        var matched = 0
        while matched <= end && tokens[end - matched] == tokens[tail - matched] {
            matched += 1
        }
        guard matched >= Self.maximumMatch else { return nil }
        let tStart = tail - matched + 1
        if let jt = jumpTarget, tStart == jt { return nil }
        let sStart = end - matched + 1
        let j0 = tail - matched
        let ownSeam = j0 - 1
        guard ownSeam > end + 1 else { return nil }
        let horizon = forRecord ? 1 : min(depth, 31)
        if let legacy = findLegacySeamJump(
            tail: tail, end: end, sStart: sStart, tStart: tStart, j0: j0, ownSeam: ownSeam,
            horizon: horizon, forRecord: forRecord)
        {
            return legacy
        }
        let widths = Self.targetDeleteWidths

        // R1: Generalized observed prior `d`-token deletion (direct at `tStart` with
        // boundary slack, or earlier in `tokens[0 ..< tStart]`).
        if Self.seamPriorSkipEnabled {
            for d in widths {
                let scanStart = forRecord ? max(sStart, end + 1 - (d - 1)) : (end + 1)
                let scanEnd = min(end + horizon, ownSeam - d)
                guard scanStart <= scanEnd else { continue }

                var priorBases: [(base: Int, allowTemplate: Bool)] = []
                if sStart - d >= 4, tStart >= 4,
                    tokensEqual(sStart - d - 4, tStart - 4, count: 4)
                {
                    priorBases.append((sStart - d, true))
                } else if sStart - d - 1 >= 5, tStart - 1 >= 5,
                    tokens[sStart - d - 1] != tokens[tStart - 1],
                    tokensEqual(sStart - d - 6, tStart - 6, count: 5)
                {
                    priorBases.append((sStart - d, true))
                } else if sStart - d >= 3, tStart >= 3,
                    tokensEqual(sStart - d - 3, tStart - 3, count: 3)
                {
                    priorBases.append((sStart - d, false))
                }
                if priorBases.isEmpty, tStart >= 12, sStart >= d + 10 {
                    let backMax = min(32, tStart - 6)
                    if backMax >= 5 {
                        for gap in 5 ... backMax {
                            let tPrev = tStart - 1 - gap
                            guard tPrev >= 5, tPrev + 4 < tStart else { continue }
                            guard let ends = index[
                                Self.key(tokens[tPrev - 2], tokens[tPrev - 1], tokens[tPrev])]
                            else { continue }
                            var examined = 0
                            var foundBase = -1
                            for rawEnd in ends.reversed() {
                                let sPrev = Int(rawEnd)
                                if sPrev >= sStart - d || sPrev < 5 { continue }
                                examined += 1
                                if examined > Self.candidates { break }
                                guard sPrev + 1 + d + 4 <= sStart else { continue }
                                guard tokens[sPrev + 1] != tokens[tPrev + 1] else { continue }
                                if tokensEqual(sPrev - 5, tPrev - 5, count: 6),
                                    tokensEqual(sPrev + 1 + d, tPrev + 1, count: 4)
                                {
                                    foundBase = sPrev + 1
                                    break
                                }
                            }
                            if foundBase >= 0 {
                                priorBases.append((foundBase, true))
                                break
                            }
                        }
                    }
                }

                for entry in priorBases {
                    let sBase = entry.base
                    // R1-exact: `S` absent from copied stretch `tokens[tStart...tail]`.
                    if !containsExactSpan(sBase, count: d, in: tStart, through: tail) {
                        for at in scanStart ... scanEnd {
                            guard tokensEqual(at, sBase, count: d) else { continue }
                            guard !forRecord || overlapMatches(at: at, end: end, skip: d)
                            else { continue }
                            return SeamJumpPlan(
                                at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                        }
                    }
                    guard entry.allowTemplate else { continue }
                    // R1-template: Hamming-1 (any slot) OR outer-framed Hamming<=2 (`d >= 4`),
                    // absent from `tokens[tStart...tail]`.
                    func matchesPriorTemplate(_ pos: Int) -> Bool {
                        guard pos >= 0, pos + d <= tokens.count else { return false }
                        var diffs = 0
                        for o in 0 ..< d where tokens[pos + o] != tokens[sBase + o] {
                            diffs += 1
                            if diffs > 2 { return false }
                        }
                        if diffs == 1 { return true }
                        if diffs == 2, d >= 4,
                            tokens[pos] == tokens[sBase],
                            tokens[pos + d - 1] == tokens[sBase + d - 1]
                        {
                            return true
                        }
                        return false
                    }
                    var tplSeen = false
                    if tail - d + 1 >= tStart {
                        for j in tStart ... (tail - d + 1) where matchesPriorTemplate(j) {
                            tplSeen = true
                            break
                        }
                    }
                    if !tplSeen {
                        for at in scanStart ... scanEnd where matchesPriorTemplate(at) {
                            guard !forRecord || overlapMatches(at: at, end: end, skip: d)
                            else { continue }
                            return SeamJumpPlan(
                                at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                        }
                    }
                }
            }
        }

        // R2: Own-seam `d`-token boundary marker (`tokens[(tStart - shift - d)..<(tStart - shift)]`).
        if Self.seamOwnBoundaryEnabled {
            for d in widths {
                let scanStart = forRecord ? max(sStart, end + 1 - (d - 1)) : (end + 1)
                let scanEnd = min(end + horizon, ownSeam - d)
                guard scanStart <= scanEnd else { continue }
                for shift in 0 ... 1 {
                    let bStart = tStart - shift - d
                    guard bStart > end, bStart + d <= tokens.count else { continue }
                    guard isNonDegenerate(bStart, count: d) else { continue }
                    if sStart - shift >= d, tokensEqual(sStart - shift - d, bStart, count: d) {
                        continue
                    }
                    if !containsExactSpan(bStart, count: d, in: tStart, through: tail) {
                        for at in scanStart ... scanEnd {
                            guard tokensEqual(at, bStart, count: d) else { continue }
                            guard !forRecord || overlapMatches(at: at, end: end, skip: d)
                            else { continue }
                            return SeamJumpPlan(
                                at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                        }
                    }
                    // R2-digit: Hamming-1 digit variant of `S_seam` (`d >= 3`, digit in `15...24`).
                    var hasDigit = false
                    for o in 0 ..< d where tokens[bStart + o] >= 15 && tokens[bStart + o] <= 24 {
                        hasDigit = true
                        break
                    }
                    if hasDigit {
                        func matchesSeamDigit(_ pos: Int) -> Bool {
                            guard pos >= 0, pos + d <= tokens.count else { return false }
                            var diffs = 0
                            for o in 0 ..< d where tokens[pos + o] != tokens[bStart + o] {
                                let a = tokens[bStart + o]
                                let b = tokens[pos + o]
                                guard a >= 15, a <= 24, b >= 15, b <= 24 else { return false }
                                diffs += 1
                                if diffs > 1 { return false }
                            }
                            return diffs == 1
                        }
                        var digitSeen = false
                        if tail - d + 1 >= tStart {
                            for j in tStart ... (tail - d + 1) where matchesSeamDigit(j) {
                                digitSeen = true
                                break
                            }
                        }
                        if !digitSeen {
                            for at in scanStart ... scanEnd where matchesSeamDigit(at) {
                                guard !forRecord || overlapMatches(at: at, end: end, skip: d)
                                else { continue }
                                return SeamJumpPlan(
                                    at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                            }
                        }
                    }
                }
            }
        }

        // R3: Contiguous `d`-token source stutter (`S + S`, non-periodic).
        if Self.seamStutterEnabled {
            for d in widths {
                let scanStart = forRecord ? max(sStart, end + 1 - (d - 1)) : (end + 1)
                let scanEnd = min(end + horizon, ownSeam - d)
                guard scanStart <= scanEnd else { continue }
                var stutterSeen = false
                if tail - d + 1 >= tStart + d {
                    for j in (tStart + d) ... (tail - d + 1) {
                        if isNonDegenerate(j, count: d), tokensEqual(j - d, j, count: d) {
                            stutterSeen = true
                            break
                        }
                    }
                }
                guard !stutterSeen else { continue }
                for at in scanStart ... scanEnd {
                    guard at >= d, isNonDegenerate(at, count: d),
                        tokensEqual(at - d, at, count: d)
                    else { continue }
                    if at > d, tokens[at - d - 1] == tokens[at - 1] { continue }
                    if at + d <= ownSeam, tokens[at + d] == tokens[at] { continue }
                    guard !forRecord || overlapMatches(at: at, end: end, skip: d)
                    else { continue }
                    return SeamJumpPlan(
                        at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                }
            }
        }

        // R4: Pre-source delimited or recurring document span (`tokens[0 ..< sStart]`).
        if Self.seamPreSpanEnabled {
            for d in widths {
                guard sStart >= d else { continue }
                let scanStart = forRecord ? max(sStart, end + 1 - (d - 1)) : (end + 1)
                let scanEnd = min(end + horizon, ownSeam - d)
                guard scanStart <= scanEnd else { continue }
                let preMax = sStart - d
                for at in scanStart ... scanEnd {
                    guard isNonDegenerate(at, count: d) else { continue }
                    if containsExactSpan(at, count: d, in: tStart, through: tail) { continue }
                    var matchedPre = false
                    for p in 0 ... preMax {
                        guard tokensEqual(p, at, count: d) else { continue }
                        if p >= 1, p + d < sStart {
                            let delim = tokens[p - 1]
                            if delim == tokens[p + d], delim != 220 {
                                matchedPre = true
                                break
                            }
                        }
                        if d >= 4 {
                            let beforeHit = containsExactSpan(
                                at, count: d, in: sStart, through: at - 1)
                            let afterHit = containsExactSpan(
                                at, count: d, in: at + d, through: ownSeam)
                            if beforeHit || afterHit {
                                matchedPre = true
                                break
                            }
                        }
                    }
                    guard matchedPre else { continue }
                    guard !forRecord || overlapMatches(at: at, end: end, skip: d)
                    else { continue }
                    return SeamJumpPlan(
                        at: forRecord ? (end + 1) : at, skip: d, ownSeam: ownSeam)
                }
            }
        }
        return nil
    }

    private func splicedTokens(first: Int, depth: Int, plan: SeamJumpPlan) -> [Int32]? {
        guard depth > 0, first >= 0 else { return nil }
        let maxIdx = first + depth - 1 + max(0, plan.skip)
        guard maxIdx < tokens.count else { return nil }
        var out: [Int32] = []
        out.reserveCapacity(depth)
        for k in 0 ..< depth {
            let idx = first + k < plan.at ? first + k : first + k + plan.skip
            guard idx >= 0, idx < tokens.count else { return nil }
            out.append(tokens[idx])
        }
        return out
    }

    /// Only a verbatim match ending at the current carry counts, never a resume's credit.
    func continuousSource(depth: Int) -> ArraySlice<Int32>? {
        guard let a = lastLongAnchor, a.targetEnd == tokens.count - 1,
            a.length == Self.maximumMatch, depth > 0, depth <= a.targetEnd - a.sourceEnd
        else { return nil }
        if let plan = findSeamJump(tail: a.targetEnd, end: a.sourceEnd, depth: depth),
            let spliced = splicedTokens(first: a.sourceEnd + 1, depth: depth, plan: plan)
        {
            return ArraySlice(spliced)
        }
        return tokens[(a.sourceEnd + 1)...(a.sourceEnd + depth)]
    }

    /// The seam of a repeated passage. When the newest tokens repeat an earlier
    /// stretch verbatim over `matched` tokens at distance `period`, the source
    /// runs into the start of this very copy after `period - matched` more
    /// tokens; what stands there is the copy's own beginning, not passage text
    /// (on both public prompts the copy ends two tokens before that point, to
    /// the token). Returns the `depth` source tokens after the newest verbatim
    /// match of at least `maximumMatch` tokens (the one `proposalWithLength`
    /// takes) when they and `margin` more end before the seam; nil otherwise.
    /// Reads the tokens and the index only: no anchor, resume or counter moves.
    func seamSource(depth: Int, margin: Int) -> ArraySlice<Int32>? {
        guard depth > 0, margin >= 0, quiet == 0 else { return nil }
        let tail = tokens.count - 1
        if let j = jumpedAnchor(tail: tail) {
            let rem = j.ownSeam - j.sourceEnd - 1
            guard rem >= depth, rem - depth >= margin,
                j.sourceEnd + depth < tokens.count
            else { return nil }
            return tokens[(j.sourceEnd + 1)...(j.sourceEnd + depth)]
        }
        guard let seam = seam() else { return nil }
        if let plan = findSeamJump(tail: tail, end: seam.end, depth: depth) {
            let extra = max(0, plan.skip)
            guard seam.left >= extra, seam.left - extra >= depth,
                seam.left - extra - depth >= margin,
                let spliced = splicedTokens(first: seam.end + 1, depth: depth, plan: plan)
            else { return nil }
            return ArraySlice(spliced)
        }
        guard seam.left >= depth, seam.left - depth >= margin else { return nil }
        return tokens[(seam.end + 1)...(seam.end + depth)]
    }

    /// Whether the opening copy window already sees a valid seam jump within `depth` drafts.
    func hasOpeningSeamJump(depth: Int) -> Bool {
        guard Self.seamCrossEnabled, depth > 0, quiet == 0, openingAcceptedEnd == nil,
            let seam = seam(),
            let plan = findSeamJump(tail: tokens.count - 1, end: seam.end, depth: depth)
        else { return false }
        let extra = max(0, plan.skip)
        guard seam.left >= extra, seam.left - extra >= depth else { return false }
        return splicedTokens(first: seam.end + 1, depth: depth, plan: plan) != nil
    }

    /// Un-spliced seam source bypassing `findSeamJump` (used by `settleOpening`
    /// to inspect the nominal source token after a short opening window).
    func rawSeamSource(depth: Int, margin: Int) -> ArraySlice<Int32>? {
        guard depth > 0, margin >= 0, quiet == 0, let seam = seam(),
            seam.left >= depth, seam.left - depth >= margin,
            seam.end + depth < tokens.count
        else { return nil }
        return tokens[(seam.end + 1)...(seam.end + depth)]
    }

    /// Source tokens left before the seam of the copy the newest tokens
    /// continue; negative once past it, nil when no such copy is known.
    func seamRemaining() -> Int? {
        if let j = jumpedAnchor(tail: tokens.count - 1) {
            return j.ownSeam - j.sourceEnd - 1
        }
        return seam()?.left
    }

    /// The seam also counts through a one-token realignment
    /// (`DARKBLOOM_QWEN4_MTP_WIDE_SEAM_REALIGN=0/off`: verbatim matches only).
    /// A repeat often drops, adds or swaps one token where it starts, which
    /// restarts the verbatim match while the copy itself goes on. With at least
    /// `enterMatch` tokens matched since, and a verbatim stretch of at least
    /// `maximumMatch` before the one token, the copy began where that earlier
    /// stretch began.
    static let seamRealign = !off("DARKBLOOM_QWEN4_MTP_WIDE_SEAM_REALIGN")

    private func seam() -> (end: Int, left: Int)? {
        let tail = tokens.count - 1
        guard tail >= Self.maximumMatch,
            let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        // Equal tokens ending at source `e` and target `t`.
        func run(_ e: Int, _ t: Int) -> Int {
            var n = 0
            while n <= e && tokens[e - n] == tokens[t - n] { n += 1 }
            return n
        }
        var examined = 0
        for rawEnd in ends.reversed() {
            let end = Int(rawEnd)
            if end >= tail { continue }
            examined += 1
            if examined > Self.candidates { break }
            let matched = run(end, tail)
            if matched >= Self.maximumMatch { return (end, (tail - end) - matched - 2) }
            guard Self.seamRealign, matched >= Self.enterMatch else { continue }
            var best = 0, left = 0
            for (dt, ds) in [(1, 1), (0, 1), (1, 0)] {
                let t = tail - matched - dt, e = end - matched - ds
                guard e >= 0, t > e else { continue }
                let before = run(e, t)
                if before > best { best = before; left = (t - before + 1) - end - 3 }
            }
            if best >= Self.maximumMatch { return (end, left) }
        }
        return nil
    }

    /// A realigned copy whose match may count from before the break. Target
    /// position `p >= start` corresponds to source position `p - delta`. The
    /// carry applies only once `confirm` tokens from `start` on are committed
    /// (verified by the target) and equal to the source, and only while the
    /// backward match at that alignment still reaches back to `start`; any
    /// later break ends it for good.
    private struct Resume {
        let start: Int
        let delta: Int
        let confirm: Int
        let carry: Int
    }
    private var resume: Resume?
    private var lastResumeStart = Int.min / 2

    /// Pair at once after a confirmed realignment (`resumesCopy`), on by default
    /// (needs `resumeEnabled`). `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_PAIR=0/off`:
    /// the round after it runs a single window, as without it. Read once.
    nonisolated(unsafe) static var resumePairsEnabled: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_REALIGN_PAIR")

    /// The newest tokens continue a confirmed realigned copy: at least
    /// `confirm` committed tokens since the resume, every one equal to the
    /// source. The break before it then no longer holds back the next window
    /// (the one-round cooldown after a dropped window, and `misses` of the
    /// round that broke). Any later break makes this false for good.
    var resumesCopy: Bool {
        guard Self.resumePairsEnabled, let r = resume, r.delta > 0, r.start >= r.delta,
            tokens.count - r.start >= r.confirm
        else { return false }
        for p in r.start ..< tokens.count where tokens[p] != tokens[p - r.delta] { return false }
        return true
    }

    /// `length`, the backward match of the newest token at `tail` against the
    /// source token at `end`, plus the carried pre-break match when this is
    /// the confirmed resumed alignment.
    private func carried(length: Int, end: Int, tail: Int) -> Int {
        guard let r = resume, length < Self.maximumMatch, tail - end == r.delta else {
            return length
        }
        let run = tail + 1 - r.start
        guard run >= r.confirm, length >= run else { return length }
        if Self.generalResumeEnabled, r.start > lastConfirmedResumeStart {
            lastConfirmedResumeStart = r.start
        }
        return min(Self.maximumMatch, length + r.carry)
    }

    private func updateLongAnchor(targetEnd: Int, sourceEnd: Int, length: Int) {
        guard Self.generalResumeEnabled, length >= Self.resumeMinimum else { return }
        if let a = lastLongAnchor,
            targetEnd < a.targetEnd || (targetEnd == a.targetEnd && length <= a.length)
        {
            return
        }
        jumpTarget = nil
        jumpOwnSeam = nil
        pendingJump = nil
        lastLongAnchor = Anchor(targetEnd: targetEnd, sourceEnd: sourceEnd, length: length)
    }

    private func canResumeAgain(start: Int, anchorEnd: Int) -> Bool {
        guard lastConfirmedResumeStart > Int.min / 4 else { return true }
        return start - lastConfirmedResumeStart >= Self.resumeSpacing
            || anchorEnd >= lastConfirmedResumeStart + Self.resumeMinimum
    }

    /// Evaluate whether a raw (un-carried) backward match of `rawLength` tokens
    /// ending at `(tail, end)` resumes the most recent `>= resumeMinimum` verbatim
    /// copy (`lastLongAnchor`) across a short break (multi-token edit, deletion,
    /// missed realignment, or prompt jump). Pure; never mutates `resume`.
    private func anchorResumeCandidate(
        rawLength: Int, end: Int, tail: Int
    ) -> (resume: Resume, rank: (Int, Int, Int))? {
        guard Self.generalResumeEnabled, Self.resumeEnabled,
            rawLength >= 3, rawLength < Self.resumeMinimum,
            let a = lastLongAnchor, a.length >= Self.resumeMinimum
        else { return nil }
        let runStartTarget = tail - rawLength + 1
        let runStartSource = end - rawLength + 1
        let targetGap = runStartTarget - (a.targetEnd + 1)
        guard targetGap >= 0, targetGap <= Self.generalResumeMaxTargetGap else { return nil }
        let delta = tail - end
        guard delta > 0, runStartTarget >= delta else { return nil }
        if let r = resume, r.start == runStartTarget, r.delta == delta { return nil }
        guard canResumeAgain(start: runStartTarget, anchorEnd: a.targetEnd) else { return nil }
        let sourceGap = runStartSource - (a.sourceEnd + 1)
        let tier: Int
        let confirm: Int
        if targetGap <= Self.generalResumeTightTargetGap,
            Self.generalResumeTightSourceRange.contains(sourceGap)
        {
            tier = 0
            confirm = 4
        } else if Self.generalResumeLocalSourceRange.contains(sourceGap) {
            tier = 1
            confirm = 6
        } else {
            tier = 2
            confirm = 7
        }
        let cand = Resume(start: runStartTarget, delta: delta, confirm: confirm, carry: a.length)
        return (cand, (tier, -rawLength, abs(sourceGap)))
    }

    /// Note a realigned proposal (`realignedProposal`): `start` the target
    /// position of its first draft, `source` the source position of it,
    /// `drafts` its length, `before` the match that ended at the break,
    /// `single` whether the break was a one-token edit; `evidence` whether
    /// more than the head's first draft matched the source there.
    private func noteRealigned(
        start: Int, source: Int, drafts: Int, before: Int, single: Bool,
        prefixEnd: Int, hitEnd: Int, back: Int, evidence: Bool
    ) {
        guard Self.resumeEnabled else { return }
        if !Self.generalResumeEnabled {
            if let r = resume, r.start == start, r.delta == start - source { return }
            guard single, before >= Self.resumeMinimum,
                start - lastResumeStart >= Self.resumeSpacing
            else {
                // A break too close to the last resume, or not a clean one-token
                // edit: no carry, and the last resume (if any) is over.
                resume = nil
                return
            }
            resume = Resume(start: start, delta: start - source, confirm: drafts, carry: before)
            lastResumeStart = start
            return
        }
        let runStart = single ? start : start - back
        let delta = start - source
        if let r = resume, r.start == runStart, r.delta == delta { return }
        guard before >= Self.resumeMinimum, delta > 0, runStart >= delta,
            canResumeAgain(start: runStart, anchorEnd: prefixEnd)
        else {
            // A one-token shift on the confirmed source can earn one narrow match.
            // Require fresh committed evidence; never chain these smaller credits.
            if Self.nearbyResumeEnabled, single, evidence, start == prefixEnd + 2,
                before >= Self.enterMatch, before < Self.resumeMinimum,
                let prior = resume, prior.carry >= Self.resumeMinimum,
                prior.start == lastConfirmedResumeStart,
                prefixEnd - prior.start + 1 >= Self.enterMatch,
                prefixEnd - hitEnd == prior.delta, abs(delta - prior.delta) == 1,
                delta > 0, start >= delta
            {
                resume = Resume(
                    start: start, delta: delta, confirm: max(3, drafts), carry: Self.enterMatch)
            } else {
                resume = nil
            }
            return
        }
        var confirm: Int
        var tight = single
        if single {
            confirm = drafts
        } else {
            let targetGap = runStart - (prefixEnd + 1)
            let sourceGap = (source - back) - (hitEnd + 1)
            if targetGap >= 0, targetGap <= Self.generalResumeTightTargetGap,
                Self.generalResumeTightSourceRange.contains(sourceGap)
            {
                confirm = max(4, drafts + back)
                tight = true
            } else {
                confirm = 6
            }
        }
        if Self.realignLongEnabled, tight, before >= Self.realignLongMinMatch,
            evidence || !Self.realignLongNeedsEvidence
        {
            confirm = 0
        }
        resume = Resume(start: runStart, delta: delta, confirm: confirm, carry: before)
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
            if Self.generalResumeEnabled, let a = lastLongAnchor, end == a.targetEnd + 1 {
                let nextSource = a.sourceEnd + 1
                if Self.seamCrossEnabled, a.length == Self.maximumMatch,
                    let stop = openingAcceptedEnd, end < stop,
                    let pj = pendingJump, end == pj.targetPos, nextSource == pj.expectedSource
                {
                    let jumped = nextSource + pj.skip
                    pendingJump = nil
                    if jumped >= 0, jumped < end, tokens[jumped] == token {
                        lastLongAnchor = Anchor(
                            targetEnd: end, sourceEnd: jumped, length: Self.maximumMatch)
                        jumpTarget = end
                        jumpOwnSeam = pj.ownSeam
                    } else if nextSource < end, tokens[nextSource] == token {
                        lastLongAnchor = Anchor(
                            targetEnd: end, sourceEnd: nextSource,
                            length: min(Self.maximumMatch, a.length + 1))
                    }
                } else if nextSource < end, tokens[nextSource] == token {
                    lastLongAnchor = Anchor(
                        targetEnd: end, sourceEnd: nextSource,
                        length: min(Self.maximumMatch, a.length + 1))
                } else if Self.seamCrossEnabled, a.length == Self.maximumMatch,
                    let plan = findSeamJump(
                        tail: a.targetEnd, end: a.sourceEnd, depth: 1, forRecord: true),
                    plan.at == nextSource
                {
                    let jumped = nextSource + plan.skip
                    if jumped >= 0, jumped < end, tokens[jumped] == token {
                        lastLongAnchor = Anchor(
                            targetEnd: end, sourceEnd: jumped, length: Self.maximumMatch)
                        jumpTarget = end
                        jumpOwnSeam = plan.ownSeam
                    }
                }
            }
        }
    }

    private func truncate(to length: Int) {
        tokens.removeSubrange(length...)
        resume = nil
        lastLongAnchor = nil
        jumpTarget = nil
        jumpOwnSeam = nil
        openingAcceptedEnd = nil
        pendingJump = nil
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
    /// `consult`, when given, reads the head's first draft even where the
    /// fold skipped it (after a full long copy), at the cost of a host wait; it
    /// is called only when a realigned copy is possible, never twice per round.
    func proposeRound(
        limit: Int, head: (() -> (token: Int, probability: Float)?)?,
        consult: (() -> (token: Int, probability: Float)?)? = nil
    ) -> (drafts: [Int], short: Bool, tiny: Bool) {
        let base = proposeBase(limit: limit, head: head)
        if !base.drafts.isEmpty || quiet > 0 { return base }
        guard Self.realignEnabled, let consult else { return base }
        let drafts = realignedProposal(limit: limit, consult: consult)
        if drafts.isEmpty { return base }
        // A tight realignment (`realignLongEnabled`): a full window, as a long copy.
        if Self.realignLongEnabled, Self.generalResumeEnabled, drafts.count >= limit,
            let r = resume, r.confirm == 0, r.start <= tokens.count
        {
            return (drafts, false, false)
        }
        return (drafts, true, true)
    }

    private func proposeBase(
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

    /// Copy after a break. A long match (`enterMatch` tokens) that ended up to
    /// `realignLookback` tokens ago and was followed by a different token
    /// (an edit: substitution, insertion or deletion) usually resumes a few
    /// source positions on. The nominal resume point is the one a one-token
    /// substitution gives; the head's first draft picks the source position
    /// within `realignWindow` of it that holds the same token (most tokens
    /// since the break matched, then the source token before it equal to the
    /// replaced one, then nearest), and the tokens after it are the drafts. The
    /// head must be at least `tinyConfidence` sure, so a round copies only
    /// where the head and a long earlier match agree on the first token.
    /// Pure given `consult`'s answer; never pauses a source.
    private func realignedProposal(
        limit: Int, consult: () -> (token: Int, probability: Float)?
    ) -> [Int] {
        guard limit >= Self.minimumCopy, tokens.count > Self.enterMatch + 3 else { return [] }
        let tail = tokens.count - 1
        var found: (since: Int, end: Int, replaced: Int32, length: Int)?
        for since in 0 ... Self.realignLookback {
            let prefixEnd = tail - since - 1
            guard prefixEnd >= Self.enterMatch + 2 else { break }
            let replaced = tokens[tail - since]
            guard
                let ends = index[
                    Self.key(tokens[prefixEnd - 2], tokens[prefixEnd - 1], tokens[prefixEnd])]
            else { continue }
            var bestEnd = -1
            var bestLength = 0
            var examined = 0
            for rawEnd in ends.reversed() {
                let end = Int(rawEnd)
                if end >= prefixEnd { continue }
                examined += 1
                if examined > Self.candidates { break }
                var length = 3
                let cap = min(Self.maximumMatch, end + 1)
                while length < cap && tokens[end - length] == tokens[prefixEnd - length] {
                    length += 1
                }
                if length >= Self.enterMatch, tokens[end + 1] != replaced, length > bestLength {
                    bestEnd = end
                    bestLength = length
                }
            }
            if bestEnd >= 0 {
                found = (since, bestEnd, replaced, bestLength)
                break
            }
        }
        guard let hit = found else { return [] }
        let nominal = hit.end + 2 + hit.since
        let low = max(1, nominal - Self.realignWindow)
        let high = min(tokens.count - 2, nominal + Self.realignWindow, tail - 1)
        guard low <= high else { return [] }
        if let uniqueStart = uniqueRealignStartWithoutConsult(
            hit: hit, limit: limit, low: low, high: high, tail: tail)
        {
            let last = min(tokens.count, uniqueStart + limit)
            guard last - uniqueStart >= Self.minimumCopy else { return [] }
            noteRealigned(
                start: tokens.count, source: uniqueStart, drafts: last - uniqueStart,
                before: hit.length,
                single: abs(uniqueStart - nominal) <= 1,
                prefixEnd: tail - 1, hitEnd: hit.end, back: 0,
                evidence: true)
            return tokens[uniqueStart ..< last].map(Int.init)
        }
        guard let head = consult(), head.probability >= Self.tinyConfidence,
            let headToken = Int32(exactly: head.token)
        else { return [] }
        var bestStart = -1
        var bestKey = (0, 0, 0)
        var bestBack = 0
        for q in low ... high where tokens[q] == headToken {
            var back = 0
            while back < hit.since && q - 1 - back >= 0 && tokens[tail - back] == tokens[q - 1 - back] {
                back += 1
            }
            let fits = q - 1 - hit.since >= 0 && tokens[q - 1 - hit.since] == hit.replaced
            let key = (-back, fits ? 0 : 1, abs(q - nominal))
            if bestStart < 0 || key < bestKey {
                bestStart = q
                bestKey = key
                bestBack = back
            }
        }
        guard bestStart >= 0 else { return [] }
        let last = min(tokens.count, bestStart + limit)
        guard last - bestStart >= Self.minimumCopy else { return [] }
        // One-token substitution, insertion or deletion: the source resumes
        // within one position of the nominal point, and every token since the
        // break (after the edited one) already follows it.
        let hasEvidence = Self.realignLongContiguousEvidence
            ? (bestBack >= 1 || (hit.since == 0 && bestKey.1 == 0))
            : (bestKey.1 == 0 || bestBack >= 1)
        noteRealigned(
            start: tokens.count, source: bestStart, drafts: last - bestStart,
            before: hit.length,
            single: abs(bestStart - nominal) <= 1 && bestBack == hit.since,
            prefixEnd: tail - hit.since - 1, hitEnd: hit.end, back: bestBack,
            evidence: hasEvidence)
        return tokens[bestStart ..< last].map(Int.init)
    }

    /// Separate helper for wide post-break realignment (`limit >= resumeMinimum`):
    /// when a full-length (`maximumMatch`) verbatim copy broke on the newest committed
    /// token (`hit.since == 0`), check whether `hit.replaced` occurs at `tokens[q - 1]`
    /// for a unique `q` across the entire `low ... high` window with a tight `sourceGap`
    /// and a full `limit`-token suffix. When unique, `consultedHead()` is bypassed with
    /// zero GPU/host-wait cost; otherwise returns `nil` and falls back to `consult()`.
    private func uniqueRealignStartWithoutConsult(
        hit: (since: Int, end: Int, replaced: Int32, length: Int),
        limit: Int, low: Int, high: Int, tail: Int
    ) -> Int? {
        guard Self.realignUniqueBypassEnabled, Self.realignLongEnabled, Self.generalResumeEnabled,
            limit >= Self.resumeMinimum, hit.since == 0,
            hit.length >= max(Self.maximumMatch, Self.realignLongMinMatch),
            canResumeAgain(start: tokens.count, anchorEnd: tail - 1)
        else { return nil }
        var match = -1
        for q in low ... high where tokens[q - 1] == hit.replaced {
            if match >= 0 { return nil }
            match = q
        }
        guard match >= 0 else { return nil }
        let sourceGap = match - (hit.end + 1)
        guard Self.generalResumeTightSourceRange.contains(sourceGap),
            tokens.count - match >= limit
        else { return nil }
        return match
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
        var bestEnd = -1
        var bestLength = 0
        var bestAnchor: (resume: Resume, rank: (Int, Int, Int), end: Int, raw: Int)?
        if let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])] {
            var examined = 0
            for rawEnd in ends.reversed() {
                let end = Int(rawEnd)
                if end >= tail { continue }
                examined += 1
                if examined > Self.candidates { break }
                var raw = 3
                let cap = min(Self.maximumMatch, end + 1)
                while raw < cap && tokens[end - raw] == tokens[tail - raw] {
                    raw += 1
                }
                if raw >= Self.resumeMinimum {
                    updateLongAnchor(targetEnd: tail, sourceEnd: end, length: raw)
                } else if let cand = anchorResumeCandidate(rawLength: raw, end: end, tail: tail) {
                    if bestAnchor == nil || cand.rank < bestAnchor!.rank {
                        bestAnchor = (cand.resume, cand.rank, end, raw)
                    }
                }
                let length = carried(length: raw, end: end, tail: tail)
                if length > bestLength {
                    bestEnd = end
                    bestLength = length
                    if length == Self.maximumMatch { break }
                }
            }
        }
        if bestLength < Self.resumeMinimum, let cand = bestAnchor {
            resume = cand.resume
            let length = carried(length: cand.raw, end: cand.end, tail: tail)
            if length > bestLength {
                bestEnd = cand.end
                bestLength = length
            }
        }
        if bestLength < Self.maximumMatch, let j = jumpedAnchor(tail: tail) {
            bestEnd = j.sourceEnd
            bestLength = Self.maximumMatch
        }
        guard bestLength >= enter else { return ([], 0) }
        let first = bestEnd + 1
        if bestLength == Self.maximumMatch,
            let plan = findSeamJump(tail: tail, end: bestEnd, depth: limit),
            let spliced = splicedTokens(first: first, depth: limit, plan: plan),
            spliced.count >= Self.minimumCopy
        {
            if openingAcceptedEnd == nil {
                pendingJump = (
                    targetPos: tail + 1 + (plan.at - first),
                    expectedSource: plan.at,
                    skip: plan.skip,
                    ownSeam: plan.ownSeam)
            }
            return (spliced.map(Int.init), bestLength)
        }
        if openingAcceptedEnd == nil { pendingJump = nil }
        let last = min(tokens.count, first + limit)
        guard last - first >= Self.minimumCopy else { return ([], 0) }
        return (tokens[first ..< last].map(Int.init), bestLength)
    }

    /// Predict the next verify window `[bonus, d_0, ..., d_{depth-1}]` (length
    /// `1 + depth`) when the newest committed tokens have a high-confidence
    /// long match (`>= minimumMatch`, default `enterMatch = 12`), proposals are
    /// neither paused nor recovering from a recent long-copy miss (unless the
    /// copy was found again and confirmed since, `resumesCopy`), the current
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
        guard ahead >= 1, quiet == 0, misses == 0 || resumesCopy, depth >= Self.minimumCopy,
            currentDrafts.count >= depth,
            tokens.count > minimumMatch
        else { return nil }
        let tail = tokens.count - 1
        guard tail >= 2 else { return nil }
        var bestEnd = -1
        var bestLength = 0
        if let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])] {
            var examined = 0
            for rawEnd in ends.reversed() {
                let end = Int(rawEnd)
                if end >= tail { continue }
                examined += 1
                if examined > Self.candidates { break }
                var raw = 3
                let cap = min(Self.maximumMatch, end + 1)
                while raw < cap && tokens[end - raw] == tokens[tail - raw] {
                    raw += 1
                }
                if raw >= Self.resumeMinimum {
                    updateLongAnchor(targetEnd: tail, sourceEnd: end, length: raw)
                }
                let length = carried(length: raw, end: end, tail: tail)
                if length > bestLength {
                    bestEnd = end
                    bestLength = length
                    if length == Self.maximumMatch { break }
                }
            }
        }
        // A tight realignment has no 3-gram at its alignment yet: use the resume's.
        if bestLength < minimumMatch, Self.realignLongEnabled, Self.generalResumeEnabled,
            let r = resume, r.confirm == 0, r.delta > 0, r.start >= r.delta, tail >= r.delta,
            (r.start ..< tokens.count).allSatisfy({ tokens[$0] == tokens[$0 - r.delta] })
        {
            bestEnd = tail - r.delta
            bestLength = min(Self.maximumMatch, r.carry + tokens.count - r.start)
        }
        if bestLength < Self.maximumMatch, let j = jumpedAnchor(tail: tail) {
            bestEnd = j.sourceEnd
            bestLength = Self.maximumMatch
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

    /// Look ahead along an uninterrupted source without advancing the index,
    /// realignment anchor, or a pause counter. From the current carry we need
    /// seven further pair inputs and a whole 32-row verification window.
    func hasWideContinuation(
        after drafts: [Int], stopTokens: Set<Int>, allowResumed: Bool = false
    ) -> Bool {
        let tail = tokens.count - 1
        guard drafts.count == 3, tail >= Self.enterMatch - 1, !isPaused,
            let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return false }
        for rawEnd in ends.reversed().prefix(Self.candidates + 1) {
            let end = Int(rawEnd)
            guard end >= Self.enterMatch - 1, tail - end >= 39,
                (3 ..< Self.enterMatch).allSatisfy({ tokens[end - $0] == tokens[tail - $0] }),
                drafts.indices.allSatisfy({ Int(tokens[end + 1 + $0]) == drafts[$0] })
            else { continue }
            return stopTokens.isEmpty || !tokens[(end + 1)...(end + 39)].contains {
                stopTokens.contains(Int($0))
            }
        }
        if allowResumed, Self.resumeEnabled, let r = resume, r.delta >= 39,
            r.start >= r.delta, tail >= r.delta
        {
            let run = tail + 1 - r.start
            let end = tail - r.delta
            if run >= max(3, r.confirm),
                (r.start ... tail).allSatisfy({ tokens[$0] == tokens[$0 - r.delta] }),
                drafts.indices.allSatisfy({ Int(tokens[end + 1 + $0]) == drafts[$0] })
            {
                return stopTokens.isEmpty || !tokens[(end + 1)...(end + 39)].contains {
                    stopTokens.contains(Int($0))
                }
            }
        }
        return false
    }

    /// The `width` source tokens after `drafts` (the next round's carry and
    /// drafts), all committed already. Moves no index, anchor or counter.
    func wideContinuation(after drafts: [Int], width: Int) -> [Int]? {
        let tail = tokens.count - 1
        let depth = drafts.count
        guard width > Self.enterMatch, depth > 0, tail >= Self.enterMatch - 1,
            !isPaused, let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        for rawEnd in ends.reversed().prefix(Self.candidates + 1) {
            let end = Int(rawEnd)
            guard end >= Self.enterMatch - 1, tail - end >= depth + width,
                (3 ..< Self.enterMatch).allSatisfy({ tokens[end - $0] == tokens[tail - $0] }),
                drafts.indices.allSatisfy({ Int(tokens[end + 1 + $0]) == drafts[$0] })
            else { continue }
            return tokens[(end + 1 + depth) ..< (end + 1 + depth + width)].map(Int.init)
        }
        return nil
    }

    /// A proposal was skipped because proposals are paused.
    func notePausedProposal() {
        if quiet > 0 { quiet -= 1 }
    }

    /// Outcome of a round that drafted a copy: `accepted` of its drafts.
    func observe(accepted: Int, short: Bool = false) {
        if openingAcceptedEnd == nil {
            openingAcceptedEnd = tokens.count + accepted
        }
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
