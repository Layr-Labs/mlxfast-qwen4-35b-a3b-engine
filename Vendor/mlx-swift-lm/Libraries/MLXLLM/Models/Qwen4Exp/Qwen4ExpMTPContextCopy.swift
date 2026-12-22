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
    static let localResume = !off("DARKBLOOM_QWEN4_MTP_LOCAL_RESUME")
    private var lastConfirmedResumeStart = Int.min / 2

    static let repeatEditExt = !off("DARKBLOOM_QWEN4_MTP_REPEAT_EDIT_EXT")

    /// Infer a repeated deletion only from the prefix already committed
    /// in this request. Two separated omissions of the very same sequence
    /// must be bracketed by verbatim matches. No token is committed here.
    func repeatedOmission(depth: Int, margin: Int) -> [Int]? {
        let tail = tokens.count - 1
        guard depth > 0, margin >= 0, quiet == 0, tail >= Self.maximumMatch,
            let span = seam(), span.left >= depth + margin,
            let hits = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])],
            hits.count <= Self.candidates
        else { return nil }
        var source = span.end + 1, destination = tail + 1
        let start = source
        while source > 0 && tokens[source - 1] == tokens[destination - 1] {
            source -= 1
            destination -= 1
        }
        let run = start - source
        let side = 8
        guard run >= Self.maximumMatch, source >= 2 * (side + 2) else { return nil }
        // Reject a second plausible source, even with identical short context.
        for h in hits {
            let q = Int(h)
            if q == span.end || q >= tail || q + 1 < Self.maximumMatch { continue }
            if tokens[(q + 1 - Self.maximumMatch)...q].elementsEqual(tokens[(tail + 1 - Self.maximumMatch)...tail]) { return nil }
        }
        let minD = Self.repeatEditExt ? 1 : 2
        var distance = 0
        for d in minD ... min(16, source - side) {
            guard tokens[(source - d - side)..<(source - d)].elementsEqual(tokens[(destination - side)..<destination]) else { continue }
            if distance != 0 { return nil }
            distance = d
        }
        guard distance > 0 else { return nil }
        let mark = tokens[(source - distance)..<source]
        // Reject a self-overlap and a marker kept intact in the matched run.
        for n in 1 ..< distance where mark.prefix(n).elementsEqual(mark.suffix(n)) {
            if n > 1 { return nil }
        }
        func begins(_ i: Int) -> Bool {
            tokens[i] == mark.first && tokens[i..<(i + distance)].elementsEqual(mark)
        }
        var left = source - distance, right = destination
        while left > 0 && tokens[left - 1] == tokens[right - 1] {
            left -= 1
            right -= 1
        }
        guard left >= distance + side, begins(left - distance),
            tokens[(left - distance - side)..<(left - distance)].elementsEqual(tokens[(right - side)..<right])
        else { return nil }
        // Neither of the two intervening exact runs may contain a
        // counterexample. The old source ends before the repeated text.
        for i in left ..< source - distance where begins(i) { return nil }
        for i in source ..< start where begins(i) { return nil }
        let limit = min(span.end + 1 + span.left - margin, right - side - margin)
        guard limit - start >= depth + distance else { return nil }
        var cursor = start
        var out = [Int]()
        out.reserveCapacity(depth)
        var skipped = 0
        var lastEditOut = -side
        while out.count < depth {
            guard cursor < limit else { return nil }
            if cursor <= limit - distance, begins(cursor) {
                if !Self.repeatEditExt {
                    guard skipped == 0, out.count >= side, out.count + side <= depth else { return nil }
                } else {
                    guard out.count >= side, out.count - lastEditOut >= side, out.count + side <= depth else { return nil }
                }
                skipped += 1
                lastEditOut = out.count
                cursor += distance
            } else {
                out.append(Int(tokens[cursor]))
                cursor += 1
            }
        }
        return skipped > 0 ? out : nil
    }

    /// Infer a repeated fixed substitution (`oldMark -> newMark`, lengths 1..12)
    /// strictly from the prefix already committed in this request: two separated
    /// identical replacements each bracketed by `side = 8` exact matches, with zero
    /// intact `oldMark` counterexamples in the intervening runs. Target verifies all drafts.
    func repeatedSubstitution(depth: Int, margin: Int) -> [Int]? {
        guard Self.repeatEditExt else { return nil }
        let tail = tokens.count - 1
        guard depth > 0, margin >= 0, quiet == 0, tail >= Self.maximumMatch,
            let span = seam(), span.left >= depth + margin,
            let hits = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])],
            hits.count <= Self.candidates
        else { return nil }
        var source = span.end + 1, destination = tail + 1
        let start = source
        while source > 0 && tokens[source - 1] == tokens[destination - 1] {
            source -= 1
            destination -= 1
        }
        let run = start - source
        let side = 8
        guard run >= Self.maximumMatch, source >= 2 * (side + 2), destination >= 2 * (side + 2) else { return nil }
        for h in hits {
            let q = Int(h)
            if q == span.end || q >= tail || q + 1 < Self.maximumMatch { continue }
            if tokens[(q + 1 - Self.maximumMatch)...q].elementsEqual(tokens[(tail + 1 - Self.maximumMatch)...tail]) { return nil }
        }
        var oldLen = 0, newLen = 0
        for dOld in 1 ... min(12, source - side) {
            for dNew in 1 ... min(12, destination - side) {
                guard tokens[(source - dOld - side)..<(source - dOld)].elementsEqual(tokens[(destination - dNew - side)..<(destination - dNew)]) else { continue }
                if tokens[(source - dOld)..<source].elementsEqual(tokens[(destination - dNew)..<destination]) { continue }
                if oldLen != 0 { return nil }
                oldLen = dOld
                newLen = dNew
            }
        }
        guard oldLen > 0, newLen > 0 else { return nil }
        let oldMark = tokens[(source - oldLen)..<source]
        let newMark = tokens[(destination - newLen)..<destination]
        for n in 1 ..< oldLen where oldMark.prefix(n).elementsEqual(oldMark.suffix(n)) {
            if n > 1 { return nil }
        }
        func beginsOld(_ i: Int) -> Bool {
            tokens[i] == oldMark.first && tokens[i..<(i + oldLen)].elementsEqual(oldMark)
        }
        func beginsNew(_ i: Int) -> Bool {
            tokens[i] == newMark.first && tokens[i..<(i + newLen)].elementsEqual(newMark)
        }
        var left = source - oldLen, right = destination - newLen
        while left > 0 && right > 0 && tokens[left - 1] == tokens[right - 1] {
            left -= 1
            right -= 1
        }
        guard left >= oldLen + side, right >= newLen + side,
            beginsOld(left - oldLen), beginsNew(right - newLen),
            tokens[(left - oldLen - side)..<(left - oldLen)].elementsEqual(tokens[(right - newLen - side)..<(right - newLen)])
        else { return nil }
        for i in left ..< source - oldLen where beginsOld(i) { return nil }
        for i in source ..< start where beginsOld(i) { return nil }
        let limit = min(span.end + 1 + span.left - margin, right - newLen - side - margin)
        guard limit > start + oldLen else { return nil }
        var cursor = start
        var out = [Int]()
        out.reserveCapacity(depth)
        var replaced = 0
        var lastEditOut = -side
        while out.count < depth {
            guard cursor < limit else { return nil }
            if cursor <= limit - oldLen, beginsOld(cursor) {
                guard out.count >= side, out.count - lastEditOut >= side, out.count + newLen + side <= depth else { return nil }
                for tok in newMark { out.append(Int(tok)) }
                replaced += 1
                lastEditOut = out.count
                cursor += oldLen
            } else {
                out.append(Int(tokens[cursor]))
                cursor += 1
            }
        }
        return replaced > 0 ? out : nil
    }

    func repeatedEdit(depth: Int, margin: Int) -> [Int]? {
        repeatedOmission(depth: depth, margin: margin) ?? repeatedSubstitution(depth: depth, margin: margin)
    }

    /// After a long verbatim copy, an edit can skip a short run in
    /// the source. Require one match for the actual new carry within
    /// the existing realignment window and an unambiguous source.
    /// Do not extend the span past the beginning of the repeat. Never enter the
    /// current copy or inspect anything beyond committed host history.
    /// This is a proposal only. Do not change the normal resume state.
    func continuationAfterOmission(depth: Int, margin: Int) -> [Int]? {
        guard quiet == 0, depth >= Self.minimumCopy, margin >= 0,
            Self.resumeEnabled, Self.generalResumeEnabled, Self.realignEnabled,
            Self.realignLongEnabled,
            let anchor = lastLongAnchor, anchor.length == Self.maximumMatch,
            anchor.targetEnd == tokens.count - 2, anchor.sourceEnd >= Self.maximumMatch - 1
        else { return nil }
        let tail = tokens.count - 1
        let first = anchor.sourceEnd + 1
        let last = min(first + Self.realignWindow, tail - 1)
        let token = tokens[tail]
        guard first < last, tokens[first] != token,
            let at = tokens[(first + 1)...last].firstIndex(of: token),
            !tokens[(at + 1)..<(last + 1)].contains(token)
        else { return nil }
        // A token elsewhere in the document only competes if the ordinary
        // realignment can reach it. Check both directions from the mismatch.
        if Self.localResume {
            let low = max(0, first - Self.realignWindow)
            guard !tokens[low..<first].contains(token) else { return nil }
        } else if tokens[..<at].contains(token) || tokens[(last + 1)..<tail].contains(token) {
            return nil
        }
        var source = anchor.sourceEnd
        var target = anchor.targetEnd
        while source >= 0, tokens[source] == tokens[target] {
            source -= 1
            target -= 1
        }
        let matched = anchor.targetEnd - target
        guard matched >= Self.maximumMatch, matched >= Self.realignLongMinMatch,
            depth <= target - at - 2 - margin
        else { return nil }
        return tokens[(at + 1)...(at + depth)].map(Int.init)
    }

    /// Only a verbatim match ending at the current carry counts, never a resume's credit.
    func continuousSource(depth: Int) -> ArraySlice<Int32>? {
        guard let a = lastLongAnchor, a.targetEnd == tokens.count - 1,
            a.length == Self.maximumMatch, depth > 0, depth <= a.targetEnd - a.sourceEnd
        else { return nil }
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
    /// A fallback only for the first opening. Do not extend past the
    /// beginning of the repeat. Disagreeing raw matches are ambiguous.
    func unambiguousOpening(
        minLength: Int, lookahead: Int, margin: Int, requiredRun: Int = 0, prefixRun: Int? = nil, prospective: Bool = false
    ) -> ArraySlice<Int32>? {
        let tail = tokens.count - 1
        guard quiet == 0, minLength >= Self.enterMatch, tail >= minLength, lookahead > 0,
            margin >= 0, let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        var selected: ArraySlice<Int32>?
        var seen = 0
        for raw in ends.reversed() {
            let end = Int(raw)
            if end >= tail { continue }
            seen += 1
            if seen > Self.candidates { return nil }
            var length = 3
            while end >= length && tokens[end - length] == tokens[tail - length] { length += 1 }
            guard length >= minLength else { continue }
            // Only shorten the evidence requirement for a verbatim match to
            // the entire prefix (allow for a single beginning-of-sequence token).
            // Every alternative must independently meet its requirement.
            let atStart = end + 1 - length <= 1
            let need = atStart ? min(requiredRun, prefixRun ?? requiredRun) : requiredRun
            guard length >= need, (tail - end) - length - 2 >= lookahead + margin else {
                return nil
            }
            if !prospective, length < requiredRun {
                guard let prior = unambiguousOpeningPreCarry(
                    minLength: max(Self.enterMatch, minLength - 1), lookahead: lookahead + 1,
                    margin: margin, requiredRun: max(1, requiredRun - 1),
                    prefixRun: max(1, need - 1), withoutLast: true),
                    prior.startIndex == end else { return nil }
            }
            let next = tokens[(end + 1)...(end + lookahead)]
            if let selected, !selected.elementsEqual(next) { return nil }
            selected = next
        }
        // A common start in repeated rows is weak evidence for extending.
        guard let selected, selected.count >= 6 else { return nil }
        let start = selected.startIndex
        let key = Self.key(tokens[start], tokens[start + 1], tokens[start + 2])
        if let matches = index[key], matches.count >= 3 {
            if matches.count > Self.candidates { return nil }
            var occurrences = 0
            for raw in matches {
                let end = Int(raw)
                guard end + 3 < tokens.count else { continue }
                if tokens[end + 1] == tokens[start + 3],
                    tokens[end + 2] == tokens[start + 4], tokens[end + 3] == tokens[start + 5]
                {
                    occurrences += 1
                    if occurrences >= 3 { return nil }
                }
            }
        }
        return selected
    }

    /// The `width` tokens of the wide window after an opening whose `drafts`
    /// all held and whose bonus was `bonus`: that bonus and what follows it.
    /// As `unambiguousOpening`, over the long sources (`minLength`) that
    /// continue with `drafts` and `bonus` (a source the bonus rules out is
    /// none): nil unless all of them agree on the window and have room for it.
    func openingWindow(
        drafts: [Int], bonus: Int, width: Int, minLength: Int, margin: Int
    ) -> [Int]? {
        let tail = tokens.count - 1
        let depth = drafts.count
        let lookahead = depth + width
        guard quiet == 0, minLength >= Self.enterMatch, tail >= minLength, width > 0, margin >= 0,
            let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        var selected: ArraySlice<Int32>?
        var seen = 0
        for raw in ends.reversed() {
            let end = Int(raw)
            if end >= tail { continue }
            seen += 1
            if seen > Self.candidates { return nil }
            var length = 3
            while end >= length && tokens[end - length] == tokens[tail - length] { length += 1 }
            guard length >= minLength else { continue }
            // A source the drafts or the bonus rule out is not a candidate.
            guard end + 1 + depth <= tail,
                drafts.indices.allSatisfy({ Int(tokens[end + 1 + $0]) == drafts[$0] }),
                Int(tokens[end + 1 + depth]) == bonus
            else { continue }
            guard (tail - end) - length - 2 >= lookahead + margin else { return nil }
            let next = tokens[(end + 1)...(end + lookahead)]
            if let selected, !selected.elementsEqual(next) { return nil }
            selected = next
        }
        // As `unambiguousOpening`: a common start in repeated rows is weak evidence.
        guard let selected, selected.count == lookahead, lookahead >= 6 else { return nil }
        let start = selected.startIndex
        let key = Self.key(tokens[start], tokens[start + 1], tokens[start + 2])
        if let matches = index[key], matches.count >= 3 {
            if matches.count > Self.candidates { return nil }
            var occurrences = 0
            for raw in matches {
                let end = Int(raw)
                guard end + 3 < tokens.count else { continue }
                if tokens[end + 1] == tokens[start + 3],
                    tokens[end + 2] == tokens[start + 4], tokens[end + 3] == tokens[start + 5]
                {
                    occurrences += 1
                    if occurrences >= 3 { return nil }
                }
            }
        }
        return selected.dropFirst(depth).map(Int.init)
    }

    /// The windows `openingWindow` may be asked for once the bonus is known, before it is: for each bonus that a long source which
    /// continues with `drafts` names, the newest such source's `width` tokens from that bonus on, as the planner takes them.
    /// Newest first, at most `most`.
    func openingWindows(drafts: [Int], width: Int, minLength: Int, margin: Int, most: Int) -> [[Int]] {
        let tail = tokens.count - 1
        let depth = drafts.count
        let lookahead = depth + width
        guard quiet == 0, minLength >= Self.enterMatch, tail >= minLength, width > 0, margin >= 0, depth >= 6,
            let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return [] }
        // As `openingWindow`: a common start in repeated rows is weak evidence.
        if startsOften(drafts) { return [] }
        var windows = [[Int]](), seen = 0, bonuses = Set<Int32>()
        for raw in ends.reversed() where Int(raw) < tail {
            let end = Int(raw)
            seen += 1
            if seen > Self.candidates || windows.count == most { break }
            var length = 3
            while end >= length && tokens[end - length] == tokens[tail - length] { length += 1 }
            guard length >= minLength, end + 1 + depth <= tail,
                drafts.indices.allSatisfy({ Int(tokens[end + 1 + $0]) == drafts[$0] }),
                bonuses.insert(tokens[end + 1 + depth]).inserted,
                (tail - end) - length - 2 >= lookahead + margin
            else { continue }
            windows.append(tokens[(end + 1 + depth) ... (end + lookahead)].map(Int.init))
        }
        return windows
    }

    /// Whether three or more earlier stretches begin as `drafts` does.
    private func startsOften(_ drafts: [Int]) -> Bool {
        guard drafts.count >= 6,
            let matches = index[Self.key(Int32(drafts[0]), Int32(drafts[1]), Int32(drafts[2]))], matches.count >= 3
        else { return false }
        return matches.count > Self.candidates || matches.lazy.map(Int.init).filter { end in
            end + 3 < self.tokens.count && (1 ... 3).allSatisfy { Int(self.tokens[end + $0]) == drafts[2 + $0] }
        }.count >= 3
    }

    /// Every window of `width` tokens the planner can go on with behind an opening whose `drafts` all hold, one for each bonus that
    /// leads to one. With the bonus as its only new token `wideCopySpan` takes a source in three ways, each fixed by that token:
    /// the longest match that ends with it (`proposalWithLength`, from `enterMatch` tokens on; a bonus the copy's own source has next
    /// is the plain case), a run of one to eight source tokens left out before it (`continuationAfterOmission`, which `omissionFirst`
    /// puts before the match), and a tight realignment that finds it just before the resume point (`realignedProposal`; only there the
    /// head has a say too). A bonus in none of them opens no wide round. At most `most`, the likelier ones first.
    func windowsBehindOpening(drafts: [Int], width: Int, margin: Int, most: Int, omissionFirst: Bool) -> [[Int]] {
        let known = tokens.count, bonusAt = known + drafts.count
        guard quiet == 0, drafts.count >= Self.enterMatch, width > drafts.count, known > Self.maximumMatch, !startsOften(drafts)
        else { return [] }
        let held = drafts.suffix(3).map { Int32($0) }
        guard let ends = index[Self.key(held[0], held[1], held[2])] else { return [] }
        func token(_ i: Int) -> Int32 { i < known ? tokens[i] : Int32(drafts[i - known]) }
        // Matches that end with the last draft, newest first. The longest one is the copy's own.
        var matches = [(end: Int, length: Int)]()
        for raw in ends.reversed().prefix(4 * Self.candidates) where Int(raw) + 1 < known {
            var length = 3
            let end = Int(raw)
            while length < Self.maximumMatch, end >= length, tokens[end - length] == token(bonusAt - 1 - length) { length += 1 }
            matches.append((end, length))
        }
        guard let longest = matches.map(\.length).max(), longest >= Self.resumeMinimum,
            let own = matches.first(where: { $0.length == longest })?.end
        else { return [] }
        var starts = [Int](), seen = Set<Int32>()
        func add(_ start: Int) {
            guard start >= 0, start + width <= bonusAt, seen.insert(token(start)).inserted else { return }
            starts.append(start)
        }
        let next = own + 1
        add(next)
        // As `continuationAfterOmission`: the bonus once within the realignment window and not in the one before it.
        if omissionFirst, longest == Self.maximumMatch, Self.resumeEnabled, Self.generalResumeEnabled, Self.realignEnabled,
            Self.realignLongEnabled
        {
            var run = longest
            while own >= run, tokens[own - run] == token(bonusAt - 1 - run) { run += 1 }
            let last = min(next + Self.realignWindow, bonusAt - 1)
            let before = (max(0, next - Self.realignWindow) ... next).map(token)
            let ahead = next < last ? ((next + 1) ... last).map(token) : []
            for (i, bonus) in ahead.enumerated()
            where !before.contains(bonus) && ahead.lazy.filter({ $0 == bonus }).count == 1
                && width - 1 <= (bonusAt - 1 - run) - (next + 1 + i) - 2 - margin
            { add(next + 1 + i) }
        }
        // The longest match with the bonus, the newest of equal ones. With the bonus it is one token longer.
        for match in matches.enumerated().sorted(by: { ($1.element.length, $0.offset) < ($0.element.length, $1.offset) }).map(\.element)
        where match.length + 1 >= Self.enterMatch { add(match.end + 1) }
        // `realignedProposal` ranks the places that hold the bonus by their distance; `noteRealigned` takes them as a long copy from
        // three tokens back to the end of its window.
        if Self.realignEnabled, Self.realignLongEnabled, Self.generalResumeEnabled {
            for skip in [-1, 1, -2, 2, -3, 3] + Array(4 ... Self.realignWindow) { add(next + skip) }
        }
        return starts.prefix(most).map { start in (start ..< start + width).map { Int(token($0)) } }
    }

    /// Pre-carry mirror of `unambiguousOpening`: called at the end of prompt
    /// prefill (one token before the carry is appended). Matches `minLength`
    /// and `requiredRun` one token earlier and checks the identical post-carry
    /// 6-gram starting at `selected.startIndex + 1` (`end + 2`), so any prompt
    /// whose post-carry `unambiguousOpening` succeeds is guaranteed to pass.
    func unambiguousOpeningPreCarry(
        minLength: Int, lookahead: Int, margin: Int, requiredRun: Int = 0, prefixRun: Int? = nil, withoutLast: Bool = false
    ) -> ArraySlice<Int32>? {
        let tail = tokens.count - (withoutLast ? 2 : 1)
        guard quiet == 0, minLength >= Self.enterMatch, tail >= minLength, lookahead > 0,
            margin >= 0, let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        var selected: ArraySlice<Int32>?
        var seen = 0
        for raw in ends.reversed() {
            let end = Int(raw)
            if end >= tail { continue }
            seen += 1
            if seen > Self.candidates { return nil }
            var length = 3
            while end >= length && tokens[end - length] == tokens[tail - length] { length += 1 }
            guard length >= minLength else { continue }
            // Only shorten the evidence requirement for a verbatim match to
            // the entire prefix (allow for a single beginning-of-sequence token).
            // Every alternative must independently meet its requirement.
            let atStart = end + 1 - length <= 1
            let need = atStart ? min(requiredRun, prefixRun ?? requiredRun) : requiredRun
            guard length >= need, (tail - end) - length - 2 >= lookahead + margin else {
                return nil
            }
            let next = tokens[(end + 1)...(end + lookahead)]
            if let selected, !selected.elementsEqual(next) { return nil }
            selected = next
        }
        guard let selected, selected.count >= 7 else { return nil }
        let start = selected.startIndex + 1
        let key = Self.key(tokens[start], tokens[start + 1], tokens[start + 2])
        if let matches = index[key], matches.count >= 3 {
            if matches.count > Self.candidates { return nil }
            var occurrences = 0
            for raw in matches {
                let end = Int(raw)
                guard end + 3 <= tail else { continue }
                if tokens[end + 1] == tokens[start + 3],
                    tokens[end + 2] == tokens[start + 4], tokens[end + 3] == tokens[start + 5]
                {
                    occurrences += 1
                    if occurrences >= 3 { return nil }
                }
            }
        }
        return selected
    }

    func seamSource(depth: Int, margin: Int) -> ArraySlice<Int32>? {
        guard depth > 0, margin >= 0, quiet == 0, let seam = seam(),
            seam.left >= depth + margin
        else { return nil }
        return tokens[(seam.end + 1)...(seam.end + depth)]
    }

    /// Source tokens left before the seam of the copy the newest tokens
    /// continue; negative once past it, nil when no such copy is known.
    func seamRemaining() -> Int? { seam()?.left }

    /// The seam also counts through a one-token realignment
    /// (`DARKBLOOM_QWEN4_MTP_WIDE_SEAM_REALIGN=0/off`: verbatim matches only).
    /// A repeat often drops, adds or swaps one token where it starts, which
    /// restarts the verbatim match while the copy itself goes on. With at least
    /// `enterMatch` tokens matched since, and a verbatim stretch of at least
    /// `maximumMatch` before the one token, the copy began where that earlier
    /// stretch began.
    static let seamRealign = !off("DARKBLOOM_QWEN4_MTP_WIDE_SEAM_REALIGN")

    // The same committed suffix can be probed at several wide widths.
    // Cache only the source search (including a miss). Policy checks stay live.
    private var seamCount = -1
    private var savedSeam: (end: Int, left: Int)?
    private func seam() -> (end: Int, left: Int)? {
        if seamCount != tokens.count {
            savedSeam = findSeam()
            seamCount = tokens.count
        }
        return savedSeam
    }

    private func findSeam() -> (end: Int, left: Int)? {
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
                if nextSource < end, tokens[nextSource] == token {
                    lastLongAnchor = Anchor(
                        targetEnd: end, sourceEnd: nextSource,
                        length: min(Self.maximumMatch, a.length + 1))
                }
            }
        }
    }

    private func truncate(to length: Int) {
        seamCount = -1
        tokens.removeSubrange(length...)
        resume = nil
        lastLongAnchor = nil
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
        guard low <= high, let head = consult(), head.probability >= Self.tinyConfidence,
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
        var bestAnchor: (resume: Resume, rank: (Int, Int, Int), end: Int, raw: Int)?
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
        if bestLength < Self.resumeMinimum, let cand = bestAnchor {
            resume = cand.resume
            let length = carried(length: cand.raw, end: cand.end, tail: tail)
            if length > bestLength {
                bestEnd = cand.end
                bestLength = length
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
        // A tight realignment has no 3-gram at its alignment yet: use the resume's.
        if bestLength < minimumMatch, Self.realignLongEnabled, Self.generalResumeEnabled,
            let r = resume, r.confirm == 0, r.delta > 0, r.start >= r.delta, tail >= r.delta,
            (r.start ..< tokens.count).allSatisfy({ tokens[$0] == tokens[$0 - r.delta] })
        {
            bestEnd = tail - r.delta
            bestLength = min(Self.maximumMatch, r.carry + tokens.count - r.start)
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
