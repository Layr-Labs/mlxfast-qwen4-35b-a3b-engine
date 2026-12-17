// CBv2MTPRunAhead.swift
//
// Runs the first layers of the next verify window ahead, behind the current
// round, on rounds whose drafts are all copied from the context.
//
// After a streak of fully accepted full-copy rounds, the host knows the next
// window's tokens before the current round is read back: the copy source
// continues. Right after round N is submitted, the target's leading
// pure-DeltaNet layers (no KV, no PLE) run on that predicted window from N's
// full-acceptance recurrent state. Nothing is bound or committed: the layers
// stage into a scratch recurrent transaction (`CBv2RecurrentRunAheadInput`).
//
// Round N+1 adopts the result only when its host tokens equal the predicted
// ones and its bound recurrent inputs for those layers are the very arrays the
// run-ahead read (`===`). The second holds only when N committed every
// position, since a strict prefix commits new arrays. The adopted layers are
// then the same ops on the same inputs the ordinary forward would build, so
// every value, staged replay and committed state is unchanged. On any other
// outcome the run-ahead is dropped; it wrote into no request state.
// The idea follows dadon's public entry 0e8c97c1 (layers 0 and 1, an
// adoption guard); the code here is separate.

import Foundation
import MLX

public enum CBv2MTPRunAhead {
    private static func flag(_ key: String) -> String? {
        ProcessInfo.processInfo.environment[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// `DARKBLOOM_MTP_RUN_AHEAD` (`0/off/false/no`: off). Read per round.
    nonisolated(unsafe) public static var enabled: Bool =
        !["0", "off", "false", "no"].contains(flag("DARKBLOOM_MTP_RUN_AHEAD") ?? "")

    /// Fully accepted full-copy rounds in a row before a round runs ahead
    /// (`DARKBLOOM_MTP_RUN_AHEAD_STREAK`, default 2).
    nonisolated(unsafe) public static var streak: Int =
        flag("DARKBLOOM_MTP_RUN_AHEAD_STREAK").flatMap(Int.init).map { max(1, $0) } ?? 2

    /// Leading layers run ahead (`DARKBLOOM_MTP_RUN_AHEAD_LAYERS`, default 2).
    /// The target caps it at its leading pure-DeltaNet layers.
    nonisolated(unsafe) public static var layers: Int =
        flag("DARKBLOOM_MTP_RUN_AHEAD_LAYERS").flatMap(Int.init).map { max(1, $0) } ?? 2

    /// Also run a leading layer that carries PLE, with the PLE's recurrent
    /// state as a further staged state under the same identity guard
    /// (`DARKBLOOM_MTP_RUN_AHEAD_PLE=0` turns it off). The target refuses it
    /// unless its PLE table is resident.
    nonisolated(unsafe) public static var includesPLE: Bool =
        !["0", "off", "false", "no"].contains(flag("DARKBLOOM_MTP_RUN_AHEAD_PLE") ?? "")

    /// Lab check, off by default (`DARKBLOOM_MTP_RUN_AHEAD_CHECK=1`): every
    /// adoption also builds those layers the ordinary way from the live
    /// inputs and compares every array bit for bit (one host sync).
    nonisolated(unsafe) public static var checksAdoption: Bool =
        flag("DARKBLOOM_MTP_RUN_AHEAD_CHECK") == "1"

    public struct Counts: Sendable, Equatable {
        /// Run-aheads submitted.
        public var started = 0
        /// Offered to the next verify window: same request and host tokens.
        public var offered = 0
        /// Adopted by the next verify window.
        public var hits = 0
        /// Dropped: the next window differed, the round was not fully
        /// accepted, or no verify window followed.
        public var misses = 0
        /// Adopted windows that then committed fewer than all their positions.
        public var partialAfterHit = 0
        /// `checksAdoption`: adoptions compared, and those with any differing bit.
        public var checked = 0
        public var checkMismatches = 0
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var current = Counts()

    public static func counts() -> Counts { lock.withLock { current } }
    public static func resetCounts() { lock.withLock { current = Counts() } }

    static func recordStart() { lock.withLock { current.started += 1 } }
    static func recordPartialAfterHit() { lock.withLock { current.partialAfterHit += 1 } }
    static func recordOutcome(hit: Bool, offered: Bool = false) {
        lock.withLock {
            if offered { current.offered += 1 }
            if hit { current.hits += 1 } else { current.misses += 1 }
        }
    }

    /// A run-ahead offered to one verify forward.
    package final class Offer: @unchecked Sendable {
        package let prefix: any CBv2MTPRunAheadPrefix
        /// The verify window's host tokens.
        package let tokens: [Int]
        package var adopted = false

        init(prefix: any CBv2MTPRunAheadPrefix, tokens: [Int]) {
            self.prefix = prefix
            self.tokens = tokens
        }
    }

    @TaskLocal package static var offer: Offer?

    package static func recordCheck(equal: Bool) {
        lock.withLock {
            current.checked += 1
            if !equal { current.checkMismatches += 1 }
        }
    }
}

/// The target's leading layers of a predicted window, already submitted.
package protocol CBv2MTPRunAheadPrefix: AnyObject {
    var tokens: [Int] { get }
    /// Every array to submit: the residual after the last layer run and the
    /// layers' staged recurrent outputs.
    var roots: [MLXArray] { get }
}

/// A target that can run its leading DeltaNet layers on a predicted window
/// from a scratch recurrent transaction.
package protocol CBv2MTPRunAheadTarget: AnyObject {
    /// The leading layers that write no KV, at most `limit`, and the
    /// recurrent states they stage: their own and, with `includesPLE`, a PLE
    /// layer's. Without `includesPLE` the layers stop at the first PLE.
    func cbv2RunAheadPlan(limit: Int, includesPLE: Bool) -> (layers: [Int], states: [Int])
    func cbv2RunAhead(
        tokens: [Int], recurrent: CBv2RecurrentRunAheadInput,
        sortMinimumAssignments: Int?
    ) -> (any CBv2MTPRunAheadPrefix)?
}

/// A drafter that can name the next full-copy window on the host.
package protocol CBv2MTPRunAheadPredicting: AnyObject {
    /// `[bonus, drafts...]` of the round after the one in flight, when its
    /// copy source continues through it; nil otherwise. `currentDrafts` are
    /// the in-flight round's copied drafts.
    func runAheadWindow(requestState: any CBv2MTPRequestState, currentDrafts: [Int]) -> [Int]?
}
