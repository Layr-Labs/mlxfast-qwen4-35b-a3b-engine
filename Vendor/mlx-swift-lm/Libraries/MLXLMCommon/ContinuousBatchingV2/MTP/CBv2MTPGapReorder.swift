// CBv2MTPGapReorder.swift
//
// Shortens the host's serial path between an MTP round's acceptance readback
// and the first launch of the next verify window. Only host work that the
// next window does not read moves, so every committed token, every target
// value and every recurrent/KV state stay exactly as before.

import Foundation

/// `DARKBLOOM_MTP_GAP_REORDER`: unset or anything but `0/off/false/no` is on.
/// A lab process may flip `enabled` between requests (engine thread idle).
///
/// When on, arrays dropped on that path are freed after the round is
/// submitted instead (freeing a stale MLX graph costs host time, and no launch
/// reads it):
/// - a copied verification can retain the previous compact recurrent
///   state and its evaluation roots through the synchronous forward,
///   subject to the per-request bound. The engine step also drains
///   any leftover roots (`CBv2RecurrentRequestState.releaseHeldArrays`);
/// - Qwen4's first copied draft step keeps the consumed cache-only prefold and
///   its lazy head tail until `prefoldVerifyWindow` (`heldPrefold`).
public enum CBv2MTPGapReorder {
    nonisolated(unsafe) public static var enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_MTP_GAP_REORDER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "off", "false", "no"].contains(raw ?? "")
    }()
}
