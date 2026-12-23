// CBv2EdgeCuts.swift
//
// Less waiting at the edges of a request. The same launches, values and tokens.

import Foundation

public enum CBv2EdgeCuts {
    private static func on(_ key: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// `DARKBLOOM_CBV2_WAKE_CONSUMER` (default on, `0`: off): the reader of a wide round comes back to its thread while the head still runs.
    public static let wake = on("DARKBLOOM_CBV2_WAKE_CONSUMER")
}
