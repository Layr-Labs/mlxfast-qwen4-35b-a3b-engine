// What a launch really built, as opposed to what was selected at load. A table
// lookup can decline at serve time (for one, inside a compiled trace), and the
// earlier kernel then runs without a word.

import Foundation

enum Qwen4ExpLaunchLog {
    /// `DARKBLOOM_QWEN4_LAUNCH_LOG=1`: the eager paths report too. Load-time
    /// checks launch them as well, so a line alone does not prove that decode did.
    static let eagerOn = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_LAUNCH_LOG"] == "1"
    private static let lock = NSLock()
    nonisolated(unsafe) private static var seen = Set<String>()

    /// One line per site, width and outcome.
    static func once(_ site: String, _ rows: Int, _ text: String) {
        let line = "[qwen4-launched] \(site) \(rows) rows: \(text)\n"
        if lock.withLock({ seen.insert(line).inserted }) {
            FileHandle.standardError.write(Data(line.utf8))
        }
    }

    static func eager(_ site: String, _ rows: Int, _ text: () -> String) {
        if eagerOn { once(site, rows, text()) }
    }
}
