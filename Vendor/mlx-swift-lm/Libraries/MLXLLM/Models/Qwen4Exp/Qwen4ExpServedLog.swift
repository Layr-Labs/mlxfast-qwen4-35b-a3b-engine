// Which kernel a decode window really launched. A race winner, a table or a
// plan is chosen at load; a lookup or a guard can still decline when the window
// runs, and the earlier kernel then serves without a word. The first wide window
// of the engine arms the log. The load-time checks, the assistant's too, run
// before it and print nothing. Off by default: `DARKBLOOM_QWEN4_SERVED_LOG=1`.

import Foundation

enum Qwen4ExpServedLog {
    enum Site: String, Sendable {
        case q8 = "wide q8"
        case hcDown = "wide hc down"
        case hcUp = "wide hc up"
        case head = "head"
        case front = "wide routed front"
        case tail = "wide routed tail"
        case norm = "query and key norm"
    }
    private struct Key: Hashable {
        let site: Site
        let k: Int
        let n: Int
        let rows: Int
        let kernel: String
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var seen = Set<Key>()
    /// Launches still looked at. At zero the log costs one comparison a call.
    nonisolated(unsafe) private static var remaining = 0

    private static let armed: Void = {
        guard ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SERVED_LOG"] == "1"
        else { return }
        lock.withLock { remaining = 8_192 }
    }()

    static func arm() { _ = armed }

    /// One line per site, shape, width and kernel. `shape` is read only while armed.
    static func note(
        _ site: Site, _ kernel: String, _ shape: @autoclosure () -> (k: Int, n: Int, rows: Int)
    ) {
        guard remaining > 0 else { return }
        let s = shape()
        let fresh = lock.withLock { () -> Bool in
            remaining -= 1
            return seen.insert(Key(site: site, k: s.k, n: s.n, rows: s.rows, kernel: kernel))
                .inserted
        }
        guard fresh else { return }
        FileHandle.standardError.write(Data(
            "[qwen4-served] \(site.rawValue) \(s.k)x\(s.n) \(s.rows) rows: \(kernel)\n".utf8))
    }
}
