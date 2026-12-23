// Copyright © 2026 Eigen Labs.

/// Errors taken by a submission whose catch goes on without it.
///
/// MLX hands a failed command buffer's error to whoever submits or waits next, and only once. A catch that drops its own lead or stops its
/// early layers can take the error of the round in flight that way, and the read-out of that round would then pass on what the failed buffer
/// left. So such a catch notes the error here. The engine compares the count behind every forward and before it publishes a step's tokens,
/// and ends the requests of that step (`EngineLoopV2.openSubmissionFault`).
/// Written and read by the thread that builds the graphs.
public enum CBv2SubmissionFaults {
    nonisolated(unsafe) public private(set) static var count = 0
    nonisolated(unsafe) private(set) static var last: (any Error)?
    /// A forward of an engine step runs (`checkedModelForward`), which reads the notes itself.
    nonisolated(unsafe) static var engineReads = false

    public static func note(_ error: any Error) {
        count += 1
        last = error
    }

    /// Behind a forward: outside an engine step no one reads its notes. The process ends, as with any error that has no handler, before the
    /// forward passes on a wrong row. `noted`: the count in front of the forward.
    public static func refuse(since noted: Int) {
        if count != noted, !engineReads, let last { fatalError("forward submission: \(last)") }
    }
}
