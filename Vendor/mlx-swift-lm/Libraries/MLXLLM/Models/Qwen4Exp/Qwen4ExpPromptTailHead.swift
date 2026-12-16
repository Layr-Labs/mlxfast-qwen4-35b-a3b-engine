// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// The output head of a long teacher-forced forward (the stepper's timed
/// prompt: all prompt tokens in one `cbv2Forward`, of which only the last
/// position's logits are read) over the last `rows` positions only, applying
/// the reserved-token mask only to the single kept last row.
///
/// Without it the head projects every prompt position (`[512, 2048] x [2048,
/// 248320]`) and masks all 512 rows (`254 MB`), of which one row is read.
/// Keeping `rows = 64` stays on MLX's exact `qmm_t_nax` BM=64 matrix kernel
/// and tile as `M = 512`, so the kept last row has identical bits, and masking
/// only the kept 1-row slice cuts reserved-token mask DRAM traffic 64x
/// (`63.6 MB -> 1.0 MB`) with identical bits because masking is element-wise.
///
/// Kill switch: `DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD=0` (also `false/no/off`).
enum Qwen4ExpPromptTailHead {
    static let environmentKey = "DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD"

    static let rows = 64

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func logits(
        _ hidden: MLXArray,
        unmaskedHead: (MLXArray) -> MLXArray,
        postMask: (MLXArray) -> MLXArray,
        enabled: Bool = enabledInProcess
    ) -> MLXArray {
        guard enabled, hidden.ndim == 3, hidden.dim(1) > rows,
            CBv2CertifiedTokenRequest.current == nil
        else { return postMask(unmaskedHead(hidden)) }
        let length = hidden.dim(1)
        let tail = hidden[0..., (length - rows)..., 0...]
        let rawTailLogits = unmaskedHead(tail)
        let lastRow = rawTailLogits[0..., (rows - 1)..., 0...]
        return postMask(lastRow)
    }
}
