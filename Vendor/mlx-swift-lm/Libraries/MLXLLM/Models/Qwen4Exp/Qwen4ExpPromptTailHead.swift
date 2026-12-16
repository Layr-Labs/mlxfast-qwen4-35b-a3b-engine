// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// The output head of a long teacher-forced forward (the stepper's timed
/// prompt: all prompt tokens in one `cbv2Forward`, of which only the last
/// position's logits are read) over the last `rows` positions only.
///
/// Without it the head projects every prompt position: at 512 tokens a
/// `[512, 2048] x [2048, 248320]` product, its reserved-token mask and a
/// 254 MB logits tensor, of which one row is read.
///
/// Exact: every head row is independent of the others (affine head, then
/// the element-wise reserved mask). `rows` (64) stays above every vector /
/// split-K row limit of MLX's quantized matmul and of the Qwen 4 QMV / QMM
/// routes, so the tail takes the same matrix kernel and tile (`qmm_t_nax`,
/// BM 64) as the full prompt, and the kept row has the same bits.
/// Forwards of `rows` positions or fewer (decode steps, MTP verify windows,
/// correctness steps) are unchanged. The engine's own prompt path already
/// narrows through `cbv2RecurrentPrefill`.
///
/// Returns `[B, 1, vocab]` (the last position) when narrowed.
/// `DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD=0` (also `false/no/off`) keeps the full
/// head.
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
