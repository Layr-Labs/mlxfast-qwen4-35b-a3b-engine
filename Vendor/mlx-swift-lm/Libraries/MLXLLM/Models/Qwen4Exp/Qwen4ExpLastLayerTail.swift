// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// The stepper's long teacher-forced forward (all prompt tokens in one
/// `cbv2Forward`) reads one row of the last layer's output
/// (`Qwen4ExpPromptTailHead`), but the last layer's K/V and every earlier
/// layer's state must cover every row. So only the last layer's routed MoE (the
/// largest block of that layer) narrows: it runs over the last `tailRows` rows,
/// and the rows above them take zeros, so every later op (the injection, the
/// final mixer) keeps its full-window shape, kernels and tiles, and the kept
/// rows keep their bits. The zero rows are never read.
///
/// Exact where each kept row's MoE bits do not depend on the other rows of the
/// window. The expert GEMMs are row-independent per sorted row inside one
/// kernel family, so `tailRows` keeps at least the sorted rows MLX's NAX
/// kernels take (1024 assignments), and the claim is checked on this GPU at
/// model load with the real last-layer weights (`preCheck`, random windows:
/// the kept rows of a full window against the tail alone, bit for bit); a miss
/// leaves the feature off. Kill: DARKBLOOM_QWEN4_LAST_LAYER_TAIL=0.
enum Qwen4ExpLastLayerTail {
    static let tailRows = 128
    static let minimumWidth = 256

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    static var isVerified: Bool { lock.withLock { verified } }
    nonisolated(unsafe) private static var mixOK = false
    static var mixVerified: Bool { lock.withLock { mixOK } }

    /// Rows to keep for a forward of `width` rows, or 0.
    static func rows(width: Int, batch: Int) -> Int {
        guard enabledInProcess, batch == 1, width >= minimumWidth,
            CBv2CertifiedTokenRequest.current == nil,
            lock.withLock({ verified })
        else { return 0 }
        return tailRows
    }

    static func moe(_ x: MLXArray, rows: Int, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        let length = x.dim(1)
        guard rows > 0, rows < length else { return body(x) }
        let y = body(x[0..., (length - rows)..., 0...])
        let zeros = MLXArray.zeros([x.dim(0), length - rows, y.dim(2)], dtype: y.dtype)
        return concatenated([zeros, y], axis: 1)
    }

    static func preCheck(_ layer: Qwen4ExpDecoderLayer?) {
        guard enabledInProcess, let layer else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let width = 512
        var ok = true
        for seed in 0 ..< 3 {
            let key = MLXRandom.key(UInt64(1234 + seed))
            let x = (MLXRandom.normal([1, width, 2048], key: key) * 0.7).asType(.bfloat16)
            let full = layer.routedMLP(x)
            let tailFull = layer.routedMLP(x, tailRows: tailRows)
            let kept = full[0..., (width - tailRows)..., 0...]
            let tail = tailFull[0..., (width - tailRows)..., 0...]
            let same = arrayEqual(kept.view(dtype: .uint16), tail.view(dtype: .uint16))
            if !same.item(Bool.self) {
                ok = false
                break
            }
        }
        lock.withLock { verified = ok }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-last-layer-tail] load-time self-check: \(ok ? "ok" : "mismatched (off)"), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// The final hyper-connection mix of the kept rows against the same rows
    /// inside a full window, bit for bit (random streams, this GPU).
    static func preCheckMixer(_ mixer: Qwen4ExpGatedResidual) {
        guard enabledInProcess else { return }
        let width = 512
        var ok = true
        for seed in 0 ..< 3 {
            let key = MLXRandom.key(UInt64(4321 + seed))
            let h = (MLXRandom.normal([1, width, mixer.hcCount * mixer.hiddenSize], key: key))
                .asType(.bfloat16)
            let full = mixer.mix(h)[0..., (width - tailRows)..., 0...]
            let tail = mixer.mix(h[0..., (width - tailRows)..., 0...])
            if !arrayEqual(full.view(dtype: .uint16), tail.view(dtype: .uint16)).item(Bool.self) {
                ok = false
                break
            }
        }
        lock.withLock { mixOK = ok }
        FileHandle.standardError.write(
            Data("[qwen4-last-layer-tail] final mix self-check: \(ok ? "ok" : "mismatched (off)")\n".utf8))
    }
}
