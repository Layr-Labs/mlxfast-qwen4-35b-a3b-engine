// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Fuses the three identical-index row gathers of `selectOutputRow` in the
// 1-layer MTP assistant (`hcAttnBranch`, `hcAttnHyper`, `hcAttnInject`) into a
// single GPU kernel launch without any CPU readback. Bit-checked against three
// `MLX.take(..., axis: 1)` calls at model load.
// Kill: DARKBLOOM_QWEN4_MTP_SELECT3=0.

import Foundation
import MLX
import MLXFast
import MLXLMCommon

enum Qwen4ExpSelect3Row {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_SELECT3"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_mtp_select3_row_bf16",
        inputNames: ["a", "b", "c", "row"],
        outputNames: ["oa", "ob", "oc"],
        source: """
            const uint gid = thread_position_in_grid.x;
            const int s = a_shape[1];
            const int raw = int(row[0]);
            const int r = raw < 0 ? raw + s : raw;
            const uint d0 = uint(a_shape[2]);
            const uint d1 = uint(b_shape[2]);
            const uint d2 = uint(c_shape[2]);
            if (r < 0 || r >= s) { return; }
            if (gid < d0) {
                oa[gid] = a[size_t(r) * d0 + gid];
            } else if (gid < d0 + d1) {
                const uint j = gid - d0;
                ob[j] = b[size_t(r) * d1 + j];
            } else if (gid < d0 + d1 + d2) {
                const uint j = gid - d0 - d1;
                oc[j] = c[size_t(r) * d2 + j];
            }
            """,
        ensureRowContiguous: true)

    private static func launch(
        _ a: MLXArray, _ b: MLXArray, _ c: MLXArray, row: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard a.ndim == 3, b.ndim == 3, c.ndim == 3,
            a.dim(0) == 1, b.dim(0) == 1, c.dim(0) == 1,
            b.dim(1) == a.dim(1), c.dim(1) == a.dim(1),
            a.dim(1) > 0,
            a.dtype == .bfloat16, b.dtype == .bfloat16, c.dtype == .bfloat16,
            row.ndim == 1, row.dim(0) == 1, row.dtype == .int32 || row.dtype == .uint32
        else { return nil }
        let total = a.dim(2) + b.dim(2) + c.dim(2)
        guard total > 0 else { return nil }
        let out = kernel(
            [a, b, c, row],
            grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
            outputShapes: [[1, 1, a.dim(2)], [1, 1, b.dim(2)], [1, 1, c.dim(2)]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        guard out.count == 3 else { return nil }
        return (out[0], out[1], out[2])
    }

    static func apply(
        _ a: MLXArray, _ b: MLXArray, _ c: MLXArray, row: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard enabled, lock.withLock({ verified }), Device.defaultDevice().deviceType == .gpu
        else { return nil }
        return launch(a, b, c, row: row)
    }

    static func preCheck() {
        lock.withLock { verified = false }
        guard enabled, Device.defaultDevice().deviceType == .gpu else { return }
        let ok: Bool? = try? withError { error -> Bool in
            for s in [4, 12] {
                let a = MLXRandom.normal([1, s, 2048], key: MLXRandom.key(UInt64(0x5331_0000 + s)))
                    .asType(.bfloat16)
                let b = MLXRandom.normal([1, s, 8192], key: MLXRandom.key(UInt64(0x5332_0000 + s)))
                    .asType(.bfloat16)
                let c = MLXRandom.normal([1, s, 4], key: MLXRandom.key(UInt64(0x5333_0000 + s)))
                    .asType(.bfloat16)
                try checkedEval(a, b, c)
                for idx in [0, s - 1, min(1, s - 1)] {
                    let row = MLXArray([Int32(idx)])
                    guard let got = launch(a, b, c, row: row) else { return false }
                    let w0 = take(a, row, axis: 1)
                    let w1 = take(b, row, axis: 1)
                    let w2 = take(c, row, axis: 1)
                    try error.check()
                    let c0 = arrayEqual(got.0.view(dtype: .uint16), w0.view(dtype: .uint16))
                    let c1 = arrayEqual(got.1.view(dtype: .uint16), w1.view(dtype: .uint16))
                    let c2 = arrayEqual(got.2.view(dtype: .uint16), w2.view(dtype: .uint16))
                    try checkedEval(c0, c1, c2)
                    guard c0.item(Bool.self), c1.item(Bool.self), c2.item(Bool.self) else {
                        return false
                    }
                }
            }
            return true
        }
        let passed = ok == true
        lock.withLock { verified = passed }
        FileHandle.standardError.write(
            Data("[qwen4-mtp-select3] load-time self-check: \(passed ? "ok" : "mismatched (off)")\n".utf8))
    }
}
