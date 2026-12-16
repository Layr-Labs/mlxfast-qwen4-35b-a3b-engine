// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A dense PR #25 window still writes raw index keys. Return the three tile
/// outputs and the 128-row key-only projection in the usual fourth slot.
enum Qwen4ExpQSATile3 {
    static func packed(
        _ linears: [Linear], rows: Int, expectedCount: Int = 3
    ) -> [Qwen4ExpMoEDecodeFolds.Packed]? {
        guard linears.count == expectedCount else { return nil }
        var out: [Qwen4ExpMoEDecodeFolds.Packed] = []
        out.reserveCapacity(expectedCount)
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: rows) else { return nil }
            out.append(p)
        }
        return out
    }

    static func project(_ x: MLXArray, _ linears: [Linear], key: Linear?) -> [MLXArray]? {
        guard Qwen4ExpQSAProjectionFold.isEnabled, x.shape == [1, 4, 2048],
            let key, let projections = packed(linears, rows: 4, expectedCount: 3),
            let qkv = CBv2Qwen4QSATile3.project(x: x, projections: projections),
            qkv.count == 3
        else { return nil }
        return qkv + [Qwen4ExpAffineQMM.apply(key, x)]
    }

    /// Compact 4-bank tile fold `[8192, 512, 512, 128]` for dense W=3 and W=4
    /// windows, returning `[q, k, v, rawIndexKeys]` in a single launch.
    static func projectCompact4(_ x: MLXArray, _ linears: [Linear], key: Linear?) -> [MLXArray]? {
        guard Qwen4ExpQSAProjectionFold.isEnabled, x.ndim == 3, x.dim(0) == 1,
            (x.dim(1) == 3 || x.dim(1) == 4), x.dim(2) == 2048,
            let key, let projections = packed(linears + [key], rows: x.dim(1), expectedCount: 4),
            let qkvi = CBv2Qwen4QSATile3.projectCompact4(x: x, projections: projections),
            qkvi.count == 4
        else { return nil }
        return qkvi
    }

    /// Compare every output bit with the existing four-projection path,
    /// slicing its 640-wide index output exactly as the dense caller does.
    static func preCheck(_ linears: [Linear], index: Linear, key: Linear?) -> Bool {
        guard let key else { return false }
        for seed: UInt64 in [9_315, 9_316] {
            let x = (MLXRandom.normal([1, 4, 2048], key: MLXRandom.key(seed))
                * Float(seed == 9_315 ? 0.5 : 4)).asType(.bfloat16)
            guard let got = project(x, linears, key: key),
                let stock = Qwen4ExpQSAProjectionFold.project(x, linears + [index], tile: true),
                stock.count == 4, stock[3].shape == [1, 4, 640]
            else { return false }
            let wanted = [stock[0], stock[1], stock[2], stock[3][0..., 0..., 512...]]
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(got + wanted)
            for (a, b) in zip(got, wanted) {
                guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == a.dtype else {
                    return false
                }
                let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
                if differing != 0 { return false }
            }
        }
        return true
    }

    /// Bitwise qualification for the compact 4-bank QSA fold at `rows` (3 or 4):
    /// compares all 4 output tensors bit-for-bit against the existing 640-wide
    /// fold (sliced to `[512...]`).
    static func preCheckCompact4(
        _ linears: [Linear], index: Linear, key: Linear?, rows: Int
    ) -> Bool {
        guard (rows == 3 || rows == 4), let key else { return false }
        for seed: UInt64 in [9_315, 9_316] {
            let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(seed + UInt64(rows * 17)))
                * Float(seed == 9_315 ? 0.5 : 4)).asType(.bfloat16)
            guard let got = projectCompact4(x, linears, key: key),
                let stock = Qwen4ExpQSAProjectionFold.project(x, linears + [index], tile: true),
                stock.count == 4, stock[3].shape == [1, rows, 640]
            else { return false }
            let wanted = [stock[0], stock[1], stock[2], stock[3][0..., 0..., 512...]]
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(got + wanted)
            for (a, b) in zip(got, wanted) {
                guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == a.dtype else {
                    return false
                }
                let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
                if differing != 0 { return false }
            }
        }
        return true
    }
}
