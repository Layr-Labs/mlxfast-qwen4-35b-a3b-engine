// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// W=4 QSA tile. The existing MLXLMCommon kernel pads unused projection
/// slots. Only the standard geometry table requires a fourth bank.
/// The caller verifies the complete dense path at load, including index keys.
public enum CBv2Qwen4QSATile3 {
    public static let environmentKey = "DARKBLOOM_QWEN4_QSA_TILE3"
    public static let compactFoldEnvironmentKey = "DARKBLOOM_QWEN4_QSA_COMPACT_FOLD"

    public static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    public static let compactFoldEnabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[compactFoldEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let outputDims = [8192, 512, 512]
    static let compactOutputDims = [8192, 512, 512, 128]

    private static func acceptsBanks(
        _ projections: [Qwen4ExpTileProjection], expectedDims: [Int]
    ) -> Bool {
        guard projections.count == expectedDims.count,
            projections.allSatisfy({ $0.weight.ndim == 2 }),
            projections.map({ $0.weight.dim(0) }) == expectedDims
        else { return false }
        for p in projections {
            guard p.bits == 8, p.groupSize == 64, p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.weight.dim(1) == 2048 * p.bits / 32,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.scales.shape == [p.weight.dim(0), 2048 / p.groupSize],
                p.biases.shape == p.scales.shape
            else { return false }
        }
        return true
    }

    static func accepts(_ projections: [Qwen4ExpTileProjection]) -> Bool {
        acceptsBanks(projections, expectedDims: outputDims)
    }

    static func acceptsCompact4(_ projections: [Qwen4ExpTileProjection]) -> Bool {
        acceptsBanks(projections, expectedDims: compactOutputDims)
    }

    public static func project(x: MLXArray, projections: [Qwen4ExpTileProjection]) -> [MLXArray]? {
        guard enabledInProcess, Qwen4ExpTileQMV.enabledInProcess,
            Qwen4ExpTileQMV.qsaFoldEnabledInProcess,
            Qwen4ExpAffineQMV.isEnabled(environment: Qwen4ExpEnvironment.snapshot),
            x.ndim >= 2, x.dtype == .bfloat16, x.dim(-1) == 2048
        else { return nil }
        let rows = x.size / 2048
        guard rows == 4, let geometry = Qwen4ExpTileQMV.qsaFoldTiles[rows], accepts(projections),
            let ys = Qwen4ExpTileQMV.applyFold(
                x: x, projections: projections, rows: rows, leading: Array(x.shape.dropLast()),
                geometry: geometry)
        else { return nil }
        for _ in 0 ..< 3 { Qwen4ExpAffineQMVInvocation.recordNative() }
        return ys
    }

    /// Compact 4-bank QSA fold `[8192, 512, 512, 128]` for dense B1 BF16
    /// 8-bit g64 W=3 and W=4 windows: fuses Q, K, V and the 128-row key-only
    /// index projection into a single tile launch without padding or projecting
    /// the 512 unused index-query rows.
    public static func projectCompact4(
        x: MLXArray, projections: [Qwen4ExpTileProjection]
    ) -> [MLXArray]? {
        guard compactFoldEnabledInProcess, Qwen4ExpTileQMV.enabledInProcess,
            Qwen4ExpTileQMV.qsaFoldEnabledInProcess,
            Qwen4ExpAffineQMV.isEnabled(environment: Qwen4ExpEnvironment.snapshot),
            x.ndim >= 2, x.dtype == .bfloat16, x.dim(-1) == 2048
        else { return nil }
        let rows = x.size / 2048
        guard (rows == 3 || rows == 4), let geometry = Qwen4ExpTileQMV.qsaFoldTiles[rows],
            acceptsCompact4(projections),
            let ys = Qwen4ExpTileQMV.applyFold(
                x: x, projections: projections, rows: rows, leading: Array(x.shape.dropLast()),
                geometry: geometry)
        else { return nil }
        for _ in 0 ..< 4 { Qwen4ExpAffineQMVInvocation.recordNative() }
        return ys
    }
}
