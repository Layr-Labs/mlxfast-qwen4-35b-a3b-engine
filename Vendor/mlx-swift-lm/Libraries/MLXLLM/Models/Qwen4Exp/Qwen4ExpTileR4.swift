// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The exact multi-row tile (`Qwen4ExpTileQMV`'s kernel, copied verbatim in
// `Qwen4ExpTileR4Sources.swift`) at 4 output rows per SIMD group for 2-4
// window rows. Each lane loads and expands its window rows' x once per K
// block and shares them across the SIMD group's output rows, so R=4 halves
// the per-weight x work of the stock R=2 tables. Every output keeps the
// one-row statements and order (`qmv_unpack`, `qmv_qdot_unpacked`,
// `simd_sum`), so the bits do not depend on R.
//
// Kinds are checked at load against the one-row route on the real bank
// (`preCheck`, from `Qwen4ExpAffineQMM.preCheckTiles`); an unchecked or
// mismatched kind keeps the stock route. `DARKBLOOM_QWEN4_TILE_R4`: unset =
// `inproj,head`; `all` adds `outproj`; `0` = off.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpTileR4 {
    enum Bank: String, CaseIterable {
        case inproj, outproj, head

        static func of(bits: Int, inputDim: Int, outputDim: Int) -> Bank? {
            switch (bits, inputDim, outputDim) {
            case (8, 2048, 12_352): return .inproj
            case (8, 4096, 2048): return .outproj
            case (6, 2048, 248_320): return .head
            default: return nil
            }
        }
    }

    static let enabledBanks: Set<Bank> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_TILE_R4"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if raw.isEmpty || raw == "1" { return [.inproj, .head] }
        if ["0", "false", "no", "off"].contains(raw) { return [] }
        if raw == "all" { return Set(Bank.allCases) }
        return Set(raw.split(separator: ",").compactMap { Bank(rawValue: String($0)) })
    }()

    static let rowsPerSimdgroup = 4

    /// (bank, window rows) when this tile takes the call; one chunk of all rows.
    static func applies(rows: Int, bits: Int, inputDim: Int, outputDim: Int) -> Bank? {
        guard (2 ... 4).contains(rows),
            let bank = Bank.of(bits: bits, inputDim: inputDim, outputDim: outputDim),
            enabledBanks.contains(bank)
        else { return nil }
        return bank
    }

    private static let kernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_alu_affine_qmv_tile_r4",
        inputNames: ["x", "w", "scales", "biases", "tokens"],
        outputNames: ["y"],
        source: aluCopyTileSource,
        header: aluCopyAffineQMVHeader + aluCopyMultiTokenHeader,
        ensureRowContiguous: true)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]

    private static func key(bits: Int, groupSize: Int, inputDim: Int, outputDim: Int, rows: Int)
        -> String
    {
        "b\(bits) g\(groupSize) k\(inputDim) n\(outputDim) rows\(rows)"
    }

    static func launch(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int,
        groupSize: Int, rows: Int, outputShape: [Int]
    ) -> MLXArray? {
        guard let kernel else { return nil }
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let packs = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: inputDim, outputDim: outputDim, bits: bits)
        let valuesPerThread = (bits == 6 ? 4 : 32 / bits) * packs
        guard packs == 2, inputDim % (valuesPerThread * 32) == 0,
            groupSize % valuesPerThread == 0
        else { return nil }
        let r = rowsPerSimdgroup
        return kernel(
            [x, weight, scales, biases, MLXArray(Int32(rows))],
            template: [
                ("T", scales.dtype),
                ("BITS", bits),
                ("GS", groupSize),
                ("K_SIZE", inputDim),
                ("N_SIZE", outputDim),
                ("PACKS_PER_THREAD", packs),
                ("ROWS", r),
                ("TOKENS_PER_TG", rows),
                ("PARTIAL", 0),
            ],
            grid: (32, 2, (outputDim + 2 * r - 1) / (2 * r)),
            threadGroup: (32, 2, 1),
            outputShapes: [outputShape],
            outputDTypes: [scales.dtype]
        ).first
    }

    /// The tile's output for a pre-checked kind, else nil (stock route).
    static func apply(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int,
        groupSize: Int
    ) -> MLXArray? {
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let rows = x.size / inputDim
        guard applies(rows: rows, bits: bits, inputDim: inputDim, outputDim: outputDim) != nil,
            lock.withLock({ verdicts[key(
                bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim,
                rows: rows)] }) == true
        else { return nil }
        return launch(
            x: x, weight: weight, scales: scales, biases: biases, bits: bits,
            groupSize: groupSize, rows: rows, outputShape: Array(x.shape.dropLast()) + [outputDim])
    }

    /// Load-time check of a bank's kinds (rows 2-4) against the one-row
    /// route, bit for bit, on three probes each. Returns (checked, failed).
    static func preCheck(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    ) -> (checked: Int, failed: Int) {
        guard weight.ndim == 2, scales.ndim == 2 else { return (0, 0) }
        let inputDim = scales.dim(1) * groupSize
        let outputDim = weight.dim(0)
        var checked = 0
        var failed = 0
        for rows in 2 ... 4 {
            guard applies(rows: rows, bits: bits, inputDim: inputDim, outputDim: outputDim) != nil
            else { continue }
            let k = key(
                bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim,
                rows: rows)
            if lock.withLock({ verdicts[k] }) != nil { continue }
            checked += 1
            var ok = true
            for (probe, scale) in [(0, Float(0.5)), (1, Float(4)), (2, Float(0.01))] where ok {
                let x =
                    (MLXRandom.normal(
                        [rows, inputDim], key: MLXRandom.key(UInt64(0x414C_5534 + 16 * rows + probe)))
                    * scale).asType(scales.dtype)
                guard
                    let got = launch(
                        x: x, weight: weight, scales: scales, biases: biases, bits: bits,
                        groupSize: groupSize, rows: rows, outputShape: [rows, outputDim])
                else {
                    ok = false
                    break
                }
                var wanted: [MLXArray] = []
                for row in 0 ..< rows {
                    guard
                        let one = Qwen4ExpAffineQMV.tryMatmul(
                            x: x[row ..< row + 1], weight: weight, scales: scales,
                            biases: biases, bits: bits, groupSize: groupSize)
                    else {
                        ok = false
                        break
                    }
                    wanted.append(one.reshaped(1, outputDim))
                }
                guard ok else { break }
                let want = concatenated(wanted, axis: 0)
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(got, want)
                ok =
                    got.shape == want.shape && got.dtype == want.dtype
                    && notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self) == 0
            }
            lock.withLock { verdicts[k] = ok }
            if !ok { failed += 1 }
            FileHandle.standardError.write(
                Data(
                    "[qwen4-tile-r4] self-check \(ok ? "ok" : "MISMATCH: keeps the stock route") \(k)\n"
                        .utf8))
        }
        return (checked, failed)
    }
}
