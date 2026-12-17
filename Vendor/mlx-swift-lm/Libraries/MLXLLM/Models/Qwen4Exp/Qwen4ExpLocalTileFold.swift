// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Local exact multi-projection 8-bit group-64 affine QMV tile fold for
// Qwen4Exp shapes not listed in MLXLMCommon's fixed `Qwen4ExpTileQMV`:
//   1. Dense QSA input fold `[8192, 512, 512, 128]` (skips the 512 dead
//      index-query rows when strictly below the QSA budget, saving ~10.8 MB
//      of 8-bit weight reads per verify round across 10 full-attention layers).
//   2. PLE input fold `[8192, 2048]` (`key_proj` + `value_proj` in one tiled
//      launch instead of two non-tiled launches, reading `embeddings` once).
//
// Arithmetic matches `Qwen4ExpTileQMV` and `Qwen4ExpAffineQMV` statement for
// statement (`qmv_load_vector`, `qmv_unpack`, `qmv_qdot_unpacked`, `simd_sum`).
// Every compiled kind self-checks bit-for-bit against the one-row
// `Qwen4ExpAffineQMV.tryMulti` route (at load time via `preCheck`, or on first
// use as fallback) and falls back cleanly on any mismatch.
//
// Kill switch: `DARKBLOOM_QWEN4_LOCAL_TILE_FOLD=0` (also `false/no/off`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpLocalTileFold {
    static let environmentKey = "DARKBLOOM_QWEN4_LOCAL_TILE_FOLD"

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Packed 64-bit load + SHUF factor shuffle + qwen4_lane_sum kernel for `LocalTileFold`,
    /// raced per (outputDims, rows) at load. Kill: `DARKBLOOM_QWEN4_LOCAL_TILE_FOLD_OPT=0`.
    private static let optEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LOCAL_TILE_FOLD_OPT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Direct 8-output two-window kernel (`[1, 4, N]` per window), eliminating `concatenated`
    /// and 8 slice views per paired attention layer. Kill: `DARKBLOOM_QWEN4_LOCAL_TILE_FOLD_TWO=0`.
    private static let twoOutputsEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LOCAL_TILE_FOLD_TWO"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    static let maxRows = 8
    static let supportedInputDim = 2048
    static let supportedBits = 8
    static let supportedGroupSize = 64

    static let tileTable: [Int: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)] = [
        3: (2, 3), 4: (2, 4), 5: (2, 5), 6: (2, 6), 7: (2, 7), 8: (4, 4),
    ]

    static func geometry(
        rows: Int, inputDim: Int, outputDims: [Int], bits: Int, groupSize: Int
    ) -> (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)? {
        guard isEnabled,
            Qwen4ExpTileQMV.enabledInProcess,
            (3 ... maxRows).contains(rows),
            inputDim == supportedInputDim,
            bits == supportedBits,
            groupSize == supportedGroupSize,
            outputDims == [8192, 512, 512, 128] || outputDims == [8192, 2048],
            let geom = tileTable[rows],
            outputDims.allSatisfy({ $0 % (2 * geom.rowsPerSimdgroup) == 0 })
        else { return nil }
        return geom
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]
    nonisolated(unsafe) private static var optVerdicts: [String: Bool] = [:]
    nonisolated(unsafe) private static var twoOutputVerdicts: [String: Bool] = [:]

    /// Direct two-window projection `[1, 4, 2048] x 2 -> ([y0a..y3a], [y0b..y3b])`
    /// without allocating `concatenated([first, second], axis: 1)` or 8 slice views.
    static func projectPair(
        _ first: MLXArray, _ second: MLXArray, _ linears: [Linear]
    ) -> ([MLXArray], [MLXArray])? {
        guard isEnabled, twoOutputsEnabled,
            first.shape == [1, 4, supportedInputDim], second.shape == first.shape,
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            linears.count == 4, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        var packed: [Qwen4ExpTileProjection] = []
        packed.reserveCapacity(4)
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: 8) else { return nil }
            packed.append(p)
        }
        let outputDims = packed.map { $0.weight.dim(0) }
        guard let geom = geometry(
            rows: 8, inputDim: supportedInputDim, outputDims: outputDims,
            bits: packed[0].bits, groupSize: packed[0].groupSize),
            geom.rowsPerThreadgroup == 4
        else { return nil }
        for p in packed {
            guard p.bits == supportedBits, p.groupSize == supportedGroupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.weight.dim(1) == supportedInputDim * supportedBits / 32,
                p.scales.shape == [p.weight.dim(0), supportedInputDim / supportedGroupSize],
                p.biases.shape == p.scales.shape
            else { return nil }
        }
        let key = kindKey(
            outputDims: outputDims, rows: 8, geometry: geom, dtype: packed[0].scales.dtype)
        guard lock.withLock({ twoOutputVerdicts[key] == true }) else { return nil }
        let useOpt = lock.withLock { optVerdicts[key] == true }
        return applyPairTwo(
            first: first, second: second, projections: packed, geometry: geom, useOpt: useOpt)
    }

    private static func kindKey(
        outputDims: [Int], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), dtype: DType
    ) -> String {
        let sizes = outputDims.map(String.init).joined(separator: "/")
        return "local_fold b8 g64 k2048 n\(sizes) rows\(rows) r\(geometry.rowsPerSimdgroup) tc\(geometry.rowsPerThreadgroup) \(dtype)"
    }

    /// Project `x` (`[..., 2048]`, `bfloat16`) through 2 or 4 packed 8-bit g64
    /// projections (`[8192, 512, 512, 128]` or `[8192, 2048]`). Uses the exact
    /// local tile fold for `rows in 3...8` when `tile == true`, otherwise
    /// returns nil so the caller falls back to `Qwen4ExpAffineQMV.tryMulti` or
    /// per-linear calls.
    ///
    /// `pair`: the two four-row windows `x` joins. Where the two-input launch
    /// was checked it reads them in place and `x` is never evaluated.
    static func project(
        _ x: MLXArray, _ linears: [Linear], tile: Bool, pair: (MLXArray, MLXArray)? = nil
    ) -> [MLXArray]? {
        guard isEnabled, tile,
            Device.defaultDevice().deviceType == .gpu,
            x.ndim >= 2, x.dtype == .bfloat16,
            x.dim(-1) == supportedInputDim,
            linears.count == 2 || linears.count == 4
        else { return nil }
        let rows = x.size / supportedInputDim
        var packed: [Qwen4ExpTileProjection] = []
        packed.reserveCapacity(linears.count)
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: rows == 8 ? 4 : rows) else {
                return nil
            }
            packed.append(p)
        }
        let outputDims = packed.map { $0.weight.dim(0) }
        // Both windows read in place (`Qwen4ExpPairAttention`).
        if rows == 8, let pair, let other = Qwen4ExpPairAttention.attention(pair, packed) {
            return other
        }
        if ((2 ... 4).contains(rows) || (rows == 8 && outputDims == [8192, 512, 512, 128])),
            outputDims == [8192, 512, 512, 128] || outputDims == [8192, 2048],
            let fast = Qwen4ExpVerifyFold8.projectPacked(x, packed, rows: rows)
        {
            return fast
        }
        guard let geom = geometry(
            rows: rows, inputDim: supportedInputDim, outputDims: outputDims,
            bits: packed[0].bits, groupSize: packed[0].groupSize)
        else { return nil }
        for p in packed {
            guard p.bits == supportedBits, p.groupSize == supportedGroupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.weight.dim(1) == supportedInputDim * supportedBits / 32,
                p.scales.shape == [p.weight.dim(0), supportedInputDim / supportedGroupSize],
                p.biases.shape == p.scales.shape
            else { return nil }
        }
        let key = kindKey(
            outputDims: outputDims, rows: rows, geometry: geom, dtype: packed[0].scales.dtype)
        guard ensureVerdict(key: key, projections: packed, rows: rows, geometry: geom, when: "first use")
        else { return nil }
        let leading = Array(x.shape.dropLast())
        let useOpt = lock.withLock { optVerdicts[key] == true }
        if let pair, rows == 8, pair.0.size == x.size / 2, pair.1.size == pair.0.size,
            pair.0.dtype == x.dtype, pair.1.dtype == x.dtype,
            lock.withLock({ verdicts[pairKey(key)] }) == true
        {
            return apply(
                x: x, projections: packed, rows: rows, leading: leading, geometry: geom,
                pair: pair, useOpt: useOpt)
        }
        return apply(
            x: x, projections: packed, rows: rows, leading: leading, geometry: geom,
            useOpt: useOpt)
    }

    private static func pairKey(_ key: String) -> String { key + " two inputs" }

    /// Load-time self-check for every supported verify width `3 ... maxRows`.
    static func preCheck(_ linears: [Linear]) -> (checked: Int, failed: Int) {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            linears.count == 2 || linears.count == 4
        else { return (0, 0) }
        var packed: [Qwen4ExpTileProjection] = []
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: 3),
                p.bits == supportedBits, p.groupSize == supportedGroupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.weight.dim(1) == supportedInputDim * supportedBits / 32,
                p.scales.shape == [p.weight.dim(0), supportedInputDim / supportedGroupSize],
                p.biases.shape == p.scales.shape
            else {
                return (0, 0)
            }
            packed.append(p)
        }
        let outputDims = packed.map { $0.weight.dim(0) }
        if outputDims == [8192, 512, 512, 128] || outputDims == [8192, 2048] {
            _ = Qwen4ExpVerifyFold8.preCheckPacked(
                packed, widths: outputDims.count == 2 ? [1, 2, 3, 4] : [2, 3, 4, 8])
            if outputDims.count == 4 {
                Qwen4ExpPairAttention.prepareAttention(packed) {
                    Qwen4ExpVerifyFold8.projectPacked($0, packed, rows: 8)
                }
            }
        }
        var checked = 0
        var failed = 0
        for rows in 3 ... maxRows {
            guard let geom = geometry(
                rows: rows, inputDim: supportedInputDim, outputDims: outputDims,
                bits: packed[0].bits, groupSize: packed[0].groupSize)
            else { continue }
            let key = kindKey(
                outputDims: outputDims, rows: rows, geometry: geom, dtype: packed[0].scales.dtype)
            if lock.withLock({ verdicts[key] }) != nil { continue }
            checked += 1
            if !ensureVerdict(
                key: key, projections: packed, rows: rows, geometry: geom, when: "load")
            {
                failed += 1
            } else {
                if rows == 8, geom.rowsPerThreadgroup == 4, linears.count == 4,
                    Qwen4ExpVerifyTile8.pairSplitEnabled
                {
                    let pairChecked = (try? withError { fault -> Bool in
                        let same = selfCheck(
                            projections: packed, rows: rows, geometry: geom, pair: true)
                        try fault.check()
                        return same
                    }) ?? false
                    lock.withLock { verdicts[pairKey(key)] = pairChecked }
                    let msg = "[qwen4-local-tile-fold] two inputs: \(pairChecked ? "ok" : "kept joined")\n"
                    FileHandle.standardError.write(Data(msg.utf8))
                }
                if optEnabled, geom.rowsPerThreadgroup * geom.rowsPerSimdgroup <= 16,
                    rows % geom.rowsPerThreadgroup == 0,
                    packed[0].scales.dtype.size == 2,
                    lock.withLock({ optVerdicts[key] }) == nil
                {
                    let optExact = (try? withError { fault -> Bool in
                        var ok = selfCheck(
                            projections: packed, rows: rows, geometry: geom, useOpt: true)
                        if ok, lock.withLock({ verdicts[pairKey(key)] }) == true {
                            ok = selfCheck(
                                projections: packed, rows: rows, geometry: geom, pair: true,
                                useOpt: true)
                        }
                        try fault.check()
                        return ok
                    }) ?? false
                    var optWon = false
                    if optExact {
                        let probes = (0 ..< 3).map { i in
                            (MLXRandom.normal(
                                [rows, supportedInputDim],
                                key: MLXRandom.key(UInt64(9_400 + rows * 8 + i)))
                                * [Float(0.5), 4, 0.01][i]).asType(.bfloat16)
                        }
                        eval(probes)
                        optWon = (try? Qwen4ExpKernelChoice.preferAlternative(
                            "local tile fold opt \(key)", outputs: linears.count
                        ) { alt, i in
                            apply(
                                x: probes[i], projections: packed, rows: rows, leading: [rows],
                                geometry: geom, useOpt: alt) ?? []
                        }) ?? false
                    }
                    lock.withLock { optVerdicts[key] = optExact && optWon }
                }
                if rows == 8, geom.rowsPerThreadgroup == 4, linears.count == 4,
                    twoOutputsEnabled, lock.withLock({ verdicts[pairKey(key)] }) == true,
                    lock.withLock({ twoOutputVerdicts[key] }) == nil
                {
                    let useOpt = lock.withLock { optVerdicts[key] == true }
                    let twoExact = (try? withError { fault -> Bool in
                        let ok = selfCheckPairTwo(
                            projections: packed, geometry: geom, useOpt: useOpt)
                        try fault.check()
                        return ok
                    }) ?? false
                    var twoWon = false
                    if twoExact {
                        let probes: [(a: MLXArray, b: MLXArray, both: MLXArray)] = (0 ..< 3).map { i in
                            let s = [Float(0.5), 4, 0.01][i]
                            let a = (MLXRandom.normal(
                                [1, 4, supportedInputDim],
                                key: MLXRandom.key(UInt64(9_500 + i * 2))) * s).asType(.bfloat16)
                            let b = (MLXRandom.normal(
                                [1, 4, supportedInputDim],
                                key: MLXRandom.key(UInt64(9_500 + i * 2 + 1))) * s).asType(.bfloat16)
                            let both = concatenated([a, b], axis: 1)
                            return (a, b, both)
                        }
                        eval(probes.flatMap { [$0.a, $0.b, $0.both] })
                        twoWon = (try? Qwen4ExpKernelChoice.preferAlternative(
                            "local tile fold pair two \(key)", outputs: 8
                        ) { alt, i in
                            let p = probes[i]
                            if alt {
                                guard let res = applyPairTwo(
                                    first: p.a, second: p.b, projections: packed, geometry: geom,
                                    useOpt: useOpt)
                                else { return [] }
                                return res.0 + res.1
                            } else {
                                guard let joined = apply(
                                    x: p.both, projections: packed, rows: 8, leading: [1, 8],
                                    geometry: geom, pair: (p.a, p.b), useOpt: useOpt)
                                else { return [] }
                                return joined.map { $0[0..., 0 ..< 4, 0...] }
                                    + joined.map { $0[0..., 4 ..< 8, 0...] }
                            }
                        }) ?? false
                    }
                    lock.withLock { twoOutputVerdicts[key] = twoExact && twoWon }
                }
            }
        }
        return (checked, failed)
    }

    private static func selfCheckPairTwo(
        projections: [Qwen4ExpTileProjection],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        useOpt: Bool
    ) -> Bool {
        let a = (MLXRandom.normal([1, 4, supportedInputDim], key: MLXRandom.key(9_511))
            * Float(0.5)).asType(.bfloat16)
        let b = (MLXRandom.normal([1, 4, supportedInputDim], key: MLXRandom.key(9_512))
            * Float(0.5)).asType(.bfloat16)
        let both = concatenated([a, b], axis: 1)
        guard
            let got = applyPairTwo(
                first: a, second: b, projections: projections, geometry: geometry, useOpt: useOpt),
            let want = apply(
                x: both, projections: projections, rows: 8, leading: [1, 8], geometry: geometry,
                pair: (a, b), useOpt: useOpt)
        else { return false }
        let refs = want.map { $0[0..., 0 ..< 4, 0...] } + want.map { $0[0..., 4 ..< 8, 0...] }
        let gots = got.0 + got.1
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(gots + refs)
        for (lhs, rhs) in zip(gots, refs) {
            guard lhs.shape == rhs.shape, lhs.dtype == rhs.dtype, lhs.dtype.size == 2 else {
                return false
            }
            let differing = notEqual(lhs.view(dtype: .uint16), rhs.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
            if differing != 0 { return false }
        }
        return true
    }

    private static func ensureVerdict(
        key: String, projections: [Qwen4ExpTileProjection], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), when: String
    ) -> Bool {
        if let known = lock.withLock({ verdicts[key] }) { return known }
        let ok = selfCheck(projections: projections, rows: rows, geometry: geometry)
        lock.withLock { verdicts[key] = ok }
        let msg =
            "[qwen4-local-tile-fold] "
            + (ok ? "self-check ok (\(when)) \(key)\n"
                : "self-check MISMATCH (\(when)) \(key): keeps fallback\n")
        FileHandle.standardError.write(Data(msg.utf8))
        return ok
    }

    private static func selfCheck(
        projections: [Qwen4ExpTileProjection], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), pair: Bool = false,
        useOpt: Bool = false
    ) -> Bool {
        let probe =
            (MLXRandom.normal([rows, supportedInputDim], key: MLXRandom.key(UInt64(9_311 + rows)))
            * Float(0.5)).asType(.bfloat16)
        guard
            let got = apply(
                x: probe, projections: projections, rows: rows, leading: [rows], geometry: geometry,
                pair: pair ? (probe[0 ..< rows / 2], probe[rows / 2 ..< rows]) : nil,
                useOpt: useOpt)
        else { return false }
        var perRow: [[MLXArray]] = []
        for row in 0 ..< rows {
            guard
                let one = Qwen4ExpAffineQMV.tryMulti(
                    x: probe[row ..< row + 1], projections: projections, tile: false),
                one.count == projections.count
            else { return false }
            perRow.append(one)
        }
        let wanted = projections.indices.map { p in
            concatenated(perRow.map { $0[p].reshaped(1, projections[p].weight.dim(0)) }, axis: 0)
        }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got + wanted)
        for (a, b) in zip(got, wanted) {
            guard a.shape == b.shape, a.dtype == b.dtype, a.dtype.size == 2 else { return false }
            let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
            if differing != 0 { return false }
        }
        return true
    }

    private struct LaunchKey: Hashable {
        let dtype: DType
        let rows: Int
        let used: Int
        let n0: Int
        let n1: Int
        let n2: Int
        let n3: Int
        let r: Int
        let tc: Int
        let leading0: Int
        let leading1: Int
        let leadingCount: Int
        let pair: Bool
        let opt: Bool
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var tokenScalars: [Int: MLXArray] = [:]

    private static func cachedTokenScalar(_ rows: Int) -> MLXArray {
        launchLock.withLock {
            if let hit = tokenScalars[rows] { return hit }
            let arr = MLXArray(Int32(rows))
            eval(arr)
            if tokenScalars.count < 32 { tokenScalars[rows] = arr }
            return arr
        }
    }

    private static func apply(
        x: MLXArray, projections: [Qwen4ExpTileProjection], rows: Int, leading: [Int],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        pair: (MLXArray, MLXArray)? = nil,
        useOpt: Bool = false
    ) -> [MLXArray]? {
        let used = projections.count
        guard used == 2 || used == 4, pair == nil || leading.count <= 2 else { return nil }
        let first = projections[0]
        let r = geometry.rowsPerSimdgroup
        let tc = geometry.rowsPerThreadgroup
        let optActive =
            useOpt && first.scales.dtype.size == 2 && (tc * r <= 16) && (rows % tc == 0)
        let chunks = (rows + tc - 1) / tc
        var padded = projections
        while padded.count < 4 { padded.append(first) }
        let sizes = padded.map { $0.weight.dim(0) }
        let tiles = sizes.map { ($0 + 2 * r - 1) / (2 * r) }
        let totalTiles = tiles[0 ..< used].reduce(0, +)
        var inputs: [MLXArray] = pair.map { [$0.0, $0.1] } ?? [x]
        for p in padded { inputs += [p.weight, p.scales, p.biases] }
        inputs.append(cachedTokenScalar(rows))
        let outputs: [MLXArray]
        let selectedKernel: MLXFast.MLXFastKernel =
            optActive
            ? (pair == nil ? optKernel : optPairKernel)
            : (pair == nil ? kernel : pairKernel)
        if leading.count <= 2 {
            let key = LaunchKey(
                dtype: first.scales.dtype, rows: rows, used: used,
                n0: sizes[0], n1: sizes[1], n2: sizes[2], n3: sizes[3],
                r: r, tc: tc,
                leading0: leading.count > 0 ? leading[0] : 0,
                leading1: leading.count > 1 ? leading[1] : 0,
                leadingCount: leading.count, pair: pair != nil, opt: optActive)
            let launch: MLXFast.MLXFastKernel.Launch = launchLock.withLock {
                if let cached = launchCache[key] { return cached }
                let outputShapes: [[Int]] = (0 ..< 4).map { idx in
                    idx < used ? (leading + [sizes[idx]]) : [1]
                }
                let built = selectedKernel.prepare(
                    template: [
                        ("T", first.scales.dtype),
                        ("K_SIZE", supportedInputDim),
                        ("N0", sizes[0]), ("N1", sizes[1]), ("N2", sizes[2]), ("N3", sizes[3]),
                        ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                        ("T3", tiles[0] + tiles[1] + tiles[2]),
                        ("ROWS", r),
                        ("TOKENS_PER_TG", tc),
                        ("PARTIAL", rows % tc == 0 ? 0 : 1),
                    ],
                    grid: (32, 2 * chunks, totalTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: outputShapes,
                    outputDTypes: Array(repeating: first.scales.dtype, count: 4))
                if launchCache.count < 64 { launchCache[key] = built }
                return built
            }
            outputs = launch(inputs)
        } else {
            let outputShapes: [[Int]] = (0 ..< 4).map { idx in
                idx < used ? (leading + [sizes[idx]]) : [1]
            }
            outputs = selectedKernel(
                inputs,
                template: [
                    ("T", first.scales.dtype),
                    ("K_SIZE", supportedInputDim),
                    ("N0", sizes[0]), ("N1", sizes[1]), ("N2", sizes[2]), ("N3", sizes[3]),
                    ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                    ("T3", tiles[0] + tiles[1] + tiles[2]),
                    ("ROWS", r),
                    ("TOKENS_PER_TG", tc),
                    ("PARTIAL", rows % tc == 0 ? 0 : 1),
                ],
                grid: (32, 2 * chunks, totalTiles),
                threadGroup: (32, 2, 1),
                outputShapes: outputShapes,
                outputDTypes: Array(repeating: first.scales.dtype, count: 4))
        }
        guard outputs.count == 4 else { return nil }
        return Array(outputs[0 ..< used])
    }

    private static let kernelHeader = """
        using namespace metal;

        template <typename T, int N>
        inline float local_qmv8_load_vector(const device T* x, thread float* xt) {
            float sum = 0.0f;
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
            return sum;
        }

        template <int N>
        inline void local_qmv8_unpack(const device uint8_t* w, thread float* wf) {
            for (int i = 0; i < N; ++i) {
                wf[i] = w[i];
            }
        }

        template <int N>
        inline float local_qmv8_qdot_unpacked(
            const thread float* wf,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
            float accum = 0.0f;
            for (int i = 0; i < N; ++i) {
                accum += xt[i] * wf[i];
            }
            return scale * accum + sum * bias;
        }
        """

    private struct PairTwoKey: Hashable {
        let dtype: DType
        let n0: Int
        let n1: Int
        let n2: Int
        let n3: Int
        let r: Int
        let opt: Bool
    }
    nonisolated(unsafe) private static var pairTwoCache:
        [PairTwoKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func applyPairTwo(
        first: MLXArray, second: MLXArray, projections: [Qwen4ExpTileProjection],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), useOpt: Bool
    ) -> ([MLXArray], [MLXArray])? {
        guard projections.count == 4 else { return nil }
        let p0 = projections[0]
        let r = geometry.rowsPerSimdgroup
        let tc = geometry.rowsPerThreadgroup
        let optActive = useOpt && p0.scales.dtype.size == 2 && (tc * r <= 16)
        let sizes = projections.map { $0.weight.dim(0) }
        let tiles = sizes.map { ($0 + 2 * r - 1) / (2 * r) }
        let totalTiles = tiles.reduce(0, +)
        var inputs: [MLXArray] = [first, second]
        for p in projections { inputs += [p.weight, p.scales, p.biases] }
        inputs.append(cachedTokenScalar(8))
        let k = PairTwoKey(
            dtype: p0.scales.dtype, n0: sizes[0], n1: sizes[1], n2: sizes[2], n3: sizes[3],
            r: r, opt: optActive)
        let launch: MLXFast.MLXFastKernel.Launch = launchLock.withLock {
            if let cached = pairTwoCache[k] { return cached }
            var outputShapes: [[Int]] = []
            for s in sizes {
                outputShapes.append([1, 4, s])
                outputShapes.append([1, 4, s])
            }
            let selected = optActive ? optPairTwoKernel : pairTwoKernel
            let built = selected.prepare(
                template: [
                    ("T", p0.scales.dtype),
                    ("K_SIZE", supportedInputDim),
                    ("N0", sizes[0]), ("N1", sizes[1]), ("N2", sizes[2]), ("N3", sizes[3]),
                    ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                    ("T3", tiles[0] + tiles[1] + tiles[2]),
                    ("ROWS", r),
                    ("TOKENS_PER_TG", tc),
                    ("PARTIAL", 0),
                ],
                grid: (32, 4, totalTiles),
                threadGroup: (32, 2, 1),
                outputShapes: outputShapes,
                outputDTypes: Array(repeating: p0.scales.dtype, count: 8))
            if pairTwoCache.count < 32 { pairTwoCache[k] = built }
            return built
        }
        let out = launch(inputs)
        guard out.count == 8 else { return nil }
        return ([out[0], out[2], out[4], out[6]], [out[1], out[3], out[5], out[7]])
    }

    private static let kernel = makeKernel(pair: false)
    /// Token group 0 reads `x`, token group 1 reads `x2`.
    private static let pairKernel = makeKernel(pair: true)
    private static let pairTwoKernel = makeKernel(pair: true, twoOutputs: true)
    private static let optKernel = makeOptKernel(pair: false)
    private static let optPairKernel = makeOptKernel(pair: true)
    private static let optPairTwoKernel = makeOptKernel(pair: true, twoOutputs: true)

    private static func makeOptKernel(pair: Bool, twoOutputs: Bool = false) -> MLXFast.MLXFastKernel {
      let outNames = twoOutputs
          ? ["y0a", "y0b", "y1a", "y1b", "y2a", "y2b", "y3a", "y3b"]
          : ["y0", "y1", "y2", "y3"]
      let ptrExpr = twoOutputs
          ? "((chunk == 0u) ? (proj == 0 ? y0a : (proj == 1 ? y1a : (proj == 2 ? y2a : y3a))) : (proj == 0 ? y0b : (proj == 1 ? y1b : (proj == 2 ? y2b : y3b))))"
          : "(proj == 0 ? y0 : (proj == 1 ? y1 : (proj == 2 ? y2 : y3)))"
      let storeExpr = twoOutputs
          ? "y[t * N_SIZE + out_row + r] = T(value);"
          : "y[(int(chunk) * TC + t) * N_SIZE + out_row + r] = T(value);"
      return MLXFast.metalKernel(
        name: "qwen4_local_affine_qmv8_opt" + (pair ? (twoOutputs ? "_two_outputs" : "_two_inputs") : ""),
        inputNames: (pair ? ["x", "x2"] : ["x"]) + [
            "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "tokens",
        ],
        outputNames: outNames,
        source: """
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                          "packed loads need only scalar alignment");
            constexpr int R = ROWS;
            constexpr int TC = TOKENS_PER_TG;
            constexpr int BN = 2 * R;
            constexpr int NV = TC * R;
            constexpr int NP = NV <= 4 ? 4 : (NV <= 8 ? 8 : 16);
            static_assert(K_SIZE == 2048 && NV <= 16, "K=2048, NV<=16");
            constexpr bool N_TAIL = (N0 % BN) != 0 || (N1 % BN) != 0
                || (N2 % BN) != 0 || (N3 % BN) != 0;
            const uint tile_all = threadgroup_position_in_grid.z;
            const int proj = tile_all < uint(T1) ? 0
                : (tile_all < uint(T2) ? 1 : (tile_all < uint(T3) ? 2 : 3));
            const int N_SIZE = proj == 0 ? N0 : (proj == 1 ? N1 : (proj == 2 ? N2 : N3));
            const device uint32_t* w = proj == 0 ? w0 : (proj == 1 ? w1 : (proj == 2 ? w2 : w3));
            const device T* scales = proj == 0 ? scales0
                : (proj == 1 ? scales1 : (proj == 2 ? scales2 : scales3));
            const device T* biases = proj == 0 ? biases0
                : (proj == 1 ? biases1 : (proj == 2 ? biases2 : biases3));
            uint chunk = threadgroup_position_in_grid.y;
            device T* y = \(ptrExpr);
            uint n_tile = tile_all - uint(proj == 0 ? 0 : (proj == 1 ? T1 : (proj == 2 ? T2 : T3)));
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            int out_row = int(n_tile) * BN + int(sg) * R;
            if (N_TAIL && out_row >= N_SIZE) {
              return;
            }
            const int rows_here = N_TAIL ? min(R, N_SIZE - out_row) : R;
            const device T* xp = \(pair ? "(chunk == 0u ? x : x2)" : "x + int(chunk) * TC * K_SIZE");
            uint factors[R] = {};
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < R; ++r) {
              if (r < rows_here) {
                const uint gi = uint(out_row + r) * 32u + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
              }
            }
            float result[TC][R] = {};
            for (uint step = 0; step < 8u; ++step) {
              const uint col = step * 256u + lane * 8u;
              const ushort owner = ushort(step * 4u + lane / 8u);
              uint2 pw[R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                if (r < rows_here) {
                  pw[r] = uint2(*(const device packed_uint2*)(
                      w + (out_row + r) * 512 + int(col / 4u)));
                }
              }
              half4 lo[R], hi[R];
              float s[R], b[R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                if (r < rows_here) {
                  lo[r] = half4(as_type<uchar4>(pw[r].x));
                  hi[r] = half4(as_type<uchar4>(pw[r].y));
                  const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                  s[r] = float(as_type<T>(sb.x));
                  b[r] = float(as_type<T>(sb.y));
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                const device packed_ushort4* a =
                    (const device packed_ushort4*)(xp + t * K_SIZE + col);
                const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
                float sum = 0.0f;
                for (int j = 0; j < 4; ++j) sum += u[j];
                for (int j = 0; j < 4; ++j) sum += v[j];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < R; ++r) {
                  if (r < rows_here) {
                    float dot8 = 0.0f;
                    for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
                    for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
                    result[t][r] += s[r] * dot8 + sum * b[r];
                  }
                }
              }
            }
            float flat[NP];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NP; ++i) flat[i] = i < NV ? result[i / R][i % R] : 0.0f;
            const float value = qwen4_lane_sum<NP>(flat, lane);
            if (lane < uint(NV)) {
              const int t = int(lane) / R;
              const int r = int(lane) % R;
              if (r < rows_here) {
                \(storeExpr)
              }
            }
            """,
        header: Qwen4ExpLaneSums.header + "\nusing namespace metal;\n",
        ensureRowContiguous: true)
    }

    private static func makeKernel(pair: Bool, twoOutputs: Bool = false) -> MLXFast.MLXFastKernel {
      let outNames = twoOutputs
          ? ["y0a", "y0b", "y1a", "y1b", "y2a", "y2b", "y3a", "y3b"]
          : ["y0", "y1", "y2", "y3"]
      let ptrExpr = twoOutputs
          ? "((chunk == 0u) ? (proj == 0 ? y0a : (proj == 1 ? y1a : (proj == 2 ? y2a : y3a))) : (proj == 0 ? y0b : (proj == 1 ? y1b : (proj == 2 ? y2b : y3b))))"
          : "(proj == 0 ? y0 : (proj == 1 ? y1 : (proj == 2 ? y2 : y3)))"
      let storeExpr = twoOutputs
          ? "y[t * N_SIZE + n] = T(r);"
          : "y[(int(chunk) * TC + t) * N_SIZE + n] = T(r);"
      return MLXFast.metalKernel(
        name: "qwen4_local_affine_qmv8_tile_fold" + (pair ? (twoOutputs ? "_two_outputs" : "_two_inputs") : ""),
        inputNames: (pair ? ["x", "x2"] : ["x"]) + [
            "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "tokens",
        ],
        outputNames: outNames,
        source: """
            constexpr int PF = 4;
            constexpr int BP = 4;
            constexpr int PPT = 2;
            constexpr int VPT = PF * PPT;
            constexpr int BLOCK = VPT * 32;
            constexpr int GS = 64;
            constexpr int SCALE_STEP = GS / VPT;
            constexpr int R = ROWS;
            constexpr int TC = TOKENS_PER_TG;
            constexpr int BN = 2 * R;
            static_assert(K_SIZE % BLOCK == 0, "whole blocks only");
            constexpr bool N_TAIL = (N0 % BN) != 0 || (N1 % BN) != 0
                || (N2 % BN) != 0 || (N3 % BN) != 0;
            const uint tile_all = threadgroup_position_in_grid.z;
            const int proj = tile_all < uint(T1) ? 0
                : (tile_all < uint(T2) ? 1 : (tile_all < uint(T3) ? 2 : 3));
            const int N_SIZE = proj == 0 ? N0 : (proj == 1 ? N1 : (proj == 2 ? N2 : N3));
            const device uint32_t* w = proj == 0 ? w0 : (proj == 1 ? w1 : (proj == 2 ? w2 : w3));
            const device T* scales = proj == 0 ? scales0
                : (proj == 1 ? scales1 : (proj == 2 ? scales2 : scales3));
            const device T* biases = proj == 0 ? biases0
                : (proj == 1 ? biases1 : (proj == 2 ? biases2 : biases3));
            uint chunk = threadgroup_position_in_grid.y;
            device T* y = \(ptrExpr);
            uint n_tile = tile_all - uint(proj == 0 ? 0 : (proj == 1 ? T1 : (proj == 2 ? T2 : T3)));
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            int out_row = int(n_tile) * BN + int(sg) * R;
            if (N_TAIL && out_row >= N_SIZE) {
              return;
            }
            const int rows_here = N_TAIL ? min(R, N_SIZE - out_row) : R;
            int in_vec_size_w = K_SIZE * BP / PF;
            int in_vec_size_g = K_SIZE / GS;
            const device uint8_t* ws = (const device uint8_t*)w
                + out_row * in_vec_size_w + int(lane) * PPT * BP;
            auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
            auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
            const device T* xp = \(pair ? "(chunk == 0u ? x : x2)" : "x + int(chunk) * TC * K_SIZE") + int(lane) * VPT;
            const int count = PARTIAL ? min(TC, int(tokens) - int(chunk) * TC) : TC;
            float result[TC][R];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              _Pragma("clang loop unroll(full)")
              for (int row = 0; row < R; ++row) result[t][row] = 0.0f;
            }
            for (int k = 0; k < K_SIZE; k += BLOCK) {
              float xv[TC][VPT];
              float sums[TC];
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                if (!PARTIAL || t < count) {
                  sums[t] = local_qmv8_load_vector<T, VPT>(xp + t * K_SIZE, xv[t]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int row = 0; row < R; ++row) {
                if (row < rows_here) {
                  float wf[VPT];
                  local_qmv8_unpack<VPT>(ws + row * in_vec_size_w, wf);
                  const float s = float(sc[row * in_vec_size_g]);
                  const float b = float(bs[row * in_vec_size_g]);
                  _Pragma("clang loop unroll(full)")
                  for (int t = 0; t < TC; ++t) {
                    if (!PARTIAL || t < count) {
                      result[t][row] += local_qmv8_qdot_unpacked<VPT>(wf, xv[t], s, b, sums[t]);
                    }
                  }
                }
              }
              ws += BLOCK * BP / PF;
              sc += BLOCK / GS;
              bs += BLOCK / GS;
              xp += BLOCK;
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              if (PARTIAL && t >= count) {
                break;
              }
              _Pragma("clang loop unroll(full)")
              for (int row = 0; row < R; ++row) {
                int n = out_row + row;
                float r = simd_sum(result[t][row]);
                if (lane == 0 && row < rows_here) {
                  \(storeExpr)
                }
              }
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)
    }
}
