// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Multi-projection 8-bit group-64 affine QMV fold for K = 2048 decode/verify:
//   - USED = 2 (`[8192, 2048]` PLE `keyProj` + `valueProj`, W = 1...4)
//   - USED = 4 (`[8192, 512, 512, 128]` / `[8192, 512, 512, 640]` QSA, W = 2...4, 8)
//
// Uses `Qwen4ExpVerifyTile8`'s `packed_uint2` weight load, `half4(uchar4)` byte
// expansion, `packed_ushort4` activation load, 32-lane `(scale, bias)`
// `simd_shuffle` strip with per-bank `min(start, n_size - ROWS)` clamping, and
// `Qwen4ExpLaneSums` butterfly reductions (`DARKBLOOM_QWEN4_LANE_SUMS`).
// Neon Strike 1 upgrade:
//   - Races both zero-barrier unstaged routes (`ROWS = 3, 4`) and cooperative
//     8-simdgroup SOA TG-staged routes (`<= 9.0 KB` TG mem, 0 bank conflicts,
//     1-row weight unpack) against the runtime baseline via `Qwen4ExpKernelChoice`.
//   - Adds split two-input `TC = 8` launch (`pair: (a, b)`) so lockstep paired
//     QSA avoids `concatenated([a, b])` materialization.
// Arithmetic matches 1-row `Qwen4ExpAffineQMV` bit-for-bit (`uint16` verified).
// Kill switches: `DARKBLOOM_QWEN4_VERIFY_FOLD8=0`,
//                `DARKBLOOM_QWEN4_VERIFY_FOLD8_STAGED=0`,
//                `DARKBLOOM_QWEN4_PAIR_QSA=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpVerifyFold8 {
    static let environmentKey = "DARKBLOOM_QWEN4_VERIFY_FOLD8"
    static let rowsEnvironmentKey = "DARKBLOOM_QWEN4_VERIFY_FOLD8_ROWS"
    static let stagedEnvironmentKey = "DARKBLOOM_QWEN4_VERIFY_FOLD8_STAGED"
    static let supportedInputDim = 2_048
    static let supportedBits = 8
    static let supportedGroupSize = 64

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static let stagedEnabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[stagedEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Pair QSA `[8192, 512, 512, 128]` across lockstep windows (`TC=8`).
    /// Kill switch: `DARKBLOOM_QWEN4_PAIR_QSA=0`.
    static let pairQSAEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let rowsOverride: Int? = {
        guard let raw = Qwen4ExpEnvironment.snapshot[rowsEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw), v == 3 || v == 4
        else { return nil }
        return v
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    enum RouteMode: Hashable {
        case unstaged(rowsPerSG: Int)
        case staged(rowsPerSG: Int, chunk: Int)

        var rowsPerSG: Int {
            switch self {
            case .unstaged(let r), .staged(let r, _): return r
            }
        }

        var simdgroupsPerTG: Int {
            switch self {
            case .unstaged: return 2
            case .staged: return 8
            }
        }

        var label: String {
            switch self {
            case .unstaged(let r): return "r\(r)"
            case .staged(let r, let c): return "staged-r\(r)-c\(c)"
            }
        }
    }

    private struct VerdictKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
    }

    private struct VerdictValue: Equatable {
        let exactPassed: Bool
        let mode: RouteMode?
        let pairVerified: Bool
    }

    private struct MetaKey: Hashable {
        let sizes: [Int]
        let span: Int
    }

    private struct LaunchKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
        let mode: RouteMode
        let leading: [Int]
        let isPair: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [VerdictKey: VerdictValue] = [:]
    nonisolated(unsafe) private static var metaCache: [MetaKey: (meta: MLXArray, totalTiles: Int)] = [:]
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    /// Fused 2-bank projection for PLE `keyProj` + `valueProj` at `W = 1...4`.
    static func projectPair(
        _ x: MLXArray, _ first: Linear, _ second: Linear
    ) -> (MLXArray, MLXArray)? {
        guard isEnabled,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMV.isEnabled(),
            x.ndim >= 2, x.dtype == .bfloat16, x.dim(-1) == supportedInputDim
        else { return nil }
        let rows = x.size / supportedInputDim
        guard (1 ... 4).contains(rows),
            let p0 = Qwen4ExpMoEDecodeFolds.qmvPacking(first, rows: rows),
            let p1 = Qwen4ExpMoEDecodeFolds.qmvPacking(second, rows: rows),
            let out = projectPacked(x, [p0, p1], rows: rows, requireTileFlag: false),
            out.count == 2
        else { return nil }
        return (out[0], out[1])
    }

    /// Multi-bank (`2` or `4`) projection for already-unpacked `Qwen4ExpTileProjection`s.
    static func projectPacked(
        _ x: MLXArray, _ projections: [Qwen4ExpTileProjection], rows: Int,
        requireTileFlag: Bool = true, pair: (MLXArray, MLXArray)? = nil
    ) -> [MLXArray]? {
        let used = projections.count
        guard isEnabled,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            !requireTileFlag || Qwen4ExpTileQMV.enabledInProcess,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMV.isEnabled(),
            x.ndim >= 2, x.dtype == .bfloat16, x.dim(-1) == supportedInputDim,
            x.size == rows * supportedInputDim,
            (used == 2 && (1 ... 4).contains(rows))
                || (used == 4 && ((2 ... 4).contains(rows) || (rows == 8 && pairQSAEnabled))),
            validate(projections, minRows: 4)
        else { return nil }
        let sizes = projections.map { $0.weight.dim(0) }
        let vKey = VerdictKey(sizes: sizes, tokenRows: rows)
        guard let verdict = ensureVerdict(key: vKey, projections: projections, when: "first use"),
            let mode = verdict.mode
        else { return nil }
        let leading = Array(x.shape.dropLast())
        let usePair: (MLXArray, MLXArray)?
        if let pair, used == 4, rows == 8, verdict.pairVerified,
            pair.0.size == x.size / 2, pair.1.size == pair.0.size,
            pair.0.dtype == x.dtype, pair.1.dtype == x.dtype
        {
            usePair = pair
        } else {
            usePair = nil
        }
        return dispatch(
            x: x, projections: projections, sizes: sizes, tokenRows: rows,
            mode: mode, leading: leading, pair: usePair)
    }

    /// Load-time `0-ULP` `.uint16` self-check + timing race across requested widths.
    @discardableResult
    static func preCheck(_ linears: [Linear], widths: [Int]) -> (checked: Int, failed: Int) {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            linears.count == 2 || linears.count == 4
        else { return (0, 0) }
        var packed: [Qwen4ExpTileProjection] = []
        packed.reserveCapacity(linears.count)
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: 1) else {
                return (0, 0)
            }
            packed.append(p)
        }
        return preCheckPacked(packed, widths: widths, requireTileFlag: linears.count == 4)
    }

    @discardableResult
    static func preCheckPacked(
        _ projections: [Qwen4ExpTileProjection], widths: [Int], requireTileFlag: Bool = true
    ) -> (checked: Int, failed: Int) {
        let used = projections.count
        guard isEnabled,
            !requireTileFlag || Qwen4ExpTileQMV.enabledInProcess,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            used == 2 || used == 4,
            validate(projections, minRows: 4)
        else { return (0, 0) }
        let sizes = projections.map { $0.weight.dim(0) }
        var checked = 0
        var failed = 0
        for rows in widths {
            guard (used == 2 && (1 ... 4).contains(rows))
                || (used == 4 && ((2 ... 4).contains(rows) || (rows == 8 && pairQSAEnabled)))
            else { continue }
            let key = VerdictKey(sizes: sizes, tokenRows: rows)
            if lock.withLock({ verdicts[key] }) != nil { continue }
            checked += 1
            let verdict = ensureVerdict(key: key, projections: projections, when: "load")
            if verdict?.exactPassed != true {
                failed += 1
            }
        }
        return (checked, failed)
    }

    private static func validate(_ projections: [Qwen4ExpTileProjection], minRows: Int) -> Bool {
        for p in projections {
            let n = p.weight.dim(0)
            guard p.bits == supportedBits, p.groupSize == supportedGroupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                n >= minRows,
                p.weight.dim(1) == supportedInputDim / 4,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.scales.shape == [n, supportedInputDim / supportedGroupSize],
                p.biases.shape == p.scales.shape
            else { return false }
        }
        return true
    }

    private static func candidateModes(for tokenRows: Int) -> [RouteMode] {
        var modes: [RouteMode] = []
        if tokenRows == 8 {
            modes.append(.unstaged(rowsPerSG: 2))
            if stagedEnabledInProcess {
                modes.append(.staged(rowsPerSG: 2, chunk: 1))
                modes.append(.staged(rowsPerSG: 4, chunk: 1))
            }
            return modes
        }
        let defaultUnstaged = rowsOverride ?? (tokenRows <= 2 ? 4 : 3)
        modes.append(.unstaged(rowsPerSG: defaultUnstaged))
        if rowsOverride == nil {
            let otherR = defaultUnstaged == 4 ? 3 : 4
            modes.append(.unstaged(rowsPerSG: otherR))
        }
        if stagedEnabledInProcess {
            let chunks = tokenRows == 1 ? [8] : (tokenRows == 2 ? [4, 1] : [2, 1])
            for r in [2, 4] {
                for c in chunks {
                    modes.append(.staged(rowsPerSG: r, chunk: c))
                }
            }
        }
        return modes
    }

    private static func ensureVerdict(
        key: VerdictKey, projections: [Qwen4ExpTileProjection], when: String
    ) -> VerdictValue? {
        if let known = lock.withLock({ verdicts[key] }) { return known }
        let selected = selectBestMode(
            projections: projections, sizes: key.sizes, tokenRows: key.tokenRows)
        lock.withLock {
            if verdicts.count < 64 { verdicts[key] = selected }
        }
        let label =
            "b8 g64 k2048 n\(key.sizes.map(String.init).joined(separator: "/")) rows\(key.tokenRows)"
        let desc = selected.mode.map {
            "\($0.label) (pair=\(selected.pairVerified))"
        } ?? "rejected (kept baseline)"
        let msg = "[qwen4-verify-fold8] \(when) \(label): \(desc)\n"
        FileHandle.standardError.write(Data(msg.utf8))
        return selected
    }

    private static func baselineFallback(
        x: MLXArray, projections: [Qwen4ExpTileProjection], rows: Int,
        pair: (MLXArray, MLXArray)? = nil
    ) -> [MLXArray]? {
        if projections.count == 4, (3 ... Qwen4ExpLocalTileFold.maxRows).contains(rows),
            let local = Qwen4ExpLocalTileFold.applyFallback(
                x: x, projections: projections, rows: rows, pair: pair)
        {
            return local
        }
        return Qwen4ExpAffineQMV.tryMulti(x: x, projections: projections, tile: false)
    }

    private static func selectBestMode(
        projections: [Qwen4ExpTileProjection], sizes: [Int], tokenRows: Int
    ) -> VerdictValue {
        var probes: [MLXArray] = []
        for (i, scale) in [Float(0.5), Float(4.0), Float(0.01)].enumerated() {
            let seed = UInt64(0x5646_3800 + tokenRows * 16 + i)
            let x = (MLXRandom.normal([1, tokenRows, supportedInputDim], key: MLXRandom.key(seed))
                * scale).asType(.bfloat16)
            probes.append(x)
        }
        probes.append(makeEdgeProbe(rows: tokenRows))
        CBv2DeferredHostFill.resolveBeforeEvaluation()

        var serialRefs: [[MLXArray]] = []
        var baselineRefs: [[MLXArray]] = []
        for probe in probes {
            var perRow: [[MLXArray]] = []
            perRow.reserveCapacity(tokenRows)
            for row in 0 ..< tokenRows {
                guard let one = Qwen4ExpAffineQMV.tryMulti(
                    x: probe[0..., row ..< row + 1, 0...], projections: projections, tile: false),
                    one.count == projections.count
                else { return VerdictValue(exactPassed: false, mode: nil, pairVerified: false) }
                perRow.append(one)
            }
            let serial = projections.indices.map { idx in
                concatenated(perRow.map { $0[idx].reshaped(1, 1, sizes[idx]) }, axis: 1)
            }
            guard let base = baselineFallback(x: probe, projections: projections, rows: tokenRows),
                base.count == projections.count
            else { return VerdictValue(exactPassed: false, mode: nil, pairVerified: false) }
            eval(serial + base)
            for idx in projections.indices {
                let s = serial[idx]
                let b = base[idx]
                guard s.shape == [1, tokenRows, sizes[idx]], s.dtype == .bfloat16,
                    b.shape == s.shape, b.dtype == .bfloat16,
                    notEqual(s.view(dtype: .uint16), b.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self) == 0
                else {
                    return VerdictValue(exactPassed: false, mode: nil, pairVerified: false)
                }
            }
            serialRefs.append(serial)
            baselineRefs.append(base)
        }

        let timedProbes = Array(probes.prefix(3))
        var anyExact = false
        var bestMode: RouteMode?
        var bestPairVerified = false
        let racePrefix =
            "fold8 n\(sizes.map(String.init).joined(separator: "/")) rows=\(tokenRows)"

        for mode in candidateModes(for: tokenRows) {
            var exact = true
            var pairOk = projections.count == 4 && tokenRows == 8 && Qwen4ExpVerifyTile8.pairSplitEnabled
            for (pIdx, probe) in probes.enumerated() {
                guard let got = dispatch(
                    x: probe, projections: projections, sizes: sizes,
                    tokenRows: tokenRows, mode: mode, leading: [1, tokenRows], pair: nil),
                    got.count == projections.count
                else {
                    exact = false
                    break
                }
                let pairGot: [MLXArray]?
                if pairOk {
                    let left = contiguous(probe[0..., 0 ..< 4, 0...])
                    let right = contiguous(probe[0..., 4 ..< 8, 0...])
                    pairGot = dispatch(
                        x: probe, projections: projections, sizes: sizes,
                        tokenRows: tokenRows, mode: mode, leading: [1, tokenRows],
                        pair: (left, right))
                } else {
                    pairGot = nil
                }
                eval(got + (pairGot ?? []))
                for idx in projections.indices {
                    let g = got[idx]
                    let s = serialRefs[pIdx][idx]
                    guard g.shape == s.shape, g.dtype == .bfloat16,
                        notEqual(g.view(dtype: .uint16), s.view(dtype: .uint16))
                            .asType(.int32).sum().item(Int.self) == 0
                    else {
                        exact = false
                        break
                    }
                    if pairOk {
                        if let pg = pairGot, pg.count == projections.count,
                            pg[idx].shape == s.shape, pg[idx].dtype == .bfloat16,
                            notEqual(pg[idx].view(dtype: .uint16), s.view(dtype: .uint16))
                                .asType(.int32).sum().item(Int.self) == 0
                        {
                            // exact match
                        } else {
                            pairOk = false
                        }
                    }
                }
                if !exact { break }
            }
            guard exact else { continue }
            anyExact = true

            let vsLabel = bestMode.map { "\(racePrefix) \(mode.label) vs \($0.label)" }
                ?? "\(racePrefix) \(mode.label) vs baseline"
            let wonIncumbent = (try? Qwen4ExpKernelChoice.preferAlternative(
                vsLabel, outputs: projections.count
            ) { alternative, trialIdx in
                let x = timedProbes[trialIdx % timedProbes.count]
                if alternative {
                    return dispatch(
                        x: x, projections: projections, sizes: sizes,
                        tokenRows: tokenRows, mode: mode, leading: [1, tokenRows], pair: nil) ?? []
                }
                if let current = bestMode {
                    return dispatch(
                        x: x, projections: projections, sizes: sizes,
                        tokenRows: tokenRows, mode: current, leading: [1, tokenRows], pair: nil) ?? []
                }
                return baselineFallback(x: x, projections: projections, rows: tokenRows) ?? []
            }) ?? false

            guard wonIncumbent else { continue }
            if bestMode != nil {
                let wonBaseline = (try? Qwen4ExpKernelChoice.preferAlternative(
                    "\(racePrefix) \(mode.label) vs baseline", outputs: projections.count
                ) { alternative, trialIdx in
                    let x = timedProbes[trialIdx % timedProbes.count]
                    if alternative {
                        return dispatch(
                            x: x, projections: projections, sizes: sizes,
                            tokenRows: tokenRows, mode: mode, leading: [1, tokenRows], pair: nil) ?? []
                    }
                    return baselineFallback(x: x, projections: projections, rows: tokenRows) ?? []
                }) ?? false
                guard wonBaseline else { continue }
            }
            bestMode = mode
            bestPairVerified = pairOk
        }

        return VerdictValue(exactPassed: anyExact, mode: bestMode, pairVerified: bestPairVerified)
    }

    private static func makeEdgeProbe(rows: Int) -> MLXArray {
        let minSub = Float(bitPattern: 0x0001_0000)
        let pattern: [Float] = [
            0.0, -0.0, 1.0, -1.0, 0.0625, -0.25, 64.0, -64.0,
            minSub, -minSub, 128.0, -128.0, 0.5, -0.5, 3.75, -3.75,
        ]
        var values = [Float](repeating: 0.0, count: rows * supportedInputDim)
        for row in 0 ..< rows {
            let base = row * supportedInputDim
            for col in 0 ..< supportedInputDim {
                values[base + col] = pattern[(col + row * 5) % pattern.count]
            }
        }
        return MLXArray(values, [1, rows, supportedInputDim]).asType(.bfloat16)
    }

    private static func cachedMeta(sizes: [Int], span: Int) -> (meta: MLXArray, totalTiles: Int) {
        let key = MetaKey(sizes: sizes, span: span)
        return lock.withLock {
            if let hit = metaCache[key] { return hit }
            let tiles = sizes.map { ($0 + span - 1) / span }
            let total = tiles.reduce(0, +)
            let words: [UInt32]
            if sizes.count == 2 {
                words = [UInt32(sizes[0]), UInt32(sizes[1]), UInt32(tiles[0])]
            } else {
                let t1 = tiles[0]
                let t2 = t1 + tiles[1]
                let t3 = t2 + tiles[2]
                words = [
                    UInt32(sizes[0]), UInt32(sizes[1]), UInt32(sizes[2]), UInt32(sizes[3]),
                    UInt32(t1), UInt32(t2), UInt32(t3),
                ]
            }
            let arr = MLXArray(words)
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(arr)
            let entry = (arr, total)
            if metaCache.count < 64 { metaCache[key] = entry }
            return entry
        }
    }

    private static func dispatch(
        x: MLXArray, projections: [Qwen4ExpTileProjection], sizes: [Int],
        tokenRows: Int, mode: RouteMode, leading: [Int], pair: (MLXArray, MLXArray)?
    ) -> [MLXArray]? {
        let span = mode.simdgroupsPerTG * mode.rowsPerSG
        let (meta, totalTiles) = cachedMeta(sizes: sizes, span: span)
        let lKey = LaunchKey(
            sizes: sizes, tokenRows: tokenRows, mode: mode, leading: leading, isPair: pair != nil)
        let launch: MLXFast.MLXFastKernel.Launch? = lock.withLock {
            if let hit = launchCache[lKey] { return hit }
            guard let built = makeLaunch(
                used: projections.count, sizes: sizes, totalTiles: totalTiles,
                tokenRows: tokenRows, mode: mode, leading: leading, isPair: pair != nil)
            else { return nil }
            if launchCache.count < 128 { launchCache[lKey] = built }
            return built
        }
        guard let launch else { return nil }
        var inputs: [MLXArray] = []
        inputs.reserveCapacity(3 + projections.count * 3)
        if let pair {
            inputs.append(pair.0)
            inputs.append(pair.1)
        } else {
            inputs.append(x)
        }
        for p in projections {
            inputs.append(p.weight)
            inputs.append(p.scales)
            inputs.append(p.biases)
        }
        inputs.append(meta)
        let out = launch(inputs)
        return out.count == projections.count ? out : nil
    }

    private static func makeLaunch(
        used: Int, sizes: [Int], totalTiles: Int, tokenRows: Int, mode: RouteMode,
        leading: [Int], isPair: Bool
    ) -> MLXFast.MLXFastKernel.Launch? {
        let shapes = sizes.map { leading + [$0] }
        let dtypes = Array(repeating: DType.bfloat16, count: used)
        switch mode {
        case .unstaged(let rowsPerSG):
            let kernel: MLXFast.MLXFastKernel
            if isPair {
                guard used == 4 else { return nil }
                kernel = quadPairKernel
            } else {
                kernel = used == 2 ? pairKernel : quadKernel
            }
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", tokenRows), ("ROWS", rowsPerSG)],
                grid: (32, 2, totalTiles), threadGroup: (32, 2, 1),
                outputShapes: shapes, outputDTypes: dtypes)
        case .staged(let rowsPerSG, let chunk):
            let kernel: MLXFast.MLXFastKernel
            if isPair {
                guard used == 4 else { return nil }
                kernel = quadPairStagedKernel
            } else {
                kernel = used == 2 ? pairStagedKernel : quadStagedKernel
            }
            return kernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("TC", tokenRows),
                    ("ROWS", rowsPerSG), ("CHUNK", chunk),
                ],
                grid: (32, 8, totalTiles), threadGroup: (32, 8, 1),
                outputShapes: shapes, outputDTypes: dtypes)
        }
    }

    private static let useLaneSums: Bool = {
        let on = Qwen4ExpLaneSums.on("fold8")
        if on { Qwen4ExpLaneSums.report("qwen4_verify_fold8", applied: true) }
        return on
    }()

    private static let closingReduction: String = useLaneSums
        ? """
            if (TC * ROWS <= 16) {
                constexpr int NV = TC * ROWS;
                constexpr int NP = NV <= 2 ? 2 : (NV <= 4 ? 4 : (NV <= 8 ? 8 : 16));
                float flat[NP];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NP; ++i) {
                    flat[i] = i < NV ? result[i / ROWS][i % ROWS] : 0.0f;
                }
                const float value = qwen4_lane_sum<NP>(flat, lane);
                if (lane < uint(NV)) {
                    const uint t = lane / uint(ROWS);
                    const uint r = lane % uint(ROWS);
                    if (base + r >= start) {
                        y[ulong(t) * ulong(n_size) + ulong(base + r)] = T(value);
                    }
                }
            } else {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; ++h) {
                    constexpr int HALF_T = TC / 2;
                    constexpr int HNV = HALF_T * ROWS;
                    float flat[16];
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 16; ++i) {
                        flat[i] = i < HNV ? result[h * HALF_T + i / ROWS][i % ROWS] : 0.0f;
                    }
                    const float value = qwen4_lane_sum<16>(flat, lane);
                    if (lane < uint(HNV)) {
                        const uint t = uint(h * HALF_T) + lane / uint(ROWS);
                        const uint r = lane % uint(ROWS);
                        if (base + r >= start) {
                            y[ulong(t) * ulong(n_size) + ulong(base + r)] = T(value);
                        }
                    }
                }
            }
            """
        : """
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    const float value = simd_sum(result[t][r]);
                    if (lane == 0u && base + uint(r) >= start) {
                        y[ulong(t) * ulong(n_size) + ulong(base + uint(r))] = T(value);
                    }
                }
            }
            """

    private static let kernelHeader = """
        using namespace metal;
        \(useLaneSums ? Qwen4ExpLaneSums.header : "")

        template <typename T, int TC, int ROWS>
        inline void vf8_project_bank(
            const device T* x,
            const device T* x2,
            bool splitInputs,
            const device uint* w,
            const device T* scales,
            const device T* biases,
            device T* y,
            uint n_size,
            uint n_tile,
            uint sg,
            uint lane) {
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                          "packed loads need only scalar alignment");
            const uint start = (n_tile * 2u + sg) * uint(ROWS);
            const uint base = min(start, n_size - uint(ROWS));
            uint factors[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) {
                const uint gi = (base + uint(r)) * 32u + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
            }
            float result[TC][ROWS] = {};
            for (uint step = 0u; step < 8u; ++step) {
                const uint col = step * 256u + lane * 8u;
                const ushort owner = ushort(step * 4u + (lane >> 3));
                uint2 pw[ROWS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    const uint wi = (base + uint(r)) * 512u + (col >> 2);
                    pw[r] = uint2(*(const device packed_uint2*)(w + wi));
                }
                half4 bytes[ROWS][2];
                float s[ROWS], b[ROWS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    bytes[r][0] = half4(as_type<uchar4>(pw[r].x));
                    bytes[r][1] = half4(as_type<uchar4>(pw[r].y));
                    const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                    s[r] = float(as_type<T>(sb.x));
                    b[r] = float(as_type<T>(sb.y));
                }
                constexpr int HALF_TC = TC > 1 ? (TC / 2) : 1;
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                    const device T* src = splitInputs
                        ? ((t < HALF_TC ? x : x2) + ulong(t % HALF_TC) * 2048ul)
                        : (x + ulong(t) * 2048ul);
                    const device packed_ushort4* a = (const device packed_ushort4*)(src + col);
                    float sum = 0.0f;
                    float dots[ROWS] = {};
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; ++h) {
                        const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            sum += v[j];
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < ROWS; ++r) {
                                dots[r] += v[j] * float(bytes[r][h][j]);
                            }
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < ROWS; ++r) {
                        const float term = s[r] * dots[r] + sum * b[r];
                        result[t][r] += term;
                    }
                }
            }
            \(closingReduction)
        }

        template <typename T, int TC, int ROWS, int CHUNK>
        inline void vf8_staged_project_bank(
            const device T* x,
            const device T* x2,
            bool splitInputs,
            const device uint* w,
            const device T* scales,
            const device T* biases,
            device T* y,
            uint n_size,
            uint n_tile,
            uint sg,
            uint lane,
            threadgroup float* tg_x) {
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                          "packed loads need only scalar alignment");
            const uint start = (n_tile * 8u + sg) * uint(ROWS);
            const uint base = min(start, n_size - uint(ROWS));
            uint factors[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) {
                const uint gi = (base + uint(r)) * 32u + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
            }
            float result[TC][ROWS] = {};
            for (uint step = 0u; step < 8u; step += uint(CHUNK)) {
                if (step > 0u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint s = sg; s < uint(CHUNK * TC); s += 8u) {
                    constexpr int HALF_TC = TC > 1 ? (TC / 2) : 1;
                    const uint c = s / uint(TC);
                    const int t = int(s % uint(TC));
                    const uint col = (step + c) * 256u + lane * 8u;
                    const device T* src = splitInputs
                        ? ((t < HALF_TC ? x : x2) + ulong(t % HALF_TC) * 2048ul)
                        : (x + ulong(t) * 2048ul);
                    const device packed_ushort4* a = (const device packed_ushort4*)(src + col);
                    const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                    const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
                    float sum = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; ++j) {
                        sum += u[j];
                        tg_x[(s * 9u + uint(j)) * 32u + lane] = u[j];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; ++j) {
                        sum += v[j];
                        tg_x[(s * 9u + uint(4 + j)) * 32u + lane] = v[j];
                    }
                    tg_x[(s * 9u + 8u) * 32u + lane] = sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int c = 0; c < CHUNK; ++c) {
                    const uint s_step = step + uint(c);
                    const uint col = s_step * 256u + lane * 8u;
                    const ushort owner = ushort(s_step * 4u + (lane >> 3));
                    uint2 pw[ROWS];
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < ROWS; ++r) {
                        const uint wi = (base + uint(r)) * 512u + (col >> 2);
                        pw[r] = uint2(*(const device packed_uint2*)(w + wi));
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < ROWS; ++r) {
                        const half4 lo = half4(as_type<uchar4>(pw[r].x));
                        const half4 hi = half4(as_type<uchar4>(pw[r].y));
                        const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                        const float s = float(as_type<T>(sb.x));
                        const float b = float(as_type<T>(sb.y));
                        const float4 wlo = float4(lo);
                        const float4 whi = float4(hi);
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TC; ++t) {
                            const uint slice = uint(c * TC + t);
                            const uint sb_base = slice * 9u * 32u + lane;
                            float dot8 = 0.0f;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; ++j) {
                                dot8 += tg_x[sb_base + uint(j) * 32u] * wlo[j];
                            }
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; ++j) {
                                dot8 += tg_x[sb_base + uint(4 + j) * 32u] * whi[j];
                            }
                            const float term = s * dot8 + tg_x[sb_base + 8u * 32u] * b;
                            result[t][r] += term;
                        }
                    }
                }
            }
            \(closingReduction)
        }
        """

    private static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_pair",
        inputNames: ["x", "w0", "scales0", "biases0", "w1", "scales1", "biases1", "meta"],
        outputNames: ["y0", "y1"],
        source: """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[2];
            if (z < t1) {
                vf8_project_bank<T, TC, ROWS>(x, x, false, w0, scales0, biases0, y0, meta[0], z, sg, lane);
            } else {
                vf8_project_bank<T, TC, ROWS>(x, x, false, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let pairStagedKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_pair_staged",
        inputNames: ["x", "w0", "scales0", "biases0", "w1", "scales1", "biases1", "meta"],
        outputNames: ["y0", "y1"],
        source: """
            threadgroup float tg_x[CHUNK * TC * 9 * 32];
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[2];
            if (z < t1) {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x, false, w0, scales0, biases0, y0, meta[0], z, sg, lane, tg_x);
            } else {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x, false, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane, tg_x);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let quadKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_quad",
        inputNames: [
            "x", "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "meta",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[4], t2 = meta[5], t3 = meta[6];
            if (z < t1) {
                vf8_project_bank<T, TC, ROWS>(x, x, false, w0, scales0, biases0, y0, meta[0], z, sg, lane);
            } else if (z < t2) {
                vf8_project_bank<T, TC, ROWS>(x, x, false, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane);
            } else if (z < t3) {
                vf8_project_bank<T, TC, ROWS>(x, x, false, w2, scales2, biases2, y2, meta[2], z - t2, sg, lane);
            } else {
                vf8_project_bank<T, TC, ROWS>(x, x, false, w3, scales3, biases3, y3, meta[3], z - t3, sg, lane);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let quadPairKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_quad_split",
        inputNames: [
            "x", "x2", "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "meta",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[4], t2 = meta[5], t3 = meta[6];
            if (z < t1) {
                vf8_project_bank<T, TC, ROWS>(x, x2, true, w0, scales0, biases0, y0, meta[0], z, sg, lane);
            } else if (z < t2) {
                vf8_project_bank<T, TC, ROWS>(x, x2, true, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane);
            } else if (z < t3) {
                vf8_project_bank<T, TC, ROWS>(x, x2, true, w2, scales2, biases2, y2, meta[2], z - t2, sg, lane);
            } else {
                vf8_project_bank<T, TC, ROWS>(x, x2, true, w3, scales3, biases3, y3, meta[3], z - t3, sg, lane);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let quadStagedKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_quad_staged",
        inputNames: [
            "x", "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "meta",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
            threadgroup float tg_x[CHUNK * TC * 9 * 32];
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[4], t2 = meta[5], t3 = meta[6];
            if (z < t1) {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x, false, w0, scales0, biases0, y0, meta[0], z, sg, lane, tg_x);
            } else if (z < t2) {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x, false, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane, tg_x);
            } else if (z < t3) {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x, false, w2, scales2, biases2, y2, meta[2], z - t2, sg, lane, tg_x);
            } else {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x, false, w3, scales3, biases3, y3, meta[3], z - t3, sg, lane, tg_x);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let quadPairStagedKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_quad_staged_split",
        inputNames: [
            "x", "x2", "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "meta",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
            threadgroup float tg_x[CHUNK * TC * 9 * 32];
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[4], t2 = meta[5], t3 = meta[6];
            if (z < t1) {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x2, true, w0, scales0, biases0, y0, meta[0], z, sg, lane, tg_x);
            } else if (z < t2) {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x2, true, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane, tg_x);
            } else if (z < t3) {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x2, true, w2, scales2, biases2, y2, meta[2], z - t2, sg, lane, tg_x);
            } else {
                vf8_staged_project_bank<T, TC, ROWS, CHUNK>(
                    x, x2, true, w3, scales3, biases3, y3, meta[3], z - t3, sg, lane, tg_x);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)
}
