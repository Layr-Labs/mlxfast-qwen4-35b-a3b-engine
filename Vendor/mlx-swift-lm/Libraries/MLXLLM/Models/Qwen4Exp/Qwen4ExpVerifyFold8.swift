// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Baseline and direct variants use no barriers or shared storage. An optional
// load-time trial shares BF16 inputs and FP32 sums across eight SIMD groups.
// Kill both trials with DARKBLOOM_QWEN4_FOLD8_EIGHT=0.
// Multi-projection 8-bit group-64 affine
// QMV fold for K = 2048 decode/verify windows:
//   - USED = 2 (`[8192, 2048]` PLE `keyProj` + `valueProj`, W = 1...4)
//   - USED = 4 (`[8192, 512, 512, 128]` / `[8192, 512, 512, 640]` QSA, W = 2...4)
//
// Uses `Qwen4ExpVerifyTile8`'s `packed_uint2` weight load, `half4(uchar4)` byte
// expansion, `packed_ushort4` activation load, 32-lane `(scale, bias)`
// `simd_shuffle` strip with per-bank `min(start, n_size - ROWS)` clamping, and
// `Qwen4ExpLaneSums` butterfly reductions (`DARKBLOOM_QWEN4_LANE_SUMS`).
// Arithmetic matches 1-row `Qwen4ExpAffineQMV` bit-for-bit (`uint16` verified).
// Kill switch: `DARKBLOOM_QWEN4_VERIFY_FOLD8=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpVerifyFold8 {
    static let environmentKey = "DARKBLOOM_QWEN4_VERIFY_FOLD8"
    static let rowsEnvironmentKey = "DARKBLOOM_QWEN4_VERIFY_FOLD8_ROWS"
    static let supportedInputDim = 2_048
    static let supportedBits = 8
    static let supportedGroupSize = 64

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Pair QSA `[8192, 512, 512, 128]` across lockstep windows (`TC=8, ROWS=2`).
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

    static func rowsPerSimdgroup(for tokenRows: Int) -> Int {
        if tokenRows == 8 { return 2 }
        return rowsOverride ?? (tokenRows <= 2 ? 4 : 3)
    }

    private struct VerdictKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
        let rowsPerSG: Int
    }

    private struct MetaKey: Hashable {
        let sizes: [Int]
        let rowsPerSG: Int
    }

    private struct LaunchKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
        let rowsPerSG: Int
        let leading: [Int]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [VerdictKey: Bool] = [:]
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
        requireTileFlag: Bool = true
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
                || (used == 4 && ((2 ... 4).contains(rows) || rows == 8))
        else { return nil }
        let r = rowsPerSimdgroup(for: rows)
        guard validate(projections, minRows: r) else { return nil }
        let sizes = projections.map { $0.weight.dim(0) }
        let vKey = VerdictKey(sizes: sizes, tokenRows: rows, rowsPerSG: r)
        switch ensureVerdict(key: vKey, projections: projections, atLoad: false) {
        case .rejected:
            return nil
        case .eight(let launch) where x.shape == [1, rows, supportedInputDim]:
            let out = launch(eightInputs(x, projections))
            if out.count == used { return out }
        default:
            break
        }
        let leading = Array(x.shape.dropLast())
        return dispatch(
            x: x, projections: projections, sizes: sizes, tokenRows: rows, rowsPerSG: r,
            leading: leading)
    }

    /// Load-time `0-ULP` `.uint16` self-check across requested widths.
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
            used == 2 || used == 4
        else { return (0, 0) }
        let sizes = projections.map { $0.weight.dim(0) }
        var checked = 0
        var failed = 0
        for rows in widths {
            guard (used == 2 && (1 ... 4).contains(rows))
                || (used == 4 && ((2 ... 4).contains(rows) || rows == 8))
            else { continue }
            let r = rowsPerSimdgroup(for: rows)
            guard validate(projections, minRows: r) else { continue }
            let key = VerdictKey(sizes: sizes, tokenRows: rows, rowsPerSG: r)
            if lock.withLock({ verdicts[key] }) != nil { continue }
            checked += 1
            if case .rejected = ensureVerdict(key: key, projections: projections, atLoad: true) {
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

    // Eight SIMD groups cover a complete power-of-two tile. The fixed bank
    // boundaries replace the metadata buffer only on exact covered shapes.
    // The existing 2-SG verdict is still required before either load trial.
    private enum Verdict {
        case rejected
        case stock
        case eight(MLXFast.MLXFastKernel.Launch)
    }

    nonisolated(unsafe) private static var eightLaunches: [VerdictKey: MLXFast.MLXFastKernel.Launch] = [:]

    // Called with lock held. Publish a tested descriptor and its validity
    // together, leaving the original Bool cache available to load prechecks.
    private static func cachedVerdict(_ key: VerdictKey) -> Verdict? {
        guard let valid = verdicts[key] else { return nil }
        guard valid else { return .rejected }
        if let launch = eightLaunches[key] { return .eight(launch) }
        return .stock
    }

    private static let eightEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FOLD8_EIGHT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static func ensureVerdict(
        key: VerdictKey, projections: [Qwen4ExpTileProjection], atLoad: Bool
    ) -> Verdict {
        if let known = lock.withLock({ cachedVerdict(key) }) { return known }
        let ok = selfCheck(
            projections: projections, sizes: key.sizes,
            tokenRows: key.tokenRows, rowsPerSG: key.rowsPerSG)
        var decision: Verdict = ok ? .stock : .rejected
        if ok, atLoad, eightEnabled, rowsOverride == nil,
            let launch = chooseEight(key, projections)
        {
            decision = .eight(launch)
        }
        let result = lock.withLock {
            if let known = cachedVerdict(key) { return known }
            guard verdicts.count < 64 else { return ok ? Verdict.stock : Verdict.rejected }
            if case .eight(let launch) = decision { eightLaunches[key] = launch }
            verdicts[key] = ok
            return decision
        }
        let when = atLoad ? "load" : "first use"
        let label =
            "b8 g64 k2048 n\(key.sizes.map(String.init).joined(separator: "/")) "
            + "rows\(key.tokenRows) r\(key.rowsPerSG)"
        let msg =
            "[qwen4-verify-fold8] "
            + (ok ? "self-check ok (\(when)) \(label)\n"
                : "self-check MISMATCH (\(when)) \(label): keeps fallback\n")
        FileHandle.standardError.write(Data(msg.utf8))
        return result
    }

    private static func eightInputs(_ x: MLXArray, _ projections: [Qwen4ExpTileProjection])
        -> [MLXArray]
    {
        var inputs = [x]
        inputs.reserveCapacity(1 + 3 * projections.count)
        for p in projections {
            inputs.append(p.weight)
            inputs.append(p.scales)
            inputs.append(p.biases)
        }
        return inputs
    }

    // Only the preCheckPacked path calls this. The published launch retains
    // its configuration, never the probes, weights or outputs. No lock spans
    // evaluation or a timing trial. An error keeps the previous winner.
    private static func chooseEight(_ key: VerdictKey, _ projections: [Qwen4ExpTileProjection])
        -> MLXFast.MLXFastKernel.Launch?
    {
        let tc = key.tokenRows, sizes = key.sizes
        guard sizes == [8192, 2048] || sizes == [8192, 512, 512, 128]
            || sizes == [8192, 512, 512, 640] else { return nil }
        let rows = tc == 8 ? 2 : 4
        let span = 8 * rows
        guard sizes.allSatisfy({ $0.isMultiple(of: span) }), let last = sizes.last else { return nil }
        let tiles = sizes.reduce(0, +) / span
        let label = "fold8 eight n\(sizes.map(String.init).joined(separator: "/")) TC=\(tc)"
        var winner: MLXFast.MLXFastKernel.Launch?
        var incumbent = "stock"
        for staged in [false, true] {
            let mode = staged ? "shared" : "direct"
            let candidate = eightKernel(quad: sizes.count == 4, staged: staged).prepare(
                template: [
                    ("T", DType.bfloat16), ("TC", tc), ("ROWS", rows), ("LAST", last),
                ],
                grid: (32, 8, tiles), threadGroup: (32, 8, 1),
                outputShapes: sizes.map { [1, tc, $0] },
                outputDTypes: Array(repeating: DType.bfloat16, count: sizes.count))
            let won = (try? withError { error -> Bool in
                var xs = [MLXArray]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let seed = UInt64(0x5646_3800 + tc * 16 + i)
                    let x = MLXRandom.normal([1, tc, supportedInputDim], key: MLXRandom.key(seed))
                    xs.append((x * scale).asType(.bfloat16))
                }
                xs.append(makeEdgeProbe(rows: tc))
                let inputs = xs.map { eightInputs($0, projections) }
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try error.check()
                try checkedEval(xs)
                func stock(_ i: Int) -> [MLXArray] {
                    dispatch(
                        x: xs[i], projections: projections, sizes: sizes, tokenRows: tc,
                        rowsPerSG: key.rowsPerSG, leading: [1, tc]) ?? []
                }
                var checks = [MLXArray]()
                for i in xs.indices {
                    let expected = stock(i)
                    let got = candidate(inputs[i])
                    try error.check()
                    guard expected.count == sizes.count, got.count == sizes.count else { return false }
                    for j in sizes.indices {
                        let lhs = expected[j], rhs = got[j]
                        guard lhs.shape == [1, tc, sizes[j]], rhs.shape == lhs.shape,
                            lhs.dtype == .bfloat16, rhs.dtype == .bfloat16 else { return false }
                        checks.append(arrayEqual(lhs.view(dtype: .uint16), rhs.view(dtype: .uint16)))
                    }
                }
                try error.check()
                try checkedEval(checks)
                guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "\(label) \(mode) vs \(incumbent)", outputs: sizes.count,
                    timeGraphConstruction: false, trials: 10, cutoff: 0.98
                ) { alternative, i in
                    let launch = alternative ? candidate : winner
                    let out = launch.map { $0(inputs[i]) } ?? stock(i)
                    try error.check()
                    return out
                }
            }) ?? false
            if won {
                winner = candidate
                incumbent = mode
            }
        }
        return winner
    }

    private static func selfCheck(
        projections: [Qwen4ExpTileProjection], sizes: [Int], tokenRows: Int, rowsPerSG: Int
    ) -> Bool {
        var probes: [MLXArray] = []
        for (i, scale) in [Float(0.5), Float(4.0), Float(0.01)].enumerated() {
            let seed = UInt64(0x5646_3800 + tokenRows * 16 + i)
            let x = (MLXRandom.normal([1, tokenRows, supportedInputDim], key: MLXRandom.key(seed))
                * scale).asType(.bfloat16)
            probes.append(x)
        }
        probes.append(makeEdgeProbe(rows: tokenRows))
        for probe in probes {
            guard let got = dispatch(
                x: probe, projections: projections, sizes: sizes,
                tokenRows: tokenRows, rowsPerSG: rowsPerSG, leading: [1, tokenRows]),
                got.count == projections.count
            else { return false }
            var perRow: [[MLXArray]] = []
            perRow.reserveCapacity(tokenRows)
            for row in 0 ..< tokenRows {
                guard let one = Qwen4ExpAffineQMV.tryMulti(
                    x: probe[0..., row ..< row + 1, 0...], projections: projections, tile: false),
                    one.count == projections.count
                else { return false }
                perRow.append(one)
            }
            let serial = projections.indices.map { idx in
                concatenated(perRow.map { $0[idx].reshaped(1, 1, sizes[idx]) }, axis: 1)
            }
            let multi = Qwen4ExpAffineQMV.tryMulti(
                x: probe, projections: projections,
                tile: projections.count == 4 && tokenRows >= 3 ? true : false)
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(got + serial + (multi ?? []))
            for idx in projections.indices {
                let g = got[idx]
                let s = serial[idx]
                guard g.shape == [1, tokenRows, sizes[idx]], g.dtype == .bfloat16,
                    s.shape == g.shape, s.dtype == .bfloat16
                else { return false }
                let diffSerial = notEqual(g.view(dtype: .uint16), s.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
                if diffSerial != 0 { return false }
                if let multi, multi.count == projections.count {
                    let m = multi[idx]
                    guard m.shape == g.shape, m.dtype == .bfloat16 else { return false }
                    let diffMulti = notEqual(g.view(dtype: .uint16), m.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self)
                    if diffMulti != 0 { return false }
                }
            }
        }
        return true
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

    private static func cachedMeta(sizes: [Int], rowsPerSG: Int) -> (meta: MLXArray, totalTiles: Int) {
        let key = MetaKey(sizes: sizes, rowsPerSG: rowsPerSG)
        return lock.withLock {
            if let hit = metaCache[key] { return hit }
            let span = 2 * rowsPerSG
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
        tokenRows: Int, rowsPerSG: Int, leading: [Int]
    ) -> [MLXArray]? {
        let (meta, totalTiles) = cachedMeta(sizes: sizes, rowsPerSG: rowsPerSG)
        let lKey = LaunchKey(sizes: sizes, tokenRows: tokenRows, rowsPerSG: rowsPerSG, leading: leading)
        let launch: MLXFast.MLXFastKernel.Launch? = lock.withLock {
            if let hit = launchCache[lKey] { return hit }
            guard let built = makeLaunch(
                used: projections.count, sizes: sizes, totalTiles: totalTiles,
                tokenRows: tokenRows, rowsPerSG: rowsPerSG, leading: leading)
            else { return nil }
            if launchCache.count < 64 { launchCache[lKey] = built }
            return built
        }
        guard let launch else { return nil }
        var inputs: [MLXArray] = []
        inputs.reserveCapacity(2 + projections.count * 3)
        inputs.append(x)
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
        used: Int, sizes: [Int], totalTiles: Int, tokenRows: Int, rowsPerSG: Int, leading: [Int]
    ) -> MLXFast.MLXFastKernel.Launch? {
        let kernel = used == 2 ? pairKernel : quadKernel
        let grid = (32, 2, totalTiles)
        let tg = (32, 2, 1)
        let shapes = sizes.map { leading + [$0] }
        let dtypes = Array(repeating: DType.bfloat16, count: used)
        switch (tokenRows, rowsPerSG) {
        case (1, 3):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 1), ("ROWS", 3)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (1, 4):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 1), ("ROWS", 4)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (2, 3):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 2), ("ROWS", 3)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (2, 4):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 2), ("ROWS", 4)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (3, 3):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 3), ("ROWS", 3)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (3, 4):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 3), ("ROWS", 4)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (4, 3):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 4), ("ROWS", 3)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (4, 4):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 4), ("ROWS", 4)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        case (8, 2):
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 8), ("ROWS", 2)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        default:
            return nil
        }
    }

    private static let useLaneSums: Bool = {
        let on = Qwen4ExpLaneSums.on("fold8")
        if on { Qwen4ExpLaneSums.report("qwen4_verify_fold8", applied: true) }
        return on
    }()

    private static let closingReduction: String = useLaneSums
        ? """
            {
                constexpr int NV = TC * ROWS;
                constexpr int NP = NV <= 2 ? 2 : (NV <= 4 ? 4 : (NV <= 8 ? 8 : 16));
                static_assert(NV <= 16, "lane sums: at most 16 values");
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

    // Pack eight BF16 activations and their ordered FP32 sum as five
    // 32-lane planes. At most 24 (token, step) blocks, 15,360 bytes.
    // All eight SIMD groups reach one barrier, including the tail banks.
    private static let shareX = """
        static_assert(TC >= 1 && (TC <= 4 || TC == 8), "Fold8 width");
        constexpr uint steps = TC <= 3 ? 8u : (TC == 4 ? 6u : 3u);
        threadgroup uint shared_x[TC * steps * 160u];
        for (uint block = sg; block < TC * steps; block += 8u) {
            const uint t = block / steps;
            const uint step = block % steps;
            const uint col = step * 256u + lane * 8u;
            const device packed_ushort4* a =
                (const device packed_ushort4*)(x + ulong(t) * 2048ul + col);
            const uint dst = block * 160u + lane;
            float sum = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h) {
                const ushort4 raw = ushort4(a[h]);
                const uint2 pair = as_type<uint2>(raw);
                shared_x[dst + 64u * h] = pair.x;
                shared_x[dst + 64u * h + 32u] = pair.y;
                const float4 v = float4(as_type<vec<T, 4>>(raw));
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) sum += v[j];
            }
            shared_x[dst + 128u] = as_type<uint>(sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    private static let sharedStart = """
        constexpr uint steps = TC <= 3 ? 8u : (TC == 4 ? 6u : 3u);
        const uint src = (uint(t) * steps + step) * 160u + lane;
        float sum = step < steps ? as_type<float>(shared_x[src + 128u]) : 0.0f;
        """
    private static let sharedRead = """
        float4 v;
        if (step < steps) {
            const uint off = src + 64u * h;
            const uint2 pair = uint2(shared_x[off], shared_x[off + 32u]);
            v = float4(as_type<vec<T, 4>>(pair));
        } else {
            v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
        }
        """

    private static func eightKernel(quad: Bool, staged: Bool) -> MLXFast.MLXFastKernel {
        let count = quad ? 4 : 2
        let names = ["x"] + (0 ..< count).flatMap { ["w\($0)", "scales\($0)", "biases\($0)"] }
        let layout = quad ? [8192, 512, 512, 0] : [8192, 0]
        var source = """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            constexpr uint span = 8u * ROWS;
            \(staged ? shareX : "")

            """
        let shared = staged ? "shared_x, " : ""
        var start = 0
        for (i, n) in layout.enumerated() {
            if i != 0 { source += "else " }
            if n != 0 { source += "if (z < \(start + n)u / span) " }
            let size = n == 0 ? "uint(LAST)" : "\(n)u"
            source += """
                {
                    vf8_project_bank<T, TC, ROWS>(\(shared)x, w\(i), scales\(i), biases\(i),
                        y\(i), \(size), z - \(start)u / span, sg, lane);
                }

                """
            start += n
        }
        let mode = staged ? "shared" : "direct"
        return MLXFast.metalKernel(
            name: "qwen4_vf8_eight_\(count)_\(mode)", inputNames: names,
            outputNames: (0 ..< count).map { "y\($0)" },
            source: source, header: bankHeader(eight: true, staged: staged),
            ensureRowContiguous: true)
    }

    private static let kernelHeader = bankHeader(eight: false, staged: false)

    private static func bankHeader(eight: Bool, staged: Bool) -> String {
        let start = staged ? sharedStart : "float sum = 0.0f;"
        let read = staged ? sharedRead : "const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));"
        let add = staged ? "if (step >= steps) sum += v[j];" : "sum += v[j];"
        return """
        using namespace metal;
        \(useLaneSums ? Qwen4ExpLaneSums.header : "")
        template <typename T, int TC, int ROWS>
        inline void vf8_project_bank(
            \(staged ? "const threadgroup uint* shared_x, " : "")const device T* x,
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
            const uint start = (n_tile * \(eight ? 8 : 2)u + sg) * uint(ROWS);
            const uint base = \(eight ? "start" : "min(start, n_size - uint(ROWS))");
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
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                    const device packed_ushort4* a =
                        (const device packed_ushort4*)(x + ulong(t) * 2048ul + col);
                    \(start)
                    float dots[ROWS] = {};
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; ++h) {
                        \(read)
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            \(add)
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
        """
    }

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
                vf8_project_bank<T, TC, ROWS>(x, w0, scales0, biases0, y0, meta[0], z, sg, lane);
            } else {
                vf8_project_bank<T, TC, ROWS>(x, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane);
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
                vf8_project_bank<T, TC, ROWS>(x, w0, scales0, biases0, y0, meta[0], z, sg, lane);
            } else if (z < t2) {
                vf8_project_bank<T, TC, ROWS>(x, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane);
            } else if (z < t3) {
                vf8_project_bank<T, TC, ROWS>(x, w2, scales2, biases2, y2, meta[2], z - t2, sg, lane);
            } else {
                vf8_project_bank<T, TC, ROWS>(x, w3, scales3, biases3, y3, meta[3], z - t3, sg, lane);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)
}
