// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Zero-barrier, zero-threadgroup-memory multi-projection 8-bit group-64 affine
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

    /// Weight rows per SIMD group for the paired eight-row launch: 3 reads
    /// each eight-token activation strip for three rows instead of two (the
    /// same per-row arithmetic). `DARKBLOOM_QWEN4_VERIFY_FOLD8_PAIR_ROWS=2`
    /// keeps two rows.
    static let pairRows: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_FOLD8_PAIR_ROWS"]?
            .trimmingCharacters(in: .whitespaces)
        return raw == "2" ? 2 : 3
    }()

    static func rowsPerSimdgroup(for tokenRows: Int) -> Int {
        if tokenRows == 8 { return pairRows }
        return rowsOverride ?? (tokenRows <= 2 ? 4 : 3)
    }

    static let compactMode: (enabled: Bool, force: String?) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_FOLD8_COMPACT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "off"].contains(raw) { return (false, nil) }
        if raw.isEmpty || ["1", "true", "yes", "on"].contains(raw) { return (true, nil) }
        return (true, raw)
    }()

    private struct VerdictKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
        let rowsPerSG: Int
    }

    private struct CompactKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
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
        let compact: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [VerdictKey: Bool] = [:]
    nonisolated(unsafe) private static var compactSelection: [CompactKey: Int] = [:]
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
        let sizes = projections.map { $0.weight.dim(0) }
        let compactRows = lock.withLock { compactSelection[CompactKey(sizes: sizes, tokenRows: rows)] }
        let r = compactRows ?? rowsPerSimdgroup(for: rows)
        guard validate(projections, minRows: r) else { return nil }
        let vKey = VerdictKey(sizes: sizes, tokenRows: rows, rowsPerSG: r)
        guard ensureVerdict(key: vKey, projections: projections, when: "first use") else {
            return nil
        }
        let leading = Array(x.shape.dropLast())
        return dispatch(
            x: x, projections: projections, sizes: sizes, tokenRows: rows, rowsPerSG: r,
            leading: leading, compact: compactRows != nil)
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
            if !ensureVerdict(key: key, projections: projections, when: "load") {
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

    private static func ensureVerdict(
        key: VerdictKey, projections: [Qwen4ExpTileProjection], when: String
    ) -> Bool {
        if let known = lock.withLock({ verdicts[key] }) { return known }
        let ok = selfCheck(
            projections: projections, sizes: key.sizes,
            tokenRows: key.tokenRows, rowsPerSG: key.rowsPerSG)
        lock.withLock {
            if verdicts.count < 64 { verdicts[key] = ok }
        }
        let label =
            "b8 g64 k2048 n\(key.sizes.map(String.init).joined(separator: "/")) "
            + "rows\(key.tokenRows) r\(key.rowsPerSG)"
        let msg =
            "[qwen4-verify-fold8] "
            + (ok ? "self-check ok (\(when)) \(label)\n"
                : "self-check MISMATCH (\(when)) \(label): keeps fallback\n")
        FileHandle.standardError.write(Data(msg.utf8))
        if ok, key.tokenRows == 8, key.rowsPerSG == 3 {
            FileHandle.standardError.write(
                Data("[qwen4-fold8-pair-rows] rows8 r3 on (\(when))\n".utf8))
        }
        return ok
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
        tokenRows: Int, rowsPerSG: Int, leading: [Int], compact: Bool = false
    ) -> [MLXArray]? {
        let (meta, totalTiles) = cachedMeta(sizes: sizes, rowsPerSG: rowsPerSG)
        let lKey = LaunchKey(
            sizes: sizes, tokenRows: tokenRows, rowsPerSG: rowsPerSG, leading: leading,
            compact: compact)
        let launch: MLXFast.MLXFastKernel.Launch? = lock.withLock {
            if let hit = launchCache[lKey] { return hit }
            guard let built = makeLaunch(
                used: projections.count, sizes: sizes, totalTiles: totalTiles,
                tokenRows: tokenRows, rowsPerSG: rowsPerSG, leading: leading, compact: compact)
            else { return nil }
            if launchCache.count < 128 { launchCache[lKey] = built }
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
        used: Int, sizes: [Int], totalTiles: Int, tokenRows: Int, rowsPerSG: Int, leading: [Int],
        compact: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch? {
        let kernel: MLXFast.MLXFastKernel
        if compact && useLaneSums {
            kernel = used == 2 ? compactPairKernel : compactQuadKernel
        } else {
            kernel = used == 2 ? pairKernel : quadKernel
        }
        let grid = (32, 2, totalTiles)
        let tg = (32, 2, 1)
        let shapes = sizes.map { leading + [$0] }
        let dtypes = Array(repeating: DType.bfloat16, count: used)
        let tpl: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", tokenRows), ("ROWS", rowsPerSG),
        ]
        guard (1 ... 4).contains(tokenRows) && (rowsPerSG == 3 || rowsPerSG == 4)
            || (tokenRows == 8 && (rowsPerSG == 2 || rowsPerSG == 3))
        else { return nil }
        return kernel.prepare(
            template: tpl, grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
    }

    static func refineCold(_ layers: [Qwen4ExpDecoderLayer]) {
        lock.withLock { compactSelection.removeAll(); launchCache.removeAll() }
        guard isEnabled, compactMode.enabled, useLaneSums, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled()
        else { return }
        var pleB = [[Qwen4ExpTileProjection]](), qsaB = [[Qwen4ExpTileProjection]](), qsaK = [[Qwen4ExpTileProjection]]()
        let pack: (Linear) -> Qwen4ExpTileProjection? = { Qwen4ExpMoEDecodeFolds.qmvPacking($0, rows: 1) }
        for l in layers {
            if let p = l.ple, let p0 = pack(p.keyProj), let p1 = pack(p.valueProj), validate([p0, p1], minRows: 4) { pleB.append([p0, p1]) }
            if let a = l.selfAttn, let p0 = pack(a.qProj), let p1 = pack(a.kProj), let p2 = pack(a.vProj) {
                if let p3 = pack(a.indexer.indexQKProj), validate([p0, p1, p2, p3], minRows: 4) { qsaB.append([p0, p1, p2, p3]) }
                if let kL = a.indexer.denseKeyOnlyLinear(), let p3 = pack(kL), validate([p0, p1, p2, p3], minRows: 4) { qsaK.append([p0, p1, p2, p3]) }
            }
        }
        var spPLE = [[Qwen4ExpTileProjection]]()
        if pleB.count > 12 { for i in 0 ..< 12 { spPLE.append(pleB[i * (pleB.count - 1) / 11]) } } else { spPLE = pleB }
        var sum = [String]()
        func race(_ name: String, _ banks: [[Qwen4ExpTileProjection]], _ widths: [Int]) {
            guard let b0 = banks.first else { return }
            var sz = [Int]()
            for p in b0 { sz.append(p.weight.dim(0)) }
            let nC = banks.count, stepN = min(4, nC)
            for w in widths {
                let incR = rowsPerSimdgroup(for: w), cr = w == 8 ? 2 : 3
                var prs = [MLXArray]()
                for (i, sc) in [Float(0.5), 4.0, 0.01].enumerated() {
                    prs.append((MLXRandom.normal([1, w, supportedInputDim], key: MLXRandom.key(UInt64(0x5646_8000 + w * 16 + i))) * sc).asType(.bfloat16))
                }
                prs.append(makeEdgeProbe(rows: w))
                var ok = true
                for pr in prs {
                    guard let r = dispatch(x: pr, projections: b0, sizes: sz, tokenRows: w, rowsPerSG: incR, leading: [1, w], compact: false),
                        let g = dispatch(x: pr, projections: b0, sizes: sz, tokenRows: w, rowsPerSG: cr, leading: [1, w], compact: true),
                        g.count == r.count else { ok = false; break }
                    CBv2DeferredHostFill.resolveBeforeEvaluation(); eval(r + g)
                    for idx in g.indices {
                        if notEqual(g[idx].view(dtype: .uint16), r[idx].view(dtype: .uint16)).asType(.int32).sum().item(Int.self) != 0 { ok = false; break }
                    }
                    if !ok { break }
                }
                guard ok else { sum.append("\(name)w\(w)=MISMATCH"); continue }
                let take: Bool = compactMode.force.map { $0 == "force" || $0 == "r\(cr)" } ?? ((try? Qwen4ExpKernelChoice.preferAlternative(
                    "verify fold8 cold \(name)w\(w) cr\(cr) vs stock\(incR)",
                    outputs: stepN * sz.count, timeGraphConstruction: false, trials: 12, cutoff: 0.985
                ) { alt, i in
                    var out = [MLXArray](); out.reserveCapacity(stepN * sz.count)
                    for s in 0 ..< stepN {
                        guard let y = dispatch(x: prs[0], projections: banks[(i * stepN + s) % nC], sizes: sz,
                                               tokenRows: w, rowsPerSG: alt ? cr : incR, leading: [1, w], compact: alt)
                        else { return [] }
                        out.append(contentsOf: y)
                    }
                    return out
                }) ?? false)
                if take {
                    lock.withLock {
                        compactSelection[CompactKey(sizes: sz, tokenRows: w)] = cr
                        verdicts[VerdictKey(sizes: sz, tokenRows: w, rowsPerSG: cr)] = true
                    }
                    sum.append("\(name)w\(w)=r\(cr)")
                } else { sum.append("\(name)w\(w)=stock") }
            }
        }
        race("ple_", spPLE, [2, 3, 4])
        if Qwen4ExpTileQMV.enabledInProcess { race("qsa_", qsaB, [2, 3, 4, 8]); race("qsak_", qsaK, [2, 3, 4, 8]) }
        if !sum.isEmpty { FileHandle.standardError.write(Data("[qwen4-verify-fold8-compact] \(sum.joined(separator: " "))\n".utf8)) }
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
                static_assert(NV <= 32, "lane sums: at most 32 values");
                constexpr int NA0 = NV < 16 ? NV : 16;
                constexpr int NP = NA0 <= 2 ? 2 : (NA0 <= 4 ? 4 : (NA0 <= 8 ? 8 : 16));
                constexpr int NR = NV > 16 ? NV - 16 : 0;
                constexpr int NQ = NR <= 2 ? 2 : (NR <= 4 ? 4 : (NR <= 8 ? 8 : 16));
                float flat[NP];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NP; ++i) {
                    flat[i] = i < NA0 ? result[i / ROWS][i % ROWS] : 0.0f;
                }
                const float value = qwen4_lane_sum<NP>(flat, lane);
                if (lane < uint(NA0)) {
                    const uint t = lane / uint(ROWS);
                    const uint r = lane % uint(ROWS);
                    if (base + r >= start) {
                        y[ulong(t) * ulong(n_size) + ulong(base + r)] = T(value);
                    }
                }
                // Values 16 and up (more than 16 per SIMD group): a second
                // closing sum, again simd_sum's bits for each value.
                if (NR > 0) {
                    float rest[NQ];
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < NQ; ++i) {
                        rest[i] = i < NR ? result[(16 + i) / ROWS][(16 + i) % ROWS] : 0.0f;
                    }
                    const float tail = qwen4_lane_sum<NQ>(rest, lane);
                    if (lane < uint(NR)) {
                        const uint t = (16u + lane) / uint(ROWS);
                        const uint r = (16u + lane) % uint(ROWS);
                        if (base + r >= start) {
                            y[ulong(t) * ulong(n_size) + ulong(base + r)] = T(tail);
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
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                    const device packed_ushort4* a =
                        (const device packed_ushort4*)(x + ulong(t) * 2048ul + col);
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

    private static let compactKernelHeader: String = kernelHeader
        .replacingOccurrences(
            of: "for (uint step = 0u; step < 8u; ++step) {",
            with: "#pragma clang loop unroll(disable)\nfor (uint step = 0u; step < 8u; ++step) {")
        .replacingOccurrences(
            of: "_Pragma(\"clang loop unroll(full)\")\n        for (int t = 0; t < TC; ++t) {",
            with: "#pragma clang loop unroll(disable)\nfor (int t = 0; t < TC; ++t) {")
        + "\n"

    private static let compactPairKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_pair_compact",
        inputNames: ["x", "w0", "scales0", "biases0", "w1", "scales1", "biases1", "meta"],
        outputNames: ["y0", "y1"],
        source: """
const uint z = threadgroup_position_in_grid.z, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, t1 = meta[2];
const bool b0 = z < t1;
vf8_project_bank<T, TC, ROWS>(x, b0 ? w0 : w1, b0 ? scales0 : scales1, b0 ? biases0 : biases1, b0 ? y0 : y1, b0 ? meta[0] : meta[1], b0 ? z : z - t1, sg, lane);
""",
        header: compactKernelHeader, ensureRowContiguous: true)

    private static let compactQuadKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_quad_compact",
        inputNames: [
            "x", "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "meta",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
const uint z = threadgroup_position_in_grid.z, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint t1 = meta[4], t2 = meta[5], t3 = meta[6];
const device uint* w; const device T* sc; const device T* bs; device T* y; uint ns, nt;
if (z < t1) { w = w0; sc = scales0; bs = biases0; y = y0; ns = meta[0]; nt = z; }
else if (z < t2) { w = w1; sc = scales1; bs = biases1; y = y1; ns = meta[1]; nt = z - t1; }
else if (z < t3) { w = w2; sc = scales2; bs = biases2; y = y2; ns = meta[2]; nt = z - t2; }
else { w = w3; sc = scales3; bs = biases3; y = y3; ns = meta[3]; nt = z - t3; }
vf8_project_bank<T, TC, ROWS>(x, w, sc, bs, y, ns, nt, sg, lane);
""",
        header: compactKernelHeader, ensureRowContiguous: true)
}
