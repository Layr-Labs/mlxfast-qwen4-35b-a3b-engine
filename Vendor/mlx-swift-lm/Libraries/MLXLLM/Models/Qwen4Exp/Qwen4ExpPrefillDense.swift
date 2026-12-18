// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Launch order of the dense 8-bit prompt projections, in bands of two columns
/// by default; `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=0` turns it off.
///
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=n` (1 to 1024): the threadgroups walk
///   all row tiles of n neighbouring 64-row weight blocks before the next n.
///   MLX walks every weight block of one row tile first, so the whole bank (9 to
///   27 MB) is gone through once per row tile. 0: today's path. 1024 is MLX's
///   order from this file's kernel (no bank has that many blocks), a control.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS`: which banks, a comma list of
///   `gdn_in`, `gdn_out`, `qsa_q`, `qsa_o` (default: the two
///   wide ones, `gdn_in,qsa_q`).
///
/// The kernel is MLX's own text (`Qwen4ExpGDNHalfOut.staged`) with MLX's tile
/// sizes. Only the order of the threadgroups changes; each computes and writes
/// what it did. At load every bank is compared bit for bit with today's path,
/// over the whole 512-row window and over its two halves; a bank that differs,
/// or whose launch fails, keeps today's path. Nothing is timed at load.
enum Qwen4ExpPrefillDense {
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.flatMap { (0 ... 1024).contains($0) ? $0 : nil } ?? 2
    }()
    /// False with `BAND=0`: the only cost of the hooks then.
    static let active = band > 0

    /// Tile shape of the DeltaNet in-projection (N 12352, K 2048), raced at load.
    ///
    /// The kernel is the same `qmm_t_nax_staged_impl` with other `BM` (rows of a
    /// threadgroup) and `SM` (rows of a SIMD group). `BN` and `BK` stay 64, so
    /// every output element is the same chain as today: the same 64-wide K steps
    /// in the same order, the same 16x32 matrix-unit products over the same
    /// fragments, one float accumulator per element. Only how many rows share a
    /// dequantized weight tile and how many SIMD groups share a barrier change.
    /// Every candidate is compared bit for bit with today's path on every bank
    /// (whole window and halves) and then timed against the incumbent with
    /// `Qwen4ExpKernelChoice.preferAlternative`, separately for 512 and 256 rows.
    /// A candidate that fails to compile, launch or match is dropped.
    /// `DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES`: `0` off (today's tile);
    /// `BMxSM` (e.g. `128x32`) forces that candidate if it passes the check.
    struct Tile: Equatable {
        let bm: Int
        let sm: Int
        var threads: Int { bm / sm * 32 }
        var name: String { "\(bm)x\(sm)" }
    }
    static let incumbentTile = Tile(bm: 64, sm: 16)
    /// 128x32: four SIMD groups of 32 rows; half the weight walks and unpacking
    /// per row, today's 128 threads per barrier. 256x32: eight groups, a quarter
    /// of the walks, eight SIMD groups resident per 18 KiB threadgroup. Not
    /// here: 128x16 (measured slower before) and 64x32 (two SIMD groups per
    /// threadgroup at today's threadgroup memory). A challenger must be 2 %
    /// faster than the tile it meets (`preferAlternative`), so ties keep 64x16.
    private static let tileCandidates = [Tile(bm: 128, sm: 32), Tile(bm: 256, sm: 32)]
    private static let tileSetting: String = {
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES"] ?? "1")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }()
    static let tileRace = !["0", "false", "off", "no"].contains(tileSetting)
    /// Rows of a launch (512 or 256) -> chosen tile; empty: the incumbent.
    nonisolated(unsafe) private static var gdnInTiles: [Int: Tile] = [:]

    enum Kind: Int, CaseIterable {
        case gdnIn, gdnOut, qsaQ, qsaO

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048][rawValue] }
    }
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] ?? "gdn_in,qsa_q"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear)? {
        lock.withLock { table[ObjectIdentifier(bank)] }
    }

    // MARK: Hooks (called only when `active`)

    /// First statement of `Qwen4ExpAffineQMM.apply`. The DeltaNet
    /// out-projection of a part is MLX's split-K product there (other bits), so
    /// only its whole window is served here and the parts in `applyGDNOut`.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        if capturing {
            captured.append(linear)
            return nil
        }
        guard x.dtype == .bfloat16, x.ndim == 2 || (x.ndim == 3 && x.dim(0) == 1),
            x.dim(-2) >= 64, let e = entry(for: linear), x.dim(-1) == e.kind.k
        else { return nil }
        let rows = x.dim(-2)
        guard rows == 512 || (e.kind == .gdnIn && parts.contains(rows)) else { return nil }
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]))
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray) -> MLXArray {
        let rows = x.dim(0)
        if kind == .gdnIn, let tile = lock.withLock({ gdnInTiles[rows] }), tile != incumbentTile {
            return run(kind, bank, x, tile: tile)
        }
        return kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
            ],
            grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    /// The same product with tile `tile`.
    private static func run(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, tile: Tile)
        -> MLXArray
    {
        let rows = x.dim(0)
        return tiledKernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
                ("TBM", tile.bm), ("TSM", tile.sm),
            ],
            grid: (kind.n / 64 * tile.threads, (rows + tile.bm - 1) / tile.bm, 1),
            threadGroup: (tile.threads, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    // MARK: Load

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var jobs = [(Kind, Linear)]()
        for layer in gdn {
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { jobs.append((.gdnIn, captured[0])) }
        }
        captured = []
        jobs += gdn.map { (.gdnOut, $0.outProj) }
        jobs += attention.map { (.qsaQ, $0.qProj) }
        jobs += attention.map { (.qsaO, $0.oProj) }

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            if verify(kind, linear, q) {
                next[ObjectIdentifier(linear)] = (kind, q)
                same[kind, default: 0] += 1
            } else {
                different[kind, default: 0] += 1
            }
        }
        lock.withLock {
            table = next
            gdnInTiles = [:]
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            return "\(kind.name) \(same[kind] ?? 0) of \(jobs.filter { $0.0 == kind }.count)"
                + (bad > 0 ? " (\(bad) DIFFERENT, stock)" : "")
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band): "
                    + "bit-identical and served: " + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
        if tileRace {
            // Served in-projection banks in layer order.
            raceTiles(.gdnIn, banks: jobs.compactMap { job in
                job.0 == .gdnIn ? next[ObjectIdentifier(job.1)]?.bank : nil
            })
        }
    }

    /// Bit check of every candidate tile on every served bank, then one race
    /// per launch height against the best so far. Load time only.
    private static func raceTiles(_ kind: Kind, banks: [QuantizedLinear]) {
        guard !banks.isEmpty else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let forced = tileCandidates.first { $0.name == tileSetting }
        let wanted = forced.map { [$0] } ?? tileCandidates
        var passed = [Tile]()
        var notes = [String]()
        for tile in wanted {
            var ok = true
            for bank in banks where ok {
                ok = verify(kind, bank, tile: tile)
            }
            notes.append("\(tile.name) " + (ok ? "same" : "DIFFERENT or failed"))
            if ok { passed.append(tile) }
        }
        var chosen = [Int: Tile]()
        var input: MLXArray?
        if !passed.isEmpty {
            let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(8400)) * 4)
                .asType(.bfloat16)
            if (try? checkedEval([flat])) != nil { input = flat }
        }
        for rows in parts {
            guard let x = input else { break }
            var best = incumbentTile
            for tile in passed {
                if let forced, tile == forced {
                    best = tile
                    continue
                }
                let challenger = tile
                let incumbent = best
                // Three banks ten layers apart per sample, so the weights come
                // from memory as in the prompt pass; halves as two launches.
                let wins = (try? Qwen4ExpKernelChoice.preferAlternative(
                    "prefill dense \(kind.name) rows=\(rows) tile \(challenger.name) vs \(incumbent.name)",
                    outputs: 512 / rows, timeGraphConstruction: false, trials: 16
                ) { alternative, i in
                    let bank = banks[(i * 10 + 3) % banks.count]
                    let tile = alternative ? challenger : incumbent
                    return stride(from: 0, to: 512, by: rows).map { at in
                        let part = rows == 512 ? x : x[at ..< at + rows]
                        return tile == incumbentTile
                            ? runIncumbent(kind, bank, part) : run(kind, bank, part, tile: tile)
                    }
                }) ?? false
                if wins { best = challenger }
            }
            chosen[rows] = best
        }
        lock.withLock { gdnInTiles = chosen }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let picks = parts.map { "rows=\($0) -> \((chosen[$0] ?? incumbentTile).name)" }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] \(kind.name) tiles: checked " + notes.joined(separator: ", ")
                    + "; " + picks.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    /// Today's tile, whatever is chosen.
    private static func runIncumbent(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray)
        -> MLXArray
    {
        let rows = x.dim(0)
        return kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
            ],
            grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    /// A candidate tile against today's path, whole window and both parts.
    private static func verify(_ kind: Kind, _ q: QuantizedLinear, tile: Tile) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            for seed in 0 ..< 2 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = runIncumbent(kind, q, flat)
                want += [stock, stock]
                got += [
                    run(kind, q, flat, tile: tile),
                    concatenated(
                        [run(kind, q, flat[..<h], tile: tile), run(kind, q, flat[h...], tile: tile)],
                        axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(_ kind: Kind, _ linear: Linear, _ q: QuantizedLinear) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            for seed in 0 ..< 2 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = Qwen4ExpAffineQMM.apply(linear, flat.reshaped([1, 512, kind.k]))
                    .reshaped([512, kind.n])
                want += [stock, stock]
                got += [
                    run(kind, q, flat),
                    concatenated([run(kind, q, flat[..<h]), run(kind, q, flat[h...])], axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            uint3 tid = threadgroup_position_in_grid;
            // Cell i of the grid, counted along x: bands of `width` columns,
            // row-major inside a band. The last band may be narrower.
            const uint gx = threadgroups_per_grid.x;
            const uint gy = threadgroups_per_grid.y;
            const uint i = tid.y * gx + tid.x;
            const uint first = i / (uint(BAND) * gy) * uint(BAND);
            const uint width = min(uint(BAND), gx - first);
            const uint j = i - first * gy;
            tid.x = first + j % width;
            tid.y = j / width;
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)

    /// `kernel` with the tile rows as template values (`Tile`).
    private static let tiledKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_tiled",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            uint3 tid = threadgroup_position_in_grid;
            const uint gx = threadgroups_per_grid.x;
            const uint gy = threadgroups_per_grid.y;
            const uint i = tid.y * gx + tid.x;
            const uint first = i / (uint(BAND) * gy) * uint(BAND);
            const uint width = min(uint(BAND), gx - first);
            const uint j = i - first * gy;
            tid.x = first + j % width;
            tid.y = j / width;
            qmm_t_nax_staged_impl<T, 64, 8, T, TBM, 64, 64, TSM>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpPrefillDense`'s load-time comparison; nothing with it off.
    func preparePrefillDenseBanks() {
        guard Qwen4ExpPrefillDense.active else { return }
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn))
    }
}
