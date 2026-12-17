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
/// or whose launch fails, keeps today's path. The env-band walk is not timed.
///
/// A second walk (`qwen4_prefill_dense_race`, the same text, `BAND` =
/// `raceBand`) is compared the same way, as uint16, and timed with
/// `preferAlternative` against the env-band kernel. It serves a kind only
/// when that race wins. `DARKBLOOM_QWEN4_PREFILL_DENSE_RACE=0` keeps the
/// env band. The tile is the same either way: `Ws` is 9,216 bf16 elements,
/// 18,432 bytes, already the MLX staged tile (over 16 KB; this path adds
/// none).
enum Qwen4ExpPrefillDense {
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.flatMap { (0 ... 1024).contains($0) ? $0 : nil } ?? 2
    }()
    /// False with `BAND=0`: the only cost of the hooks then.
    static let active = band > 0

    /// Second walk raced against `band`. Unset, and `band` is the default 2:
    /// 32, so each row tile reuses 32 neighbouring 64-row weight blocks
    /// before the next 32. A number from 1 to 1024, other than `band`, is
    /// that width. `0` / `false` / `off` / `no`, or a width equal to `band`,
    /// keeps the env band (no second kernel).
    static let raceBand: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_RACE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "false", "off", "no"].contains(raw ?? "") { return band }
        if let n = raw.flatMap({ Int($0) }), (1 ... 1024).contains(n) {
            return n == band ? band : n
        }
        return band == 2 ? 32 : band
    }()
    /// A second kernel exists only when the race width differs and the hook is on.
    static var racing: Bool { active && raceBand != band }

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
    nonisolated(unsafe) private static var table: [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, raced: Bool)] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear, raced: Bool)? {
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), raced: e.raced)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, raced: e.raced)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`. `raced` selects the second walk.
    /// The grid, the tile, and the per-cell arithmetic stay the env-band kernel's.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, raced: Bool = false
    ) -> MLXArray {
        let rows = x.dim(0)
        let width = raced ? raceBand : band
        return (raced ? racedKernel : kernel)(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", width),
            ],
            grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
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

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, raced: Bool)]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        var racedCount = [Kind: Int]()
        // One timing per kind, after that kind's first uint16 match. A later
        // bank of a winning kind still has to match; a lost or failed kind
        // stays on the env band.
        var racedKinds = Set<Kind>()
        var lostKinds = Set<Kind>()
        let canRace = racing && Device.defaultDevice().deviceType == .gpu
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            guard verify(kind, linear, q) else {
                different[kind, default: 0] += 1
                continue
            }
            var useRace = false
            if canRace, !lostKinds.contains(kind) {
                if racedKinds.contains(kind) {
                    useRace = verifyRace(kind, linear, q)
                    if !useRace { lostKinds.insert(kind) }
                } else if verifyRace(kind, linear, q), race(kind, linear, q) {
                    racedKinds.insert(kind)
                    useRace = true
                } else {
                    lostKinds.insert(kind)
                }
            }
            if lostKinds.contains(kind) { useRace = false }
            next[ObjectIdentifier(linear)] = (kind, q, useRace)
            same[kind, default: 0] += 1
            if useRace { racedCount[kind, default: 0] += 1 }
        }
        lock.withLock { table = next }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            let raced = racedCount[kind] ?? 0
            return "\(kind.name) \(same[kind] ?? 0) of \(jobs.filter { $0.0 == kind }.count)"
                + (raced > 0 ? " (race \(raceBand) on \(raced))" : "")
                + (bad > 0 ? " (\(bad) DIFFERENT, stock)" : "")
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band)"
                    + (racing ? " race \(raceBand)" : "")
                    + ": bit-identical and served: " + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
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

    /// The second walk against today's path (the affine product), whole window
    /// and both halves. A miss keeps the env band for that kind.
    private static func verifyRace(_ kind: Kind, _ linear: Linear, _ q: QuantizedLinear) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            for seed in 0 ..< 2 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8400 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = Qwen4ExpAffineQMM.apply(linear, flat.reshaped([1, 512, kind.k]))
                    .reshaped([512, kind.n])
                want += [stock, stock]
                got += [
                    run(kind, q, flat, raced: true),
                    concatenated([
                        run(kind, q, flat[..<h], raced: true),
                        run(kind, q, flat[h...], raced: true),
                    ], axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    /// Env-band kernel against the second walk, on three evaluated inputs.
    /// A pin is not passed: this label is not in the calibrated table, so the
    /// six-pair median decides. A loss, a throw, or no GPU keeps the env band.
    private static func race(_ kind: Kind, _ linear: Linear, _ q: QuantizedLinear) -> Bool {
        (try? withError { error -> Bool in
            var inputs = [MLXArray]()
            for seed in 0 ..< 3 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8500 + seed)))
                    * Float(seed == 0 ? 1 : 7)).asType(.bfloat16)
                try error.check()
                try checkedEval(flat)
                inputs.append(flat)
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "prefill dense band \(raceBand) vs \(band) \(kind.name)",
                outputs: 1
            ) { alternative, i in
                let y = run(kind, q, inputs[i], raced: alternative)
                try error.check()
                return [y]
            }
            try error.check()
            return faster
        }) ?? false
    }

    /// MLX's staged tile text. Both kernels share it; only `BAND` and the
    /// kernel name differ. `qwen4_prefill_dense` is the env-band walk.
    private static let kernelSource = """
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
            """

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: kernelSource,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)

    /// Same text as `kernel`. Serves only after uint16 match and a won race.
    private static let racedKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_race",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: kernelSource,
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
