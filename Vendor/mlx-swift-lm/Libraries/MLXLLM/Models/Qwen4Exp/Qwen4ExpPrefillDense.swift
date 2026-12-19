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
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_TALL=0|race|force` (default `race`): the
///   same kernel text instantiated with BM = 128 instead of 64. Eight SIMD
///   groups of 16 rows (instead of four) share each dequantized 64 x 64 weight
///   tile in the same 18 KiB of threadgroup memory: half the dequantization
///   and weight-tile reads per FLOP, and twice the SIMD groups per resident
///   threadgroup. Every SIMD group runs the identical K loop over its own 16
///   rows (same fragments, same `mma` chain, same K order, same store), so
///   every output element is the same chain as at BM = 64. Per kind it is
///   compared bit for bit with today's path on every served bank (whole
///   window and both halves), then cold-raced at the served width across up
///   to 12 banks (`> 100 MB`, past the SLC) and kept only below `0.985`.
///
/// The kernel is MLX's own text (`Qwen4ExpGDNHalfOut.staged`) with MLX's tile
/// sizes. Only the order of the threadgroups changes; each computes and writes
/// what it did. At load every bank is compared bit for bit with today's path,
/// over the whole 512-row window and over its two halves; a bank that differs,
/// or whose launch fails, keeps today's path. Nothing is timed at load except
/// the TALL race.
enum Qwen4ExpPrefillDense {
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.flatMap { (0 ... 1024).contains($0) ? $0 : nil } ?? 2
    }()
    /// False with `BAND=0`: the only cost of the hooks then.
    static let active = band > 0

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

    /// `off`, `race` (default) or `force` (skip the race, keep the bit check).
    private static let tallMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_TALL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        if ["force", "1", "true", "on", "yes"].contains(raw) { return "force" }
        return "race"
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)] = [:]
    /// Kinds served by the BM = 128 instantiation (set by `prepare` only).
    nonisolated(unsafe) private static var tallKinds: Set<Kind> = []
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

    /// `x` `[rows, K]` bf16 -> `[rows, N]`. `tall` nil: the kind's served form.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, tall: Bool? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
        let useTall = tall ?? lock.withLock { tallKinds.contains(kind) }
        if useTall {
            return tallKernel(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [
                    ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
                ],
                grid: (kind.n / 64 * 256, (rows + 127) / 128, 1),
                threadGroup: (256, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])[0]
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

        lock.withLock { tallKinds = [] }
        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)]()
        var served = [Kind: [(Linear, QuantizedLinear)]]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            if verify(kind, linear, q, tall: false) {
                next[ObjectIdentifier(linear)] = (kind, q)
                served[kind, default: []].append((linear, q))
                same[kind, default: 0] += 1
            } else {
                different[kind, default: 0] += 1
            }
        }
        let tallChoice = chooseTall(served)
        lock.withLock {
            table = next
            tallKinds = tallChoice.kinds
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            return "\(kind.name) \(same[kind] ?? 0) of \(jobs.filter { $0.0 == kind }.count)"
                + (bad > 0 ? " (\(bad) DIFFERENT, stock)" : "")
                + (tallChoice.notes[kind].map { " [\($0)]" } ?? "")
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band): "
                    + "bit-identical and served: " + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    /// TALL per kind: every served bank bit for bit against today's path, then
    /// (`race`) a cold race at the served width; nothing is served on a miss.
    private static func chooseTall(_ served: [Kind: [(Linear, QuantizedLinear)]])
        -> (kinds: Set<Kind>, notes: [Kind: String])
    {
        var chosen = Set<Kind>()
        var notes = [Kind: String]()
        guard tallMode != "off" else { return (chosen, notes) }
        for kind in Kind.allCases {
            guard let banks = served[kind], !banks.isEmpty else { continue }
            var exact = true
            for (linear, q) in banks where !verify(kind, linear, q, tall: true) {
                exact = false
                break
            }
            guard exact else {
                notes[kind] = "tall DIFFERENT, off"
                continue
            }
            if tallMode == "force" {
                chosen.insert(kind)
                notes[kind] = "tall forced"
                continue
            }
            // The width the layer launches: the split DeltaNet window's halves
            // for the in-projection, else the whole window.
            let rows = kind == .gdnIn && Qwen4ExpGDNPrefill.splitRows ? 256 : 512
            let maxCold = 12
            let step = max(1, banks.count / maxCold)
            var cold = [QuantizedLinear]()
            var index = 0
            while index < banks.count && cold.count < maxCold {
                cold.append(banks[index].1)
                index += step
            }
            let px = MLXRandom.normal(
                [rows, kind.k], key: MLXRandom.key(UInt64(8360 + kind.rawValue))
            ).asType(.bfloat16)
            let result = try? withError { error -> (won: Bool, ratio: Double) in
                try checkedEval(px)
                let r = try Qwen4ExpPrefillMoEAhead.coldRace(pairs: 12, cutoff: 0.985) { alt in
                    var outs = [MLXArray]()
                    outs.reserveCapacity(cold.count)
                    for q in cold { outs.append(run(kind, q, px, tall: alt)) }
                    try error.check()
                    return outs
                }
                try error.check()
                return r
            }
            if let result {
                if result.won { chosen.insert(kind) }
                notes[kind] = String(
                    format: "tall %@ (%ld cold, %ld rows, %.4f)", result.won ? "on" : "off",
                    cold.count, rows, result.ratio)
            } else {
                notes[kind] = "tall race failed, off"
            }
        }
        return (chosen, notes)
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, tall: Bool
    ) -> Bool {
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
                    run(kind, q, flat, tall: tall),
                    concatenated(
                        [run(kind, q, flat[..<h], tall: tall), run(kind, q, flat[h...], tall: tall)],
                        axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static let bandSource = """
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

        """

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

    /// BM = 128: 256 threads, the same 18 KiB weight tiles, the same band order.
    private static let tallKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_tall",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: "threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];\n" + bandSource + """
            qmm_t_nax_staged_impl<T, 64, 8, T, 128, 64, 64, 16>(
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
