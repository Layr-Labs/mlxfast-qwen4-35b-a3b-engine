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

    enum Kind: Int, CaseIterable {
        case gdnIn, gdnOut, qsaQ, qsaO

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048][rawValue] }
    }
    private static let denseMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_MODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return ["swz", "staged"].contains(raw) ? raw : "race"
    }()
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"]
            ?? "gdn_in,gdn_out,qsa_q,qsa_o"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table:
        [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, swz: Bool)] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear, swz: Bool)? {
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), swz: e.swz)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, swz: e.swz)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, swz: Bool)
        -> MLXArray
    {
        let rows = x.dim(0)
        return (swz ? swzKernel : kernel)(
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

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, swz: Bool)]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        var byKind = [Kind: [(Linear, QuantizedLinear)]]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            byKind[kind, default: []].append((linear, q))
        }
        var choiceNotes = [String]()
        for kind in Kind.allCases where byKind[kind] != nil {
            let group = byKind[kind]!
            let legacyDefault = (kind == .gdnIn || kind == .qsaQ)
            var useSwz = false
            var serve = false
            if denseMode == "swz" {
                useSwz = true; serve = true
                choiceNotes.append("\(kind.name)=swz(forced)")
            } else if denseMode == "staged" {
                useSwz = false; serve = legacyDefault
                choiceNotes.append("\(kind.name)=\(serve ? "staged" : "stock")(forced)")
            } else if denseMode == "off" {
                useSwz = false; serve = legacyDefault
            } else {
                // Multi-layer cold-DRAM race (>84..300 MB >> 48 MB SLC, cutoff=0.985).
                let sampleCount = min(group.count, kind == .gdnIn ? 12 : 16)
                let step = max(1, group.count / sampleCount)
                var sample = [(Linear, QuantizedLinear)]()
                var i = 0
                while i < group.count && sample.count < sampleCount {
                    sample.append(group[i]); i += step
                }
                let x = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8400 + kind.rawValue)))
                    * 1.0).asType(.bfloat16)
                eval(x)
                let x3 = x.reshaped([1, 512, kind.k])
                func runSample(_ mode: Int) -> [MLXArray] {
                    sample.map { pair in
                        if mode == 0 {
                            return Qwen4ExpAffineQMM.apply(pair.0, x3).reshaped([512, kind.n])
                        }
                        return run(kind, pair.1, x, swz: mode == 2)
                    }
                }
                var best = legacyDefault ? 1 : 0
                var rNotes = [String]()
                for cand in (legacyDefault ? [2] : [1, 2]) {
                    if let res = try? withError({ fault -> (won: Bool, ratio: Double) in
                        let r = try Qwen4ExpPrefillMoEAhead.coldRace(pairs: 12, cutoff: 0.985) { alt in
                            runSample(alt ? cand : best)
                        }
                        try fault.check()
                        return r
                    }) {
                        rNotes.append(String(format: "%@=%.4f", cand == 2 ? "swz" : "staged", res.ratio))
                        if res.won { best = cand }
                    }
                }
                serve = best > 0
                useSwz = best == 2
                choiceNotes.append("\(kind.name)=\(best == 2 ? "swz" : (best == 1 ? "staged" : "stock"))[\(rNotes.joined(separator: ","))]")
            }
            guard serve else { continue }
            for (linear, q) in group {
                if verify(kind, linear, q, swz: useSwz) {
                    next[ObjectIdentifier(linear)] = (kind, q, useSwz)
                    same[kind, default: 0] += 1
                } else {
                    different[kind, default: 0] += 1
                }
            }
        }
        lock.withLock { table = next }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            return "\(kind.name) \(same[kind] ?? 0)/\(jobs.filter { $0.0 == kind }.count)"
                + (bad > 0 ? " (\(bad) DIFF)" : "")
        }
        var swzCheck = ""
        if let g0 = byKind[.gdnIn]?.first {
            let eq = (try? withError { fault -> Bool in
                let x = (MLXRandom.normal([512, Kind.gdnIn.k], key: MLXRandom.key(8399)) * 4)
                    .asType(.bfloat16)
                let a = run(.gdnIn, g0.1, x, swz: false)
                let b = run(.gdnIn, g0.1, x, swz: true)
                let bh = concatenated(
                    [run(.gdnIn, g0.1, x[..<256], swz: true), run(.gdnIn, g0.1, x[256...], swz: true)],
                    axis: 0)
                try fault.check()
                return try Qwen4ExpGDNPrefill.sameBits([b, bh], [a, a])
            }) ?? false
            swzCheck = " swz==staged:\(eq ? "ok" : "DIFF")"
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band)\(swzCheck) [\(choiceNotes.joined(separator: " "))]: "
                    + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(_ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, swz: Bool)
        -> Bool
    {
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
                    run(kind, q, flat, swz: swz),
                    concatenated(
                        [run(kind, q, flat[..<h], swz: swz), run(kind, q, flat[h...], swz: swz)],
                        axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static let swzKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_swz",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * 64];
            uint3 tid = threadgroup_position_in_grid;
            const uint gx = threadgroups_per_grid.x;
            const uint gy = threadgroups_per_grid.y;
            const uint i = tid.y * gx + tid.x;
            const uint first = i / (uint(BAND) * gy) * uint(BAND);
            const uint width = min(uint(BAND), gx - first);
            const uint j = i - first * gy;
            tid.x = first + j % width;
            tid.y = j / width;
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16, true>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)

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
