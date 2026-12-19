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
        case gdnIn, gdnOut, qsaQ, qsaO, shDown

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o", "sh_down"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096, 512][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048, 2048][rawValue] }
        var gs: Int { rawValue == 4 ? 128 : 64 }
    }
    private static let explicitBanks: Bool = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] else {
            return false
        }
        return !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }()
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"]
            ?? "gdn_in,qsa_q,gdn_out,qsa_o,sh_down"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()
    static let swzMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_SWZ"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return raw == "force" ? "force" : "race"
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private struct Entry {
        let kind: Kind
        let bank: QuantizedLinear
        let useSwz: Bool
        let bm: Int
        let band: Int
    }

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: Entry] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> Entry? {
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), useSwz: e.useSwz, bm: e.bm, band: e.band)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        let rows = x.dim(0)
        return run(e.kind, e.bank, x, useSwz: e.useSwz, bm: min(e.bm, rows == 256 ? 128 : 256), band: e.band)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, useSwz: Bool, bm: Int = 64, band: Int,
        bankOverride: (MLXArray, MLXArray, MLXArray)? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
        let effBM = useSwz ? bm : 64
        let thr = (effBM / 16) * 32
        let bw = bankOverride?.0 ?? bank.weight
        let bs = bankOverride?.1 ?? bank.scales
        let bb = bankOverride?.2 ?? bank.biases!
        let tpl: [(String, any KernelTemplateArg)] = useSwz
            ? [("T", x.dtype), ("K", kind.k), ("N", kind.n), ("GS", kind.gs), ("BM", effBM), ("BAND", band)]
            : [("T", x.dtype), ("K", kind.k), ("N", kind.n), ("GS", kind.gs), ("BAND", band)]
        return (useSwz ? swzKernel : kernel)(
            [x, bw, bs, bb],
            template: tpl,
            grid: (kind.n / 64 * thr, (rows + effBM - 1) / effBM, 1),
            threadGroup: (thr, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    // MARK: Load

    static func prepare(
        gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention], shared: [Qwen3NextMLP]
    ) {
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
        jobs += shared.map { (.shDown, $0.downProj) }

        var next = [ObjectIdentifier: Entry]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        var modeNote = [Kind: String]()
        for kind in Kind.allCases where kinds.contains(kind.name) {
            let isDefaultWide = kind == .gdnIn || kind == .qsaQ
            let allowStaged = isDefaultWide || explicitBanks
            if !allowStaged && swzMode == "off" { continue }
            var supported = [(Linear, QuantizedLinear)]()
            for (jk, linear) in jobs where jk == kind {
                if let q = Qwen4ExpGDNHalfOut.supports(linear, groupSize: kind.gs),
                    q.weight.dim(0) == kind.n, q.weight.dim(1) * 4 == kind.k
                {
                    supported.append((linear, q))
                }
            }
            guard let sample = supported.first else { continue }
            // Default narrow banks (`gdn_out`, `qsa_o`, `sh_down`) only enter `PrefillDense` when `swz` wins.
            var useSwz = false
            var winBM = 64
            var winBand = band
            if swzMode != "off", !Qwen4ExpHCPrefillNax.available {
                let okBMs = [64, 128, 256].filter { verifySwzVsStaged(kind, sample.1, bm: $0, band: band) }
                modeNote[kind] = okBMs.count == 3 ? "swz=0ulp(bm64,128,256;no-nax)" : "swz=DIFF(\(okBMs))"
            }
            if allowStaged {
                var stagedOK = [(Linear, QuantizedLinear)]()
                for (linear, q) in supported {
                    if verify(kind, linear, q, useSwz: false, bm: 64, band: band) {
                        stagedOK.append((linear, q))
                    } else {
                        different[kind, default: 0] += 1
                    }
                }
                if swzMode != "off", Qwen4ExpHCPrefillNax.available, let first = stagedOK.first {
                    let okBMs = [64, 128, 256].filter { verifySwzVsStaged(kind, first.1, bm: $0, band: band) }
                    if !okBMs.isEmpty {
                        if swzMode == "force" {
                            useSwz = true
                            winBM = okBMs.last!
                            modeNote[kind] = "swz16k-bm\(winBM)-b\(band)(forced)"
                        } else {
                            let cands = okBMs.map { (bm: $0, band: band) }
                            let r = raceSwz(kind, first.1, refBand: band, cands: cands)
                            if r.won {
                                useSwz = true
                                winBM = r.bm
                                winBand = r.band
                            }
                            modeNote[kind] = r.note
                        }
                    }
                }
                for (linear, q) in stagedOK {
                    if useSwz && !verify(kind, linear, q, useSwz: true, bm: winBM, band: winBand) {
                        next[ObjectIdentifier(linear)] = Entry(kind: kind, bank: q, useSwz: false, bm: 64, band: band)
                    } else {
                        next[ObjectIdentifier(linear)] = Entry(kind: kind, bank: q, useSwz: useSwz, bm: winBM, band: winBand)
                    }
                    same[kind, default: 0] += 1
                }
            } else if swzMode != "off", Qwen4ExpHCPrefillNax.available {
                let okBMs = [64, 128, 256].filter {
                    verify(kind, sample.0, sample.1, useSwz: true, bm: $0, band: band)
                }
                if !okBMs.isEmpty {
                    let chosen: (won: Bool, bm: Int, band: Int, note: String)
                    if swzMode == "force" {
                        let fb = okBMs.last!
                        chosen = (true, fb, band, "swz16k-bm\(fb)-b\(band)(forced)")
                    } else {
                        var cands = [(bm: Int, band: Int)]()
                        for bm in okBMs {
                            if bm < 256 { cands.append((bm, band)) }
                            cands.append((bm, 1024))
                        }
                        chosen = raceSwz(kind, sample.1, refBand: 1024, cands: cands)
                    }
                    modeNote[kind] = chosen.note
                    if chosen.won {
                        for (linear, q) in supported {
                            if verify(kind, linear, q, useSwz: true, bm: chosen.bm, band: chosen.band) {
                                next[ObjectIdentifier(linear)] = Entry(
                                    kind: kind, bank: q, useSwz: true, bm: chosen.bm, band: chosen.band)
                                same[kind, default: 0] += 1
                            } else {
                                different[kind, default: 0] += 1
                            }
                        }
                    }
                }
            }
        }
        lock.withLock { table = next }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            let note = modeNote[kind].map { " [\($0)]" } ?? ""
            return "\(kind.name) \(same[kind] ?? 0) of \(jobs.filter { $0.0 == kind }.count)\(note)"
                + (bad > 0 ? " (\(bad) DIFFERENT, stock)" : "")
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band): "
                    + "bit-identical and served: " + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    private static func verifySwzVsStaged(_ kind: Kind, _ q: QuantizedLinear, bm: Int, band: Int) -> Bool {
        (try? withError { error -> Bool in
            let h = 256
            let halfBM = min(bm, 128)
            for seed in 0 ..< 2 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8350 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let rw = run(kind, q, flat, useSwz: false, bm: 64, band: band)
                let gw = run(kind, q, flat, useSwz: true, bm: bm, band: band)
                let rh = concatenated([run(kind, q, flat[..<h], useSwz: false, bm: 64, band: band), run(kind, q, flat[h...], useSwz: false, bm: 64, band: band)], axis: 0)
                let gh = concatenated([run(kind, q, flat[..<h], useSwz: true, bm: halfBM, band: band), run(kind, q, flat[h...], useSwz: true, bm: halfBM, band: band)], axis: 0)
                try error.check()
                guard try Qwen4ExpGDNPrefill.sameBits([gw, gh], [rw, rh]) else { return false }
            }
            return true
        }) ?? false
    }

    private static func raceSwz(
        _ kind: Kind, _ q: QuantizedLinear, refBand: Int, cands: [(bm: Int, band: Int)]
    ) -> (won: Bool, bm: Int, band: Int, note: String) {
        defer { Memory.clearCache() }
        let coldCount = (kind == .gdnIn || kind == .qsaQ) ? 10 : (kind == .shDown ? 64 : 12)
        var bestWon = false
        var bestBM = 64
        var bestBand = refBand
        var parts = [String]()
        guard (try? withError { error -> Bool in
            let zeroU = MLXArray(UInt32(0)), zeroB = MLXArray(Float(0)).asType(.bfloat16)
            try checkedEval(zeroU, zeroB)
            var banks = [(MLXArray, MLXArray, MLXArray)]()
            var xs = [MLXArray]()
            for i in 0 ..< coldCount {
                banks.append(try Qwen4ExpHCPrefillNax.cloneBank(q.weight, q.scales, q.biases!, zeroU: zeroU, zeroB: zeroB))
                let xi = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8360 + i)))
                    * Float(i % 2 == 0 ? 1 : 3)).asType(.bfloat16)
                try checkedEval(xi); xs.append(xi)
            }
            var seen = Set<String>()
            for c in cands where seen.insert("\(c.bm)-\(c.band)").inserted {
                let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                    let swz = alt ? true : bestWon
                    let curBM = alt ? c.bm : bestBM
                    let curBand = alt ? c.band : bestBand
                    return (0 ..< coldCount).map {
                        run(kind, q, xs[$0], useSwz: swz, bm: curBM, band: curBand, bankOverride: banks[$0])
                    }
                }
                parts.append(String(format: "bm%d-b%d=%.4f", c.bm, c.band, r.ratio))
                if r.won {
                    bestWon = true
                    bestBM = c.bm
                    bestBand = c.band
                }
            }
            try error.check()
            return true
        }) != nil else { return (false, 64, refBand, "race-err") }
        let lbl = bestWon ? "swz16k(bm\(bestBM)-b\(bestBand))" : ((kind == .gdnIn || kind == .qsaQ) ? "staged" : "stock")
        return (bestWon, bestBM, bestBand, "\(lbl) [\(parts.joined(separator: ","))]")
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, useSwz: Bool, bm: Int, band: Int
    ) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            let halfBM = min(bm, 128)
            for seed in 0 ..< 2 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = Qwen4ExpAffineQMM.apply(linear, flat.reshaped([1, 512, kind.k]))
                    .reshaped([512, kind.n])
                want += [stock, stock]
                got += [
                    run(kind, q, flat, useSwz: useSwz, bm: bm, band: band),
                    concatenated([
                        run(kind, q, flat[..<h], useSwz: useSwz, bm: halfBM, band: band),
                        run(kind, q, flat[h...], useSwz: useSwz, bm: halfBM, band: band),
                    ], axis: 0),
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
            qmm_t_nax_staged_impl<T, GS, 8, T, 64, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)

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
            qmm_t_nax_swz_impl<T, GS, 8, T, BM, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n" + Qwen4ExpGDNHalfOut.swzStaged + "\n",
        ensureRowContiguous: true)
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpPrefillDense`'s load-time comparison; nothing with it off.
    func preparePrefillDenseBanks() {
        guard Qwen4ExpPrefillDense.active else { return }
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn),
            shared: model.layers.map(\.mlp.sharedExpert))
    }
}
