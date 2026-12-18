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
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] ?? "gdn_in,qsa_q"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let mode16K = Qwen4ExpGDNHalfOut.parseRaceMode("DARKBLOOM_QWEN4_PREFILL_DENSE_16K")
    private static let outMode = Qwen4ExpGDNHalfOut.parseRaceMode("DARKBLOOM_QWEN4_PREFILL_DENSE_OUT")

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table:
        [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, use16K: Bool)] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear, use16K: Bool)? {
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), use16K: e.use16K)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, use16K: e.use16K)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, use16K: Bool = false
    ) -> MLXArray {
        let rows = x.dim(0)
        return (use16K ? kernel16K : kernel)(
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
        lock.withLock { table = [:] }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var byKind: [Kind: [(Linear, QuantizedLinear)]] = [:]
        func addSupported(_ kind: Kind, _ linear: Linear) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { return }
            byKind[kind, default: []].append((linear, q))
        }
        for layer in gdn {
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { addSupported(.gdnIn, captured[0]) }
            addSupported(.gdnOut, layer.outProj)
        }
        captured = []
        for attn in attention {
            addSupported(.qsaQ, attn.qProj)
            addSupported(.qsaO, attn.oProj)
        }

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, use16K: Bool)]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        var notes = [String]()
        for kind in Kind.allCases {
            let entries = byKind[kind] ?? []
            guard !entries.isEmpty else { continue }
            let inDefault = kinds.contains(kind.name)
            let tryOut16K = !inDefault && (kind == .gdnOut || kind == .qsaO)
                && outMode != .off && mode16K != .off
            guard inDefault || tryOut16K else { continue }

            let (serveKind, pick16K, note) = select16K(
                kind: kind, entries: entries, inDefault: inDefault, tryOut16K: tryOut16K)
            if let note { notes.append(note) }
            guard serveKind else { continue }
            for (linear, q) in entries {
                if verify(kind, linear, q, use16K: pick16K) {
                    next[ObjectIdentifier(linear)] = (kind, q, pick16K)
                    same[kind, default: 0] += 1
                } else if pick16K && inDefault && verify(kind, linear, q, use16K: false) {
                    next[ObjectIdentifier(linear)] = (kind, q, false)
                    same[kind, default: 0] += 1
                } else {
                    different[kind, default: 0] += 1
                }
            }
        }
        lock.withLock { table = next }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        var list = [String]()
        for kind in Kind.allCases {
            let bad = different[kind] ?? 0
            let total = byKind[kind]?.count ?? 0
            list.append(
                "\(kind.name) \(same[kind] ?? 0) of \(total)"
                    + (bad > 0 ? " (\(bad) DIFFERENT, stock)" : ""))
        }
        let raceSummary = notes.isEmpty ? "" : " [" + notes.joined(separator: ", ") + "]"
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band)\(raceSummary): "
                    + "bit-identical and served: " + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    private static func select16K(
        kind: Kind, entries: [(Linear, QuantizedLinear)], inDefault: Bool, tryOut16K: Bool
    ) -> (serve: Bool, use16K: Bool, note: String?) {
        guard mode16K != .off, verify(kind, entries[0].0, entries[0].1, use16K: true) else {
            return (inDefault, false, nil)
        }
        if mode16K == .force || (tryOut16K && outMode == .force) {
            return (true, true, "\(kind.name)=16k(forced)")
        }
        let smp = Qwen4ExpGDNHalfOut.spreadSample(entries, cap: kind == .gdnIn || kind == .gdnOut ? 16 : entries.count)
        guard smp.count >= 8 else { return (inDefault, false, nil) }
        let rows = (kind == .gdnIn || kind == .gdnOut) ? 256 : 512
        let x = MLXRandom.normal([rows, kind.k], key: MLXRandom.key(UInt64(8350 + kind.rawValue))).asType(.bfloat16)
        let x3 = x.reshaped([1, rows, kind.k])
        let passes = kind == .qsaO ? 2 : 1
        guard let r = try? withError({ error -> (won: Bool, ratio: Double) in
            try checkedEval(x)
            let res = try Qwen4ExpGDNHalfOut.coldRace(pairs: 12, cutoff: 0.985) { alt in
                var o = [MLXArray](); o.reserveCapacity(smp.count * passes)
                for _ in 0 ..< passes {
                    for (lin, q) in smp {
                        if alt { o.append(run(kind, q, x, use16K: true)) }
                        else if inDefault { o.append(run(kind, q, x, use16K: false)) }
                        else if kind == .gdnOut { o.append(Qwen4ExpGDNHalfOut.launchDirect(x, q, use16K: false)) }
                        else { o.append(Qwen4ExpAffineQMM.apply(lin, x3)) }
                    }
                }
                return o
            }
            try error.check(); return res
        }) else { return (inDefault, false, nil) }
        let tag = r.won ? "16k" : (inDefault ? "18k" : "stock")
        return (tryOut16K ? r.won : inDefault, r.won, String(format: "%@=%@(%.4f,%dc)", kind.name, tag, r.ratio, smp.count))
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, use16K: Bool = false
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
                    run(kind, q, flat, use16K: use16K),
                    concatenated(
                        [run(kind, q, flat[..<h], use16K: use16K),
                         run(kind, q, flat[h...], use16K: use16K)], axis: 0),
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

    /// 16,384 B TGP (`2 TGs/core`), 85 GPR, 0 B spill, `r4_xor` BCF + `2x packed_uint4`.
    private static let kernel16K = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_bcf16k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
threadgroup T Ws[8192];
uint3 tid = threadgroup_position_in_grid;
const uint gx = threadgroups_per_grid.x, gy = threadgroups_per_grid.y;
const uint i = tid.y * gx + tid.x, first = i / (uint(BAND) * gy) * uint(BAND);
const uint width = min(uint(BAND), gx - first), j = i - first * gy;
tid.x = first + j % width; tid.y = j / width;
qwen4_dense_bcf16k<T, K, N>(x, w, scales, biases, y, Ws, int(x_shape[0]),
  tid, simdgroup_index_in_threadgroup, ushort(thread_index_in_simdgroup));
""",
        header: Qwen4ExpHCPrefillNax.header + Qwen4ExpGDNHalfOut.bcf16KHeader,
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
