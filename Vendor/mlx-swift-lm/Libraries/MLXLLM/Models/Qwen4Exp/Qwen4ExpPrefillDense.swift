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

    /// 16 KiB bank-conflict-free + `2x packed_uint4` staged kernel (`2 TGs/core`),
    /// strictly load-raced per `(Kind, T)` against live incumbent (`trials: 16, cutoff: 0.99`).
    /// `DARKBLOOM_QWEN4_PREFILL_DENSE_16K=0` keeps 18 KiB incumbent; `=force` skips race.
    private static let dense16KMode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_16K"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    private static let dense16KEnabled = !["0", "false", "off", "no"].contains(dense16KMode)

    enum Kind: Int, CaseIterable {
        case gdnIn, gdnOut, qsaQ, qsaO

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048][rawValue] }
        var rowSizes: [Int] {
            switch self {
            case .gdnIn, .gdnOut: return [512, 256]
            case .qsaQ, .qsaO: return [512]
            }
        }
    }

    private enum Choice: String, Sendable {
        case stock
        case banded18K = "18k-band"
        case banded16K = "16k-band"
        case linear16K = "16k-lin"
    }

    private struct ShapeKey: Hashable, Sendable {
        let kind: Kind
        let rows: Int
    }

    private static let banksExplicit: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw != nil && !raw!.isEmpty
    }()

    private static let kinds: Set<String> = {
        let fallback = dense16KEnabled ? "gdn_in,gdn_out,qsa_q,qsa_o" : "gdn_in,qsa_q"
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] ?? fallback
        var set = Set<String>()
        for part in raw.lowercased().split(separator: ",") {
            let trimmed = part.trimmingCharacters(in: .whitespaces)
            if !trimmed.isEmpty { set.insert(trimmed) }
        }
        if set.isEmpty {
            for k in Kind.allCases { set.insert(k.name) }
        }
        return set
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)] = [:]
    nonisolated(unsafe) private static var choices: [ShapeKey: Choice] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func lookup(
        for bank: AnyObject, rows: Int
    ) -> (kind: Kind, bank: QuantizedLinear, choice: Choice)? {
        lock.withLock {
            guard let e = table[ObjectIdentifier(bank)],
                let c = choices[ShapeKey(kind: e.kind, rows: rows)],
                c != .stock
            else { return nil }
            return (e.kind, e.bank, c)
        }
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
            x.dim(-2) >= 64
        else { return nil }
        let rows = x.dim(-2)
        guard let e = lookup(for: linear, rows: rows), x.dim(-1) == e.kind.k else { return nil }
        guard rows == 512 || (e.kind == .gdnIn && parts.contains(rows)) else { return nil }
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), choice: e.choice)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard x.dtype == .bfloat16, x.ndim == 2, parts.contains(x.dim(0)),
            let e = lookup(for: bank, rows: x.dim(0)), e.kind == .gdnOut, x.dim(1) == e.kind.k
        else { return nil }
        return run(e.kind, e.bank, x, choice: e.choice)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, choice: Choice = .banded18K
    ) -> MLXArray {
        let rows = x.dim(0)
        switch choice {
        case .banded16K, .linear16K:
            let b = choice == .banded16K ? band : 0
            return kernel16K(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", b)],
                grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])[0]
        case .banded18K, .stock:
            return kernel(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band)],
                grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])[0]
        }
    }

    // MARK: Load

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
        guard active else { return }
        // Clear table first so `Qwen4ExpAffineQMM.apply` always hits stock MLX during checks/races.
        lock.withLock {
            table = [:]
            choices = [:]
        }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var jobsByKind: [Kind: [(Linear, QuantizedLinear)]] = [:]
        var totalByKind: [Kind: Int] = [:]
        func addJob(_ kind: Kind, _ linear: Linear) {
            totalByKind[kind, default: 0] += 1
            guard kinds.contains(kind.name),
                let q = Qwen4ExpGDNHalfOut.supports(linear),
                q.weight.dim(0) == kind.n, q.weight.dim(1) * 4 == kind.k
            else { return }
            jobsByKind[kind, default: []].append((linear, q))
        }
        for layer in gdn {
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { addJob(.gdnIn, captured[0]) }
        }
        captured = []
        for layer in gdn { addJob(.gdnOut, layer.outProj) }
        for layer in attention { addJob(.qsaQ, layer.qProj) }
        for layer in attention { addJob(.qsaO, layer.oProj) }

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)]()
        var pickedChoices = [ShapeKey: Choice]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()

        for kind in Kind.allCases {
            guard let banks = jobsByKind[kind], let first = banks.first else { continue }
            let incumbentBanded = (kind == .gdnIn || kind == .qsaQ) || banksExplicit
            var kindChoices = [Int: Choice]()
            if !dense16KEnabled {
                for r in kind.rowSizes {
                    kindChoices[r] = incumbentBanded ? .banded18K : .stock
                }
            } else {
                let exact16K = verify(kind, first.0, first.1, choice512: .banded16K, choice256: .banded16K)
                for r in kind.rowSizes {
                    if !exact16K {
                        kindChoices[r] = incumbentBanded ? .banded18K : .stock
                    } else if dense16KMode == "force" {
                        kindChoices[r] = .banded16K
                    } else {
                        kindChoices[r] = raceShape(
                            kind: kind, rows: r, linear: first.0, q: first.1,
                            incumbentBanded: incumbentBanded)
                    }
                }
            }
            var anyServed = false
            for (_, c) in kindChoices where c != .stock { anyServed = true }
            if !anyServed {
                for (r, c) in kindChoices { pickedChoices[ShapeKey(kind: kind, rows: r)] = c }
                continue
            }
            let c512 = kindChoices[512] ?? .stock
            let c256 = kindChoices[256] ?? .stock
            var allExact = true
            for (linear, q) in banks {
                if verify(kind, linear, q, choice512: c512, choice256: c256) {
                    next[ObjectIdentifier(linear)] = (kind, q)
                    same[kind, default: 0] += 1
                } else {
                    allExact = false
                    different[kind, default: 0] += 1
                }
            }
            if !allExact && incumbentBanded && (c512 != .banded18K || c256 != .banded18K) {
                // Fall back to incumbent 18K for this kind if any bank differed on 16K.
                same[kind] = 0
                different[kind] = 0
                for (linear, q) in banks {
                    next.removeValue(forKey: ObjectIdentifier(linear))
                    if verify(kind, linear, q, choice512: .banded18K, choice256: .banded18K) {
                        next[ObjectIdentifier(linear)] = (kind, q)
                        same[kind, default: 0] += 1
                    } else {
                        different[kind, default: 0] += 1
                    }
                }
                for r in kind.rowSizes { kindChoices[r] = .banded18K }
            }
            for (r, c) in kindChoices { pickedChoices[ShapeKey(kind: kind, rows: r)] = c }
        }

        lock.withLock {
            table = next
            choices = pickedChoices
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        var partsDesc = [String]()
        for kind in Kind.allCases {
            let bad = different[kind] ?? 0
            var tagParts = [String]()
            for r in kind.rowSizes {
                let c = pickedChoices[ShapeKey(kind: kind, rows: r)] ?? .stock
                tagParts.append("T\(r)=\(c.rawValue)")
            }
            let tag = tagParts.joined(separator: "/")
            partsDesc.append(
                "\(kind.name) \(same[kind] ?? 0)/\(totalByKind[kind] ?? 0) [\(tag)]"
                    + (bad > 0 ? " (\(bad) DIFF, stock)" : ""))
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band): "
                    + partsDesc.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    private static func raceShape(
        kind: Kind, rows: Int, linear: Linear, q: QuantizedLinear, incumbentBanded: Bool
    ) -> Choice {
        let won: Choice? = try? withError { error -> Choice in
            var xs = [MLXArray]()
            for i in 0 ..< 3 {
                let seed = UInt64(8340 + kind.rawValue * 16 + (rows == 512 ? 0 : 8) + i)
                let scale: Float = i == 1 ? 12 : (i == 2 ? 2 : 1)
                xs.append((MLXRandom.normal([rows, kind.k], key: MLXRandom.key(seed)) * scale)
                    .asType(.bfloat16))
            }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(xs)

            if incumbentBanded {
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "prefill-dense \(kind.name) T=\(rows) 16k vs 18k",
                    outputs: 1, trials: 16, cutoff: 0.99
                ) { use16K, i in
                    let y = run(kind, q, xs[i], choice: use16K ? .banded16K : .banded18K)
                    try error.check()
                    return [y]
                }
                try error.check()
                return faster ? .banded16K : .banded18K
            }

            if kind == .gdnOut && rows == 256 {
                // Compare banded 16K against GDNHalfOut's unbanded 16K and 18K.
                let beatsLin16 = try Qwen4ExpKernelChoice.preferAlternative(
                    "prefill-dense gdn_out T=256 16k-band vs 16k-lin",
                    outputs: 1, trials: 16, cutoff: 0.99
                ) { banded, i in
                    let y = run(kind, q, xs[i], choice: banded ? .banded16K : .linear16K)
                    try error.check()
                    return [y]
                }
                try error.check()
                guard beatsLin16 else { return .stock }
                let beats18 = try Qwen4ExpKernelChoice.preferAlternative(
                    "prefill-dense gdn_out T=256 16k-band vs 18k-lin",
                    outputs: 1, trials: 16, cutoff: 0.99
                ) { banded, i in
                    let y = banded
                        ? run(kind, q, xs[i], choice: .banded16K)
                        : Qwen4ExpGDNHalfOut.launchDirect(xs[i], q, fast16K: false)
                    try error.check()
                    return [y]
                }
                try error.check()
                return beats18 ? .banded16K : .stock
            }

            // gdn_out T=512 and qsa_o T=512: incumbent is stock MLX.
            let beatsStockBand = try Qwen4ExpKernelChoice.preferAlternative(
                "prefill-dense \(kind.name) T=\(rows) 16k-band vs stock",
                outputs: 1, trials: 16, cutoff: 0.99
            ) { alt, i in
                let y = alt
                    ? run(kind, q, xs[i], choice: .banded16K)
                    : Qwen4ExpAffineQMM.apply(linear, xs[i].reshaped([1, rows, kind.k]))
                        .reshaped([rows, kind.n])
                try error.check()
                return [y]
            }
            try error.check()
            if beatsStockBand { return .banded16K }

            let beatsStockLin = try Qwen4ExpKernelChoice.preferAlternative(
                "prefill-dense \(kind.name) T=\(rows) 16k-lin vs stock",
                outputs: 1, trials: 16, cutoff: 0.99
            ) { alt, i in
                let y = alt
                    ? run(kind, q, xs[i], choice: .linear16K)
                    : Qwen4ExpAffineQMM.apply(linear, xs[i].reshaped([1, rows, kind.k]))
                        .reshaped([rows, kind.n])
                try error.check()
                return [y]
            }
            try error.check()
            return beatsStockLin ? .linear16K : .stock
        }
        return won ?? (incumbentBanded ? .banded18K : .stock)
    }

    /// Today's path against chosen kernel(s), whole window and/or both halves.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear,
        choice512: Choice = .banded18K, choice256: Choice = .banded18K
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
                if choice512 != .stock {
                    want.append(stock)
                    got.append(run(kind, q, flat, choice: choice512))
                }
                if kind.rowSizes.contains(h), choice256 != .stock {
                    want.append(stock)
                    got.append(
                        concatenated(
                            [run(kind, q, flat[..<h], choice: choice256),
                             run(kind, q, flat[h...], choice: choice256)], axis: 0))
                }
            }
            guard !got.isEmpty else { return true }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static let kernel16K = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_16k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * 64];
            qwen4_staged16k::qmm_t_nax_staged16k_impl<T, K, N, BAND>(
                w, scales, biases, x, y, Ws, int(x_shape[0]),
                threadgroup_position_in_grid, threadgroups_per_grid.x, threadgroups_per_grid.y,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged16K + "\n",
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
