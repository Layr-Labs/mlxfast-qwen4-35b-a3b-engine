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
/// or whose launch fails, keeps today's path. For verified banks a second
/// trial compares register-direct weights with this staged launch.
/// DARKBLOOM_QWEN4_PREFILL_DENSE_DIRECT=0 skips it, force ignores timing
/// after parity passes. BAND and BANKS still govern eligibility.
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

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    private struct Entry {
        let kind: Kind
        let bank: QuantizedLinear
        let directRows: Set<Int>
    }
    private static let directMode: String = Qwen4ExpEnvironment.snapshot[
        "DARKBLOOM_QWEN4_PREFILL_DENSE_DIRECT"]?
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "auto"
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), direct: e.directRows.contains(rows))
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, direct: e.directRows.contains(x.dim(0)))
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, direct: Bool = false
    ) -> MLXArray {
        let rows = x.dim(0)
        if direct {
            return directKernel(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band)],
                grid: ((kind.n + 127) / 128 * 256, rows / 64, 1),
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

        var next: [ObjectIdentifier: Entry] = [:]
        var choices: [Kind: [Int: Bool]] = [:]
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            if verify(kind, linear, q) {
                var directRows: Set<Int> = []
                if directMode != "0" {
                    let sizes: [Int] = kind == .gdnIn || kind == .gdnOut ? parts : [512]
                    for rows in sizes {
                        let prior: Bool? = choices[kind]?[rows]
                        if prior == false { continue }
                        let use = checkDirect(kind, q, rows: rows, time: prior == nil)
                        if prior == nil { choices[kind, default: [:]][rows] = use }
                        if use { directRows.insert(rows) }
                    }
                }
                next[ObjectIdentifier(linear)] = Entry(kind: kind, bank: q, directRows: directRows)
                same[kind, default: 0] += 1
            } else {
                different[kind, default: 0] += 1
            }
        }
        lock.withLock { table = next }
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

    // Time once per shape. Every bank that would use the winner must pass
    // its own bit check. No table lock is held while building or evaluating.
    private static func checkDirect(
        _ kind: Kind, _ bank: QuantizedLinear, rows: Int, time: Bool
    ) -> Bool {
        let label = "prefill dense \(kind.name) rows=\(rows) direct vs staged"
        let selected: Bool? = try? withError { fault -> Bool? in
            var probes: [MLXArray] = []
            var staged: [MLXArray] = []
            var direct: [MLXArray] = []
            for i in 0 ..< (time ? 3 : 2) {
                let x = (MLXRandom.normal([rows, kind.k], key: MLXRandom.key(UInt64(8400 + i)))
                    * Float(i == 1 ? 24 : 1)).asType(.bfloat16)
                probes.append(x)
                staged.append(run(kind, bank, x))
                direct.append(run(kind, bank, x, direct: true))
                try fault.check()
            }
            guard try Qwen4ExpGDNPrefill.sameBits(direct, staged) else { return nil }
            guard time else { return true }
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                label, outputs: 1, timeGraphConstruction: false
            ) { alternative, i -> [MLXArray] in
                let y = run(kind, bank, probes[i], direct: alternative)
                try fault.check()
                return [y]
            }
            try fault.check()
            return won || directMode == "force"
        }
        if selected == nil || (time && directMode == "force") {
            let result = selected == nil ? "mismatch or error, kept staged" : "forced after bit check"
            FileHandle.standardError.write(Data("[qwen4-kernel-choice] \(label) \(result)\n".utf8))
        }
        return selected ?? false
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

    // Eight independent 32x32 SIMD tiles. Each lane holds four weight
    // rows, prefetching the next g64 group while consuming the current one.
    // Keep the band width in units of 64 columns, rounded up to whole tiles.
    private static let directKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_direct",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
            constexpr uint bandTiles = (BAND + 1) / 2;
            const uint gx = threadgroups_per_grid.x;
            const uint gy = threadgroups_per_grid.y;
            const uint3 tg = threadgroup_position_in_grid;
            const uint i = tg.y * gx + tg.x;
            const uint first = i / (bandTiles * gy) * bandTiles;
            const uint width = min(bandTiles, gx - first);
            const uint j = i - first * gy;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int row = int(j / width) * 64 + (sg / 4) * 32;
            const int col = int(first + j % width) * 128 + (sg % 4) * 32;
            // The last 64 columns of gdn_in use only two groups per row.
            if (col >= N) return;

            const short2 sc = BaseNAXFrag::get_coord();
            constexpr int groups = K / 64;
            uint cur[4][4];
            float scale[4], bias[4];
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 4; ++r) {
              const int wr = col + r * 8 + sc.y;
              scale[r] = float(scales[wr * groups]);
              bias[r] = float(biases[wr * groups]);
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < 4; ++s) {
                cur[r][s] = w[wr * (K / 4) + s * 4 + sc.x / 4];
              }
            }
            NAXTile<float, 2, 2> D;
            D.clear();
            for (int g = 0; g < groups; ++g) {
              uint next[4][4];
              float nextScale[4], nextBias[4];
              if (g + 1 < groups) {
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 4; ++r) {
                  const int wr = col + r * 8 + sc.y;
                  nextScale[r] = float(scales[wr * groups + g + 1]);
                  nextBias[r] = float(biases[wr * groups + g + 1]);
                  STEEL_PRAGMA_UNROLL
                  for (short s = 0; s < 4; ++s) {
                    next[r][s] = w[wr * (K / 4) + (g + 1) * 16 + s * 4 + sc.x / 4];
                  }
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < 4; ++s) {
                frag_t A[2], B[2];
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 4; ++r) {
                  const int xr = row + r * 8 + sc.y;
                  const device T* p = x + xr * K + g * 64 + s * 16 + sc.x;
                  const vec<T, 4> a = *(const device vec<T, 4>*)p;
                  STEEL_PRAGMA_UNROLL
                  for (short c = 0; c < 4; ++c) {
                    const int f = (r % 2) * 4 + c;
                    const uint8_t v = uint8_t(cur[r][s] >> (8 * c));
                    A[r / 2][f] = a[c];
                    B[r / 2][f] = static_cast<T>(scale[r] * v + bias[r]);
                  }
                }
                STEEL_PRAGMA_UNROLL
                for (short m = 0; m < 2; ++m) {
                  BaseNAXFrag::mma(
                      D.frag_at(m, 0), D.frag_at(m, 1), A[m], metal::bool_constant<false>{},
                      B[0], B[1], metal::bool_constant<true>{});
                }
              }
              if (g + 1 < groups) {
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 4; ++r) {
                  scale[r] = nextScale[r];
                  bias[r] = nextBias[r];
                  STEEL_PRAGMA_UNROLL
                  for (short s = 0; s < 4; ++s) cur[r][s] = next[r][s];
                }
              }
            }
            D.store(y + row * N + col, N);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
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
