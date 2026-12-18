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
/// or whose launch fails, keeps today's path. The optional resident layout
/// below then races this verified path (DARKBLOOM_QWEN4_PREFILL_DENSE_RESIDENT=0
/// disables it for all four families).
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

        // Only the split GDN kernels and whole-window attention are timed.
        var raceRows: Int { self == .gdnIn || self == .gdnOut ? 256 : 512 }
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
        let banded: Bool
        var resident: Resident?

        func project(_ x: MLXArray) -> MLXArray? {
            if let resident, resident.matches(bank, rows: x.dim(0)),
                let y = resident.project(x)
            {
                return y
            }
            return banded ? run(kind, bank, x) : nil
        }
    }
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
        return e.project(x.reshaped([rows, e.kind.k]))?
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return e.project(x)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray) -> MLXArray {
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

        var next = [ObjectIdentifier: Entry]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            if verify(kind, linear, q) {
                next[ObjectIdentifier(linear)] = Entry(kind: kind, bank: q, banded: true)
                same[kind, default: 0] += 1
            } else {
                different[kind, default: 0] += 1
            }
        }
        prepareResident(jobs, entries: &next)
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

// Move the staged kernel's 8-bit -> BF16 conversion out of the K loop.
// A panel is [32 rows][16 K], stored as two 16x16 fragments in lane order.
// The same panel format works for activations. Direct A loads avoid adding
// a dependency to the split GDN schedule when that wins.
extension Qwen4ExpPrefillDense {
    private static let packWeights = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_weights",
        inputNames: ["w", "scales", "biases"], outputNames: ["panels"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint f = i / 32;
            const uint k = (f / 2 % (K / 16)) * 16;
            const uint row = (f / (K / 8)) * 32 + (f & 1) * 16;
            const short2 sc = BaseNAXFrag::get_coord();
            vec<T, 8> v;
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; ++h) {
                const uint offset = (row + sc.y + 8 * h) * K + k + sc.x;
                const float s = float(scales[offset / 64]);
                const float b = float(biases[offset / 64]);
                const uchar4 codes = as_type<uchar4>(w[offset / 4]);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c)
                    v[h * 4 + c] = static_cast<T>(s * codes[c] + b);
            }
            ((device vec<T, 8>*)panels)[i] = v;
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal; using namespace mlx::steel;\n",
        ensureRowContiguous: true)

    private static let packInputs = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_inputs",
        inputNames: ["x"], outputNames: ["panels"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint f = i / 32;
            const uint k = (f / 2 % (K / 16)) * 16;
            const uint row = (f / (K / 8)) * 32 + (f & 1) * 16;
            vec<T, 8> v;
            BaseNAXFrag::load(v, x + row * K + k, K, Int<1>{});
            ((device vec<T, 8>*)panels)[i] = v;
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal; using namespace mlx::steel;\n",
        ensureRowContiguous: true)

    // Same BaseNAXFrag::mma as qmm_t_nax_staged_impl. No K split, no
    // cross-lane sum, no threadgroup storage or barrier. Walk M fastest
    // to give neighbouring groups the same B panels.
    private static let multiply = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_resident",
        inputNames: ["x", "panels"], outputNames: ["y"],
        source: """
            constexpr short TM = SM / 16, TN = SN / 16;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint m = (threadgroup_position_in_grid.x * 2 + (sg & 1)) * SM;
            const uint n = (threadgroup_position_in_grid.y * (64 / SN) + (sg >> 1)) * SN;
            using Frag = vec<T, 8>;
            const device Frag* wp = (const device Frag*)panels + n * (K / 8) + lane;
            const device Frag* xp = (const device Frag*)x + m * (K / 8) + lane;
            const short2 sc = BaseNAXFrag::get_coord();
            NAXTile<float, TM, TN> acc;
            acc.clear();
            STEEL_PRAGMA_NO_UNROLL
            for (int start = 0; start < K; start += 16 * STEPS) {
                STEEL_PRAGMA_UNROLL
                for (short t = 0; t < STEPS; ++t) {
                    const int k = start + 16 * t;
                    Frag a[TM], b[TN];
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TN; ++j)
                        b[j] = wp[(j / 2) * (K * 4) + k * 4 + (j & 1) * 32];
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < TM; ++i) {
                        if constexpr (PACK_A) {
                            a[i] = xp[(i / 2) * (K * 4) + k * 4 + (i & 1) * 32];
                        } else {
                            STEEL_PRAGMA_UNROLL
                            for (short h = 0; h < 2; ++h) {
                                const device T* p = x + (m + i * 16 + sc.y + h * 8) * K + sc.x + k;
                                const vec<T, 4> v = *(const device vec<T, 4>*)p;
                                STEEL_PRAGMA_UNROLL
                                for (short c = 0; c < 4; ++c) a[i][h * 4 + c] = v[c];
                            }
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < TM; ++i) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < TN; j += 2)
                            BaseNAXFrag::mma(acc.frag_at(i, j), acc.frag_at(i, j + 1),
                                a[i], metal::bool_constant<false>{},
                                b[j], b[j + 1], metal::bool_constant<true>{});
                    }
                }
            }
            acc.store(y + m * N + n, N);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal; using namespace mlx::steel;\n",
        ensureRowContiguous: true)

    private struct Schedule {
        let sm: Int
        let sn: Int
        let packA: Bool
    }

    private struct Resident {
        let kind: Kind
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let data: MLXArray
        let stream = StreamOrDevice.default
        let schedule: Schedule

        func matches(_ q: QuantizedLinear, rows: Int) -> Bool {
            rows == kind.raceRows && stream == .default && weight === q.weight
                && scales === q.scales && biases === q.biases
        }

        func project(_ x: MLXArray) -> MLXArray? {
            let m = x.dim(0), k = kind.k, n = kind.n
            let sm = schedule.sm, sn = schedule.sn
            let a: MLXArray
            if schedule.packA {
                guard let packed = packInputs(
                    [x], template: [("T", x.dtype), ("K", k)],
                    grid: (m * k / 8, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [x.shape], outputDTypes: [x.dtype]).first
                else { return nil }
                a = packed
            } else {
                a = x
            }
            let threads = 32 * 2 * (64 / sn)
            return multiply(
                [a, data],
                template: [
                    ("T", x.dtype), ("K", k), ("N", n), ("SM", sm), ("SN", sn),
                    ("PACK_A", schedule.packA), ("STEPS", sm * sn == 1024 ? 2 : 1),
                ],
                grid: (m / (2 * sm) * threads, n / 64, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [x.dtype]).first
        }
    }

    private enum ProbeError: Error { case noOutput }

    private struct Probe {
        let entry: Entry
        let x: MLXArray
        let data: MLXArray

        func project(_ schedule: Schedule?) throws -> MLXArray {
            if let schedule {
                guard let y = resident(schedule).project(x) else { throw ProbeError.noOutput }
                return y
            }
            if let y = entry.project(x) { return y }
            if entry.kind == .gdnOut { return Qwen4ExpGDNHalfOut.launch(x, entry.bank) }
            return Qwen4ExpAffineQMM.apply(entry.bank, x)
        }

        func resident(_ schedule: Schedule) -> Resident {
            let q = entry.bank
            return Resident(
                kind: entry.kind, weight: q.weight, scales: q.scales, biases: q.biases!,
                data: data, schedule: schedule)
        }
    }

    private static func makeProbe(_ entry: Entry, seed: Int) throws -> Probe {
        let kind = entry.kind, q = entry.bank
        let x = (MLXRandom.normal(
            [kind.raceRows, kind.k], key: MLXRandom.key(UInt64(9140 + seed)))
            * Float(seed.isMultiple(of: 2) ? 1 : 24)).asType(.bfloat16)
        guard let data = packWeights(
            [q.weight, q.scales, q.biases!],
            template: [("T", DType.bfloat16), ("K", kind.k)],
            grid: (kind.n * kind.k / 8, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[kind.n, kind.k]], outputDTypes: [.bfloat16]).first
        else { throw ProbeError.noOutput }
        try checkedEval(x, data)
        return Probe(entry: entry, x: x, data: data)
    }

    private static func select(_ probes: [Probe]) throws -> Schedule? {
        let reference = try probes.map { try $0.project(nil) }
        try checkedEval(reference)
        var best: Schedule?
        for pack in [false, true] {
            for (sm, sn) in [(32, 32), (64, 32), (32, 64)] {
                let candidate = Schedule(sm: sm, sn: sn, packA: pack)
                guard try Qwen4ExpGDNPrefill.sameBits(
                    probes.map { try $0.project(candidate) }, reference)
                else { continue }
                // Rotate through several real banks in each sample so the
                // expanded weights don't get an unrealistically hot cache.
                let trial = try Qwen4ExpPrefillMoEAhead.coldRace(
                    pairs: 8, cutoff: best == nil ? 0.96 : 0.985
                ) { alt in
                    try probes.map { try $0.project(alt ? candidate : best) }
                }
                let label = "[qwen4-prefill-dense] \(probes[0].entry.kind.name) \(candidate)"
                let result = String(format: " vs current %.4f\n", trial.ratio)
                FileHandle.standardError.write(Data((label + result).utf8))
                if trial.won { best = candidate }
            }
        }
        return best
    }

    private static func prepareResident(
        _ jobs: [(Kind, Linear)], entries: inout [ObjectIdentifier: Entry]
    ) {
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_RESIDENT"),
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpHCPrefillNax.available
        else { return }
        let limit = min(Int(ProcessInfo.processInfo.physicalMemory), Memory.memoryLimit)
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        for kind in Kind.allCases {
            let banks = jobs.compactMap { job -> Entry? in
                guard job.0 == kind, let q = Qwen4ExpGDNHalfOut.supports(job.1),
                    q.weight.shape == [kind.n, kind.k / 4],
                    q.scales.shape == [kind.n, kind.k / 64], q.biases?.shape == q.scales.shape
                else { return nil }
                if let banded = entries[ObjectIdentifier(q)] { return banded }
                // Never override a failed comparison of the staged launch.
                guard !kinds.contains(kind.name) else { return nil }
                return Entry(kind: kind, bank: q, banded: false)
            }
            let bytes = banks.count * kind.n * kind.k * 2
            guard banks.count >= 6, Memory.activeMemory + bytes + (16 << 30) <= limit else { continue }
            let winner = try? withError { fault -> Schedule? in
                let probes = try banks.prefix(6).enumerated().map {
                    try makeProbe($0.element, seed: $0.offset)
                }
                try fault.check()
                let choice = try select(probes)
                try fault.check()
                return choice
            }
            guard let winner else { continue }
            var installed = 0
            for (index, bank) in banks.enumerated() {
                let resident = try? withError { fault -> Resident? in
                    let p = try makeProbe(bank, seed: index + 101)
                    let ok = try Qwen4ExpGDNPrefill.sameBits([p.project(winner)], [p.project(nil)])
                    try fault.check()
                    return ok ? p.resident(winner) : nil
                }
                guard let resident else { continue }
                var entry = bank
                entry.resident = resident
                entries[ObjectIdentifier(bank.bank)] = entry
                installed += 1
            }
            let msg = "[qwen4-prefill-dense] \(kind.name) resident \(winner) installed \(installed)/\(banks.count)\n"
            FileHandle.standardError.write(Data(msg.utf8))
        }
    }
}
