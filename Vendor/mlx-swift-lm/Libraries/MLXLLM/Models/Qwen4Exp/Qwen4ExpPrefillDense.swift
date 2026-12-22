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
///   `gdn_in`, `gdn_out`, `qsa_q`, `qsa_o`, `ple_key`, `ple_value`, `qsa_k`, `qsa_v` (default: all). `ple_key` and `ple_value` are
///   the per-layer embedding's projections; they stay on MLX's product unless `DARKBLOOM_QWEN4_PREFILL_DENSE_PLE=1`. `qsa_k` and `qsa_v`
///   are the attention's keys and values: MLX takes two launches each there, the second behind a barrier, so the values' product ran
///   behind the query instead of beside it. `DARKBLOOM_QWEN4_PREFILL_DENSE_KV=0` leaves them on it.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BCF`: `0|off` keeps the 18.4 KiB staged
///   kernel; `auto` (default) bit-checks and cold-races bank-conflict-free
///   `r4_xor` 16 KiB (`DB=true`) and 8 KiB (`DB=false`) NAX kernels per bank
///   kind across distinct layers; `force16k` / `force8k` forces one variant
///   after bit verification.
///
/// Every bank is compared bit for bit with today's path at load, over the whole
/// 512-row window and over its two halves; a bank that differs, or whose launch
/// fails, keeps today's path.
enum Qwen4ExpPrefillDense {
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.flatMap { (0 ... 1024).contains($0) ? $0 : nil } ?? 2
    }()
    /// False with `BAND=0`: the only cost of the hooks then.
    static let active = band > 0

    /// Slice `final_hc` in MTP prefill to the last 64 rows (exact BM=64 NAX tile
    /// parity on row S-1 at 1/8th cost). Kill: `DARKBLOOM_QWEN4_PREFILL_FINAL_HC_TAIL=0`.
    static let finalHCTailEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_FINAL_HC_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return !["0", "false", "off", "no"].contains(raw)
    }()

    private enum BCFMode { case off, auto, force16k, force8k }
    private static let bcfMode: BCFMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BCF"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return .off }
        if raw == "force16k" { return .force16k }
        if raw == "force8k" { return .force8k }
        return .auto
    }()

    /// Per-kind kernel variant: 0 = 18.4 KiB staged incumbent, 1 = 16 KiB BCF
    /// (`DB=true`, 82 GPR), 2 = 8 KiB BCF (`DB=false`, 76 GPR).
    private enum Variant: Int {
        case stock = 0, bcf16k = 1, bcf8k = 2
        var label: String { ["18k", "bcf16k", "bcf8k"][rawValue] }
    }

    enum Kind: Int, CaseIterable {
        case gdnIn, gdnOut, qsaQ, qsaO, pleKey, pleValue, qsaK, qsaV

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o", "ple_key", "ple_value", "qsa_k", "qsa_v"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096, 2048, 2048, 2048, 2048][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048, 8192, 2048, 512, 512][rawValue] }
        /// The equal runs of K that MLX sums apart in fp32 and adds in a second launch: `qmm_nax_k_partitions` for 512 rows and 512
        /// columns. One run for the wider banks.
        var runs: Int { self == .qsaK || self == .qsaV ? 4 : 1 }
        /// Served by the launch over resident bf16 weights or not at all, so there is nothing to race.
        var residentOnly: Bool { rawValue >= Kind.pleKey.rawValue }
    }
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"]
            ?? "gdn_in,gdn_out,qsa_q,qsa_o,ple_key,ple_value,qsa_k,qsa_v"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private struct Q8Panel {
        let w: MLXArray
        let sb: MLXArray
        let panel: Panel
    }
    private typealias Bank = (
        kind: Kind, bank: QuantizedLinear, variant: Variant, expanded: MLXArray?, panel: Panel?,
        q8Panel: Q8Panel?
    )
    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: Bank] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> Bank? {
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), variant: e.variant, expanded: e.expanded, panel: e.panel, q8Panel: e.q8Panel)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, variant: e.variant, expanded: e.expanded, panel: e.panel, q8Panel: e.q8Panel)
    }

    private static let smallInputGroups =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_INPUT_SG2"] == "1"

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock,
        expanded: MLXArray? = nil, panel: Panel? = nil, eight: Bool? = nil, q8Panel: Q8Panel? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
        if let q8Panel { return projectQ8(q8Panel.panel, kind, x, q8Panel.w, q8Panel.sb) }
        if let expanded {
            if let panel { return project(panel, kind, x, expanded) }
            let sm = 32
            // Reduce rows per group on small input projections without changing K order.
            let small = smallInputGroups && kind == .gdnIn && rows <= 8 * sm
            let sg = kind.k == 2048 && !small ? ((eight ?? eightGroups.contains(kind)) && rows % (8 * sm) == 0 ? 8 : 4) : 2
            if rows % (sm * sg) == 0 {
                if kind.runs > 1 {
                    return directRuns(
                        [x, expanded], template: [
                            ("T", x.dtype), ("K", kind.k), ("N", kind.n),
                            ("SM", sm), ("SN", 32), ("SG", sg), ("RUNS", kind.runs),
                        ], grid: (32 * sg * (kind.n / 32), rows / (sm * sg), 1),
                        threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, kind.n]],
                        outputDTypes: [x.dtype])[0]
                }
                if qsaBandsEnabled, kind == .qsaO || (kind == .qsaQ && !qsaWideBand) {
                    return directBanded(
                        [x, expanded], template: [
                            ("T", x.dtype), ("K", kind.k), ("N", kind.n),
                            ("SM", sm), ("SN", 32), ("SG", sg), ("BAND", kind == .qsaQ ? 2 : (qsaWideBand ? 8 : 4)),
                        ], grid: (32 * sg * (kind.n / 32), rows / (sm * sg), 1),
                        threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, kind.n]],
                        outputDTypes: [x.dtype])[0]
                }
                return direct(
                    [x, expanded], template: [
                        ("T", x.dtype), ("K", kind.k), ("N", kind.n),
                        ("SM", sm), ("SN", 32), ("SG", sg),
                    ], grid: (32 * sg * (kind.n / 32), rows / (sm * sg), 1),
                    threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, kind.n]],
                    outputDTypes: [x.dtype])[0]
            }
        }
        if variant != .stock {
            return kernelBCF(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [
                    ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
                    ("DB", variant == .bcf16k),
                ],
                grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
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

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention], ple: [Qwen4ExpPLELayer] = []) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var jobs = [(Kind, Linear)]()
        var inputs = [(Qwen35GatedDeltaNet, Linear)]()
        for layer in gdn {
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 {
                jobs.append((.gdnIn, captured[0]))
                inputs.append((layer, captured[0]))
            }
        }
        captured = []
        jobs += gdn.map { (.gdnOut, $0.outProj) }
        jobs += attention.map { (.qsaQ, $0.qProj) }
        jobs += attention.map { (.qsaO, $0.oProj) }
        if ["1", "on", "true"].contains(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_PLE"] ?? "") {
            jobs += ple.map { (.pleKey, $0.keyProj) }
            jobs += ple.map { (.pleValue, $0.valueProj) }
        }
        if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_KV") {
            jobs += attention.map { (.qsaK, $0.kProj) }
            jobs += attention.map { (.qsaV, $0.vProj) }
        }

        var next = [ObjectIdentifier: Bank]()
        var byKind = [Kind: [(Linear, QuantizedLinear)]]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            byKind[kind, default: []].append((linear, q))
        }
        var chosenVariant = [Kind: Variant]()
        for kind in Kind.allCases {
            guard let list = byKind[kind], !list.isEmpty else { continue }
            if kind.residentOnly {
                for (linear, q) in list {
                    if let expanded = predecode(kind, q, linear: linear) {
                        next[ObjectIdentifier(linear)] = (kind, q, .stock, expanded, nil, nil)
                        same[kind, default: 0] += 1
                    } else {
                        different[kind, default: 0] += 1
                    }
                }
                continue
            }
            let picked = selectVariant(kind: kind, banks: list)
            chosenVariant[kind] = picked
            for (linear, q) in list {
                if verify(kind, linear, q, variant: picked) {
                    let expanded = predecode(kind, q, linear: linear)
                    next[ObjectIdentifier(linear)] = (kind, q, picked, expanded, nil, nil)
                    same[kind, default: 0] += 1
                } else if picked != .stock, verify(kind, linear, q, variant: .stock) {
                    next[ObjectIdentifier(linear)] = (kind, q, .stock, nil, nil, nil)
                    same[kind, default: 0] += 1
                } else {
                    different[kind, default: 0] += 1
                }
            }
            if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL") {
                let ids = list.map { ObjectIdentifier($0.0) }
                preparePanel(kind, ids: ids, table: &next)
            }
        }
        for kind in [Kind.gdnIn, .qsaQ] { prepareEight(kind, (byKind[kind] ?? []).compactMap { next[ObjectIdentifier($0.0)] }) }
        if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL") {
            for (kind, list) in byKind {
                prepareQ8Panel(kind, ids: list.map { ObjectIdentifier($0.0) }, table: &next)
            }
        }
        lock.withLock { table = next }
        preparePhases(inputs, banks: next)
        let cached = next.values.filter { $0.expanded != nil }.count
        FileHandle.standardError.write(Data("[qwen4-prefill-dense] resident BF16 \(cached)/\(next.count)\n".utf8))
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            let v = chosenVariant[kind]?.label ?? "-"
            return "\(kind.name)[\(v)] \(same[kind] ?? 0) of \(jobs.filter { $0.0 == kind }.count)"
                + (bad > 0 ? " (\(bad) DIFFERENT, stock)" : "")
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band): "
                    + "bit-identical and served: " + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    // MARK: Eight SIMD groups

    /// The kinds whose threadgroups hold eight SIMD groups (256 rows) in place of four: a weight tile then serves twice the rows from one
    /// core. The same tiles and K order, so the same bits. `DARKBLOOM_QWEN4_PREFILL_DENSE_EIGHT=0`: four, as before.
    nonisolated(unsafe) private static var eightGroups: Set<Kind> = []

    /// Every bank of the kind must give the bits of four groups, and eight must win on banks that are not in the cache. The race runs its
    /// launches one after another, as the prompt pass does: each reads the one before it.
    private static func prepareEight(_ kind: Kind, _ banks: [Bank]) {
        eightGroups.remove(kind)
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_EIGHT"), !smallInputGroups, banks.count >= 3,
            banks.allSatisfy({ $0.expanded != nil && $0.panel == nil }), kind != .qsaQ || !qsaBandsEnabled || qsaWideBand
        else { return }
        let rows = kind == .gdnIn ? 256 : 512, zero = MLXArray(Float(0)).asType(.bfloat16)
        func form(_ bank: Bank, _ x: MLXArray, _ eight: Bool) -> MLXArray { run(kind, bank.bank, x, expanded: bank.expanded, eight: eight) }
        let result = try? withError { fault -> (same: Int, won: Bool, ratio: Double) in
            var same = 0
            for (i, bank) in banks.enumerated() {
                let x = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8700 + i))) * Float(i % 2 == 0 ? 1 : 24)).asType(.bfloat16)
                let parts = rows == 512 ? [x] : [x[..<256], x[256...]]
                if try Qwen4ExpGDNPrefill.sameBits(parts.map { form(bank, $0, true) }, parts.map { form(bank, $0, false) }) { same += 1 }
            }
            try fault.check()
            guard same == banks.count else { return (same, false, 1) }
            let x = MLXRandom.normal([rows, kind.k], key: MLXRandom.key(8790)).asType(.bfloat16)
            try checkedEval(x, zero)
            let sample = (0 ..< min(banks.count, 6)).map { banks[$0 * banks.count / min(banks.count, 6)] }
            let race = try Qwen4ExpHCPrefillNax.minRace(pairs: 10, warmup: 2, cutoff: 0.992) { eight in
                var last = x
                for bank in sample { last = x + form(bank, last, eight)[0..., ..<kind.k] * zero }
                return [last]
            }
            try fault.check()
            return (same, race.won, race.ratio)
        }
        if let result, result.won { eightGroups.insert(kind) }
        FileHandle.standardError.write(
            Data(
                (result.map {
                    String(format: "[qwen4-prefill-dense] %@ eight SIMD groups: %d of %d banks same bits, ratio %.4f, %@\n", kind.name, $0.same,
                        banks.count, $0.ratio, $0.won ? "served" : "four kept")
                } ?? "[qwen4-prefill-dense] \(kind.name) eight SIMD groups: launch error, four kept\n").utf8))
    }

    /// Bit-checks and cold-races 16 KiB (`DB=true`) and 8 KiB (`DB=false`) BCF
    /// kernels against the 18.4 KiB staged incumbent across distinct layers.
    private static func selectVariant(
        kind: Kind, banks: [(Linear, QuantizedLinear)]
    ) -> Variant {
        guard bcfMode != .off, let first = banks.first else { return .stock }
        let candidates: [Variant]
        switch bcfMode {
        case .off: return .stock
        case .force16k: candidates = [.bcf16k]
        case .force8k: candidates = [.bcf8k]
        case .auto: candidates = [.bcf16k, .bcf8k]
        }
        var verifiedCands: [Variant] = []
        for cand in candidates {
            if verify(kind, first.0, first.1, variant: cand) {
                verifiedCands.append(cand)
            }
        }
        guard !verifiedCands.isEmpty else { return .stock }
        if bcfMode == .force16k || bcfMode == .force8k {
            return verifiedCands[0]
        }
        // Cold-race across distinct layers (stride over up to 4 banks so 48 MB SLC stays cold).
        let raceCount = min(banks.count, kind.k * kind.n >= 16_000_000 ? 3 : 6)
        let raceBanks = (0 ..< raceCount).map { banks[$0 * banks.count / raceCount].1 }
        let x512 = MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8400 + kind.rawValue)))
            .asType(.bfloat16)
        eval(x512)
        var best: Variant = .stock
        var bestRatio = 1.0
        for cand in verifiedCands {
            let outcome = try? withError { error -> (Bool, Double) in
                let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                    let v: Variant = alt ? cand : .stock
                    return raceBanks.map { run(kind, $0, x512, variant: v) }
                }
                try error.check()
                return r
            }
            if let (won, ratio) = outcome {
                FileHandle.standardError.write(
                    Data(
                        String(
                            format: "[qwen4-prefill-dense-bcf] %@ %@ vs 18k: ratio=%.4f (%@)\n",
                            kind.name, cand.label, ratio, won ? "faster" : "slower"
                        ).utf8))
                if won && ratio < bestRatio {
                    best = cand
                    bestRatio = ratio
                }
            }
        }
        return best
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, variant: Variant = .stock, expanded: MLXArray? = nil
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
                    run(kind, q, flat, variant: variant, expanded: expanded),
                    concatenated(
                        [
                            run(kind, q, flat[..<h], variant: variant, expanded: expanded),
                            run(kind, q, flat[h...], variant: variant, expanded: expanded),
                        ], axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    // Decode only immutable model weights. The same affine operation as
    // the staged loader produces one BF16 per byte. Keep the original
    // quantized bank and require bit equality on both full and half panels.
    private static func predecode(_ kind: Kind, _ q: QuantizedLinear, linear: Linear) -> MLXArray? {
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_RESIDENT"),
            let bias = q.biases, q.scales.dtype == .bfloat16, bias.dtype == .bfloat16,
            q.weight.dtype == .uint32, q.scales.size == kind.n * kind.k / 64,
            bias.size == q.scales.size,
            Memory.activeMemory + kind.n * kind.k * 2 + (16 << 30)
                < min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        else { return nil }
        return try? withError { fault -> MLXArray? in
            let packed = expandBytes(
                [q.weight, q.scales, bias], template: [("T", DType.bfloat16)],
                grid: (kind.k * kind.n / 4, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[kind.n, kind.k]], outputDTypes: [.bfloat16])[0]
            try checkedEval(packed)
            try fault.check()
            return verify(kind, linear, q, expanded: packed) ? packed : nil
        }
    }

    private static let expandBytes = MLXFast.metalKernel(
        name: "qwen4_prompt_decode_bytes", inputNames: ["w", "s", "b"], outputNames: ["d"],
        source: """
            const uint i = thread_position_in_grid.x;
            const float scale = float(s[i >> 4]), bias = float(b[i >> 4]);
            const uchar4 bytes = as_type<uchar4>(w[i]);
            for (int j = 0; j < 4; ++j) d[4u * i + j] = T(scale * float(bytes[j]) + bias);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let directSource = """
            using Frag=typename BaseNAXFrag::template dtype_frag_t<T>;
            constexpr int BM=SM*SG;
            const uint gy=threadgroup_position_in_grid.y, gx=threadgroup_position_in_grid.x;
            const uint m0 = gy * BM + simdgroup_index_in_threadgroup * SM;
            const uint n0 = gx * SN;
            const short2 co = BaseNAXFrag::get_coord();
            NAXTile<float, SM / 16, SN / 16> tile;
            tile.clear();
            #pragma clang loop unroll_count(4)
            for (uint off=0; off<uint(K); off+=16u) {
              Frag a[SM/16];
              _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++) {
                _Pragma("clang loop unroll(full)") for(int v=0;v<2;v++){
                  const uint base=(m0 + i*16u+uint(co.y)+v*8u)*K+off+uint(co.x);
                  const vec<T,4> av=*(const device vec<T,4>*)(x+base);
                  for(int t=0;t<4;t++)a[i][4*v+t]=av[t];
                }
              }
              _Pragma("clang loop unroll(full)") for(int j=0;j<SN/16;j+=2) {
                Frag b[2];
                _Pragma("clang loop unroll(full)") for(int l=0;l<2;l++)
                _Pragma("clang loop unroll(full)") for(int v=0;v<2;v++){
                  const uint base=(n0 + (j+l)*16u+uint(co.y)+v*8u)*K+off+uint(co.x);
                  const vec<T,4> bv=*(const device vec<T,4>*)(w+base);
                  for(int t=0;t<4;t++)b[l][4*v+t]=bv[t];
                }
                _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++)
                  BaseNAXFrag::mma(tile.frag_at(i,j),tile.frag_at(i,j+1),a[i], metal::bool_constant<false>{},b[0],b[1],metal::bool_constant<true>{});
              }
            }
            tile.store(y+m0*N+n0,N);
            """

    private static let direct = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_direct", inputNames: ["x", "w"], outputNames: ["y"],
        source: directSource, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    // The same tile with K in RUNS equal runs, each summed from zero and added in order: MLX's split product and its sum in one launch.
    // Without its two anchors in `directSource` it is that launch, whose bits differ, and the check at load keeps MLX's.
    private static let directRuns = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_runs", inputNames: ["x", "w"], outputNames: ["y"],
        source: directSource.replacingOccurrences(of: """
            tile.clear();
            #pragma clang loop unroll_count(4)
            for (uint off=0; off<uint(K); off+=16u) {
            """, with: """
            NAXTile<float, SM / 16, SN / 16> sum;
            sum.clear();
            for (uint run=0; run<uint(RUNS); run++) {
            tile.clear();
            #pragma clang loop unroll_count(4)
            for (uint off=run*(uint(K)/RUNS); off<(run+1)*(uint(K)/RUNS); off+=16u) {
            """).replacingOccurrences(of: "tile.store(y+m0*N+n0,N);", with: """
            _Pragma("clang loop unroll(full)") for (int f=0; f<(SM/16)*(SN/16); f++) sum.val_frags[f] += tile.val_frags[f];
            }
            sum.store(y+m0*N+n0,N);
            """),
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    // Preserve the flat BF16 weights and K loop. Only the order of output tiles changes:
    // column bands of BAND tiles, each covering every row tile (a bijection of the grid).
    // On by default for the QSA q (band 2) and o (band 4) projections;
    // `DARKBLOOM_QWEN4_PREFILL_QSA_BANDS=0` turns it off. Off as well when the tile-index
    // line is not in `directSource`.
    private static let bandAnchor = "const uint gy=threadgroup_position_in_grid.y, gx=threadgroup_position_in_grid.x;"
    /// The output in bands of 8 tiles, the query in no bands. `DARKBLOOM_QWEN4_PREFILL_QSA_BAND8=0`: bands of 4 and of 2, as before.
    private static let qsaWideBand = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_QSA_BAND8")
    private static let qsaBandsEnabled: Bool = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_QSA_BANDS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "off", "false", "no"].contains(r) { return false }
        guard directSource.components(separatedBy: bandAnchor).count == 2 else {
            FileHandle.standardError.write(Data("[qwen4-prefill-dense] qsa bands: tile index line not found, off\n".utf8))
            return false
        }
        return true
    }()
    private static let directBanded = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_qsa_banded", inputNames: ["x", "w"], outputNames: ["y"],
        source: directSource.replacingOccurrences(of: bandAnchor, with: """
            uint gx=threadgroup_position_in_grid.x, gy=threadgroup_position_in_grid.y;
            if constexpr (BAND > 0) {
              const uint nx=threadgroups_per_grid.x, ny=threadgroups_per_grid.y;
              const uint idx=gy*nx+gx;
              const uint first=idx/(uint(BAND)*ny)*uint(BAND);
              const uint width=min(uint(BAND), nx-first);
              const uint rem=idx-first*ny;
              gx=first+rem%width;
              gy=rem/width;
            }
            """),
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    // Pack each 16x16 BF16 fragment in SIMD lane order. Keep only
    // one representation of a bank after the load-time comparison.
    // Banded (`BAND > 0`), multi-SG (`SG > 1`), and `SN = 64` variants reuse
    // the exact same interleaved layout and NAX K-order; disable with
    // `DARKBLOOM_QWEN4_DENSE_PANEL_BAND=0`.
    private static let panelBandEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL_BAND")

    private enum Panel: Int, CaseIterable {
        case short, square, squareBand2, squareBand4, sg2Band2, wide64Band2, wide64Sg2Band2, tall64Band2, sg4Band4, sg4Band8, sg8

        var sm: Int {
            switch self {
            case .short, .tall64Band2: 16
            default: 32
            }
        }
        var sn: Int {
            switch self {
            case .wide64Band2, .wide64Sg2Band2, .tall64Band2: 64
            default: 32
            }
        }
        var sg: Int {
            switch self {
            case .sg2Band2, .wide64Sg2Band2: 2
            case .tall64Band2, .sg4Band4, .sg4Band8: 4
            case .sg8: 8
            default: 1
            }
        }
        var band: Int {
            switch self {
            case .short, .square, .sg8: 0
            case .squareBand4, .sg4Band4: 4
            case .sg4Band8: 8
            default: 2
            }
        }
        var isExtended: Bool { band > 0 || self == .sg8 }
        var rows: Int { sm * sg }
    }

    private static func interleave(_ kind: Kind, _ w: MLXArray) -> MLXArray {
        // lane = y[2], x[3], y[1:0], x[2]. The innermost eight
        // elements are the two four-element slices separated by y[3].
        contiguous(
            w.reshaped([kind.n / 16, 2, 2, 4, kind.k / 16, 2, 2, 4])
                .transposed(0, 4, 2, 5, 3, 6, 1, 7)
        ).reshaped(kind.n, kind.k)
    }

    private static func project(
        _ panel: Panel, _ kind: Kind, _ x: MLXArray, _ w: MLXArray
    ) -> MLXArray {
        let m = x.dim(0)
        let bm = panel.rows
        return directPanel(
            [x, w], template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n),
                ("SM", panel.sm), ("SN", panel.sn), ("SG", panel.sg), ("BAND", panel.band),
            ], grid: (32 * panel.sg * (kind.n / panel.sn), m / bm, 1),
            threadGroup: (32 * panel.sg, 1, 1), outputShapes: [[m, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    private static func agrees(
        _ panel: Panel, _ kind: Kind, _ x: MLXArray, _ bank: Bank, _ packed: MLXArray
    ) throws -> Bool {
        guard let flat = bank.expanded else { return false }
        let rows = [x, x[..<256], x[256...]]
        let a = rows.map { project(panel, kind, $0, packed) }
        let b = rows.map { run(kind, bank.bank, $0, expanded: flat) }
        return try Qwen4ExpGDNPrefill.sameBits(a, b)
    }

    private static func choosePanel(
        _ kind: Kind, _ banks: [Bank]
    ) -> Panel? {
        guard banks.count >= 3 else { return nil }
        let n = min(banks.count, kind.n >= 8192 ? 3 : 6)
        guard Memory.activeMemory + n * kind.k * kind.n * 2 + (16 << 30)
            < min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        else { return nil }
        let sample = (0 ..< n).map { banks[$0 * banks.count / n] }
        let x = (0 ..< n).map {
            MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8570 + $0)))
                .asType(.bfloat16)
        }
        let packed = sample.compactMap { bank in bank.expanded.map { interleave(kind, $0) } }
        guard packed.count == n, (try? checkedEval(x + packed)) != nil else { return nil }
        var best: Panel?
        var limit = 0.985
        let candidates = Panel.allCases.filter {
            (!($0.isExtended) || panelBandEnabled) && kind.n % $0.sn == 0 && 256 % $0.rows == 0
        }
        // Check and time the read geometries on the current GPU.
        // The full panel and both half panels share a single layout.
        for panel in candidates {
            let result: Double? = try? withError { fault -> Double? in
                for i in 0 ..< n {
                    if try !agrees(panel, kind, x[i], sample[i], packed[i]) { return nil }
                }
                try fault.check()
                let race = try Qwen4ExpHCPrefillNax.minRace(
                    pairs: 10, warmup: 2, cutoff: limit
                ) { alt in
                    sample.indices.map { i in
                        let b = sample[i]
                        return alt ? project(panel, kind, x[i], packed[i])
                            : run(kind, b.bank, x[i], expanded: b.expanded)
                    }
                }
                try fault.check()
                guard race.won else { return nil }
                if kind == .gdnIn || kind == .gdnOut {
                    let halves = x.map { $0[..<256] }
                    let half = try Qwen4ExpHCPrefillNax.minRace(
                        pairs: 8, warmup: 1, cutoff: 0.997
                    ) { alt in
                        sample.indices.map { i in
                            let b = sample[i]
                            return alt ? project(panel, kind, halves[i], packed[i])
                                : run(kind, b.bank, halves[i], expanded: b.expanded)
                        }
                    }
                    try fault.check()
                    guard half.won else { return nil }
                }
                return race.ratio
            }
            if let result, result < limit {
                best = panel
                limit = result
            }
        }
        return best
    }

    private static func preparePanel(
        _ kind: Kind, ids: [ObjectIdentifier], table: inout [ObjectIdentifier: Bank]
    ) {
        guard let picked = choosePanel(
            kind, ids.compactMap { table[$0] }.filter { $0.expanded != nil }
        ) else { return }
        for (i, id) in ids.enumerated() {
            guard let bank = table[id], bank.panel == nil, let w = bank.expanded else { continue }
            let checked: MLXArray? = try? withError { fault -> MLXArray? in
                let packed = interleave(kind, w)
                let x = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8600 + i)))
                    * Float(24)).asType(.bfloat16)
                let ok = try agrees(picked, kind, x, bank, packed)
                try fault.check()
                return ok ? packed : nil
            }
            if let checked {
                table[id] = (kind, bank.bank, bank.variant, checked, picked, nil)
            }
        }
    }

    private static let directPanelSource = """
            using Frag=typename BaseNAXFrag::template dtype_frag_t<T>;
            constexpr int BM=SM*SG;
            uint gx=threadgroup_position_in_grid.x, gy=threadgroup_position_in_grid.y;
            if constexpr (BAND > 0) {
              const uint nx=threadgroups_per_grid.x, ny=threadgroups_per_grid.y;
              const uint idx=gy*nx+gx;
              const uint first=idx/(uint(BAND)*ny)*uint(BAND);
              const uint width=min(uint(BAND), nx-first);
              const uint rem=idx-first*ny;
              gx=first+rem%width;
              gy=rem/width;
            }
            const uint m0 = gy * BM + simdgroup_index_in_threadgroup * SM;
            const uint n0 = gx * SN;
            const short2 co = BaseNAXFrag::get_coord();
            NAXTile<float, SM / 16, SN / 16> tile;
            tile.clear();
            #pragma clang loop unroll_count(16)
            for (uint off=0; off<uint(K); off+=16u) {
              Frag a[SM/16];
              _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++) {
                _Pragma("clang loop unroll(full)") for(int v=0;v<2;v++){
                  const uint base=(m0 + i*16u+uint(co.y)+v*8u)*K+off+uint(co.x);
                  const vec<T,4> av=*(const device vec<T,4>*)(x+base);
                  for(int t=0;t<4;t++)a[i][4*v+t]=av[t];
                }
              }
              _Pragma("clang loop unroll(full)") for(int j=0;j<SN/16;j+=2) {
                Frag b[2];
                const uint lane = thread_index_in_simdgroup;
                _Pragma("clang loop unroll(full)") for (int l=0; l<2; ++l) {
                  const uint base=(n0+(j+l)*16u)*K+off*16u+lane*8u;
                  const vec<T,8> bv=*(const device vec<T,8>*)(w+base);
                  for (int t=0; t<8; ++t) b[l][t]=bv[t];
                }
                _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++)
                  BaseNAXFrag::mma(tile.frag_at(i,j),tile.frag_at(i,j+1),a[i], metal::bool_constant<false>{},b[0],b[1],metal::bool_constant<true>{});
              }
            }
            tile.store(y+m0*N+n0,N);
            """

    private static let directPanel = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_panel", inputNames: ["x", "w"], outputNames: ["y"],
        source: directPanelSource, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    /// NAX-interleaved 8-bit register-dequant panel (`DARKBLOOM_QWEN4_PREFILL_DENSE_Q8_PANEL=0` disables).
    /// Halves weight DRAM/SLC traffic (1 B/wt vs 2 B/wt BF16) with 0 B TGP and bit-exact BaseNAXFrag::mma.
    private static let q8PanelEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_Q8_PANEL")

    private static let packQ8Kernel = MLXFast.metalKernel(
        name: "qwen4_prompt_pack_q8_nax", inputNames: ["w"], outputNames: ["out"],
        source: """
            // lane = y[2], x[3], y[1:0], x[2]; 8 contiguous bytes: 4 at y0 (y[3]=0) + 4 at y0+8 (y[3]=1).
            const uint idx = thread_position_in_grid.x;
            const uint lane = idx & 31u;
            const uint kb = (idx >> 5u) % uint(K / 16);
            const uint nb = (idx >> 5u) / uint(K / 16);
            const uint y_slot = ((lane >> 4u) << 2u) | ((lane >> 1u) & 3u);
            const uint x_off = ((lane & 8u) >> 0u) | ((lane & 1u) << 2u);
            const uint row0 = nb * 16u + y_slot;
            const uint col_word = (kb * 16u + x_off) >> 2u;
            const uint lo = w[row0 * uint(K / 4) + col_word];
            const uint hi = w[(row0 + 8u) * uint(K / 4) + col_word];
            ((device uint2*)out)[idx] = uint2(lo, hi);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let packSBKernel = MLXFast.metalKernel(
        name: "qwen4_prompt_pack_sb_nax", inputNames: ["s", "b"], outputNames: ["sb"],
        source: """
            // [N/16, K/64, 8, 2] uint32 -> (pack(s_lo, b_lo), pack(s_hi, b_hi)) for y_slot in 0..7.
            const uint idx = thread_position_in_grid.x;
            const uint y_slot = idx & 7u;
            const uint g = (idx >> 3u) % uint(K / 64);
            const uint nb = (idx >> 3u) / uint(K / 64);
            const uint row0 = nb * 16u + y_slot;
            const uint row1 = row0 + 8u;
            const uint g0 = row0 * uint(K / 64) + g;
            const uint g1 = row1 * uint(K / 64) + g;
            const uint p0 = as_type<uint>(ushort2(as_type<ushort>(s[g0]), as_type<ushort>(b[g0])));
            const uint p1 = as_type<uint>(ushort2(as_type<ushort>(s[g1]), as_type<ushort>(b[g1])));
            ((device uint2*)sb)[idx] = uint2(p0, p1);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static func packQ8(_ kind: Kind, _ q: QuantizedLinear) throws -> (MLXArray, MLXArray)? {
        guard let b = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16, b.dtype == .bfloat16,
            q.weight.shape == [kind.n, kind.k / 4], q.scales.shape == [kind.n, kind.k / 64],
            b.shape == q.scales.shape
        else { return nil }
        let nTasks = (kind.n / 16) * (kind.k / 16) * 32
        let sbTasks = (kind.n / 16) * (kind.k / 64) * 8
        let wOut = packQ8Kernel(
            [q.weight], template: [("K", kind.k)],
            grid: (nTasks, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[kind.n, kind.k]], outputDTypes: [.uint8])[0]
        let sbOut = packSBKernel(
            [q.scales, b], template: [("K", kind.k)],
            grid: (sbTasks, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[sbTasks * 2]], outputDTypes: [.uint32])[0]
        try checkedEval([wOut, sbOut])
        return (wOut, sbOut)
    }

    private static let directPanelQ8Source = """
            using Frag=typename BaseNAXFrag::template dtype_frag_t<T>;
            constexpr int BM=SM*SG;
            uint gx=threadgroup_position_in_grid.x, gy=threadgroup_position_in_grid.y;
            if constexpr (BAND > 0) {
              const uint nx=threadgroups_per_grid.x, ny=threadgroups_per_grid.y;
              const uint idx=gy*nx+gx;
              const uint first=idx/(uint(BAND)*ny)*uint(BAND);
              const uint width=min(uint(BAND), nx-first);
              const uint rem=idx-first*ny;
              gx=first+rem%width;
              gy=rem/width;
            }
            const uint m0 = gy * BM + simdgroup_index_in_threadgroup * SM;
            const uint n0 = gx * SN;
            const uint lane = thread_index_in_simdgroup;
            const uint y_slot = ((lane >> 4u) << 2u) | ((lane >> 1u) & 3u);
            const short2 co = BaseNAXFrag::get_coord();
            NAXTile<float, SM / 16, SN / 16> tile;
            tile.clear();
            constexpr uint GROUPS = uint(K) / 64u;
            #pragma clang loop unroll_count(4)
            for (uint g = 0; g < GROUPS; ++g) {
              uint2 sb_p[SN / 16];
              _Pragma("clang loop unroll(full)") for (int j = 0; j < SN / 16; ++j) {
                const uint sb_idx = (((n0 >> 4u) + uint(j)) * GROUPS + g) * 16u + y_slot * 2u;
                sb_p[j] = *(const device uint2*)(sb + sb_idx);
              }
              _Pragma("clang loop unroll(full)") for (uint sub = 0; sub < 4u; ++sub) {
                const uint off = g * 64u + sub * 16u;
                Frag a[SM / 16];
                _Pragma("clang loop unroll(full)") for (int i = 0; i < SM / 16; i++) {
                  _Pragma("clang loop unroll(full)") for (int v = 0; v < 2; v++) {
                    const uint base = (m0 + i * 16u + uint(co.y) + v * 8u) * K + off + uint(co.x);
                    const vec<T, 4> av = *(const device vec<T, 4>*)(x + base);
                    for (int t = 0; t < 4; t++) a[i][4 * v + t] = av[t];
                  }
                }
                _Pragma("clang loop unroll(full)") for (int j = 0; j < SN / 16; j += 2) {
                  Frag b[2];
                  _Pragma("clang loop unroll(full)") for (int l = 0; l < 2; ++l) {
                    const uint base = (n0 + (j + l) * 16u) * K + off * 16u + lane * 8u;
                    const ulong raw = *(const device ulong*)(w_q8 + base);
                    const uchar4 q0 = as_type<uchar4>(uint(raw));
                    const uchar4 q1 = as_type<uchar4>(uint(raw >> 32u));
                    const bfloat2 lo = as_type<bfloat2>(sb_p[j + l].x);
                    const bfloat2 hi = as_type<bfloat2>(sb_p[j + l].y);
                    const float sl = float(lo.x), bl = float(lo.y), sh = float(hi.x), bh = float(hi.y);
                    b[l][0] = T(sl * float(q0.x) + bl); b[l][1] = T(sl * float(q0.y) + bl);
                    b[l][2] = T(sl * float(q0.z) + bl); b[l][3] = T(sl * float(q0.w) + bl);
                    b[l][4] = T(sh * float(q1.x) + bh); b[l][5] = T(sh * float(q1.y) + bh);
                    b[l][6] = T(sh * float(q1.z) + bh); b[l][7] = T(sh * float(q1.w) + bh);
                  }
                  _Pragma("clang loop unroll(full)") for (int i = 0; i < SM / 16; i++)
                    BaseNAXFrag::mma(tile.frag_at(i, j), tile.frag_at(i, j + 1), a[i], metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
                }
              }
            }
            tile.store(y + m0 * N + n0, N);
            """

    private static let directPanelQ8 = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_panel_q8", inputNames: ["x", "w_q8", "sb"], outputNames: ["y"],
        source: directPanelQ8Source, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    private static func projectQ8(
        _ panel: Panel, _ kind: Kind, _ x: MLXArray, _ w: MLXArray, _ sb: MLXArray
    ) -> MLXArray {
        let m = x.dim(0)
        let bm = panel.rows
        return directPanelQ8(
            [x, w, sb], template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n),
                ("SM", panel.sm), ("SN", panel.sn), ("SG", panel.sg), ("BAND", panel.band),
            ], grid: (32 * panel.sg * (kind.n / panel.sn), m / bm, 1),
            threadGroup: (32 * panel.sg, 1, 1), outputShapes: [[m, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    private static func agreesQ8(
        _ panel: Panel, _ kind: Kind, _ x: MLXArray, _ bank: Bank, _ w: MLXArray, _ sb: MLXArray
    ) throws -> Bool {
        let rows = [x, x[..<256], x[256...]]
        let a = rows.map { projectQ8(panel, kind, $0, w, sb) }
        let b = rows.map { run(kind, bank.bank, $0, variant: bank.variant, expanded: bank.expanded, panel: bank.panel) }
        return try Qwen4ExpGDNPrefill.sameBits(a, b)
    }

    private static func prepareQ8Panel(
        _ kind: Kind, ids: [ObjectIdentifier], table: inout [ObjectIdentifier: Bank]
    ) {
        guard q8PanelEnabled else { return }
        let banks = ids.compactMap { table[$0] }
        guard banks.count >= 3 else { return }
        let n = min(banks.count, kind.n >= 8192 ? 3 : 6)
        let sample = (0 ..< n).map { banks[$0 * banks.count / n] }
        let x = (0 ..< n).map {
            (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8770 + $0))) * Float(12)).asType(.bfloat16)
        }
        guard (try? checkedEval(x)) != nil else { return }
        let packed: [(MLXArray, MLXArray)] = sample.compactMap { try? packQ8(kind, $0.bank) }
        guard packed.count == n else { return }
        let candidates = Panel.allCases.filter {
            (!($0.isExtended) || panelBandEnabled) && kind.n % $0.sn == 0 && 256 % $0.rows == 0
        }
        var best: Panel?
        var limit = 0.985
        for panel in candidates {
            let result: Double? = try? withError { fault -> Double? in
                for i in 0 ..< n {
                    if try !agreesQ8(panel, kind, x[i], sample[i], packed[i].0, packed[i].1) { return nil }
                }
                try fault.check()
                let race = try Qwen4ExpHCPrefillNax.minRace(
                    pairs: 10, warmup: 2, cutoff: limit
                ) { alt in
                    sample.indices.map { i in
                        let b = sample[i]
                        return alt ? projectQ8(panel, kind, x[i], packed[i].0, packed[i].1)
                            : run(kind, b.bank, x[i], variant: b.variant, expanded: b.expanded, panel: b.panel)
                    }
                }
                try fault.check()
                guard race.won else { return nil }
                if kind == .gdnIn || kind == .gdnOut {
                    let halves = x.map { $0[..<256] }
                    let half = try Qwen4ExpHCPrefillNax.minRace(
                        pairs: 8, warmup: 1, cutoff: 0.997
                    ) { alt in
                        sample.indices.map { i in
                            let b = sample[i]
                            return alt ? projectQ8(panel, kind, halves[i], packed[i].0, packed[i].1)
                                : run(kind, b.bank, halves[i], variant: b.variant, expanded: b.expanded, panel: b.panel)
                        }
                    }
                    try fault.check()
                    guard half.won else { return nil }
                }
                return race.ratio
            }
            if let result, result < limit {
                best = panel
                limit = result
            }
        }
        guard let picked = best else { return }
        let keepExpanded = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PHASES"] == "1" && kind == .gdnIn
        var count = 0
        for (i, id) in ids.enumerated() {
            guard let bank = table[id] else { continue }
            let checked: Q8Panel? = try? withError { fault -> Q8Panel? in
                guard let (w, sb) = try packQ8(kind, bank.bank) else { return nil }
                let xp = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8800 + i)))
                    * Float(24)).asType(.bfloat16)
                let ok = try agreesQ8(picked, kind, xp, bank, w, sb)
                try fault.check()
                return ok ? Q8Panel(w: w, sb: sb, panel: picked) : nil
            }
            if let checked {
                table[id] = (kind, bank.bank, bank.variant, keepExpanded ? bank.expanded : nil,
                             keepExpanded ? bank.panel : nil, checked)
                count += 1
            }
        }
        FileHandle.standardError.write(Data(
            String(format: "[qwen4-prefill-dense-q8] %@ %@ selected (%d/%d banks, ratio=%.4f)\n",
                   kind.name, "\(picked)", count, ids.count, limit).utf8))
    }


    // A produces QKV and both small gates. The middle pass reads
    // the second half for QKV and gates, the first half for Z.
    // The final pass reads just the second half's Z columns.
    // All tiles still use the complete original K loop and weight bank.
    private static func phasedKernel(panel: Bool) -> MLXFast.MLXFastKernel {
        let source = (panel ? directPanelSource : directSource)
            .replacingOccurrences(of: "const uint n0 = gx * SN;", with: """
                static_assert(SN==32 || SN==64, "whole column groups");
                const uint col = gx * SN;
                const uint n0 = PHASE == 0 ? (col < 8192u ? col : col+4096u)
                    : PHASE == 1 ? col : col+8192u;
                const bool z = n0 >= 8192u && n0 < 12288u;
                const uint offset = (PHASE == 0 || (PHASE == 1 && z)) ? 0u : 256u*K;
                """)
            .replacingOccurrences(of: "(x+base)", with: "(x+offset+base)")
            .replacingOccurrences(of: "tile.store(y+m0*N+n0,N);", with: """
                if (n0 < 8192u) tile.store(y+m0*8192u+n0,8192);
                else if (z) tile.store(y+(PHASE==2 ? 0u : 256u*8192u)+m0*4096u+(n0-8192u),4096);
                else tile.store(y+256u*(N-64u)+m0*64u+(n0-12288u),64);
                """)
        return MLXFast.metalKernel(
            name: panel ? "qwen4_prefill_gdn_phase_panel" : "qwen4_prefill_gdn_phase_direct",
            inputNames: ["x", "w"], outputNames: ["y"], source: source,
            header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
            ensureRowContiguous: true)
    }

    private static let phasesPanel = phasedKernel(panel: true)
    private static let phasesDirect = phasedKernel(panel: false)

    struct Phases {
        let w: MLXArray
        let launches: [MLXFast.MLXFastKernel.Launch]

        func project(_ x: MLXArray, _ phase: Int) -> MLXArray {
            launches[phase]([x, w])[0]
        }
    }

    private static func makePhases(_ panel: Panel?, _ w: MLXArray) -> Phases {
        let sg = panel?.sg ?? 4, sm = panel?.sm ?? 32, sn = panel?.sn ?? 32
        let kernel = panel == nil ? phasesDirect : phasesPanel
        let launches = [8256, 12352, 4096].enumerated().map { phase, n in
            kernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", 2048), ("N", n), ("PHASE", phase),
                    ("SM", sm), ("SN", sn), ("SG", sg), ("BAND", panel?.band ?? 0),
                ], grid: (32 * sg * (n / sn), 256 / (sm * sg), 1),
                threadGroup: (32 * sg, 1, 1), outputShapes: [[256*n]], outputDTypes: [.bfloat16])
        }
        return Phases(w: w, launches: launches)
    }

    // The delayed-Z dependency order is from #818. Offer both its
    // separate projections and the three launches sharing the same weights.
    struct SplitInput {
        let phases: Phases
        let parts: [MLXArray]
        let calls: [MLXFast.MLXFastKernel.Launch]

        func first(_ x: MLXArray, compact: Bool) -> (qkv: MLXArray, ba: MLXArray) {
            if compact {
                let y = phases.project(x, 0)
                return (y[..<(256*8192)].reshaped(1, 256, 8192), y[(256*8192)...].reshaped(1, 256, 64))
            }
            let q = calls[0]([x[..<256], parts[0]])[0]
            let ba = calls[2]([x, parts[2]])[0]
            return (q.reshaped(1, 256, 8192), ba.reshaped(1, 512, 64))
        }

        func middle(_ x: MLXArray, ba: MLXArray, compact: Bool)
            -> (qkv: MLXArray, z: MLXArray, ba: MLXArray)
        {
            if compact {
                let y = phases.project(x, 1)
                let q = y[..<(256*8192)].reshaped(1, 256, 8192)
                let z = y[(256*8192)..<(256*12288)].reshaped(1, 256, 32, 128)
                return (q, z, y[(256*12288)...].reshaped(1, 256, 64))
            }
            let z = calls[1]([x[..<256], parts[1]])[0]
            let q = calls[0]([depends(input: x[256...], dependencies: [z]), parts[0]])[0]
            return (q.reshaped(1, 256, 8192), z.reshaped(1, 256, 32, 128), ba[0..., 256..., 0...])
        }

        func last(_ x: MLXArray, compact: Bool) -> MLXArray {
            let y = compact ? phases.project(x, 2) : calls[1]([x[256...], parts[1]])[0]
            return y.reshaped(1, 256, 32, 128)
        }
    }

    nonisolated(unsafe) private static var preparedPhases = [ObjectIdentifier: (Qwen35GatedDeltaNet, SplitInput)]()
    static func splitInput(_ layer: Qwen35GatedDeltaNet) -> SplitInput? {
        lock.withLock { preparedPhases[ObjectIdentifier(layer)]?.1 }
    }

    private static func preparePhases(_ inputs: [(Qwen35GatedDeltaNet, Linear)], banks: [ObjectIdentifier: Bank]) {
        var verified = [ObjectIdentifier: (Qwen35GatedDeltaNet, SplitInput)]()
        defer { lock.withLock { preparedPhases = verified } }
        // Opt in (`=1`).
        guard Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PHASES"] == "1" else { return }
        for (i, pair) in inputs.enumerated() {
            let (layer, linear) = pair
            guard layer.keyDim == 2048, layer.valueDim == 4096, layer.numVHeads == 32, layer.headVDim == 128,
                let bank = banks[ObjectIdentifier(linear)], bank.kind == .gdnIn,
                let w = bank.expanded, w.shape == [12352, 2048], w.dtype == .bfloat16
            else { continue }
            let checked = try? withError { fault -> SplitInput? in
                let panel = bank.panel
                let sg = panel?.sg ?? 4, sm = panel?.sm ?? 32, sn = panel?.sn ?? 32
                func part(_ m: Int, _ n: Int) -> MLXFast.MLXFastKernel.Launch {
                    let kernel = panel == nil ? direct : directPanel
                    return kernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("K", 2048), ("N", n),
                            ("SM", sm), ("SN", sn), ("SG", sg), ("BAND", panel?.band ?? 0),
                        ], grid: (32 * sg * (n / sn), m / (sm * sg), 1),
                        threadGroup: (32 * sg, 1, 1), outputShapes: [[m, n]], outputDTypes: [.bfloat16])
                }
                let parts = [w[..<8192], w[8192..<12288], w[12288...]]
                try checkedEval(parts)
                let plan = SplitInput(phases: makePhases(panel, w), parts: parts,
                    calls: [part(256, 8192), part(256, 4096), part(512, 64)])
                for scale: Float in [0.125, 1.5] {
                    let x = (MLXRandom.normal([512, 2048], key: MLXRandom.key(UInt64(7632 + i))) * scale)
                        .asType(.bfloat16)
                    let reference = layer.projectInputs(x.reshaped(1, 512, 2048), B: 1, S: 512)
                    for compact in [false, true] {
                        let a = plan.first(x, compact: compact)
                        let b = plan.middle(x, ba: a.ba, compact: compact)
                        let z = plan.last(x, compact: compact)
                        let ba = concatenated([a.ba[0..., ..<256, 0...], b.ba], axis: 1)
                        let got = [concatenated([a.qkv, b.qkv], axis: 1), concatenated([b.z, z], axis: 1),
                            ba[0..., 0..., ..<32], ba[0..., 0..., 32...]]
                        let want = [reference.qkv, reference.z, reference.b, reference.a]
                        guard try Qwen4ExpGDNPrefill.sameBits(got, want) else { return nil }
                        try fault.check()
                    }
                }
                return plan
            }
            if let checked { verified[ObjectIdentifier(layer)] = (layer, checked) }
        }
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

    // Bank-conflict-free `r4_xor` W8 NAX kernel: 16,384 B TGP (`DB=true`, 82 GPR)
    // or 8,192 B TGP (`DB=false`, 76 GPR), 0 B spill, 2x packed_uint4 weight loads.
    private static let kernelBCF = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_bcf",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: #"""
            static_assert(sizeof(T) == 2 && (K % 64) == 0 && (N % 64) == 0, "W8 dense 64x64");
            constexpr int tile = 64 * 64;
            threadgroup T Ws[(DB ? 2 : 1) * tile];
            uint3 tid = threadgroup_position_in_grid;
            const uint gx = threadgroups_per_grid.x;
            const uint gy = threadgroups_per_grid.y;
            const uint i = tid.y * gx + tid.x;
            const uint first = i / (uint(BAND) * gy) * uint(BAND);
            const uint width = min(uint(BAND), gx - first);
            const uint j = i - first * gy;
            tid.x = first + j % width;
            tid.y = j / width;
            const uint t = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const short2 fc = hcn_frag_coord(ushort(thread_index_in_simdgroup));
            const int lane_off = hcn_bcf_lane_off(fc);
            const int y0 = int(tid.y) * 64;
            const int n0 = int(tid.x) * 64;
            const int m = y0 + int(sg) * 16;
            const int M = int(x_shape[0]);
            const device T* xa = x + size_t(m) * size_t(K);
            const int bi = int(t) >> 1, bj = int(t) & 1;
            const int row = n0 + bi;
            const int g = row * (K / 64);
            const device uint32_t* src = w + size_t(row) * size_t(K / 4) + bj * 8;
            const int off0 = ((bi >> 2) & 1) * 32, off1 = off0 ^ 32;
            threadgroup T* dst = Ws + bj * 2048 + (bi >> 2) * 64 + (bi & 3) * 8;
            HcnStage8BCF loader;
            loader.fetch(src, float(scales[g]), float(biases[g]));
            if (DB) loader.store(dst, off0, off1);
            hcn_acc C[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
            const bool full_m = (m + 16) <= M;
            const int m_rem = M - m;
            _Pragma("clang loop unroll(disable)")
            for (int step = 0; step < K / 64; step++) {
              if (!DB) loader.store(dst, off0, off1);
              threadgroup_barrier(mem_flags::mem_threadgroup);
              const int next = step + 1;
              const bool more = next < K / 64;
              if (more) loader.fetch(src + next * 16, float(scales[g + next]), float(biases[g + next]));
              const threadgroup T* wcur = Ws + (DB ? (step & 1) * tile : 0) + lane_off;
              _Pragma("clang loop unroll(disable)")
              for (short s = 0; s < 4; s++) {
                const vec<T, 8> av = full_m
                    ? hcn_load_a<T, true>(xa + step * 64 + s * 16, K, fc, 16)
                    : hcn_load_a<T, false>(xa + step * 64 + s * 16, K, fc, m_rem);
                const threadgroup T* ps = wcur + s * 1024;
                hcn_mma<T>(C[0], C[1], av, hcn_load_b_bcf<T>(ps), hcn_load_b_bcf<T>(ps + 256));
                hcn_mma<T>(C[2], C[3], av, hcn_load_b_bcf<T>(ps + 512), hcn_load_b_bcf<T>(ps + 768));
              }
              if (more) {
                if (DB) loader.store(dst + (next & 1) * tile, off0, off1);
                else threadgroup_barrier(mem_flags::mem_threadgroup);
              }
            }
            _Pragma("clang loop unroll(full)")
            for (short q = 0; q < 4; q++) {
              const int col = n0 + int(q) * 16 + int(fc.x);
              _Pragma("clang loop unroll(full)")
              for (short r = 0; r < 2; r++) {
                const int outRow = m + int(fc.y) + int(r) * 8;
                if (full_m || outRow < M) {
                  vec<T, 4> out;
                  _Pragma("clang loop unroll(full)")
                  for (short c = 0; c < 4; c++) out[c] = static_cast<T>(C[q][r * 4 + c]);
                  *(device vec<T, 4>*)(y + size_t(outRow) * size_t(N) + col) = out;
                }
              }
            }
            """#,
        header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillNax.stagedHeader,
        ensureRowContiguous: true)
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpPrefillDense`'s load-time comparison; nothing with it off.
    func preparePrefillDenseBanks() {
        guard Qwen4ExpPrefillDense.active else { return }
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn),
            ple: model.layers.compactMap(\.ple))
    }
}
