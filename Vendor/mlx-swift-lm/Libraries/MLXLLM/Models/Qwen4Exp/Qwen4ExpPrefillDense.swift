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
///   `gdn_in`, `gdn_out`, `qsa_q`, `qsa_o` (default: all four).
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
        case gdnIn, gdnOut, qsaQ, qsaO

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048][rawValue] }
    }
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

    private typealias Bank = (
        kind: Kind, bank: QuantizedLinear, variant: Variant, expanded: MLXArray?, panel: Panel?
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), variant: e.variant, expanded: e.expanded, panel: e.panel)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, variant: e.variant, expanded: e.expanded, panel: e.panel)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`. `n`: the bank's own output width
    /// (a `Cut` block), else `kind.n`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock,
        expanded: MLXArray? = nil, panel: Panel? = nil, n: Int? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
        let n = n ?? kind.n
        if let expanded {
            if let panel { return project(panel, kind, x, expanded, n: n) }
            let sm = 32
            let sg = kind.k == 2048 ? 4 : 2
            if rows % (sm * sg) == 0 {
                return direct(
                    [x, expanded], template: [
                        ("T", x.dtype), ("K", kind.k), ("N", n),
                        ("SM", sm), ("SN", 32), ("SG", sg),
                    ], grid: (32 * sg * (n / 32), rows / (sm * sg), 1),
                    threadGroup: (32 * sg, 1, 1), outputShapes: [[rows, n]],
                    outputDTypes: [x.dtype])[0]
            }
        }
        if variant != .stock {
            return kernelBCF(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [
                    ("T", x.dtype), ("K", kind.k), ("N", n), ("BAND", band),
                    ("DB", variant == .bcf16k),
                ],
                grid: (n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, n]],
                outputDTypes: [x.dtype])[0]
        }
        return kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", n), ("BAND", band),
            ],
            grid: (n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, n]],
            outputDTypes: [x.dtype])[0]
    }

    // MARK: Late Z (`Qwen4ExpGDNPrefill.lateZEnabled`)

    /// Column blocks of a gdn_in bank: q|k|v, z, b|a (`projectInputs` order).
    enum Cut: Int, CaseIterable {
        case qkv, z, ba
        var columns: Range<Int> { [0 ..< 8192, 8192 ..< 12288, 12288 ..< 12352][rawValue] }
    }
    /// Per GDN layer: its served gdn_in bank as one bank per `Cut`, made of row
    /// views of the same arrays (no copy). The kernels own one output tile per
    /// threadgroup and run the same K loop, so a block's columns are the
    /// fused bank's bits; checked per layer at load.
    nonisolated(unsafe) private static var cuts: [ObjectIdentifier: [Bank]] = [:]

    static func hasCuts(_ layer: AnyObject) -> Bool {
        lock.withLock { cuts[ObjectIdentifier(layer)] != nil }
    }

    /// `x` `[rows, K]` (512 or 256 rows) -> `[rows, cut.columns.count]`.
    static func applyGDNInCut(_ layer: AnyObject, _ cut: Cut, _ x: MLXArray) -> MLXArray? {
        guard x.dtype == .bfloat16, x.ndim == 2, x.dim(1) == Kind.gdnIn.k,
            parts.contains(x.dim(0)),
            let banks = lock.withLock({ cuts[ObjectIdentifier(layer)] })
        else { return nil }
        let e = banks[cut.rawValue]
        return run(
            e.kind, e.bank, x, variant: e.variant, expanded: e.expanded, panel: e.panel,
            n: cut.columns.count)
    }

    private static func cutBank(_ e: Bank, _ cut: Cut) -> Bank {
        let r = cut.columns
        let q = e.bank
        let view = QuantizedLinear(
            weight: q.weight[r], bias: nil, scales: q.scales[r], biases: q.biases.map { $0[r] },
            groupSize: q.groupSize, bits: q.bits, mode: q.mode)
        let rows = e.expanded.map { $0[r] }
        var views: [MLXArray] = [view.weight, view.scales]
        if let biases = view.biases { views.append(biases) }
        if let rows { views.append(rows) }
        eval(views)
        return (e.kind, view, e.variant, rows, e.panel)
    }

    /// The three blocks side by side against the fused bank, whole window and halves.
    private static func agreesCut(_ e: Bank, _ banks: [Bank], seed: Int) -> Bool {
        (try? withError { error -> Bool in
            let scale = Float(seed % 2 == 0 ? 1 : 24)
            let flat = (MLXRandom.normal([512, e.kind.k], key: MLXRandom.key(UInt64(8700 + seed)))
                * scale).asType(.bfloat16)
            var want = [MLXArray]()
            var got = [MLXArray]()
            for x in [flat, flat[..<256], flat[256...]] {
                want.append(
                    run(e.kind, e.bank, x, variant: e.variant, expanded: e.expanded, panel: e.panel))
                var blocks = [MLXArray]()
                for (cut, b) in zip(Cut.allCases, banks) {
                    let y = run(
                        b.kind, b.bank, x, variant: b.variant, expanded: b.expanded,
                        panel: b.panel, n: cut.columns.count)
                    blocks.append(y)
                }
                got.append(concatenated(blocks, axis: 1))
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static func prepareCuts(
        _ layers: [(Qwen35GatedDeltaNet, Linear)], table: [ObjectIdentifier: Bank]
    ) {
        var next = [ObjectIdentifier: [Bank]]()
        for (i, (layer, linear)) in layers.enumerated() {
            guard let e = table[ObjectIdentifier(linear)], e.kind == .gdnIn,
                layer.keyDim * 2 + layer.valueDim == Cut.qkv.columns.count,
                layer.valueDim == Cut.z.columns.count, layer.numVHeads * 2 == Cut.ba.columns.count
            else { continue }
            let banks = Cut.allCases.map { cutBank(e, $0) }
            if agreesCut(e, banks, seed: i) { next[ObjectIdentifier(layer)] = banks }
        }
        lock.withLock { cuts = next }
        FileHandle.standardError.write(
            Data("[qwen4-prefill-dense] late-Z cuts bit-identical: \(next.count) of \(layers.count)\n".utf8))
    }

    // MARK: Load

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var jobs = [(Kind, Linear)]()
        var gdnIn = [(Qwen35GatedDeltaNet, Linear)]()
        for layer in gdn {
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 {
                jobs.append((.gdnIn, captured[0]))
                gdnIn.append((layer, captured[0]))
            }
        }
        captured = []
        jobs += gdn.map { (.gdnOut, $0.outProj) }
        jobs += attention.map { (.qsaQ, $0.qProj) }
        jobs += attention.map { (.qsaO, $0.oProj) }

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
            let picked = selectVariant(kind: kind, banks: list)
            chosenVariant[kind] = picked
            for (linear, q) in list {
                if verify(kind, linear, q, variant: picked) {
                    let expanded = predecode(kind, q, linear: linear)
                    next[ObjectIdentifier(linear)] = (kind, q, picked, expanded, nil)
                    same[kind, default: 0] += 1
                } else if picked != .stock, verify(kind, linear, q, variant: .stock) {
                    next[ObjectIdentifier(linear)] = (kind, q, .stock, nil, nil)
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
        lock.withLock { table = next }
        if Qwen4ExpGDNPrefill.lateZEnabled { prepareCuts(gdnIn, table: next) }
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

    private static let direct = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_direct", inputNames: ["x", "w"], outputNames: ["y"],
        source: """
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
            """, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    // Pack each 16x16 BF16 fragment in SIMD lane order. Keep only
    // one representation of a bank after the load-time comparison.
    // Banded (`BAND > 0`), multi-SG (`SG > 1`), and `SN = 64` variants reuse
    // the exact same interleaved layout and NAX K-order; disable with
    // `DARKBLOOM_QWEN4_DENSE_PANEL_BAND=0`.
    private static let panelBandEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL_BAND")

    private enum Panel: Int, CaseIterable {
        case short, square, squareBand2, squareBand4, sg2Band2, wide64Band2, wide64Sg2Band2, tall64Band2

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
            case .tall64Band2: 4
            default: 1
            }
        }
        var band: Int {
            switch self {
            case .short, .square: 0
            case .squareBand4: 4
            default: 2
            }
        }
        var isExtended: Bool { band > 0 }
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
        _ panel: Panel, _ kind: Kind, _ x: MLXArray, _ w: MLXArray, n: Int? = nil
    ) -> MLXArray {
        let m = x.dim(0)
        let bm = panel.rows
        let n = n ?? kind.n
        return directPanel(
            [x, w], template: [
                ("T", x.dtype), ("K", kind.k), ("N", n),
                ("SM", panel.sm), ("SN", panel.sn), ("SG", panel.sg), ("BAND", panel.band),
            ], grid: (32 * panel.sg * (n / panel.sn), m / bm, 1),
            threadGroup: (32 * panel.sg, 1, 1), outputShapes: [[m, n]],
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
                table[id] = (kind, bank.bank, bank.variant, checked, picked)
            }
        }
    }

    private static let directPanel = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_panel", inputNames: ["x", "w"], outputNames: ["y"],
        source: """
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
            """, header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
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
            attention: model.layers.compactMap(\.selfAttn))
    }
}
