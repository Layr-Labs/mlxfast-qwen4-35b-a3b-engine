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
        kind: Kind, bank: QuantizedLinear, variant: Variant, expanded: MLXArray?, panel: Panel?,
        w8Panel: MLXArray?, w8Spec: Panel?
    )
    /// 0-TGP 0-barrier pre-interleaved 32x64 W8 NAX panels (`1.34 GB` vs `2.52 GB` BF16),
    /// cold-raced across distinct layers against BF16 `directPanel` and `kernelBCF`.
    /// Kill: `DARKBLOOM_QWEN4_DENSE_W8_PANEL=0`.
    private static let w8PanelEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_W8_PANEL")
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), variant: e.variant, expanded: e.expanded, panel: e.panel, w8Panel: e.w8Panel, w8Spec: e.w8Spec)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, variant: e.variant, expanded: e.expanded, panel: e.panel, w8Panel: e.w8Panel, w8Spec: e.w8Spec)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock,
        expanded: MLXArray? = nil, panel: Panel? = nil,
        w8Panel: MLXArray? = nil, w8Spec: Panel? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
        if let w8Panel, let w8Spec {
            return projectW8(w8Spec, kind, x, w8Panel)
        }
        if let expanded {
            if let panel { return project(panel, kind, x, expanded) }
            let sm = 32
            let sg = kind.k == 2048 ? 4 : 2
            if rows % (sm * sg) == 0 {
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

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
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
                    next[ObjectIdentifier(linear)] = (kind, q, picked, expanded, nil, nil, nil)
                    same[kind, default: 0] += 1
                } else if picked != .stock, verify(kind, linear, q, variant: .stock) {
                    next[ObjectIdentifier(linear)] = (kind, q, .stock, nil, nil, nil, nil)
                    same[kind, default: 0] += 1
                } else {
                    different[kind, default: 0] += 1
                }
            }
            let ids = list.map { ObjectIdentifier($0.0) }
            if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL") {
                preparePanel(kind, ids: ids, table: &next)
            }
            if w8PanelEnabled {
                prepareW8Panel(kind, ids: ids, table: &next)
            }
            if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_RESIDENT_RACE") {
                filterResidentAgainstQuantized(kind, ids: ids, table: &next)
            }
        }
        lock.withLock { table = next }
        preparePhases(inputs, banks: next)
        let cached = next.values.filter { $0.expanded != nil }.count
        let cachedW8 = next.values.filter { $0.w8Panel != nil }.count
        FileHandle.standardError.write(Data("[qwen4-prefill-dense] resident BF16 \(cached)/\(next.count), W8 panels \(cachedW8)/\(next.count)\n".utf8))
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
        // Cold-race across distinct layers (>= 100 MB >> 48+ MB M5 Max SLC).
        let raceCount = min(banks.count, kind.k * kind.n >= 16_000_000 ? 6 : 12)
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
                table[id] = (kind, bank.bank, bank.variant, checked, picked, nil, nil)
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
    private static let phasesPanelW8: MLXFast.MLXFastKernel = {
        let source = directPanelW8Source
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
            name: "qwen4_prefill_gdn_phase_panel_w8",
            inputNames: ["x", "panels"], outputNames: ["y"], source: source,
            header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
            ensureRowContiguous: true)
    }()

    struct Phases {
        let w: MLXArray
        let launches: [MLXFast.MLXFastKernel.Launch]

        func project(_ x: MLXArray, _ phase: Int) -> MLXArray {
            launches[phase]([x, w])[0]
        }
    }

    private static func makePhases(_ panel: Panel?, _ w: MLXArray, w8: Bool = false) -> Phases {
        let sg = panel?.sg ?? 4, sm = panel?.sm ?? 32, sn = panel?.sn ?? 32
        let kernel = w8 ? phasesPanelW8 : (panel == nil ? phasesDirect : phasesPanel)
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
        // Phased input loses +0.48-0.64 ms on M5 Max (confirmed on both b2d51a36 BF16 and 9eb83573 W8);
        // keep strictly opt-in (`DARKBLOOM_QWEN4_GDN_PHASES=1`) for both BF16 and W8 panels.
        guard Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PHASES"] == "1" else { return }
        let allowBF16Phases = true
        for (i, pair) in inputs.enumerated() {
            let (layer, linear) = pair
            guard layer.keyDim == 2048, layer.valueDim == 4096, layer.numVHeads == 32, layer.headVDim == 128,
                let bank = banks[ObjectIdentifier(linear)], bank.kind == .gdnIn
            else { continue }
            let useW8 = bank.w8Panel != nil && bank.w8Spec != nil
            guard (useW8 && bank.w8Panel?.shape == [386, 32, 544] && bank.w8Panel?.dtype == .uint32)
                || (allowBF16Phases && !useW8 && bank.expanded?.shape == [12352, 2048] && bank.expanded?.dtype == .bfloat16)
            else { continue }
            let checked = try? withError { fault -> SplitInput? in
                let panel = useW8 ? bank.w8Spec : bank.panel
                let sg = panel?.sg ?? 4, sm = panel?.sm ?? 32, sn = panel?.sn ?? 32
                func part(_ m: Int, _ n: Int) -> MLXFast.MLXFastKernel.Launch {
                    let kernel = useW8 ? directPanelW8 : (panel == nil ? direct : directPanel)
                    return kernel.prepare(
                        template: [
                            ("T", DType.bfloat16), ("K", 2048), ("N", n),
                            ("SM", sm), ("SN", sn), ("SG", sg), ("BAND", panel?.band ?? 0),
                        ], grid: (32 * sg * (n / sn), m / (sm * sg), 1),
                        threadGroup: (32 * sg, 1, 1), outputShapes: [[m, n]], outputDTypes: [.bfloat16])
                }
                guard let w = useW8 ? bank.w8Panel : bank.expanded else { return nil }
                let parts = useW8
                    ? [w[..<256], w[256..<384], w[384...]]
                    : [w[..<8192], w[8192..<12288], w[12288...]]
                try checkedEval(parts)
                let plan = SplitInput(phases: makePhases(panel, w, w8: useW8), parts: parts,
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

    static func packW8Raw(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, n: Int, k: Int
    ) -> MLXArray? {
        guard n > 0, k > 0, k % 64 == 0, n % 32 == 0,
            weight.dtype == .uint32, scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            weight.shape == [n, k / 4], scales.shape == [n, k / 64], biases.shape == [n, k / 64]
        else { return nil }
        let groups = (n / 32) * (k / 64)
        return packW8Kernel(
            [weight, scales, biases],
            template: [("T", DType.bfloat16), ("N", n), ("K", k)],
            grid: (32, groups, 1), threadGroup: (32, 1, 1),
            outputShapes: [[n / 32, k / 64, 544]], outputDTypes: [.uint32]).first
    }

    private static func packW8(_ kind: Kind, _ q: QuantizedLinear) -> MLXArray? {
        guard let bias = q.biases else { return nil }
        return packW8Raw(weight: q.weight, scales: q.scales, biases: bias, n: kind.n, k: kind.k)
    }

    private static func projectW8(
        _ panel: Panel, _ kind: Kind, _ x: MLXArray, _ w8: MLXArray
    ) -> MLXArray {
        let m = x.dim(0)
        let bm = panel.rows
        return directPanelW8(
            [x, w8], template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n),
                ("SM", panel.sm), ("SN", panel.sn), ("SG", panel.sg), ("BAND", panel.band),
            ], grid: (32 * panel.sg * (kind.n / panel.sn), m / bm, 1),
            threadGroup: (32 * panel.sg, 1, 1), outputShapes: [[m, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    private static func agreesW8(
        _ panel: Panel, _ kind: Kind, _ x: MLXArray, _ bank: Bank, _ w8: MLXArray
    ) throws -> Bool {
        let rows = [x, x[..<256], x[256...]]
        let a = rows.map { projectW8(panel, kind, $0, w8) }
        let b = rows.map { run(kind, bank.bank, $0, variant: bank.variant, expanded: bank.expanded, panel: bank.panel) }
        return try Qwen4ExpGDNPrefill.sameBits(a, b)
    }

    /// Cold multi-layer race (>160-300 MB >> 48 MB SLC) comparing 0-TGP W8 NAX panels
    /// against active BF16 `directPanel`/`direct` and W8 staged `kernelBCF`.
    /// For `gdnIn`/`gdnOut`, runs all `n` first halves (`M=256`) before all `n` second halves
    /// (`M=256`) so other layers naturally evict the 48+ MB SLC with zero dummy bandwidth.
    /// Releases BF16 copy when W8 wins (`-1.18 GB` across 80 dense banks).
    private static func prepareW8Panel(
        _ kind: Kind, ids: [ObjectIdentifier], table: inout [ObjectIdentifier: Bank]
    ) {
        guard Qwen4ExpHCPrefillNax.available else { return }
        let validIDs = ids.filter { table[$0] != nil }
        guard validIDs.count >= 6 else { return }
        let n = min(validIDs.count, kind == .gdnIn ? 6 : 10)
        let w8BankBytes = (kind.n / 32) * (kind.k / 64) * 544 * 4
        let memCap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + n * w8BankBytes + (16 << 30) < memCap else { return }
        let sampleIDs = (0 ..< n).map { validIDs[$0 * validIDs.count / n] }
        var sample: [Bank] = sampleIDs.compactMap { table[$0] }
        guard sample.count == n else { return }
        let x = (0 ..< n).map {
            (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8770 + kind.rawValue * 32 + $0))) * Float(12))
                .asType(.bfloat16)
        }
        var packed = sample.compactMap { packW8(kind, $0.bank) }
        guard packed.count == n, (try? checkedEval(x + packed)) != nil else { return }
        let isSplitGDN = (kind == .gdnIn || kind == .gdnOut)

        let candidates: [Panel] = [.squareBand2, .sg2Band2, .wide64Band2, .wide64Sg2Band2].filter {
            kind.n % $0.sn == 0 && 256 % $0.rows == 0
        }
        var best: Panel?
        var bestRatio = 0.985
        for cand in candidates {
            let ratio: Double? = try? withError { fault -> Double? in
                for i in 0 ..< min(n, 3) {
                    if try !agreesW8(cand, kind, x[i], sample[i], packed[i]) { return nil }
                }
                try fault.check()
                let r = try Qwen4ExpHCPrefillNax.minRace(pairs: 10, warmup: 2, cutoff: bestRatio) { alt in
                    if isSplitGDN {
                        var y0s = [MLXArray]()
                        y0s.reserveCapacity(n)
                        for i in 0 ..< n {
                            let b = sample[i]
                            let h0 = x[i][..<256]
                            y0s.append(alt
                                ? projectW8(cand, kind, h0, packed[i])
                                : run(kind, b.bank, h0, variant: b.variant, expanded: b.expanded, panel: b.panel))
                        }
                        var outs = y0s
                        outs.reserveCapacity(n * 2)
                        for i in 0 ..< n {
                            let b = sample[i]
                            let h1 = depends(input: x[i][256...], dependencies: y0s)
                            outs.append(alt
                                ? projectW8(cand, kind, h1, packed[i])
                                : run(kind, b.bank, h1, variant: b.variant, expanded: b.expanded, panel: b.panel))
                        }
                        return outs
                    } else {
                        return (0 ..< n).map { i in
                            let b = sample[i]
                            return alt
                                ? projectW8(cand, kind, x[i], packed[i])
                                : run(kind, b.bank, x[i], variant: b.variant, expanded: b.expanded, panel: b.panel)
                        }
                    }
                }
                try fault.check()
                FileHandle.standardError.write(Data(String(
                    format: "[qwen4-prefill-dense-w8] %@ panel=%d cold(%d banks) ratio=%.4f (%@)\n",
                    kind.name, cand.rawValue, n, r.ratio, r.won ? "won" : "lost"
                ).utf8))
                return r.won ? r.ratio : nil
            }
            if let ratio, ratio < bestRatio {
                best = cand
                bestRatio = ratio
            }
        }
        guard let picked = best else { return }
        var reused = [ObjectIdentifier: MLXArray](uniqueKeysWithValues: zip(sampleIDs, packed))
        // Drop strong references to sampled BF16 banks before install so overwriting `table[id]` frees BF16 immediately.
        sample.removeAll()
        packed.removeAll()
        var installed = 0
        for (i, id) in ids.enumerated() {
            guard let b = table[id] else { continue }
            let cached = reused.removeValue(forKey: id)
            if cached == nil, Memory.activeMemory + w8BankBytes + (16 << 30) >= memCap { break }
            guard let w8 = cached ?? packW8(kind, b.bank) else { continue }
            let ok: Bool = (try? withError { fault -> Bool in
                if cached == nil { try checkedEval(w8) }
                let probe = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8910 + i))) * Float(24)).asType(.bfloat16)
                let match = try agreesW8(picked, kind, probe, b, w8)
                try fault.check()
                return match
            }) ?? false
            if ok {
                table[id] = (kind, b.bank, b.variant, nil, nil, w8, picked)
                installed += 1
            }
        }
        if installed > 0 { Memory.clearCache() }
        FileHandle.standardError.write(Data(String(
            format: "[qwen4-prefill-dense-w8] %@ installed %d/%d (ratio=%.4f, released BF16)\n",
            kind.name, installed, ids.count, bestRatio
        ).utf8))
    }

    /// Cold multi-layer race of remaining resident BF16 (`directPanel`/`direct`) against
    /// selected 8-bit NAX (`bcf16k`/`bcf8k`/`18k`) when `w8Panel` did not install.
    private static func filterResidentAgainstQuantized(
        _ kind: Kind, ids: [ObjectIdentifier], table: inout [ObjectIdentifier: Bank]
    ) {
        if kind == .gdnIn, Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PHASES"] == "1" { return }
        let resident = ids.compactMap { id -> Bank? in
            guard let b = table[id], b.w8Panel == nil, b.expanded != nil else { return nil }
            return b
        }
        guard resident.count >= 3 else { return }
        let raceCount = min(resident.count, kind.k * kind.n >= 16_000_000 ? 6 : 12)
        let sample = (0 ..< raceCount).map { resident[$0 * resident.count / raceCount] }
        let rows = (kind == .gdnIn || kind == .gdnOut) && Qwen4ExpGDNPrefill.splitRows ? 256 : 512
        let xs = (0 ..< raceCount).map {
            MLXRandom.normal([rows, kind.k], key: MLXRandom.key(UInt64(8650 + kind.rawValue * 32 + $0)))
                .asType(.bfloat16)
        }
        guard (try? checkedEval(xs)) != nil else { return }
        let outcome = try? withError { fault -> (won: Bool, ratio: Double) in
            let r = try Qwen4ExpHCPrefillNax.minRace(pairs: 10, warmup: 2, cutoff: 0.99) { alt in
                sample.indices.map { i in
                    let b = sample[i]
                    return alt
                        ? run(kind, b.bank, xs[i], variant: b.variant, expanded: b.expanded, panel: b.panel)
                        : run(kind, b.bank, xs[i], variant: b.variant, expanded: nil, panel: nil)
                }
            }
            try fault.check()
            return (r.won, r.ratio)
        }
        let keepBF16 = outcome?.won ?? false
        let ratio = outcome?.ratio ?? 1.0
        if !keepBF16 {
            for id in ids {
                if let b = table[id], b.w8Panel == nil, b.expanded != nil {
                    table[id] = (b.kind, b.bank, b.variant, nil, nil, nil, nil)
                }
            }
        }
        let bfMB = Double(raceCount * kind.k * kind.n * 2) / 1_048_576.0
        let q8Label = sample[0].variant.label
        let bfLabel = sample[0].panel != nil ? "panel" : "direct"
        FileHandle.standardError.write(Data(
            String(
                format: "[qwen4-prefill-dense-resident] %@ M=%d (%d banks, %.0f MB BF16): %@ vs %@ ratio=%.4f -> %@\n",
                kind.name, rows, raceCount, bfMB, bfLabel, q8Label, ratio, keepBF16 ? "BF16" : "Q8"
            ).utf8))
    }

    private static let packW8Kernel = MLXFast.metalKernel(
        name: "qwen4_pack_dense_w8_panel",
        inputNames: ["w", "scales", "biases"], outputNames: ["panels"],
        source: """
            constexpr uint KG = uint(K) / 64u;
            constexpr uint KW = uint(K) / 4u;
            const uint n32 = threadgroup_position_in_grid.y / KG;
            const uint kg = threadgroup_position_in_grid.y % KG;
            const uint lane = thread_index_in_simdgroup;
            device uint32_t* dst = panels + (size_t(n32) * size_t(KG) + size_t(kg)) * 544u;
            const size_t sb_idx = size_t(n32 * 32u + lane) * size_t(KG) + size_t(kg);
            dst[lane] = uint(as_type<ushort>(scales[sb_idx]))
                | (uint(as_type<ushort>(biases[sb_idx])) << 16u);
            const short2 co = BaseNAXFrag::get_coord();
            const uint kw_base = kg * 16u + (uint(co.x) >> 2u);
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
              const size_t r0 = size_t(n32 * 32u + sub * 16u + uint(co.y)) * size_t(KW);
              const size_t r1 = size_t(n32 * 32u + sub * 16u + uint(co.y) + 8u) * size_t(KW);
              *(device uint4*)(dst + 32u + sub * 128u + lane * 4u) = uint4(
                  w[r0 + kw_base + 0u], w[r1 + kw_base + 0u],
                  w[r0 + kw_base + 4u], w[r1 + kw_base + 4u]);
              *(device uint4*)(dst + 288u + sub * 128u + lane * 4u) = uint4(
                  w[r0 + kw_base + 8u], w[r1 + kw_base + 8u],
                  w[r0 + kw_base + 12u], w[r1 + kw_base + 12u]);
            }
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    private static let directPanelW8Source = """
            using Frag = typename BaseNAXFrag::template dtype_frag_t<T>;
            constexpr int BM = SM * SG;
            constexpr uint KG = uint(K) / 64u;
            uint gx = threadgroup_position_in_grid.x, gy = threadgroup_position_in_grid.y;
            if constexpr (BAND > 0) {
              const uint nx = threadgroups_per_grid.x, ny = threadgroups_per_grid.y;
              const uint idx = gy * nx + gx;
              const uint first = idx / (uint(BAND) * ny) * uint(BAND);
              const uint width = min(uint(BAND), nx - first);
              const uint rem = idx - first * ny;
              gx = first + rem % width;
              gy = rem / width;
            }
            const uint m0 = gy * uint(BM) + simdgroup_index_in_threadgroup * uint(SM);
            const uint n0 = gx * SN;
            const uint lane = thread_index_in_simdgroup;
            const short2 co = BaseNAXFrag::get_coord();
            const ushort l_r0 = ushort(co.y), l_r1 = ushort(co.y + 8);
            const ushort l_r2 = ushort(co.y + 16), l_r3 = ushort(co.y + 24);
            NAXTile<float, SM / 16, SN / 16> tile;
            tile.clear();
            #pragma clang loop unroll(disable)
            for (uint kg = 0u; kg < KG; ++kg) {
              const uint k_base = kg * 64u;
              uint4 sb_pk[SN / 32];
              uint4 w01_a[SN / 32], w01_b[SN / 32];
              #pragma clang loop unroll(full)
              for (int p = 0; p < SN / 32; ++p) {
                const uint n32 = (n0 >> 5u) + uint(p);
                const device uint32_t* gp = panels + (size_t(n32) * size_t(KG) + size_t(kg)) * 544u;
                const uint sb_raw = gp[lane];
                sb_pk[p] = uint4(
                    simd_shuffle(sb_raw, l_r0), simd_shuffle(sb_raw, l_r1),
                    simd_shuffle(sb_raw, l_r2), simd_shuffle(sb_raw, l_r3));
                w01_a[p] = *(const device uint4*)(gp + 32u + lane * 4u);
                w01_b[p] = *(const device uint4*)(gp + 160u + lane * 4u);
              }
              #pragma clang loop unroll(full)
              for (int kh = 0; kh < 2; ++kh) {
                if (kh == 1) {
                  #pragma clang loop unroll(full)
                  for (int p = 0; p < SN / 32; ++p) {
                    const uint n32 = (n0 >> 5u) + uint(p);
                    const device uint32_t* gp = panels + (size_t(n32) * size_t(KG) + size_t(kg)) * 544u;
                    w01_a[p] = *(const device uint4*)(gp + 288u + lane * 4u);
                    w01_b[p] = *(const device uint4*)(gp + 416u + lane * 4u);
                  }
                }
                #pragma clang loop unroll(full)
                for (int s = 0; s < 2; ++s) {
                  const uint off = k_base + uint(kh * 32 + s * 16);
                  Frag a[SM / 16];
                  #pragma clang loop unroll(full)
                  for (int i = 0; i < SM / 16; ++i) {
                    #pragma clang loop unroll(full)
                    for (int v = 0; v < 2; ++v) {
                      const size_t base = size_t(m0 + uint(i) * 16u + uint(co.y) + uint(v) * 8u) * size_t(K) + off + uint(co.x);
                      const vec<T, 4> av = *(const device vec<T, 4>*)(x+base);
                      for (int t = 0; t < 4; ++t) a[i][4 * v + t] = av[t];
                    }
                  }
                  #pragma clang loop unroll(full)
                  for (int p = 0; p < SN / 32; ++p) {
                    Frag b[2];
                    const ushort2 u0 = as_type<ushort2>(sb_pk[p].x), u1 = as_type<ushort2>(sb_pk[p].y);
                    const ushort2 u2 = as_type<ushort2>(sb_pk[p].z), u3 = as_type<ushort2>(sb_pk[p].w);
                    const float s0 = float(as_type<T>(u0.x)), b0 = float(as_type<T>(u0.y));
                    const float s1 = float(as_type<T>(u1.x)), b1 = float(as_type<T>(u1.y));
                    const float s2 = float(as_type<T>(u2.x)), b2 = float(as_type<T>(u2.y));
                    const float s3 = float(as_type<T>(u3.x)), b3 = float(as_type<T>(u3.y));
                    const uint2 r0 = (s == 0) ? w01_a[p].xy : w01_a[p].zw;
                    const uint2 r1 = (s == 0) ? w01_b[p].xy : w01_b[p].zw;
                    const uchar4 q0 = as_type<uchar4>(r0.x), q1 = as_type<uchar4>(r0.y);
                    const uchar4 q2 = as_type<uchar4>(r1.x), q3 = as_type<uchar4>(r1.y);
                    b[0][0] = T(s0 * float(q0.x) + b0); b[0][1] = T(s0 * float(q0.y) + b0);
                    b[0][2] = T(s0 * float(q0.z) + b0); b[0][3] = T(s0 * float(q0.w) + b0);
                    b[0][4] = T(s1 * float(q1.x) + b1); b[0][5] = T(s1 * float(q1.y) + b1);
                    b[0][6] = T(s1 * float(q1.z) + b1); b[0][7] = T(s1 * float(q1.w) + b1);
                    b[1][0] = T(s2 * float(q2.x) + b2); b[1][1] = T(s2 * float(q2.y) + b2);
                    b[1][2] = T(s2 * float(q2.z) + b2); b[1][3] = T(s2 * float(q2.w) + b2);
                    b[1][4] = T(s3 * float(q3.x) + b3); b[1][5] = T(s3 * float(q3.y) + b3);
                    b[1][6] = T(s3 * float(q3.z) + b3); b[1][7] = T(s3 * float(q3.w) + b3);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < SM / 16; ++i) {
                      BaseNAXFrag::mma(
                          tile.frag_at(i, p * 2), tile.frag_at(i, p * 2 + 1), a[i],
                          metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
                    }
                  }
                }
              }
            }
            tile.store(y+m0*N+n0,N);
            """

    private static let directPanelW8 = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_panel_w8", inputNames: ["x", "panels"], outputNames: ["y"],
        source: directPanelW8Source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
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
