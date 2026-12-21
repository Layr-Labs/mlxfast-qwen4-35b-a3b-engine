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
    private typealias KVIBank = (
        attn: Qwen4ExpAttention,
        kPtr: UnsafeMutableRawPointer?, vPtr: UnsafeMutableRawPointer?, iPtr: UnsafeMutableRawPointer?,
        packed: MLXArray, panel: Panel
    )
    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: Bank] = [:]
    nonisolated(unsafe) private static var kviTable: [ObjectIdentifier: KVIBank] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static let qsaKVIMode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_QSA_KVI_RESIDENT"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    private static let qsaKVIEnabled = !["0", "false", "off", "no"].contains(qsaKVIMode)
    private static let qsaKVIForced = qsaKVIMode == "force"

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

    /// Joined 1-launch resident BF16 NAX projection for QSA `kProj (512) + vProj (512) + indexKey (128)`
    /// on 512/256-row prefill chunks. Returns 3 contiguous `[1, rows, 512/512/128]` arrays, or nil.
    static func applyQSAKVI(_ attn: Qwen4ExpAttention, _ x: MLXArray) -> [MLXArray]? {
        guard x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048,
            parts.contains(x.dim(1)),
            let e = lock.withLock({ kviTable[ObjectIdentifier(attn)] }),
            let kQ = attn.kProj as? QuantizedLinear, kQ.weight.ctx.ctx == e.kPtr,
            let vQ = attn.vProj as? QuantizedLinear, vQ.weight.ctx.ctx == e.vPtr,
            let iQ = attn.indexer.denseKeyOnlyLinear() as? QuantizedLinear, iQ.weight.ctx.ctx == e.iPtr
        else { return nil }
        let rows = x.dim(1)
        let out = projectQSAKVI(e.panel, x.reshaped([rows, 2048]), e.packed)
        guard out.count == 3 else { return nil }
        return [
            out[0].reshaped([1, rows, 512]),
            out[1].reshaped([1, rows, 512]),
            out[2].reshaped([1, rows, 128]),
        ]
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock,
        expanded: MLXArray? = nil, panel: Panel? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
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
        lock.withLock {
            table = next
            kviTable = [:]
        }
        prepareQSAKVI(attention)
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
                table[id] = (kind, bank.bank, bank.variant, checked, picked)
            }
        }
    }

    private static func projectQSAKVI(_ panel: Panel, _ x: MLXArray, _ w: MLXArray) -> [MLXArray] {
        let m = x.dim(0), bm = panel.rows
        return directPanel3(
            [x, w], template: [
                ("T", x.dtype), ("K", 2048),
                ("SM", panel.sm), ("SN", panel.sn), ("SG", panel.sg), ("BAND", panel.band),
            ], grid: (32 * panel.sg * (1152 / panel.sn), m / bm, 1),
            threadGroup: (32 * panel.sg, 1, 1),
            outputShapes: [[m, 512], [m, 512], [m, 128]],
            outputDTypes: [x.dtype, x.dtype, x.dtype])
    }

    private static func prepareQSAKVI(_ attention: [Qwen4ExpAttention]) {
        guard qsaKVIEnabled, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_RESIDENT"),
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DENSE_PANEL"),
            Qwen4ExpHCPrefillNax.available, !attention.isEmpty
        else { return }
        let totalBytes = 1152 * 2048 * 2 * attention.count
        guard Memory.activeMemory + totalBytes + (16 << 30)
            < min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        else { return }
        struct LayerSpec {
            let attn: Qwen4ExpAttention
            let kLin, vLin, iLin: Linear
            let kQ, vQ, iQ: QuantizedLinear
            let kB, vB, iB: MLXArray
        }
        var specs = [LayerSpec]()
        for attn in attention {
            guard let iLin = attn.indexer.denseKeyOnlyLinear(),
                let kQ = Qwen4ExpGDNHalfOut.supports(attn.kProj),
                let vQ = Qwen4ExpGDNHalfOut.supports(attn.vProj),
                let iQ = Qwen4ExpGDNHalfOut.supports(iLin),
                kQ.weight.shape == [512, 512], vQ.weight.shape == [512, 512], iQ.weight.shape == [128, 512],
                kQ.scales.dtype == .bfloat16, vQ.scales.dtype == .bfloat16, iQ.scales.dtype == .bfloat16,
                let kb = kQ.biases, let vb = vQ.biases, let ib = iQ.biases,
                kb.dtype == .bfloat16, vb.dtype == .bfloat16, ib.dtype == .bfloat16
            else { return }
            specs.append(LayerSpec(
                attn: attn, kLin: attn.kProj, vLin: attn.vProj, iLin: iLin,
                kQ: kQ, vQ: vQ, iQ: iQ, kB: kb, vB: vb, iB: ib))
        }
        guard specs.count == attention.count else { return }
        let packedList: [MLXArray]? = try? withError { fault -> [MLXArray]? in
            var out = [MLXArray]()
            out.reserveCapacity(specs.count)
            for s in specs {
                guard let ke = expandBytes([s.kQ.weight, s.kQ.scales, s.kB], template: [("T", DType.bfloat16)],
                    grid: (512 * 2048 / 4, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[512, 2048]], outputDTypes: [.bfloat16]).first,
                    let ve = expandBytes([s.vQ.weight, s.vQ.scales, s.vB], template: [("T", DType.bfloat16)],
                    grid: (512 * 2048 / 4, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[512, 2048]], outputDTypes: [.bfloat16]).first,
                    let ie = expandBytes([s.iQ.weight, s.iQ.scales, s.iB], template: [("T", DType.bfloat16)],
                    grid: (128 * 2048 / 4, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[128, 2048]], outputDTypes: [.bfloat16]).first
                else { return nil }
                let joined = concatenated([ke, ve, ie], axis: 0)
                let p = contiguous(
                    joined.reshaped([1152 / 16, 2, 2, 4, 2048 / 16, 2, 2, 4])
                        .transposed(0, 4, 2, 5, 3, 6, 1, 7)
                ).reshaped(1152, 2048)
                try checkedEval(p)
                try fault.check()
                out.append(p)
            }
            return out
        }
        guard let packed = packedList, packed.count == specs.count else { return }
        let xs: [MLXArray] = (0 ..< specs.count).map { (i: Int) -> MLXArray in
            let scale: Float = (i % 2 == 0) ? 1.0 : 24.0
            let key = MLXRandom.key(UInt64(8700 + i))
            let raw: MLXArray = MLXRandom.normal([512, 2048], key: key)
            let scaled: MLXArray = raw * scale
            return scaled.asType(.bfloat16)
        }
        var refs512 = [[MLXArray]](), refs256 = [[MLXArray]]()
        let refsOK: Bool = (try? withError { fault -> Bool in
            try checkedEval(xs)
            for i in specs.indices {
                let s = specs[i], x5 = xs[i].reshaped([1, 512, 2048]), x2 = xs[i][..<256].reshaped([1, 256, 2048])
                let r5 = [
                    Qwen4ExpAffineQMM.apply(s.kLin, x5).reshaped([512, 512]),
                    Qwen4ExpAffineQMM.apply(s.vLin, x5).reshaped([512, 512]),
                    Qwen4ExpAffineQMM.apply(s.iLin, x5).reshaped([512, 128]),
                ]
                let r2 = [
                    Qwen4ExpAffineQMM.apply(s.kLin, x2).reshaped([256, 512]),
                    Qwen4ExpAffineQMM.apply(s.vLin, x2).reshaped([256, 512]),
                    Qwen4ExpAffineQMM.apply(s.iLin, x2).reshaped([256, 128]),
                ]
                try checkedEval(r5 + r2)
                try fault.check()
                refs512.append(r5)
                refs256.append(r2)
            }
            return true
        }) ?? false
        guard refsOK, refs512.count == specs.count else { return }
        let candidates = Panel.allCases.filter {
            (!($0.isExtended) || panelBandEnabled) && 1152 % $0.sn == 0 && 256 % $0.rows == 0
        }
        var best: Panel?
        var bestLimit = 0.985
        for panel in candidates {
            let ratio: Double? = try? withError { fault -> Double? in
                for i in specs.indices {
                    let g5 = projectQSAKVI(panel, xs[i], packed[i])
                    let g2 = projectQSAKVI(panel, xs[i][..<256], packed[i])
                    guard g5.count == 3, g2.count == 3 else { return nil }
                    try fault.check()
                    guard try Qwen4ExpGDNPrefill.sameBits(g5 + g2, refs512[i] + refs256[i]) else { return nil }
                }
                if qsaKVIForced { return 0.90 }
                let race = try Qwen4ExpHCPrefillNax.coldRace(
                    pairs: 10, warmup: 2, cutoff: bestLimit
                ) { alt in
                    var outs = [MLXArray]()
                    outs.reserveCapacity(specs.count * 3)
                    for i in specs.indices {
                        if alt {
                            outs.append(contentsOf: projectQSAKVI(panel, xs[i], packed[i]))
                        } else {
                            let s = specs[i], x3 = xs[i].reshaped([1, 512, 2048])
                            outs.append(Qwen4ExpAffineQMM.apply(s.kLin, x3))
                            outs.append(Qwen4ExpAffineQMM.apply(s.vLin, x3))
                            outs.append(Qwen4ExpAffineQMM.apply(s.iLin, x3))
                        }
                    }
                    return outs
                }
                try fault.check()
                return race.won ? race.ratio : nil
            }
            if let ratio, ratio < bestLimit {
                best = panel
                bestLimit = ratio
                if qsaKVIForced { break }
            }
        }
        if let best {
            var nextKVI = [ObjectIdentifier: KVIBank]()
            for i in specs.indices {
                let s = specs[i]
                nextKVI[ObjectIdentifier(s.attn)] = (
                    s.attn, s.kQ.weight.ctx.ctx, s.vQ.weight.ctx.ctx, s.iQ.weight.ctx.ctx,
                    packed[i], best)
            }
            lock.withLock { kviTable = nextKVI }
            let rStr = String(format: "%.4f", bestLimit)
            FileHandle.standardError.write(
                Data("[qwen4-prefill-qsa-kvi] \(specs.count)L joined 1152 resident BF16 panel=\(best) ratio=\(rStr) (ON)\n".utf8))
        } else {
            FileHandle.standardError.write(
                Data("[qwen4-prefill-qsa-kvi] kept 3-launch Q8\n".utf8))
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
        source: directPanelSource,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    private static let directPanel3 = MLXFast.metalKernel(
        name: "qwen4_prompt_dense_panel3", inputNames: ["x", "w"], outputNames: ["yk", "yv", "yi"],
        source: directPanelSource.replacingOccurrences(
            of: "tile.store(y+m0*N+n0,N);",
            with: "if (n0 < 512u) { tile.store(yk+m0*512u+n0,512); } else if (n0 < 1024u) { tile.store(yv+m0*512u+(n0-512u),512); } else { tile.store(yi+m0*128u+(n0-1024u),128); }"),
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
