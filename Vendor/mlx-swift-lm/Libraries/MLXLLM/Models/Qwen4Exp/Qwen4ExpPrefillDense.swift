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
    static let bandExplicit: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw != nil && !raw!.isEmpty
    }()
    static let tailEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_TAIL")
    static let bandRaceEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PREFILL_DENSE_BAND_RACE")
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

    private struct Entry {
        let kind: Kind
        let bank: QuantizedLinear
        let variant: Variant
        let band: Int
        let minTailRows: Int
        let expanded: MLXArray?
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
        let fullOrPart = rows == 512 || (e.kind == .gdnIn && parts.contains(rows))
        let okTail = rows >= e.minTailRows && rows < 512
        guard fullOrPart || okTail else { return nil }
        return run(
            e.kind, e.bank, x.reshaped([rows, e.kind.k]), variant: e.variant,
            bandVal: e.band, expanded: fullOrPart ? e.expanded : nil
        ).reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, variant: e.variant, bandVal: e.band, expanded: e.expanded)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock,
        bandVal: Int = band, expanded: MLXArray? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
        if let expanded {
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
                    ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", bandVal),
                    ("DB", variant == .bcf16k),
                ],
                grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])[0]
        }
        return kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", bandVal),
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
        var byKind = [Kind: [(Linear, QuantizedLinear)]]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            byKind[kind, default: []].append((linear, q))
        }
        var chosenMeta = [Kind: String]()
        for kind in Kind.allCases {
            guard let list = byKind[kind], !list.isEmpty else { continue }
            let picked = selectVariant(kind: kind, banks: list)
            let bestBand = selectBand(kind: kind, banks: list, variant: picked)
            let minTail = detectMinTailRows(
                kind: kind, banks: list, variant: picked, bandVal: bestBand)
            chosenMeta[kind] = "\(picked.label)/b\(bestBand)/t\(minTail)"
            for (linear, q) in list {
                if verify(kind, linear, q, variant: picked, bandVal: bestBand) {
                    let expanded = predecode(kind, q, linear: linear)
                    next[ObjectIdentifier(linear)] = Entry(
                        kind: kind, bank: q, variant: picked, band: bestBand,
                        minTailRows: minTail, expanded: expanded)
                    same[kind, default: 0] += 1
                } else if picked != .stock,
                    verify(kind, linear, q, variant: .stock, bandVal: band)
                {
                    let expanded = predecode(kind, q, linear: linear)
                    next[ObjectIdentifier(linear)] = Entry(
                        kind: kind, bank: q, variant: .stock, band: band,
                        minTailRows: 513, expanded: expanded)
                    same[kind, default: 0] += 1
                } else {
                    different[kind, default: 0] += 1
                }
            }
        }
        lock.withLock { table = next }
        let cached = next.values.filter { $0.expanded != nil }.count
        FileHandle.standardError.write(Data("[qwen4-prefill-dense] resident BF16 \(cached)/\(next.count)\n".utf8))
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            let v = chosenMeta[kind] ?? "-"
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

    private static func selectBand(
        kind: Kind, banks: [(Linear, QuantizedLinear)], variant: Variant
    ) -> Int {
        guard bandRaceEnabled, !bandExplicit, let first = banks.first else { return band }
        let raceCount = min(banks.count, kind.k * kind.n >= 16_000_000 ? 3 : 6)
        let raceBanks = (0 ..< raceCount).map { banks[$0 * banks.count / raceCount].1 }
        let x512 = MLXRandom.normal(
            [512, kind.k], key: MLXRandom.key(UInt64(8450 + kind.rawValue))
        ).asType(.bfloat16)
        eval(x512)
        var cur = band
        for cand in [1, 4, 8] where cand != cur {
            guard verify(kind, first.0, first.1, variant: variant, bandVal: cand) else { continue }
            let outcome = try? withError { error -> (Bool, Double) in
                let r = try Qwen4ExpHCPrefillNax.coldRace(
                    pairs: 10, warmup: 2, cutoff: 0.985
                ) { alt in
                    let b = alt ? cand : cur
                    return raceBanks.map { run(kind, $0, x512, variant: variant, bandVal: b) }
                }
                try error.check()
                return r
            }
            if let (won, ratio) = outcome {
                let msg = String(
                    format: "[qwen4-prefill-dense-band] %@ b%d vs b%d: ratio=%.4f\n",
                    kind.name, cand, cur, ratio)
                FileHandle.standardError.write(Data(msg.utf8))
                if won { cur = cand }
            }
        }
        return cur
    }

    private static func detectMinTailRows(
        kind: Kind, banks: [(Linear, QuantizedLinear)], variant: Variant, bandVal: Int
    ) -> Int {
        guard tailEnabled, let first = banks.first, let last = banks.last else { return 513 }
        let checkBanks = first.1 === last.1 ? [first] : [first, last]
        func tailMatches(_ rowsList: [Int]) -> Bool {
            (try? withError { error -> Bool in
                var want = [MLXArray](), got = [MLXArray]()
                for (bi, pair) in checkBanks.enumerated() {
                    let flat = MLXRandom.normal(
                        [512, kind.k], key: MLXRandom.key(UInt64(8600 + kind.rawValue * 8 + bi))
                    ).asType(.bfloat16)
                    for r in rowsList {
                        let sub = contiguous(flat[..<r])
                        want.append(
                            Qwen4ExpAffineQMM.apply(pair.0, sub.reshaped([1, r, kind.k]))
                                .reshaped([r, kind.n]))
                        got.append(run(kind, pair.1, sub, variant: variant, bandVal: bandVal))
                    }
                }
                try error.check()
                return try Qwen4ExpGDNPrefill.sameBits(got, want)
            }) ?? false
        }
        guard tailMatches([377, 275]) else { return 513 }
        guard tailMatches([193, 129]) else { return 257 }
        return tailMatches([97, 65]) ? 65 : 129
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, variant: Variant = .stock,
        bandVal: Int = band, expanded: MLXArray? = nil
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
                    run(kind, q, flat, variant: variant, bandVal: bandVal, expanded: expanded),
                    concatenated(
                        [
                            run(kind, q, flat[..<h], variant: variant, bandVal: bandVal, expanded: expanded),
                            run(kind, q, flat[h...], variant: variant, bandVal: bandVal, expanded: expanded),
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
