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

    enum Variant: Int { case stock18k = 0, bcf16k = 1, bcf8k = 2 }
    private enum Mode16K { case off, race, force16k, force8k }
    private static let mode16k: Mode16K = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_16K"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" || raw == "16k" { return .force16k }
        if raw == "8k" { return .force8k }
        return ["0", "false", "off", "no"].contains(raw ?? "") ? .off : .race
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table:
        [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, variant: Variant)] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear, variant: Variant)? {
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
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), variant: e.variant)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, variant: e.variant)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock18k
    ) -> MLXArray {
        let rows = x.dim(0)
        let kObj = variant == .bcf16k ? bcf16kKernel : (variant == .bcf8k ? bcf8kKernel : kernel)
        return kObj(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
            ],
            grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    private static func variantName(_ v: Variant) -> String {
        v == .bcf16k ? "16k" : (v == .bcf8k ? "8k" : "18k")
    }

    // MARK: Load

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var byKind: [Kind: [(Linear, QuantizedLinear)]] = [:]
        var counts: [Kind: Int] = [:]
        func addJob(_ kind: Kind, _ linear: Linear) {
            counts[kind, default: 0] += 1
            guard let q = Qwen4ExpGDNHalfOut.supports(linear),
                q.weight.dim(0) == kind.n, q.weight.dim(1) * 4 == kind.k
            else { return }
            byKind[kind, default: []].append((linear, q))
        }
        for layer in gdn {
            capturing = true; captured = []
            _ = layer.projectInputs(MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { addJob(.gdnIn, captured[0]) }
            addJob(.gdnOut, layer.outProj)
        }
        captured = []
        for attn in attention { addJob(.qsaQ, attn.qProj); addJob(.qsaO, attn.oProj) }

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, variant: Variant)]()
        var notes = [String]()
        for kind in Kind.allCases {
            let items = byKind[kind] ?? []
            let total = counts[kind] ?? 0
            let defaultOn = kinds.contains(kind.name)
            guard !items.isEmpty, defaultOn || mode16k != .off else {
                notes.append("\(kind.name) 0 of \(total)"); continue
            }
            var chosen: Variant? = defaultOn ? .stock18k : nil
            var raceNote = ""
            if mode16k != .off {
                let cands: [Variant] =
                    mode16k == .force16k ? [.bcf16k] : (mode16k == .force8k ? [.bcf8k] : [.bcf16k, .bcf8k])
                var okCands = [Variant]()
                for cand in cands {
                    let firstOK = verify(kind, items[0].0, items[0].1, variant: cand)
                    let lastOK = items.count == 1 || verify(kind, items[items.count - 1].0, items[items.count - 1].1, variant: cand)
                    if firstOK && lastOK { okCands.append(cand) }
                }
                if mode16k == .force16k || mode16k == .force8k {
                    if let first = okCands.first { chosen = first; raceNote = "[\(variantName(first))=forced]" }
                } else if !okCands.isEmpty {
                    let maxCold = kind == .gdnOut ? 16 : 10
                    let step = max(1, items.count / maxCold)
                    var cold = [(Linear, QuantizedLinear)]()
                    var idx = 0
                    while idx < items.count && cold.count < maxCold { cold.append(items[idx]); idx += step }
                    let probeRows = kind == .gdnOut ? 256 : 512
                    let px = (MLXRandom.normal([probeRows, kind.k], key: MLXRandom.key(UInt64(8350 + kind.rawValue))) * Float(1.0)).asType(.bfloat16)
                    let px3 = px.reshaped([1, probeRows, kind.k])
                    let _ = try? checkedEval(px, px3)
                    var rparts = [String]()
                    for cand in okCands {
                        let baseVar = chosen
                        let res = try? withError { err -> (won: Bool, ratio: Double) in
                            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                                var outs = [MLXArray](); outs.reserveCapacity(cold.count * (kind == .gdnOut ? 2 : 1))
                                for (lin, q) in cold {
                                    if alt {
                                        outs.append(run(kind, q, px, variant: cand))
                                        if kind == .gdnOut { outs.append(run(kind, q, px, variant: cand)) }
                                    } else if let bv = baseVar {
                                        outs.append(run(kind, q, px, variant: bv))
                                        if kind == .gdnOut { outs.append(run(kind, q, px, variant: bv)) }
                                    } else if kind == .gdnOut {
                                        outs.append(Qwen4ExpGDNHalfOut.launch(px, q))
                                        outs.append(Qwen4ExpGDNHalfOut.launch(px, q))
                                    } else {
                                        outs.append(Qwen4ExpAffineQMM.apply(lin, px3).reshaped([probeRows, kind.n]))
                                    }
                                }
                                try err.check(); return outs
                            }
                            try err.check(); return r
                        }
                        if let res {
                            rparts.append(String(format: "%@=%.4f", variantName(cand), res.ratio))
                            if res.won { chosen = cand }
                        }
                    }
                    if !rparts.isEmpty { raceNote = "[\(rparts.joined(separator: ","))]" }
                }
            }
            guard let activeVar = chosen else {
                notes.append("\(kind.name) 0 of \(total)\(raceNote)"); continue
            }
            var okCount = 0, badCount = 0
            for (lin, q) in items {
                if verify(kind, lin, q, variant: activeVar) {
                    next[ObjectIdentifier(lin)] = (kind, q, activeVar); okCount += 1
                } else { badCount += 1 }
            }
            let badStr = badCount > 0 ? " (\(badCount) DIFFERENT)" : ""
            notes.append("\(kind.name)(\(variantName(activeVar))) \(okCount) of \(total)\(raceNote)\(badStr)")
        }
        lock.withLock { table = next }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(("[qwen4-prefill-dense] band \(band): " + notes.joined(separator: ", ") + String(format: "; %.0f ms\n", ms)).utf8))
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, variant: Variant = .stock18k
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
                    run(kind, q, flat, variant: variant),
                    concatenated(
                        [run(kind, q, flat[..<h], variant: variant), run(kind, q, flat[h...], variant: variant)],
                        axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    /// 94-GPR 0-spill 16,384 B (`2 TGs/core`) double-buffered `r4_xor` BCF 8-bit dense NAX kernel.
    private static let bcf16kKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_bcf16k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * 64];
            qwen4_pd_bcf_impl<T, K, N, BAND, true>(
                w, scales, biases, x, y, Ws, int(x_shape[0]),
                threadgroup_position_in_grid, threadgroups_per_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n" + bcfHeader + "\n",
        ensureRowContiguous: true)

    /// 96-GPR 0-spill 8,192 B (`4 TGs/core`) single-buffered `r4_xor` BCF 8-bit dense NAX kernel.
    private static let bcf8kKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_bcf8k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[64 * 64];
            qwen4_pd_bcf_impl<T, K, N, BAND, false>(
                w, scales, biases, x, y, Ws, int(x_shape[0]),
                threadgroup_position_in_grid, threadgroups_per_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n" + bcfHeader + "\n",
        ensureRowContiguous: true)

    private static let bcfHeader = #"""
template <typename T, int K, int N, int BAND, bool DB>
METAL_FUNC void qwen4_pd_bcf_impl(
    const device uint32_t* w, const device T* scales, const device T* biases,
    const device T* x, device T* y, threadgroup T* Ws, const int M,
    uint3 tid, uint3 grid_dims, uint sgid, uint lane) {
  constexpr int BM = 64, BN = 64, BK = 64, SM = 16, K_it = K / BK;
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
  const uint gx = grid_dims.x, gy = grid_dims.y, idx = tid.y * gx + tid.x;
  const uint first = idx / (uint(BAND) * gy) * uint(BAND), width = min(uint(BAND), gx - first), jj = idx - first * gy;
  tid.x = first + jj % width; tid.y = jj / width;
  const uint t_idx = sgid * 32u + lane, bi = t_idx >> 1, bj = (t_idx & 1u) * 32u, xoff_s = (bi & 3u) << 4;
  const int y_row = int(tid.y) * BM, y_col = int(tid.x) * BN;
  const size_t wrow = size_t(y_col + int(bi));
  const device uint32_t* wsrc = w + wrow * size_t(K / 4) + (bj >> 2);
  const device T* sc_src = scales + wrow * size_t(K / 64), *bi_src = biases + wrow * size_t(K / 64);
  auto fetch_w = [&](int kb, thread uint4& r0, thread uint4& r1, thread float& sf, thread float& bf) {
    const device packed_uint4* p4 = (const device packed_uint4*)(wsrc + kb * 16);
    r0 = uint4(p4[0]); r1 = uint4(p4[1]); sf = float(sc_src[kb]); bf = float(bi_src[kb]);
  };
  auto store_w = [&](threadgroup T* dst_base, uint4 r0, uint4 r1, float sf, float bf) {
    threadgroup T* row_p = dst_base + bi * 64u;
    uint words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) {
      const uint col = bj + uint(c) * 8u, w0 = words[c * 2], w1 = words[c * 2 + 1];
      vec<T, 8> v;
      v[0] = T(sf * float(w0 & 0xffu) + bf); v[1] = T(sf * float((w0 >> 8) & 0xffu) + bf);
      v[2] = T(sf * float((w0 >> 16) & 0xffu) + bf); v[3] = T(sf * float((w0 >> 24) & 0xffu) + bf);
      v[4] = T(sf * float(w1 & 0xffu) + bf); v[5] = T(sf * float((w1 >> 8) & 0xffu) + bf);
      v[6] = T(sf * float((w1 >> 16) & 0xffu) + bf); v[7] = T(sf * float((w1 >> 24) & 0xffu) + bf);
      *(threadgroup vec<T, 8>*)(row_p + (col ^ xoff_s)) = v;
    }
  };
  const int tile_rows = min(BM, M - y_row), sm = SM * int(sgid), rows = min(SM, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* x0 = x + int64_t(y_row + min(sm + int(sc.y), tile_rows - 1)) * int64_t(K) + sc.x;
  const device T* x1 = x + int64_t(y_row + min(sm + int(sc.y) + 8, tile_rows - 1)) * int64_t(K) + sc.x;
  const uint xoff_l = (uint(sc.y) & 3u) << 4;
  NAXTile<float, 1, 4> D; D.clear();
  uint4 r0, r1; float sf, bf;
  fetch_w(0, r0, r1, sf, bf); store_w(Ws, r0, r1, sf, bf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more) fetch_w(kb + 1, r0, r1, sf, bf);
    if (rows > 0) {
      const threadgroup T* ws = Ws + (DB ? (kb & 1) * 4096 : 0) + int(sc.y) * 64;
      STEEL_PRAGMA_NO_UNROLL for (short s = 0; s < 4; s++) {
        const uint kcol = (uint(s) * 16u + uint(sc.x)) ^ xoff_l;
        const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0 + kb * 64 + s * 16);
        const vec<T, 4> a1 = *(const device vec<T, 4>*)(x1 + kb * 64 + s * 16);
        frag_t a;
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { a[c] = a0[c]; a[4 + c] = a1[c]; }
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; j++) {
          const threadgroup T* p0 = ws + j * 32 * 64 + kcol;
          const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0);
          const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p0 + 8 * 64);
          const vec<T, 4> v0 = *(const threadgroup vec<T, 4>*)(p0 + 16 * 64);
          const vec<T, 4> v1 = *(const threadgroup vec<T, 4>*)(p0 + 24 * 64);
          frag_t b0, b1;
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { b0[c] = u0[c]; b0[4 + c] = u1[c]; b1[c] = v0[c]; b1[4 + c] = v1[c]; }
          BaseNAXFrag::mma(D.frag_at(0, j * 2), D.frag_at(0, j * 2 + 1), a,
              metal::bool_constant<false>{}, b0, b1, metal::bool_constant<true>{});
        }
      }
    }
    if (more) {
      if constexpr (!DB) threadgroup_barrier(mem_flags::mem_threadgroup);
      store_w(Ws + (DB ? ((kb + 1) & 1) * 4096 : 0), r0, r1, sf, bf);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (rows <= 0) return;
  device T* yb = y + int64_t(y_row + sm) * int64_t(N) + y_col;
  if (rows == SM) D.store(yb, N); else D.store_safe(yb, N, short2(BN, rows));
}
"""#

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
