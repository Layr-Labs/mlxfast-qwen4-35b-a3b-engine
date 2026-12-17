// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Two opt-in switches for the dense 8-bit projections of the prompt pass
/// (both OFF unless set to 1/true/on/yes; unset leaves every launch as it is):
///
/// - `DARKBLOOM_QWEN4_PREFILL_BLOCK128=1`: MLX's own staged kernel
///   (`qmm_t_nax_staged_impl`, the text of `Qwen4ExpGDNHalfOut`) with BM 128
///   instead of 64: 8 SIMD groups of 16 rows. Every SIMD group runs the same
///   loop as before, so every output element is the same chain.
/// - `DARKBLOOM_QWEN4_PREFILL_BF16` (on; `=0` turns it off): the same loop with the weight tile
///   copied from an expanded bf16 copy of the bank, made at load by the stock
///   loader's own dequantize (`T(s * q + b)`, rounded to bf16 as the stock tile
///   stores it). With BLOCK128 also on, the copy is read at BM 128.
///
/// Banks (each also has `DARKBLOOM_QWEN4_PREFILL_BANK_<NAME>=0` to leave it
/// out): GDN_IN (fused in-projection, 2048 -> 12352), GDN_OUT (4096 -> 2048),
/// QSA_Q (2048 -> 8192), QSA_O (4096 -> 2048). Rows served: GDN_IN 256 and
/// 512 (the window and its halves), GDN_OUT 512 through
/// `Qwen4ExpAffineQMM.apply` and 256/512 through `Qwen4ExpGDNHalfOut.launch`,
/// QSA_Q and QSA_O 512. Any other row count (decode, verify windows, tails,
/// the 256-row split-K shape of MLX) takes today's path.
///
/// Load: `preparePrefillDenseBanks` captures the fused in-projections, builds
/// the copies, then for every bank compares the kernel against today's path on
/// full-size inputs (random activations at two scales, 512 rows and two 256-row
/// halves, plus one-hot activations that read every weight column back through
/// the matrix unit) and keeps the bank only if every bit is equal; the plain
/// route falls back to BLOCK128 (if on) and then to today's path, per bank.
/// Decode reads the quantized banks only; nothing is freed.
enum Qwen4ExpPrefillDense {
    static let block128Flag = "DARKBLOOM_QWEN4_PREFILL_BLOCK128"
    static let bf16Flag = "DARKBLOOM_QWEN4_PREFILL_BF16"

    static func flag(
        _ key: String, default fallback: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        return fallback
    }

    static let wantBlock128: Bool = flag(block128Flag)
    static let wantBF16: Bool = flag(bf16Flag, default: true)
    /// False unless a switch is set: the only cost of the hooks when off.
    static let active: Bool = wantBlock128 || wantBF16

    enum Kind: Int, CaseIterable {
        case gdnIn, gdnOut, qsaQ, qsaO

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o"][rawValue] }
        var switchName: String { "DARKBLOOM_QWEN4_PREFILL_BANK_" + name.uppercased() }
        var k: Int { [2048, 4096, 2048, 4096][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048][rawValue] }
        /// Row counts served through `Qwen4ExpAffineQMM.apply`. GDN_OUT at 256
        /// rows would be MLX's split-K there (other bits): only `launch` takes it.
        var applyRows: [Int] { self == .gdnIn ? [256, 512] : [512] }
        var launchRows: [Int] { [256, 512] }
        var enabled: Bool { Qwen4ExpPrefillDense.flag(switchName, default: true) }
    }

    enum Mode: String {
        case stock128, plain64, plain128
        var blockM: Int { self == .plain64 ? 64 : 128 }
        var usesCopy: Bool { self != .stock128 }
    }

    struct Entry {
        let kind: Kind
        let bank: QuantizedLinear
        let mode: Mode
        let copy: MLXArray?
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var table: [ObjectIdentifier: Entry] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> Entry? {
        lock.lock()
        defer { lock.unlock() }
        return table[ObjectIdentifier(bank)]
    }

    // MARK: Hooks (called only when `active`)

    /// `Qwen4ExpAffineQMM.apply`'s first line. While `preparePrefillDenseBanks`
    /// captures the fused in-projections it records the bank and returns nil.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        if capturing {
            captured.append(linear)
            return nil
        }
        guard let e = entry(for: linear), x.dtype == .bfloat16, x.ndim == 2 || x.ndim == 3,
            x.ndim == 2 || x.dim(0) == 1, x.dim(-1) == e.kind.k
        else { return nil }
        let rows = x.size / e.kind.k
        guard e.kind.applyRows.contains(rows) else { return nil }
        let y = run(e, x.reshaped([rows, e.kind.k]))
        return y.reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// `Qwen4ExpGDNHalfOut.launch`'s first line: `x` `[rows, 4096]` bf16.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, e.kind.launchRows.contains(x.dim(0))
        else { return nil }
        return run(e, x)
    }

    // MARK: Launch

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    static func run(_ e: Entry, _ x: MLXArray) -> MLXArray {
        let rows = x.dim(0)
        let bm = e.mode.blockM
        let threads = bm / 16 * 32
        let grid = (e.kind.n / 64 * threads, (rows + bm - 1) / bm, 1)
        let template: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("K", e.kind.k), ("N", e.kind.n), ("BM", bm),
        ]
        if let copy = e.copy {
            return plainKernel(
                [x, copy], template: template, grid: grid, threadGroup: (threads, 1, 1),
                outputShapes: [[rows, e.kind.n]], outputDTypes: [x.dtype])[0]
        }
        return stockKernel(
            [x, e.bank.weight, e.bank.scales, e.bank.biases!], template: template, grid: grid,
            threadGroup: (threads, 1, 1), outputShapes: [[rows, e.kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    /// The bf16 copy `[N, K]` of a bank, written by the stock loader's own
    /// fetch/store (the dequantize of the stock tile), one 64 x 64 tile at a time.
    private static func makeCopy(_ bank: QuantizedLinear, kind: Kind) -> MLXArray {
        copyKernel(
            [bank.weight, bank.scales, bank.biases!],
            template: [("T", DType.bfloat16), ("K", kind.k), ("N", kind.n)],
            grid: (kind.n / 64 * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[kind.n, kind.k]], outputDTypes: [.bfloat16])[0]
    }

    // MARK: Load

    /// Called once at load (`preparePrefillDenseBanks`).
    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer; a dummy 512-row call
        // of `projectInputs` reaches `apply` with it. Nothing is evaluated.
        var inBanks: [Linear] = []
        for layer in gdn {
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { inBanks.append(captured[0]) }
        }
        captured = []

        var jobs: [(Kind, Linear)] = inBanks.map { (.gdnIn, $0) }
        jobs += gdn.map { (.gdnOut, $0.outProj) }
        jobs += attention.map { (.qsaQ, $0.qProj) }
        jobs += attention.map { (.qsaO, $0.oProj) }

        var built = [Kind: (banks: Int, same: Int, unsupported: Int, mode: [Mode: Int])]()
        var copyBytes = 0
        var checkNs: UInt64 = 0
        var next = [ObjectIdentifier: Entry]()
        for (kind, linear) in jobs {
            var row = built[kind] ?? (0, 0, 0, [:])
            row.banks += 1
            defer { built[kind] = row }
            guard kind.enabled, let q = Qwen4ExpGDNHalfOut.supports(linear),
                q.weight.dim(0) == kind.n, q.weight.dim(1) * 4 == kind.k
            else {
                row.unsupported += 1
                continue
            }
            var modes: [Mode] = []
            if wantBF16 { modes.append(wantBlock128 ? .plain128 : .plain64) }
            if wantBlock128 { modes.append(.stock128) }
            for mode in modes {
                let copy: MLXArray? = mode.usesCopy ? makeCopy(q, kind: kind) : nil
                let candidate = Entry(kind: kind, bank: q, mode: mode, copy: copy)
                let t0 = DispatchTime.now().uptimeNanoseconds
                let ok = verify(linear, candidate)
                checkNs += DispatchTime.now().uptimeNanoseconds - t0
                if ok {
                    next[ObjectIdentifier(linear)] = candidate
                    row.same += 1
                    row.mode[mode, default: 0] += 1
                    if copy != nil { copyBytes += kind.n * kind.k * 2 }
                    break
                }
            }
        }
        lock.lock()
        table = next
        lock.unlock()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let parts = Kind.allCases.compactMap { kind -> String? in
            guard let r = built[kind] else { return nil }
            let modes = r.mode.map { "\($0.key.rawValue)=\($0.value)" }.sorted().joined(separator: ",")
            return "\(kind.name) \(r.same)/\(r.banks) bit-identical (\(r.unsupported) off or unsupported; \(modes))"
        }
        FileHandle.standardError.write(
            Data(
                (String(
                    format:
                        "[qwen4-prefill-dense] block128=%@ bf16=%@: %@; bf16 copies %.1f MiB resident; load %.0f ms of which checks %.0f ms\n",
                    wantBlock128 ? "on" : "off", wantBF16 ? "on" : "off",
                    parts.joined(separator: "; "), Double(copyBytes) / 1_048_576, ms,
                    Double(checkNs) / 1e6)).utf8))
    }

    /// Today's path against the candidate on full-size inputs, bit for bit.
    private static func verify(_ linear: Linear, _ e: Entry) -> Bool {
        let k = e.kind.k
        return (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            // Random activations at two scales: whole window, and its two halves.
            for seed in 0 ..< 2 {
                let x = (MLXRandom.normal([1, 512, k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = Qwen4ExpAffineQMM.apply(linear, x).reshaped([512, -1])
                let flat = x.reshaped([512, k])
                want += [stock, stock]
                got += [
                    run(e, flat),
                    concatenated([run(e, flat[..<256]), run(e, flat[256...])], axis: 0),
                ]
            }
            // One-hot activations: output column j of row r is the matrix unit's
            // product of weight (j, base + r) with 1, so equal outputs mean equal
            // weight operands. 512 weight columns per probe, all of K in K/512.
            let hot = MLXArray.arange(0, k, dtype: .int32).reshaped([1, k])
            for base in stride(from: 0, to: k, by: 512) {
                let rowsIndex = MLXArray.arange(0, 512, dtype: .int32).reshaped([512, 1])
                    + MLXArray(Int32(base))
                let flat = (rowsIndex .== hot).asType(.bfloat16)
                want.append(Qwen4ExpAffineQMM.apply(linear, flat.reshaped([1, 512, k])).reshaped([512, -1]))
                got.append(run(e, flat))
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    // MARK: Kernels (built on first use; never touched with the switches off)

    private static let header =
        MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
        + Qwen4ExpGDNHalfOut.staged + "\n" + plainSource + "\n"

    /// The stock staged kernel at a template BM (64 or 128).
    private static let stockKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_stock",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            qmm_t_nax_staged_impl<T, 64, 8, T, BM, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            """,
        header: header, ensureRowContiguous: true)

    /// The same loop reading the bf16 copy.
    private static let plainKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_plain",
        inputNames: ["x", "wb"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            qmm_t_nax_plain_impl<T, T, BM, 64, 64, 16>(
                wb, x, y, Ws, K, N, int(x_shape[0]), K,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            """,
        header: header, ensureRowContiguous: true)

    /// The copy: the stock loader's fetch + store (dequantize) of each 64 x 64
    /// tile, written out row-major `[N, K]`.
    private static let copyKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_copy",
        inputNames: ["w", "scales", "biases"],
        outputNames: ["wb"],
        source: """
            threadgroup T Ws[64 * (64 + 16 / sizeof(T))];
            constexpr int LD = 64 + 16 / sizeof(T);
            const int col = threadgroup_position_in_grid.x * 64;
            const int lane = thread_position_in_threadgroup.x;
            QuantizedBlockLoaderStaged<T, 64, 64, LD, 128, 64, 8> loader(
                (const device uint8_t*)w + col * K, scales + col * (K / 64),
                biases + col * (K / 64), K, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            for (int k = 0; k < K; k += 64) {
              loader.fetch(k);
              loader.store(Ws);
              threadgroup_barrier(mem_flags::mem_threadgroup);
              for (int i = lane; i < 64 * 8; i += 128) {
                const int r = i / 8;
                const int c = (i % 8) * 8;
                *(device vec<T, 8>*)(wb + (col + r) * static_cast<int64_t>(K) + k + c) =
                    *(threadgroup vec<T, 8>*)(Ws + r * LD + c);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """,
        header: header, ensureRowContiguous: true)

    private static let plainSource = #"""
        template <
            typename T,
            short BROWS,
            short BCOLS,
            short dst_ld,
            short tgp_size>
        struct PlainBlockLoaderBF16 {
          MLX_MTL_CONST short n_vals = (BROWS * BCOLS) / tgp_size;
          MLX_MTL_CONST short per_row = BCOLS / n_vals;

          static_assert(
              BROWS * BCOLS == n_vals * tgp_size && n_vals % 8 == 0,
              "Every thread copies whole 8-value vectors");

          const short bi;
          const short bj;
          const device T* src;
          vec<T, 8> raw[n_vals / 8];

          PlainBlockLoaderBF16(
              const device T* src_,
              const int src_ld,
              ushort simd_group_id,
              ushort simd_lane_id) thread
              : bi((simd_group_id * 32 + simd_lane_id) / per_row),
                bj(((simd_group_id * 32 + simd_lane_id) % per_row) * n_vals),
                src(src_ + bi * static_cast<int64_t>(src_ld) + bj) {}

          // k: first column of the step
          void fetch(const int k) thread {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_vals / 8; i++) {
              raw[i] = *(const device vec<T, 8>*)(src + k + 8 * i);
            }
          }

          void store(threadgroup T* dst) const thread {
            dst += bi * dst_ld + bj;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_vals / 8; i++) {
              *(threadgroup vec<T, 8>*)(dst + 8 * i) = raw[i];
            }
          }
        };

        // qmm_t_nax_staged_impl with the weight tile copied from a bf16 array
        // instead of dequantized: the head differs (no scales, no biases, the
        // plain loader), everything from "This simdgroup's rows" on is the
        // stock text.
        template <
            typename T,
            typename U = T,
            int BM = 64,
            int BK = 64,
            int BN = 64,
            int SM = 16>
        METAL_FUNC void qmm_t_nax_plain_impl(
            const device T* wb,
            const device T* x,
            device U* y,
            threadgroup T* Ws,
            const int K,
            const int N,
            const int M,
            const int k_end,
            uint3 tid [[threadgroup_position_in_grid]],
            uint simd_gid [[simdgroup_index_in_threadgroup]],
            uint simd_lid [[thread_index_in_simdgroup]]) {
          static_assert(BK == 64 && BN == 64, "64-column tiles");
          static_assert(SM > 0 && SM % 16 == 0 && BM % SM == 0, "Whole row fragments");
          static_assert(
              sizeof(T) == 2, "Two tiles fit threadgroup memory for 16-bit T");

          constexpr int BK_padded = (BK + 16 / sizeof(T));
          constexpr int tile_size = BN * BK_padded;

          using loader_w_t =
              PlainBlockLoaderBF16<T, BN, BK, BK_padded, (BM / SM) * SIMD_SIZE>;
          using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;

          const int y_row = tid.y * BM;
          const int y_col = tid.x * BN;

          loader_w_t loader_w(
              wb + y_col * static_cast<int64_t>(K), K, simd_gid, simd_lid);

          // This simdgroup's rows and the two rows each thread holds in a fragment
          const int tile_rows = min(BM, M - y_row);
          constexpr int TM = SM / 16;
          const int sm = SM * int(simd_gid);
          const int rows = min(SM, tile_rows - sm);
          const short2 sc = BaseNAXFrag::get_coord();
          const device T* x0[TM];
          const device T* x1[TM];
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
            const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
            x0[m] = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
            x1[m] = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;
          }

          NAXTile<float, TM, BN / 16> Dtile;
          Dtile.clear();
          vec<T, 4> a_cur[BK / 16][TM][2];
          vec<T, 4> a_next[BK / 16][TM][2];

          loader_w.fetch(0);
          loader_w.store(Ws);
          if (rows > 0) {
            STEEL_PRAGMA_UNROLL
            for (short s = 0; s < BK / 16; s++) {
              STEEL_PRAGMA_UNROLL
              for (short m = 0; m < TM; m++) {
                a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
                a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int k = 0, it = 0; k < k_end; k += BK, it++) {
            const bool more = k + BK < k_end;
            if (more) {
              loader_w.fetch(k + BK);
            }
            if (rows > 0) {
              const int kn = more ? k + BK : k;
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short m = 0; m < TM; m++) {
                  a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
                  a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
                }
              }
              const threadgroup T* ws =
                  Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < BN / 16; j += 2) {
                  const threadgroup T* p0 = ws + (j * 16) * BK_padded + s * 16;
                  const threadgroup T* p1 = p0 + 16 * BK_padded;
                  frag_t b0;
                  frag_t b1;
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    const vec<T, 4> u0 =
                        *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BK_padded);
                    const vec<T, 4> u1 =
                        *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BK_padded);
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      b0[h * 4 + c] = u0[c];
                      b1[h * 4 + c] = u1[c];
                    }
                  }
                  STEEL_PRAGMA_UNROLL
                  for (short m = 0; m < TM; m++) {
                    frag_t a;
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      a[c] = a_cur[s][m][0][c];
                      a[4 + c] = a_cur[s][m][1][c];
                    }
                    BaseNAXFrag::mma(
                        Dtile.frag_at(m, j),
                        Dtile.frag_at(m, j + 1),
                        a,
                        metal::bool_constant<false>{},
                        b0,
                        b1,
                        metal::bool_constant<true>{});
                  }
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short m = 0; m < TM; m++) {
                  a_cur[s][m][0] = a_next[s][m][0];
                  a_cur[s][m][1] = a_next[s][m][1];
                }
              }
            }
            if (more) {
              loader_w.store(Ws + ((it + 1) & 1) * tile_size);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }

          if (rows <= 0) {
            return;
          }
          y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
          if (rows == SM) {
            Dtile.store(y, N);
          } else {
            Dtile.store_safe(y, N, short2(BN, rows));
          }
        }
        """#
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpPrefillDense`'s load-time build and bit comparison; nothing
    /// happens unless one of its switches is on.
    func preparePrefillDenseBanks() {
        guard Qwen4ExpPrefillDense.active else { return }
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn))
    }
}
