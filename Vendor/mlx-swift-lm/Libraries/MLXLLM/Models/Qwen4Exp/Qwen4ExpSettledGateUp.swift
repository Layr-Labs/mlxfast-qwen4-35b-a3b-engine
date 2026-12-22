// Copyright © 2026 Eigen Labs.
//
// The shared expert's gate and up projections (2048 -> 512 each, 8-bit) and their activated product in a wide window on the GPU's matrix
// units, with the engine's bits.
//
// The rows pass, the tables and the bound are those of `Qwen4ExpSettledQ8`: an output whose every value within the bound rounds to the same
// bf16 is taken from the matrix units, the others are formed again in the engine's order. A tile is 16 rows x 16 channels with the gate and the
// up values side by side. The product takes the place of the present launch in the front. A second launch forms the open values and writes the
// activated product; in the front it runs beside the one that does the same for the routed experts.
//
// `DARKBLOOM_QWEN4_SETTLED_SHARED=0`: the present launch. Load log: `[qwen4-wide-grouped-front] ... shared expert on the matrix units`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledShared {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED")
    static let multiTileEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED_TILES")
    /// Rows of a tile, by width.
    static let tileRows: [Int: [Int]] = [104: [16], 128: [16]]
    static var widths: Set<Int> { Set(tileRows.keys) }
    /// The same in a window whose routed experts stay on the present launches (`Qwen4ExpPairExperts.wideExperts`): rows of a tile, by width.
    /// `DARKBLOOM_QWEN4_SETTLED_SHARED_24=1`: there too; without it the present launch.
    static let fewRows: [Int: Int] = enabled && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SHARED_24"] == "1" ? [24: 8] : [:]

    /// Output o of 1,024: 16 channels of the gate, then the same 16 of up. In the checkpoint's arrays, one below the other, up starts at 512.
    static let shape = Qwen4ExpSettledQ8.Shape(
        name: "shared", k: 2048, n: 1024, label: "_shared", sets: 4, join: 4, tiles: [:],
        column: "((((o) >> 5u) << 4u) + ((o) & 15u) + (((o) & 16u) << 5u))", passes: [], together: 1, lists: [], enabled: enabled)

    /// Three arrays a layer (2.3 MiB), found by the identities of the gate's and up's weights, scales and biases. `bank` holds those arrays.
    struct Tables {
        let bank: Bank
        fileprivate let entries: [Bank.Key: (up: Bank.Key, tables: [MLXArray])]

        func lookup(_ a: [MLXArray]) -> [MLXArray]? {
            guard bank.stream == .default, a.count == 6, let g = Bank.key(a[0], a[1], a[2]), let u = Bank.key(a[3], a[4], a[5]),
                let entry = entries[g], entry.up == u else { return nil }
            return entry.tables
        }

        /// `all`: every layer's `w_g, s_g, b_g, w_u, s_u, b_u`. nil: another shape, a scale or bias outside the range the bound was proved for,
        /// or no room.
        static func make(_ all: [[MLXArray]], _ bank: Bank) throws -> Tables? {
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)), k = shape.k, half = shape.n / 2
            guard !all.isEmpty, all.count <= 64, Memory.activeMemory + (all.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return nil }
            let launch = Qwen4ExpSettledQ8.makeTables(shape)
            var entries = [Bank.Key: (up: Bank.Key, tables: [MLXArray])]()
            for a in all {
                guard a.count == 6, let g = Bank.key(a[0], a[1], a[2]), let u = Bank.key(a[3], a[4], a[5]), bank.entries[g] != nil, bank.entries[u] != nil
                else { return nil }
                for (i, v) in a.enumerated() {
                    guard v.shape == (i % 3 == 0 ? [half, k / 4] : [half, k / 128]), v.dtype == (i % 3 == 0 ? .uint32 : .bfloat16) else { return nil }
                }
                // Scales and biases by 128 columns: each twice, for the groups of 64 the tables and the engine's steps go by.
                let s: MLXArray = repeated(concatenated([a[1], a[4]], axis: 0), count: 2, axis: 1)
                let b: MLXArray = repeated(concatenated([a[2], a[5]], axis: 0), count: 2, axis: 1)
                let inside = [s, b].map { v -> MLXArray in
                    let size: MLXArray = abs(v.asType(.float32))
                    return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
                }
                let tables = launch([concatenated([a[0], a[3]], axis: 0), s, b])
                guard tables.count == 3 else { return nil }
                try checkedEval(tables + inside)
                guard inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                entries[g] = (u, tables)
            }
            return Tables(bank: bank, entries: entries)
        }
    }

    struct Plan {
        let w: Int, form: String
        let tables: Tables
        fileprivate let rows: Launch, product: Launch, close: Launch
        /// `close` with the rows pass of the shared down projection behind it (`closeWithRows`).
        var closeRows: Launch?

        /// What the product reads of `x`, for `start`.
        func prep(_ x: MLXArray) -> [MLXArray] {
            guard x.dtype == .bfloat16, x.shape == [1, w, shape.k] else { return [] }
            return rows([x])  // blocks, group sums, row factors, octet sums, rows out of range
        }

        /// The product: values, open outputs, and the shared expert's own gate value [1, W, 1]. `logit`: that gate's weight, scales, biases.
        func start(_ r: [MLXArray], _ x: MLXArray, _ t: [MLXArray], logit: [MLXArray]) -> [MLXArray]? {
            guard r.count == 5, t.count == 3, logit.count == 3 else { return nil }
            let p = product([r[0], r[1], r[2]] + t + [x] + logit)
            return p.count == 3 ? p : nil
        }

        /// The open outputs in the engine's order, and the activated product [1, W, 512]. With `closeRows` also the five outputs of its rows pass.
        func finish(_ p: [MLXArray], _ r: [MLXArray], _ x: MLXArray, _ t: [MLXArray]) -> [MLXArray]? {
            guard r.count == 5, t.count == 3, p.count == 3 else { return nil }
            let y = (closeRows ?? close)([p[0], p[1], x, r[3], r[4], t[0], t[1]])
            return y.count == (closeRows == nil ? 1 : 6) ? [y[0], p[2]] + y[1...] : nil
        }
    }

    static func makePlan(_ w: Int, _ tables: Tables, rows: Int, tiles: Int = 1) -> Plan? {
        guard enabled, widths.contains(w) || fewRows[w] == rows, Qwen4ExpAccelQ8.nearest32, let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        let (k, n) = (shape.k, shape.n), bound = [("SETS", shape.sets), ("JOIN", shape.join)], blocks = (w + rows - 1) / rows, all = blocks * rows
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: k, outputDim: 1, bits: 8)
        let productLaunch: Launch
        if tiles > 1 {
            let tileGroups = (blocks + tiles - 1) / tiles
            productLaunch = MLXFast.metalKernel(
                name: "qwen4_settled_shared_mt", inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "raw", "w_l", "s_l", "b_l"],
                outputNames: ["kept", "open", "yl"], source: productMultiSource, header: Qwen4ExpSettledQ8.matrixHeader + base + "\n", ensureRowContiguous: true
            ).prepare(
                template: [("T", DType.bfloat16), ("K", k), ("N", n), ("W", w), ("ROWS", rows), ("TILES", tiles),
                    ("PPT2", packs)] + bound,
                grid: (128 * (tileGroups * n / 32 + (w + 3) / 4), 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[all, n], [all, n / 4], [1, w, 1]], outputDTypes: [.bfloat16, .uint8, .bfloat16])
        } else {
            productLaunch = MLXFast.metalKernel(
                name: "qwen4_settled_shared", inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "raw", "w_l", "s_l", "b_l"],
                outputNames: ["kept", "open", "yl"], source: productSource, header: Qwen4ExpSettledQ8.matrixHeader + base + "\n", ensureRowContiguous: true
            ).prepare(
                template: [("T", DType.bfloat16), ("K", k), ("N", n), ("W", w), ("ROWS", rows),
                    ("PPT2", packs)] + bound,
                grid: (128 * (blocks * n / 32 + (w + 3) / 4), 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[all, n], [all, n / 4], [1, w, 1]], outputDTypes: [.bfloat16, .uint8, .bfloat16])
        }
        return Plan(
            w: w, form: tiles > 1 ? "\(rows)x32t\(tiles)" : "\(rows)x32", tables: tables,
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: Qwen4ExpSettledQ8.rowsSource,
                header: "using namespace metal;\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", rows)] + bound, grid: (k / 8, all, 1), threadGroup: (256, 1, 1),
                outputShapes: [[all * k], [all * k / 64], [all * shape.factors], [w, k / 8], [all, k / 256]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: productLaunch,
            close: MLXFast.metalKernel(
                name: "qwen4_settled_shared_close", inputNames: ["kept", "open", "x", "sp", "wild", "cs", "co"], outputNames: ["y"],
                source: closeSource, header: "using namespace metal;\n" + base + "\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("N", n), ("W", w), ("GROUPS", 4)], grid: (128 * w, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, w, n / 2]], outputDTypes: [.bfloat16]))
    }

    /// `close` and the rows pass of the shared expert's down projection in one launch: a threadgroup has a row's 512 activated values, writes them, and
    /// two of its SIMD groups go on with them. A launch less, and with `Qwen4ExpAccelTail.joinedRows` beside it a barrier less, in every layer.
    /// `DARKBLOOM_QWEN4_SHARED_JOINS_DOWN_ROWS=0`: two launches. Outputs: `close`'s, then the pass's five.
    static func closeWithRows(_ w: Int) -> Launch? {
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SHARED_JOINS_DOWN_ROWS"), let base = Qwen4ExpExpertFront.wideGroupedHeader(),
            let pass = downRows, let body = closeRowsSource
        else { return nil }
        let down = Qwen4ExpSlotSum.shape, all = (w + 15) / 16 * 16
        return MLXFast.metalKernel(
            name: "qwen4_settled_shared_close_rows", inputNames: ["kept", "open", "x", "sp", "wild", "cs", "co"],
            outputNames: ["y", "xp_d", "gx_d", "lim_d", "sp_d", "wild_d"], source: body,
            header: "using namespace metal;\n" + base + "\n" + pass, ensureRowContiguous: true
        ).prepare(
            template: [("K", shape.k), ("N", shape.n), ("W", w), ("GROUPS", 4), ("DOWN_K", down.k), ("DOWN_SETS", down.sets), ("DOWN_JOIN", down.join)],
            grid: (128 * all, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, w, shape.n / 2], [all * down.k], [all * down.k / 64], [all * down.factors], [w, down.k / 8], [all, down.k / 256]],
            outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .uint8])
    }
    /// `Qwen4ExpSettledQ8.rowsSource` for one SIMD group with a part of a row in threadgroup memory. nil: that text has changed.
    private static let downRows: String? = {
        var text = Qwen4ExpSettledQ8.rowsSource
        for (from, to) in [
            ("const uint lane = thread_index_in_simdgroup;\n", "\n"),
            ("const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u", "const uint i = j >> 5u"),
            ("*(const device uint4*)(x + m * uint(K) + j * 8u)", "uint4(as_type<uint2>(row[2u * j]), as_type<uint2>(row[2u * j + 1u]))"),
        ] {
            guard text.components(separatedBy: from).count == 2 else { return nil }
            text = text.replacingOccurrences(of: from, with: to)
        }
        guard text.hasPrefix(Qwen4ExpSettledQ8.steps) else { return nil }
        return Qwen4ExpSettledQ8.steps + """
            template <int K, int W, int R, int SETS, int JOIN>
            inline void shared_down_rows(uint lane, uint j, uint m, const threadgroup bfloat4* row, device bfloat* xp, device float* gx, device bfloat* lim,
              device float* sp, device uint8_t* wild) {

            """ + text.dropFirst(Qwen4ExpSettledQ8.steps.count) + "\n}\n"
    }()
    private static let closeRowsSource: String? = {
        let call = "shared_down_rows<DOWN_K, W, 16, DOWN_SETS, DOWN_JOIN>(lane, me, m, row, xp_d, gx_d, lim_d, sp_d, wild_d);"
        var text = closeSource
        for (from, to) in [
            // The rows that fill up the last tile have no values, but the product reads them.
            ("        threadgroup bfloat4 value[N / 4];\n".trimmingCharacters(in: .whitespaces),
             "threadgroup bfloat4 value[N / 4], row[N / 8];\nif (m >= uint(W)) { if (me < uint(DOWN_K / 8)) \(call) return; }\n"),
            ("*(device bfloat4*)(y + m * uint(N / 2) + tile * 16u + q * 4u) = gv * u;",
             "const bfloat4 done = gv * u;\n*(device bfloat4*)(y + m * uint(N / 2) + tile * 16u + q * 4u) = done;\nrow[tile * 4u + q] = done;"),
        ] {
            guard text.components(separatedBy: from).count == 2 else { return nil }
            text = text.replacingOccurrences(of: from, with: to)
        }
        return text + "\nthreadgroup_barrier(mem_flags::mem_threadgroup);\nif (me < uint(DOWN_K / 8)) \(call)\n"
    }()

    /// A threadgroup forms ROWS rows x 32 outputs, a SIMD group for each node of the engine's tree, as `Qwen4ExpSettledQ8.wholeSource` does for few
    /// rows: with 1,024 outputs a SIMD group for the whole sum of a tile would leave most of the GPU waiting for the last tiles. Then each of the
    /// four adds the nodes of its share of the tile. A byte of `open` has the open ones of four outputs. Behind the tiles a SIMD group for each
    /// token's gate value.
    private static let productSource = """
        #define ALL _Pragma("clang loop unroll(full)")
        const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, group = threadgroup_position_in_grid.x;
        constexpr uint C = uint(ROWS) / 4u, G = uint(K / 64), Blocks = (uint(W) + uint(ROWS) - 1u) / uint(ROWS), Across = uint(N) / 32u;
        if (group >= Blocks * Across) {
          const uint token = (group - Blocks * Across) * 4u + p;
          if (token >= uint(W)) return;
          float logit[4] = {};
          qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(raw + token * 2048u, w_l, s_l, b_l, 0, lane, logit);
          const float r = simd_sum(logit[0]);
          if (lane == 0u) yl[token] = T(r);
          return;
        }
        const uint nt = group / Blocks, mt = group % Blocks;
        constexpr int Factors = SETS * K / 64 / JOIN;
        static_assert(Factors % 16 == 0 && Factors <= 64, "factors");
        constexpr auto desc = matmul2d_descriptor(ROWS, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, ROWS>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        // Of a destination of 8 rows a lane has two vectors, 8 places apart.
        #define PLACE(c) uint16_t((ROWS == 8 ? 8 : 4) * (c))
        #define FOUR(from) float4(from[PLACE(c)], from[uint16_t(PLACE(c) + 1)], from[uint16_t(PLACE(c) + 2)], from[uint16_t(PLACE(c) + 3)])
        #define EACH ALL for (uint c = 0; c < C; ++c)
        #define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
        ushort ni[C], mi[C];
        float4 run[C], tot[C];      // the bound's sizes, and the node's value
        float most[C];      // sizes of its running sums: the largest of a vector's four each time
        EACH {
          const auto at = d.get_multidimensional_index(PLACE(c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          tot[c] = 0.0f;
          most[c] = 0.0f;
        }
        _Pragma("clang loop unroll(disable)")
        for (uint i = 0; i < G / 4u; ++i) {
          const uint g = 4u * i + p, xb = mt * G + g, wb = nt * G + g;
          #define RUN(h) { \\
            AT as(const_cast<device bfloat*>(xp) + (xb * 2u + (h)) * uint(32 * ROWS), extents<int32_t, 32, ROWS>()); \\
            YT ys(const_cast<device int8_t*>(cs) + (wb * 2u + (h)) * 1024u, extents<int32_t, 32, 32>()); \\
            op.run(as, ys, d); }
          RUN(0u)
          float4 s[C], bp[C];
          float gm[C];
          EACH {
            const device bfloat* cf = co + wb * 64u + ni[c];
            s[c] = float4(*(const device bfloat4*)cf);
            bp[c] = fma(s[c], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
            gm[c] = gx[xb * uint(ROWS) + mi[c]];
          }
          EACH {
            tot[c] = fma(FOUR(d), s[c], tot[c]);
            if (STEPS) most[c] += LARGEST(tot[c]);
          }
          RUN(1u)
          EACH {
            tot[c] = fma(gm[c], bp[c], fma(FOUR(d), s[c], tot[c]));
            most[c] = fma(LARGEST(tot[c]), STEPS ? 2.0f : 3.0f, most[c]);
          }
        }
        {
          // row factors x column factors, 16 of them a SIMD group: the sizes of all four are added below
          using LT = tensor<device bfloat, extents<int32_t, 16, ROWS>, tensor_inline>;
          using ZT = tensor<device bfloat, extents<int32_t, 16, 32>, tensor_inline>;
          LT l0(const_cast<device bfloat*>(lim) + mt * uint(ROWS * Factors) + p * 16u, extents<int32_t, 16, ROWS>(), array<int32_t, 2>{1, Factors});
          ZT z0(const_cast<device bfloat*>(caps) + nt * uint(32 * Factors) + p * 16u, extents<int32_t, 16, 32>(), array<int32_t, 2>{1, Factors});
          constexpr auto small = matmul2d_descriptor(ROWS, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<small, execution_simdgroup> bop;
          auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
          const bool part = p < uint(Factors / 16);
          if (part) bop.run(l0, z0, e);
          EACH {
            // Both products must place their results alike and four outputs of a row together; if not, everything is open.
            bool alike = d.is_valid_element(PLACE(c)) && e.is_valid_element(PLACE(c));
            ALL for (uint16_t j = 0; j < 4; ++j) {
              const auto to = e.get_multidimensional_index(uint16_t(PLACE(c) + j)), at = d.get_multidimensional_index(uint16_t(PLACE(c) + j));
              alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
            }
            run[c] = most[c] + (alike ? 0.0f : INFINITY) + fabs(tot[c]);
            if (part) run[c] += FOUR(e);
          }
        }
        threadgroup float4 value[4 * C * 32], size[4 * C * 32];
        EACH {
          value[(p * C + c) * 32u + lane] = tot[c];
          size[(p * C + c) * 32u + lane] = run[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The nodes as the engine adds them, a quarter of the tile a SIMD group.
        EACH if ((c & 3u) == p) {
          #define NODE(of, q) of[((q) * C + c) * 32u + lane]
          const float4 l = NODE(value, 0u) + NODE(value, 1u), h = NODE(value, 2u) + NODE(value, 3u), v = l + h;
          const float4 all = NODE(size, 0u) + NODE(size, 1u) + NODE(size, 2u) + NODE(size, 3u) + 2.0f * (fabs(l) + fabs(h));
          const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
          const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
          const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
          const uint at = (mt * uint(ROWS) + mi[c]) * uint(N) + nt * 32u + ni[c];
          *(device bfloat4*)(kept + at) = bfloat4(v);
          open[at >> 2u] = uchar(bit.x | bit.y | bit.z | bit.w);
        }
        """

    /// Multi-tile shared gate/up product: reads cs/co once per K-group across TILES consecutive ROWS-row blocks, reusing the same 16 KB TGP.
    private static let productMultiSource = Qwen4ExpSettledQ8.steps + """
        #define ALL _Pragma("clang loop unroll(full)")
        const uint group = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup;
        constexpr uint Blocks = uint((W + ROWS - 1) / ROWS), TileGroups = uint((Blocks + uint(TILES) - 1u) / uint(TILES));
        constexpr uint G = uint(K / 64), C = uint(ROWS) * 8u / 32u, total = TileGroups * uint(N / 32);
        if (group >= total) {
          const uint token = (group - total) * 4u + p;
          if (token >= uint(W)) return;
          float logit[1];
          wgf_q8_mv_1<T, 1, PPT2>(raw + token * 2048u, w_l, s_l, b_l, 0, lane, logit);
          const float r = simd_sum(logit[0]);
          if (lane == 0u) yl[token] = T(r);
          return;
        }
        const uint nt = group / TileGroups, mt0 = (group % TileGroups) * uint(TILES);
        constexpr int Factors = SETS * K / 64 / JOIN;
        static_assert(Factors % 16 == 0 && Factors <= 64, "factors");
        constexpr auto desc = matmul2d_descriptor(ROWS, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, ROWS>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define PLACE(c) uint16_t((ROWS == 8 ? 8 : 4) * (c))
        #define FOUR(from) float4(from[PLACE(c)], from[uint16_t(PLACE(c) + 1)], from[uint16_t(PLACE(c) + 2)], from[uint16_t(PLACE(c) + 3)])
        #define EACH ALL for (uint c = 0; c < C; ++c)
        #define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
        ushort ni[C], mi[C];
        float4 run[TILES][C], tot[TILES][C];
        float most[TILES][C];
        EACH {
          const auto at = d.get_multidimensional_index(PLACE(c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          ALL for (uint t = 0; t < uint(TILES); ++t) { tot[t][c] = 0.0f; most[t][c] = 0.0f; }
        }
        _Pragma("clang loop unroll(disable)")
        for (uint i = 0; i < G / 4u; ++i) {
          const uint g = 4u * i + p, wb = nt * G + g;
          float4 s[C], bp[C];
          EACH {
            const device bfloat* cf = co + wb * 64u + ni[c];
            s[c] = float4(*(const device bfloat4*)cf);
            bp[c] = fma(s[c], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
          }
          YT ys0(const_cast<device int8_t*>(cs) + (wb * 2u) * 1024u, extents<int32_t, 32, 32>());
          YT ys1(const_cast<device int8_t*>(cs) + (wb * 2u + 1u) * 1024u, extents<int32_t, 32, 32>());
          ALL for (uint t = 0; t < uint(TILES); ++t) {
            const uint mt = mt0 + t;
            if (mt >= Blocks) continue;
            const uint xb = mt * G + g;
            AT as0(const_cast<device bfloat*>(xp) + (xb * 2u) * uint(32 * ROWS), extents<int32_t, 32, ROWS>());
            op.run(as0, ys0, d);
            EACH {
              tot[t][c] = fma(FOUR(d), s[c], tot[t][c]);
              if (STEPS) most[t][c] += LARGEST(tot[t][c]);
            }
            AT as1(const_cast<device bfloat*>(xp) + (xb * 2u + 1u) * uint(32 * ROWS), extents<int32_t, 32, ROWS>());
            op.run(as1, ys1, d);
            EACH {
              const float gm = gx[xb * uint(ROWS) + mi[c]];
              tot[t][c] = fma(gm, bp[c], fma(FOUR(d), s[c], tot[t][c]));
              most[t][c] = fma(LARGEST(tot[t][c]), STEPS ? 2.0f : 3.0f, most[t][c]);
            }
          }
        }
        {
          using LT = tensor<device bfloat, extents<int32_t, 16, ROWS>, tensor_inline>;
          using ZT = tensor<device bfloat, extents<int32_t, 16, 32>, tensor_inline>;
          ZT z0(const_cast<device bfloat*>(caps) + nt * uint(32 * Factors) + p * 16u, extents<int32_t, 16, 32>(), array<int32_t, 2>{1, Factors});
          constexpr auto small = matmul2d_descriptor(ROWS, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<small, execution_simdgroup> bop;
          auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
          const bool part = p < uint(Factors / 16);
          bool alike_arr[C];
          EACH {
            bool alike = d.is_valid_element(PLACE(c)) && e.is_valid_element(PLACE(c));
            ALL for (uint16_t j = 0; j < 4; ++j) {
              const auto to = e.get_multidimensional_index(uint16_t(PLACE(c) + j)), at = d.get_multidimensional_index(uint16_t(PLACE(c) + j));
              alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
            }
            alike_arr[c] = alike;
          }
          ALL for (uint t = 0; t < uint(TILES); ++t) {
            const uint mt = mt0 + t;
            if (mt >= Blocks) continue;
            LT l0(const_cast<device bfloat*>(lim) + mt * uint(ROWS * Factors) + p * 16u, extents<int32_t, 16, ROWS>(), array<int32_t, 2>{1, Factors});
            if (part) bop.run(l0, z0, e);
            EACH {
              run[t][c] = most[t][c] + (alike_arr[c] ? 0.0f : INFINITY) + fabs(tot[t][c]);
              if (part) run[t][c] += FOUR(e);
            }
          }
        }
        threadgroup float4 value[4 * C * 32], size[4 * C * 32];
        ALL for (uint t = 0; t < uint(TILES); ++t) {
          const uint mt = mt0 + t;
          if (mt < Blocks) {
            EACH {
              value[(p * C + c) * 32u + lane] = tot[t][c];
              size[(p * C + c) * 32u + lane] = run[t][c];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (mt < Blocks) {
            EACH if ((c & 3u) == p) {
              #define NODE(of, q) of[((q) * C + c) * 32u + lane]
              const float4 l = NODE(value, 0u) + NODE(value, 1u), h = NODE(value, 2u) + NODE(value, 3u), v = l + h;
              const float4 all = NODE(size, 0u) + NODE(size, 1u) + NODE(size, 2u) + NODE(size, 3u) + 2.0f * (fabs(l) + fabs(h));
              const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
              const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
              const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
              const uint at = (mt * uint(ROWS) + mi[c]) * uint(N) + nt * 32u + ni[c];
              *(device bfloat4*)(kept + at) = bfloat4(v);
              open[at >> 2u] = uchar(bit.x | bit.y | bit.z | bit.w);
              #undef NODE
            }
          }
          if (t + 1u < uint(TILES)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    /// GROUPS SIMD groups take a row: they hold x and its octet sums, form the open outputs by turns, and then the present launch's activated
    /// product. The rows lie as in the product: 16 values of the gate, then the same 16 of up.
    private static let closeSource = """
        #define ALL _Pragma("clang loop unroll(full)")
        const uint lane = thread_index_in_simdgroup, me = thread_position_in_threadgroup.x, sid = me >> 5u, m = threadgroup_position_in_grid.x;
        constexpr uint G = uint(K / 64), P = uint(K / 256);
        static_assert(N == 1024 && GROUPS >= 4, "a lane for each word of a row, a thread for each four channels");
        threadgroup bfloat4 value[N / 4];
        ALL for (uint i = me; i < uint(N / 4); i += 32u * uint(GROUPS)) value[i] = ((const device bfloat4*)(kept + m * uint(N)))[i];
        const uint2 fours = ((const device uint2*)(open + m * uint(N / 4)))[lane];
        uint4 xw[P];
        float sm[P];
        ALL for (uint i = 0; i < P; ++i) {
          xw[i] = *(const device uint4*)(x + m * uint(K) + i * 256u + 8u * lane);
          sm[i] = sp[m * uint(K / 8) + i * 32u + lane];
        }
        const uchar own = lane < P ? wild[m * P + lane] : uchar(0);
        // the lane's 32 outputs, a bit each
        uint2 z = (fours | (fours >> 4u)) & 0x00FF00FFu;
        z = (z | (z >> 8u)) & 0xFFFFu;
        const uint word = z.x | (z.y << 16u), set = popcount(word), before = simd_prefix_exclusive_sum(set), total = simd_sum(set);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool odd = simd_any(own != 0);      // a value outside 2^-93 ... 2^60: codes are then read as they are
        _Pragma("clang loop unroll(disable)")
        for (uint turn = sid; turn < total; turn += uint(GROUPS)) {
          uint n = 0u;
          if (turn - before < set) {
            uint left = word;
            for (uint skip = turn - before; skip != 0u; --skip) left &= left - 1u;
            n = lane * 32u + ctz(left);
          }
          n = simd_or(n);
          const uint nt = n >> 5u, o = n & 31u;
          uint2 ww[P];
          float s1[P], b1[P], sum = 0.0f;
          ALL for (uint i = 0; i < P; ++i) {
            const uint wb = nt * G + 4u * i + (lane >> 3u);
            ww[i] = *(const device uint2*)(cs + ((wb * 2u + ((lane >> 2u) & 1u)) * 32u + o) * 32u + (lane & 3u) * 8u) ^ 0x80808080u;
            s1[i] = float(co[wb * 64u + o]);
            b1[i] = float(co[wb * 64u + 32u + o]);
          }
          #define FORM(STEP) ALL for (uint i = 0; i < P; ++i) { \\
            const uint a = i; \\
            const uint2 wv = ww[i]; \\
            const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
            STEP }
        """ + Qwen4ExpSettledQ8.octetSteps + """
          if (!odd) FORM(SMALL) else FORM(PLAIN)
          ALL for (ushort j = 1; j < 32; j *= 2) sum += simd_shuffle_xor(sum, j);
          if (lane == 0u) ((threadgroup bfloat*)value)[n] = bfloat(sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The present launch's activation, step by step: four channels a lane.
        if (me < uint(N / 8)) {
          const uint tile = me >> 2u, q = me & 3u;
          const bfloat4 g = value[tile * 8u + q], u = value[tile * 8u + 4u + q];
          const bfloat4 s = bfloat4(Qwen4SharedSigmoid()(g.x), Qwen4SharedSigmoid()(g.y), Qwen4SharedSigmoid()(g.z), Qwen4SharedSigmoid()(g.w));
          const bfloat4 gv = g * s;
          *(device bfloat4*)(y + m * uint(N / 2) + tile * 16u + q * 4u) = gv * u;
        }
        """
}

// The router's scores (2048 -> 256, bf16 weights) in a wide window on the GPU's matrix units, with the bits of `qwen4_router_fold`.
//
// The matrix units add in another order. As in `Qwen4ExpSettledQ8`, the product also forms a bound D on the difference, a score is taken where
// v - D and v + D round to the same bf16, and the others are formed again in the present order, here by the SIMD group that has them: 0.8 % of
// the scores on recorded inputs. The product reads the rows as they are and forms their norms itself, so it needs no launch in front of it, and
// the rows pass of the shared expert stays beside the other passes over the same rows.
//
// The bound, in units of 2^-24. The products are exact in FP32, for both factors have 8 bits. The present order adds 64 of them in each lane and
// the lanes in five levels: the term at place t of its lane (from 1) is in 65 - max(t, 2) roundings of the lane and in five of the tree, and
// each loses at most the size of what it rounds. The units add 32 products in any order, 31 roundings at most; then come seven additions in a
// SIMD group and seven across the eight. Group i of 256 columns has the places 8 i + 1 ... 8 i + 8, so none of its terms counts more than
// 69 - 8 i + 31 + 16 times, and the sum of their sizes is at most the product of the two norms. The row factor is the norm times 11 - max(i, 1),
// the column factor the norm times the rest of the weight; both are rounded up.
//
// `DARKBLOOM_QWEN4_SETTLED_ROUTER=0`: the present launch. Load log: `[qwen4-settled-router]`.
enum Qwen4ExpSettledRouter {
    private typealias Launch = MLXFast.MLXFastKernel.Launch
    private static let k = 2048, n = 256
    private struct Site {
        let linear: Linear  // held, so that its identity stays its own
        let caps: MLXArray
    }
    private struct Plan {
        let product: Launch

        /// The scores [W, 256].
        func callAsFunction(_ x: MLXArray, _ w: MLXArray, _ caps: MLXArray) -> MLXArray? { product([w, caps, x]).first }
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var sites = [ObjectIdentifier: Site]()
    nonisolated(unsafe) private static var plans = [Int: Plan]()

    /// The scores of a wide window. nil: `Qwen4ExpRouterGEMV.applyWide` serves.
    static func serve(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dtype == .bfloat16, x.shape == [1, x.dim(1), k],
            let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
                guard let site = sites[ObjectIdentifier(linear)], let plan = plans[x.dim(1)] else { return nil }
                return (site, plan)
            }) else { return nil }
        return plan(x, linear.weight, site.caps)
    }

    private static func makePlan(_ w: Int, parts: Int = 8) -> Plan {
        Plan(
            product: MLXFast.metalKernel(
                name: parts == 8 ? "qwen4_settled_router" : "qwen4_settled_router_p\(parts)", inputNames: ["w", "caps", "x"], outputNames: ["y"], source: source,
                header: Qwen4ExpSettledQ8.matrixHeader, ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("N", n), ("W", w), ("PARTS", parts)], grid: (32 * parts * ((w + 15) / 16), n / 32, 1),
                threadGroup: (32 * parts, 1, 1), outputShapes: [[w, n]], outputDTypes: [.bfloat16]))
    }

    /// Every layer against the launch that serves now, on every kind of `Qwen4ExpSettledQ8.probes`, then the time of the two.
    /// `gates`: all layers. After `Qwen4ExpRouterGEMV.prepareFoldedRouter`, before anything that traces the block.
    static func prepare(_ gates: [Linear]) {
        lock.withLock { sites.removeAll(); plans.removeAll() }
        let widths = Qwen4ExpSettledQ8.widths.filter { CBv2CopiedWide.widths.contains($0) }, shape = Qwen4ExpSettledShared.shape
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ROUTER"), !gates.isEmpty,
            !widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
            gates.allSatisfy({
                ObjectIdentifier(type(of: $0)) == ObjectIdentifier(Linear.self) && $0.bias == nil && $0.weight.dtype == .bfloat16 && $0.weight.shape == [n, k]
            }) else { return }
        func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-router] \(text)\n".utf8)) }
        guard Qwen4ExpAccelQ8.nearestHalves else { return say("the matrix units do not round to nearest") }
        let made = try? withError { fault -> [Site]? in
            let launch = MLXFast.metalKernel(
                name: "qwen4_settled_router_factors", inputNames: ["w"], outputNames: ["caps"], source: factorSource, header: "using namespace metal;\n",
                ensureRowContiguous: true
            ).prepare(template: [("K", k)], grid: (8, n, 1), threadGroup: (8, 1, 1), outputShapes: [[n * 8]], outputDTypes: [.bfloat16])
            var made = [Site]()
            for gate in gates {
                let size: MLXArray = abs(gate.weight.asType(.float32))
                let inside: MLXArray = ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
                guard let caps = launch([gate.weight]).first else { return nil }
                try checkedEval([caps, inside])
                guard inside.item(Bool.self) else { return nil }
                made.append(Site(linear: gate, caps: caps))
            }
            try fault.check()
            return made
        }
        guard let own = made ?? nil else { return say("a layer is outside the range of the bound") }
        var kept = [Int: Plan]()
        let raceP4 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ROUTER_P4")
        for w in widths {
            var chosen = makePlan(w, parts: 8)
            var chosenParts = 8
            var note = "a launch failed"
            let won = (try? withError { fault -> Bool in
                let kinds = Qwen4ExpSettledQ8.probes(w: w, shape)
                try checkedEval(kinds.map(\.x))
                func isExact(_ cand: Plan) throws -> String? {
                    for (i, site) in own.enumerated() {
                        var equal = [MLXArray]()
                        for kind in kinds {
                            guard let want = Qwen4ExpRouterGEMV.applyWide(site.linear, kind.x), let got = cand(kind.x, site.linear.weight, site.caps) else { return "no output" }
                            equal.append(Qwen4ExpSettledQ8.alike(want, got))
                        }
                        try checkedEval(equal)
                        try fault.check()
                        if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "layer \(i) differs on \(kinds[j].name)" }
                    }
                    return nil
                }
                if let err = try isExact(chosen) { note = err; return false }
                note = "bit-exact on \(own.count) layers"
                let zero = MLXArray(Float(0)).asType(.bfloat16), noise: MLXArray = kinds[0].x[0].asType(.float32)
                let order = MLXArray((0 ..< w).map { Int32($0 * 37 % n) })
                let xs = own.map { site -> MLXArray in
                    let rows: MLXArray = site.linear.weight[order].asType(.float32), size: MLXArray = sqrt(rows.square().mean(axis: -1, keepDims: true))
                    let mixed: MLXArray = rows / size * Float(0.25) + noise
                    return contiguous(mixed.asType(.bfloat16).reshaped([1, w, k]))
                }
                try checkedEval(xs)
                if raceP4 {
                    let p4 = makePlan(w, parts: 4)
                    if try isExact(p4) == nil {
                        let p4Faster = try Qwen4ExpKernelChoice.preferAlternative("settled router \(w) p4 vs p8", outputs: 8, trials: 16, cutoff: 0.985) { useP4, t in
                            var out = [MLXArray]()
                            let p = useP4 ? p4 : chosen
                            for j in 0 ..< 8 {
                                let i = (8 * t + j) % own.count, site = own[i], from: MLXArray = out.last.map { xs[i] + $0.reshaped([-1])[0] * zero } ?? xs[i]
                                guard let y = p(from, site.linear.weight, site.caps) else { return [] }
                                out.append(y)
                            }
                            return out
                        }
                        try fault.check()
                        if p4Faster { chosen = p4; chosenParts = 4 }
                    }
                }
                let faster = try Qwen4ExpKernelChoice.preferAlternative("settled router \(w)", outputs: 8, trials: 16, cutoff: 0.97) { settled, t in
                    var out = [MLXArray]()
                    for j in 0 ..< 8 {
                        let i = (8 * t + j) % own.count, site = own[i], from: MLXArray = out.last.map { xs[i] + $0.reshaped([-1])[0] * zero } ?? xs[i]
                        if settled {
                            guard let y = chosen(from, site.linear.weight, site.caps) else { return [] }
                            out.append(y)
                        } else {
                            guard let y = Qwen4ExpRouterGEMV.applyWide(site.linear, from) else { return [] }
                            out.append(y)
                        }
                    }
                    return out
                }
                try fault.check()
                return faster
            }) ?? false
            if won { kept[w] = chosen }
            say("W=\(w): " + note + (won ? ", serves (p\(chosenParts))" : ", present launch stays"))
        }
        guard !kept.isEmpty else { return }
        lock.withLock {
            sites = Dictionary(uniqueKeysWithValues: own.map { (ObjectIdentifier($0.linear), $0) })
            plans = kept
        }
    }

    // MARK: Metal

    /// A score's column factors: its norm over each 256 columns times what the row factor lacks of the weight above, rounded up.
    private static let factorSource = """
        const uint n = thread_position_in_grid.y, i = thread_position_in_grid.x;
        float s = 0.0f;
        for (uint c = 0; c < 256u; ++c) {
          const float v = float(w[n * uint(K) + i * 256u + c]);
          s = fma(v, v, s);
        }
        const float have = 11.0f - float(max(i, 1u)), need = 69.0f - 8.0f * float(i) + 31.0f + 16.0f;
        // Squares of values below 2^-63 vanish: 256 of them have a norm below 2^-59.
        const float size = (sqrt(s) + 0x1p-58f) * (need / have) * (1.0f + 0x1p-10f);
        caps[(n >> 5u) * 256u + i * 32u + (n & 31u)] = as_type<bfloat>(ushort((as_type<uint>(size) + 0xffffu) >> 16));
        """

    /// A threadgroup forms a tile of 16 rows x 32 scores, each SIMD group the sum over its 256 columns. One group for a whole tile leaves most of
    /// the GPU waiting: there are 64 tiles at 128 rows.
    private static let source = """
        #define ALL _Pragma("clang loop unroll(full)")
        #define EACH ALL for (uint c = 0; c < 4u; ++c)
        const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, mt = threadgroup_position_in_grid.x, nt = threadgroup_position_in_grid.y;
        constexpr uint Runs = uint(K / 32 / PARTS);
        // The last tile ends with the last row: at 104 rows it shares eight with the tile before, and both write the same scores.
        const uint top = min(mt * 16u, uint(W) - 16u);
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
        using YT = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>;
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        float4 tot[4];
        ushort ni[4], mi[4];
        bool alike = true;
        EACH {
          const auto at = d.get_multidimensional_index(uint16_t(4 * c));
          ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); tot[c] = 0.0f;
          ALL for (uint16_t j = 1; j < 4; ++j) { const auto to = d.get_multidimensional_index(uint16_t(4 * c + j)); alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c]; }
        }
        _Pragma("clang loop unroll(disable)")
        for (uint r = 0; r < Runs; ++r) {
          const uint i = p * Runs + r;
          AT as(const_cast<device bfloat*>(x) + top * uint(K) + i * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K});
          YT ys(const_cast<device bfloat*>(w) + nt * 32u * uint(K) + i * 32u, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, K});
          op.run(as, ys, d);
          EACH tot[c] += FOUR(d);
        }
        // The norm of each row over the group's (8 / PARTS) consecutive 256-column blocks, times each block's share of the weight.
        constexpr uint BlocksPerPart = uint(8 / PARTS);
        float4 sizeAcc[4];
        EACH sizeAcc[c] = alike ? 0.0f : INFINITY;
        ALL for (uint bi = 0; bi < BlocksPerPart; ++bi) {
          const uint blk = p * BlocksPerPart + bi;
          float norm = 0.0f;
          const device bfloat4* part = (const device bfloat4*)(x + (top + (lane & 15u)) * uint(K) + blk * 256u + (lane >> 4) * 128u);
          ALL for (uint j = 0; j < 32u; ++j) { const float4 q = float4(part[j]); norm += dot(q, q); }
          norm += simd_shuffle_xor(norm, ushort(16));
          norm = (sqrt(norm) + 0x1p-58f) * (11.0f - float(max(blk, 1u))) * (1.0f + 0x1p-10f);
          EACH sizeAcc[c] = fma(simd_shuffle(norm, mi[c]), float4(*(const device bfloat4*)(caps + (nt * 8u + blk) * 32u + ni[c])), sizeAcc[c]);
        }
        threadgroup float4 value[PARTS * 4 * 32], size[PARTS * 4 * 32];
        EACH {
          value[(p * 4u + c) * 32u + lane] = tot[c];
          size[(p * 4u + c) * 32u + lane] = sizeAcc[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p >= 4u) return;
        uint left = 0u;
        EACH if (c == p) {
          float4 v = 0.0f, D = 0.0f;
          ALL for (uint q = 0; q < uint(PARTS); ++q) { v += value[(q * 4u + c) * 32u + lane]; D += size[(q * 4u + c) * 32u + lane]; }
          D = (D + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
          const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
          const uint row = top + mi[c], n0 = nt * 32u + ni[c];
          if (row < uint(W)) {
            *(device bfloat4*)(y + row * uint(N) + n0) = bfloat4(v);
            const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
            left |= (bit.x | bit.y | bit.z | bit.w) << (4u * c);
          }
        }
        // The open ones in the engine's order, one after the other.
        while (true) {
          const uint first = simd_min(left != 0u ? lane : 32u);
          if (first == 32u) break;
          uint which = 0u;
          if (lane == first) { const uint b = ctz(left), c = b >> 2u; which = ((top + mi[c]) << 16u) | (nt * 32u + ni[c] + (b & 3u)); left &= left - 1u; }
          which = simd_or(which);
          const device bfloat* a = x + (which >> 16u) * uint(K) + lane * 4u;
          const device bfloat* b = w + (which & 0xffffu) * uint(K) + lane * 4u;
          float s = 0.0f;
          ALL for (uint i = 0; i < uint(K / 128); ++i) {
            const float4 l = float4(*(const device bfloat4*)(a + i * 128u)), r = float4(*(const device bfloat4*)(b + i * 128u));
            s += l.x * r.x; s += l.y * r.y; s += l.z * r.z; s += l.w * r.w;
          }
          ALL for (ushort j = 16; j > 0; j >>= 1) s += simd_shuffle_xor(s, j);
          if (lane == 0u) y[(which >> 16u) * uint(N) + (which & 0xffffu)] = bfloat(s);
        }
        """
}
