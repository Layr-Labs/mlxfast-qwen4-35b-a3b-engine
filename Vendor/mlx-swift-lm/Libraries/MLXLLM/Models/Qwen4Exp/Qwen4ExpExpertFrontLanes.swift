// Copyright © 2026 Eigen Labs.

import MLX
import MLXLMCommon

/// The selected front (`qwen4_moe_front_rows` / `qwen4_moe_front_routed_rows`,
/// split layout) with its SwiGLU taken over four lanes.
///
/// A threadgroup makes four products `silu(gate) * up`. One SIMD group reduced
/// its up rows, the other then reduced its gate rows behind the barrier, and
/// lane 0 took the four sigmoids in turn while 63 threads waited. Nothing in
/// the gate half depends on the up half. Here both groups reduce before the
/// barrier and lane r takes row r: its sigmoid, its product and its store.
/// The row loops, reductions, BF16 roundings and the order `(g * s) * u` are
/// the front's own (`Qwen4ExpAffineQMV`, whose sources are repeated below for
/// its 8-bit shared and 4-bit routed banks); so are the routing and the shared
/// gate logit.
///
/// All five outputs are compared bit for bit with the folded front at load
/// (`Qwen4ExpExpertFront.prepare`); a difference or a failed launch keeps the
/// front chosen there. Kill: `DARKBLOOM_QWEN4_EXPERT_FRONT_LANES=0`.
extension Qwen4ExpExpertFront {
    static let lanesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRONT_LANES")

    /// `routeOnce`: the ids come from their own launch (the separate front);
    /// else every routed threadgroup recomputes them (the folded front).
    func laneProducts(_ x: MLXArray, routeOnce: Bool, quad: Bool = false) -> Output? {
        func valid(_ bank: Packed, _ shape: [Int]) -> Bool {
            bank.weight.dtype == .uint32 && bank.scales.dtype == .bfloat16
                && bank.biases.dtype == .bfloat16 && bank.scales.shape == shape
                && bank.biases.shape == shape
        }
        guard Self.lanesEnabled, Qwen4ExpAffineQMV.isEnabled(), x.ndim == 3,
            (2 ... 4).contains(x.dim(1)), valid(gate, [512, 16]), valid(up, [512, 16]),
            valid(gateLogit, [1, 32]), valid(routed, [256, 1024, 32])
        else { return nil }
        let rows = x.dim(1)
        guard routeOnce else {
            let out = Self.lanes(
                x, gate, up, gateLogit, routed, select: logits.reshaped(rows, 256), routes: true,
                quad: quad)
            return out.count == 5 ? (out[0], out[1], out[2], out[3], out[4]) : nil
        }
        guard let route = Qwen4ExpRouteOnce.apply(logits), route.ids.shape == [rows, 8],
            route.ids.dtype == .uint32
        else { return nil }
        let out = Self.lanes(x, gate, up, gateLogit, routed, select: route.ids, routes: false)
        return out.count == 3 ? (out[0], out[1], out[2], route.ids, route.scores) : nil
    }

    /// `select`: the ids `[rows, 8]`, or the router logits `[rows, 256]`.
    private static func lanes(
        _ x: MLXArray, _ gate: Packed, _ up: Packed, _ gateLogit: Packed, _ routed: Packed,
        select: MLXArray, routes: Bool, quad: Bool = false
    ) -> [MLXArray] {
        let rows = x.dim(1)
        return (quad ? quadKernel : routes ? routingLanesKernel : indexedLanesKernel)(
            [
                x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                gateLogit.weight, gateLogit.scales, gateLogit.biases,
                routed.weight, routed.scales, routed.biases, select,
            ],
            template: [
                ("T", DType.bfloat16),
                (
                    "PPT",
                    Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
                ),
                (
                    "PPT2",
                    Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
                ),
            ],
            grid: (32, 2 * rows, quad ? 641 : 128 + 1 + 8 * 128), threadGroup: (32, 2, 1),
            outputShapes: [[1, rows, 512], [1, rows, 1], [rows * 8, 512]]
                + (routes ? [[rows, 8], [rows, 8]] : []),
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16]
                + (routes ? [.uint32, .bfloat16] : []))
    }

    /// `contractionMatches` for these kernels: the bank where a different
    /// contraction in the row loops would change the result. Eight equal
    /// synthetic experts, so that the routing form can select them.
    static func lanesContractionMatches(
        rows: Int, routeOnce: Bool, quadTail: (([MLXArray]) -> [MLXArray])? = nil
    ) throws -> Bool {
        let p = contractionProblem(rows: rows, experts: 8)
        let (x, g, u, l, r) = (p.x, p.front.gate, p.front.up, p.front.gateLogit, p.front.routed)
        let ids = MLXArray.zeros([rows, 8], dtype: .uint32)
        guard
            let ref = Qwen4ExpAffineQMV.tryMoEFront(
                x: x, gate: g, up: u, gateLogit: l, routedGateUp: r, indices: ids, topK: 8,
                rowsAdjacent: true)
        else { return false }
        let select =
            routeOnce ? ids : p.front.logits.reshaped(rows, 256)
        let got = lanes(x, g, u, l, r, select: select, routes: !routeOnce, quad: quadTail != nil)
        if let quadTail {
            guard !routeOnce, let route = Qwen4ExpFusedRouter.apply(select) else { return false }
            let reference = [
                ref.swiglu, ref.gateLogit, ref.routed,
                route.expertIDs.reshaped(rows, 8), route.routeScores.reshaped(rows, 8),
            ]
            guard try matches(reference, got) else { return false }
            return try matches(quadTail(reference), quadTail(got))
        }
        guard got.count >= 3 else { return false }
        return try matches([ref.swiglu, ref.gateLogit, ref.routed], Array(got.prefix(3)))
    }

    static func contractionProblem(rows: Int, experts: Int) -> (front: Self, x: MLXArray) {
        var values = [Float](repeating: 0, count: rows * 2048)
        var scores = [Float](repeating: 0, count: rows * 256)
        for t in 0 ..< rows {
            let i = t * 2048 + (t % 2) * 2
            values[i] = 1
            values[i + 1] = 0x1p-23
            for k in 0 ..< 8 { scores[t * 256 + k] = 4 + Float(k) * 0.5 }
        }
        let x = MLXArray(values).reshaped(1, rows, 2048).asType(.bfloat16)
        func bank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
            let groups = Array(shape.dropLast()) + [2048 / gs]
            return (
                MLXArray.full(shape, values: pattern, dtype: .uint32),
                MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16), bits, gs
            )
        }
        let g = bank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
        let u = bank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
        let l = bank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
        let pattern = (0 ..< 1024).map { UInt32($0 < 512 ? 0x2211_2211 : 0x1122_1122) }
        let r = bank([experts, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        let logits = MLXArray(scores).reshaped(1, rows, 256).asType(.bfloat16)
        return (Self(gate: g, up: u, gateLogit: l, routed: r, logits: logits, adjacent: true), x)
    }

    private static let lanesInputs = [
        "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r", "s_r", "b_r",
    ]
    private static let indexedLanesKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lanes", inputNames: lanesInputs + ["idx"],
        outputNames: ["y", "yl", "yr"],
        source: lanesSource.replacingOccurrences(
            of: "/*EXPERT*/", with: "const uint expert = idx[slot];"),
        header: lanesHeader, ensureRowContiguous: true)
    private static let routingLanesKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lanes_routed", inputNames: lanesInputs + ["logits"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: lanesSource.replacingOccurrences(of: "/*EXPERT*/", with: lanesRouteSource),
        header: lanesHeader, ensureRowContiguous: true)

    private static let quadKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_folded_quad", inputNames: lanesInputs + ["logits"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: quadSource, header: lanesHeader, ensureRowContiguous: true)

    private static let sharedSource = """
        constexpr int BITS = 8, GS = 128, BITS2 = 8, GS2 = 64, BITS_R = 4, GS_R = 64;
        constexpr int K_SIZE = 2048, N_SIZE = 512, N2_SIZE = 1, I_SIZE = 512, TOPK = 8;
        constexpr bool EARLY_RANKS = true;
        constexpr int N_TILES = N_SIZE / 4, R_TILES = I_SIZE / 4;
        threadgroup T split_up[4];
        const uint n_tile = threadgroup_position_in_grid.z;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device T* x_row = x + int(b_idx) * K_SIZE;
        if (int(n_tile) < N_TILES) {
            const int out_row = int(n_tile) * 4;
            float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (sg == 0) {
              qwen4_qmv_rows<T, BITS, GS, PPT, K_SIZE, N_SIZE>(
                  x_row, w_g, s_g, b_g, out_row, lane, gate);
            } else {
              qwen4_qmv_rows<T, BITS, GS, PPT, K_SIZE, N_SIZE>(
                  x_row, w_u, s_u, b_u, out_row, lane, up);
            }
            // Each SIMD group reduces its own four rows before the barrier;
            // lane r then carries row r: sigmoid and product for a gate
            // row, the exchange for an up row.
            T value = T(0);
            #pragma clang loop unroll(full)
            for (int row = 0; row < 4; ++row) {
              const T reduced = T(simd_sum(sg == 0 ? gate[row] : up[row]));
              if (int(lane) == row) { value = reduced; }
            }
            if (lane < 4) {
              if (sg == 0) {
                const T s = Qwen4SharedSigmoid()(value);
                value = value * s;
              } else {
                split_up[lane] = value;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane < 4) {
              y[int(b_idx) * N_SIZE + out_row + int(lane)] = value * split_up[lane];
            }
        } else if (int(n_tile) == N_TILES) {
            if (sg != 0) { return; }
            float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            qwen4_qmv_rows<T, BITS2, GS2, PPT2, K_SIZE, N2_SIZE>(
                x_row, w_l, s_l, b_l, 0, lane, logit);
            const float r = simd_sum(logit[0]);
            if (lane == 0) { yl[int(b_idx)] = T(r); }
        } else {
        """

    private static let lanesSource = """
        \(sharedSource)
            const int t = int(n_tile) - N_TILES - 1;
            const int k = t / R_TILES;
            const int out_row = (t % R_TILES) * 4;
            const int slot = int(b_idx) * TOPK + k;
            /*EXPERT*/
            constexpr size_t row_w = size_t(K_SIZE * BITS_R / 8);
            constexpr size_t row_g = size_t(K_SIZE / GS_R);
            constexpr size_t expert_rows = size_t(2 * I_SIZE);
            const device uint32_t* we = (const device uint32_t*)(
                (const device uint8_t*)w_r + size_t(expert) * expert_rows * row_w);
            const device T* se = s_r + size_t(expert) * expert_rows * row_g;
            const device T* be = b_r + size_t(expert) * expert_rows * row_g;
            float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (sg == 0) {
              stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  x_row, we, se, be, out_row, lane, gate);
            } else {
              stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  x_row, (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),
                  se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);
            }
            // Each SIMD group reduces its own four rows before the barrier;
            // lane r then carries row r: sigmoid and product for a gate
            // row, the exchange for an up row.
            T value = T(0);
            #pragma clang loop unroll(full)
            for (int row = 0; row < 4; ++row) {
              const T reduced = T(simd_sum(sg == 0 ? gate[row] : up[row]));
              if (int(lane) == row) { value = reduced; }
            }
            if (lane < 4) {
              if (sg == 0) {
                const T s = Qwen4SharedSigmoid()(value);
                value = value * s;
              } else {
                split_up[lane] = value;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane < 4) {
              yr[size_t(slot) * I_SIZE + out_row + int(lane)] = value * split_up[lane];
            }
        }
        """

    // `qwen4FrontRouteSource`, unchanged.
    private static let lanesRouteSource = """
        // MLX's block_softmax_precise of the 256-wide row runs on 64
        // threads (two SIMD groups, four values a thread). Each SIMD group
        // here plays both: lane l holds thread l's values (v0) and thread
        // 32 + l's (v1), so every simd_max / simd_sum sees MLX's values in
        // its lane order, and the two partials meet in lanes 0 and 1 as in
        // MLX's threadgroup step. No barrier, no threadgroup memory.
        uint route_ids[8];
        bfloat route_scores[8];
        {
        \(routeKeys)
        \(routeRanks)
        """

    private static let routeKeys = """
          float v0[4];
          float v1[4];
          const device T* in = logits + size_t(b_idx) * 256;
          for (int i = 0; i < 4; i++) {
            v0[i] = float(in[int(lane) * 4 + i]);
            v1[i] = float(in[(32 + int(lane)) * 4 + i]);
          }
          float m0 = -metal::numeric_limits<float>::max();
          float m1 = -metal::numeric_limits<float>::max();
          for (int i = 0; i < 4; i++) {
            m0 = (m0 < v0[i]) ? v0[i] : m0;
            m1 = (m1 < v1[i]) ? v1[i] : m1;
          }
          m0 = simd_max(m0);
          m1 = simd_max(m1);
          const float maxval = simd_max(
              lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
          float n0 = 0;
          float n1 = 0;
          for (int i = 0; i < 4; i++) {
            float e0 = metal::fast::exp(v0[i] - maxval);
            v0[i] = e0;
            n0 += e0;
            float e1 = metal::fast::exp(v1[i] - maxval);
            v1[i] = e1;
            n1 += e1;
          }
          n0 = simd_sum(n0);
          n1 = simd_sum(n1);
          const float normalizer = 1 / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
          // Packed keys (see the fused router): probability bits with the
          // expert index, plus one; one simd_max a rank.
          uint keys[8];
          for (int i = 0; i < 4; i++) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
          }
        """

    private static let routeRanks = """
          float merged_probabilities[8];
          int merged_indices[8];
          // Slot k's expert is rank 7 - k (`route_ids` is the reversed rank
          // order), so a routed SIMD group stops after that rank
          // (EARLY_RANKS); the first slot's, which writes the row's ids and
          // scores, runs all eight. The same keys and steps either way.
          const int ranks = EARLY_RANKS ? 8 - k : 8;
          for (int rank = 0; rank < ranks; ++rank) {
            uint best = 0u;
            for (int j = 0; j < 8; ++j) {
              best = keys[j] > best ? keys[j] : best;
            }
            const uint winner = simd_max(best);
            const uint w = winner - 1u;
            merged_probabilities[rank] = as_type<float>(w & 0xFFFF0000u);
            merged_indices[rank] = int(w & 0xFFFFu);
            for (int j = 0; j < 8; ++j) {
              if (keys[j] == winner) { keys[j] = 0u; }
            }
          }
          if (ranks == 8) {
            bfloat rounded_denominator = bfloat(0.0f);
            for (int output = 0; output < 8; ++output) {
              rounded_denominator = bfloat(
                  float(rounded_denominator) + merged_probabilities[8 - 1 - output]);
            }
            for (int output = 0; output < 8; ++output) {
              int source = 8 - 1 - output;
              route_ids[output] = uint(merged_indices[source]);
              route_scores[output] = bfloat(
                  merged_probabilities[source] / float(rounded_denominator));
            }
          } else {
            route_ids[k] = uint(merged_indices[8 - 1 - k]);
          }
        }
        const uint expert = route_ids[k];
        if (t == 0 && sg == 0 && lane < 8) {
          for (int output = 0; output < 8; ++output) {
            if (int(lane) == output) {
              ids_out[int(b_idx) * 8 + output] = route_ids[output];
              scores_out[int(b_idx) * 8 + output] = route_scores[output];
            }
          }
        }
        """

    // Only the first SIMD group builds scores. All others need just the
    // last winning key. Both branches are uniform within each SIMD group.
    private static let quadSource = """
        \(sharedSource)
            const int t = int(n_tile) - N_TILES - 1;
            const int k = t / 64;
            const int slot = int(b_idx) * TOPK + k;
            const int n = 8 * (t % 64) + 4 * int(sg);
            uint selected;
            if (t == 0 && sg == 0) {
              \(lanesRouteSource)
              selected = expert;
            } else {
              \(routeKeys)
              uint winner = 0u;
              for (int rank = 0; rank < 8 - k; ++rank) {
                uint best = 0u;
                for (int j = 0; j < 8; ++j) {
                  best = keys[j] > best ? keys[j] : best;
                }
                winner = simd_max(best);
                for (int j = 0; j < 8; ++j) {
                  if (keys[j] == winner) { keys[j] = 0u; }
                }
              }
              selected = (winner - 1u) & 0xFFFFu;
            }

            float acc[8] = {};
            #pragma clang loop unroll(disable)
            for (int col = 0; col < K_SIZE; col += 512) {
              float xv[16];
              const float sum = stock_load_vector<T, 16, 4>(
                  x_row + col + 16 * lane, xv);
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                #pragma clang loop unroll(full)
                for (int h = 0; h < 2; ++h) {
                  const uint row = selected * 1024 + h * 512 + n + r;
                  const uint word = row * 256 + col / 8 + 2 * lane;
                  const uint meta = row * 32 + col / 64 + lane / 4;
                  const device uint8_t* wl = (const device uint8_t*)(w_r + word);
                  acc[4*h + r] += qmv_qdot<16, 4>(
                      wl, xv, float(s_r[meta]), float(b_r[meta]), sum);
                }
              }
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              const T g = T(simd_sum(acc[r]));
              const T u = T(simd_sum(acc[4 + r]));
              if (int(lane) == r) {
                const T activated = g * Qwen4SharedSigmoid()(g);
                yr[slot * I_SIZE + n + r] = activated * u;
              }
            }
        }
        """

    // The row loops of `Qwen4ExpAffineQMV`'s front for 4- and 8-bit banks.
    private static let lanesHeader = """
        using namespace metal;

        template <int bits>
        inline constexpr short qmv_pack_factor() {
            return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
        }

        template <int bits>
        inline constexpr short qmv_bytes_per_pack() {
            constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
            return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
        }

        template <typename T, int N, int bits>
        inline float qmv_load_vector(const device T* x, thread float* xt) {
            float sum = 0.0f;
            if (bits == 4) {
                for (int i = 0; i < N; i += 4) {
                    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                    xt[i] = x[i];
                    xt[i + 1] = x[i + 1] / 16.0f;
                    xt[i + 2] = x[i + 2] / 256.0f;
                    xt[i + 3] = x[i + 3] / 4096.0f;
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) {
                    sum += x[i];
                    xt[i] = x[i];
                }
            }
            return sum;
        }

        template <int N, int bits>
        inline float qmv_qdot(
            const device uint8_t* w,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
            float accum = 0.0f;
            if (bits == 4) {
                const device uint16_t* ws = (const device uint16_t*)w;
                for (int i = 0; i < N / 4; ++i) {
                    accum +=
                        (xt[4 * i] * (ws[i] & 0x000f)
                         + xt[4 * i + 1] * (ws[i] & 0x00f0)
                         + xt[4 * i + 2] * (ws[i] & 0x0f00)
                         + xt[4 * i + 3] * (ws[i] & 0xf000));
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
            }
            return scale * accum + sum * bias;
        }

        struct Qwen4SharedSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };

        template <typename T, int BITS, int GS, int PPT, int K, int N>
        inline void qwen4_qmv_rows(
            const device T* x_row, const device uint32_t* w, const device T* scales,
            const device T* biases, int out_row, uint lane, thread float* result) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int SCALE_STEP = GS / VPT;
          int in_vec_size_w = K * BP / PF;
          int in_vec_size_g = K / GS;
          const device uint8_t* ws = (const device uint8_t*)w
              + out_row * in_vec_size_w + int(lane) * PPT * BP;
          auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* xp = x_row + int(lane) * VPT;
          float xv[VPT];
          int k = 0;
          for (; k + BLOCK <= K; k += BLOCK) {
            float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
            for (int row = 0; row < 4; ++row) {
              if (out_row + row >= N) break;
              result[row] += qmv_qdot<VPT, BITS>(
                  ws + row * in_vec_size_w, xv,
                  float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
            }
            ws += BLOCK * BP / PF;
            sc += BLOCK / GS;
            bs += BLOCK / GS;
            xp += BLOCK;
          }
        }

        template <typename T, int N, int bits>
        inline float stock_load_vector(const device T* x, thread float* xt) {
          float sum = 0.0f;
          if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
              sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
              xt[i] = x[i];
              xt[i + 1] = x[i + 1] / 16.0f;
              xt[i + 2] = x[i + 2] / 256.0f;
              xt[i + 3] = x[i + 3] / 4096.0f;
            }
          } else if (bits == 8) {
            for (int i = 0; i < N; i++) {
              sum += x[i];
              xt[i] = x[i];
            }
          }
          return sum;
        }

        template <typename T, int BITS, int GS, int K, int N>
        inline void stock_qmv_fast_rows(
            const device T* x_row, const device uint32_t* w, const device T* scales,
            const device T* biases, int out_row, uint lane, thread float* result) {
          constexpr int PPT = 2;
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int SCALE_STEP = GS / VPT;
          const int in_vec_size_w = K * BP / PF;
          const int in_vec_size_g = K / GS;
          const device uint8_t* ws = (const device uint8_t*)w
              + out_row * in_vec_size_w + int(lane) * PPT * BP;
          const device T* sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* xp = x_row + int(lane) * VPT;
          float xv[VPT];
          for (int k = 0; k < K; k += BLOCK) {
            float sum = stock_load_vector<T, VPT, BITS>(xp, xv);
            for (int row = 0; row < 4; row++) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              float s = sc[row * in_vec_size_g];
              float b = bs[row * in_vec_size_g];
              result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
            }
            ws += BLOCK * BP / PF;
            sc += BLOCK / GS;
            bs += BLOCK / GS;
            xp += BLOCK;
          }
        }
        """
}
