// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact 8-token paired MoE deduplication (`Qwen4ExpPairDedup8`).
//
// Across two adjacent 4-token verify windows (8 tokens x top-8 = 64 routed slots),
// ~42-50% of routed expert selections repeat across tokens (~32-37 unique experts out
// of 256). Rather than running 8,192 redundant 256-way softmax+top-8 routes and reading
// duplicate 4-bit expert weights (and 8x shared weights) across independent threadgroups:
//
//   1. `qwen4_pair_route_compact8` (1 TG, 8 SGs = 256 threads): runs the exact
//      per-token softmax + top-8 (`scalarLaneRoute` bit-exact) into TG memory, then
//      thread `e = 0..255` scans all 64 slots in parallel to produce monotonically
//      sorted `u_expert[64]`, 8-bit `u_tok_mask[64]`, packed 4-bit `u_tok_ranks[64]`,
//      and `u_count[1]`.
//   2. `qwen4_pair_dedup_front8` (`DARKBLOOM_QWEN4_PAIR_DEDUP_FRONT=1`, kill `=0`):
//      reads shared `gate`/`up` weights once per 4-token chunk, `gateLogit` once, and
//      each unique routed expert's 4-bit `gateUp` weights ONCE across up to 4 active
//      tokens (fast path for `popcount == 1`, L1-resident second pass for `5..8`), using
//      the exact `stock_load_vector`, `qwen4_magic_u`, `qwen4_lane_sum<4>` and
//      `Qwen4SharedSigmoid` order.
//   3. `qwen4_pair_dedup_tail8` + `qwen4_pair_combine8` (`DARKBLOOM_QWEN4_PAIR_DEDUP_TAIL=1`,
//      kill `=0`): `K=512` fits in a single `32*16` lane tile so each unique expert's
//      4-bit `down` weight is loaded ONCE into registers and reused across every slot in
//      `u_tok_mask[u]` (4 SGs/TG sharing `xr` in L1), writing pre-weighted `ys` and `yr`,
//      followed by a 16-TG vectorized `bfloat4` combine in exact sequential BF16 order.
//
// Bit-checked at load against the stock paired front & tail on real banks, tied/shared
// synthetic routes, and the contraction bank; no load-time timing race.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPairDedup8 {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let frontEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PAIR_DEDUP_FRONT")
    static let tailEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PAIR_DEDUP_TAIL")

    struct Plan {
        let routeCompact: Launch?
        let compactOnly: Launch?
        let front: Launch?
        let tail: Launch?
        let combine: Launch?
    }

    // MARK: - Launches

    static func routeCompactLaunch() -> Launch {
        routeCompactKernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: [[8, 8], [8, 8], [64], [64], [64], [1]],
            outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32, .uint32])
    }

    static func compactOnlyLaunch() -> Launch {
        compactOnlyKernel.prepare(
            grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: [[64], [64], [64], [1]],
            outputDTypes: [.uint32, .uint32, .uint32, .uint32])
    }

    static func dedupFrontLaunch() -> Launch? {
        guard Qwen4ExpLaneSums.on("front") else { return nil }
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        guard (1 ... 2).contains(packs), (1 ... 2).contains(logitPacks) else { return nil }
        return dedupFrontKernel.prepare(
            template: [("T", DType.bfloat16), ("PPT", packs), ("PPT2", logitPacks)],
            grid: (32, 2 * 66, 128), threadGroup: (32, 2, 1),
            outputShapes: [[1, 8, 512], [1, 8, 1], [64, 512]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
    }

    static func dedupTailLaunch() -> Launch? {
        guard Qwen4ExpLaneSums.on("tail") else { return nil }
        return dedupTailKernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 4 * 65, 128), threadGroup: (32, 4, 1),
            outputShapes: [[8, 2048], [64, 2048]],
            outputDTypes: [.bfloat16, .bfloat16])
    }

    static func combineLaunch() -> Launch {
        combineKernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (512, 8, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]],
            outputDTypes: [.bfloat16, .bfloat16])
    }

    /// Contraction check for `routeCompact` + `dedupFront` against the stock
    /// paired front launch on the synthetic 8-expert contraction bank.
    static func contractionMatches(
        routeCompact: Launch, dedupFront: Launch, stockFront: Launch
    ) throws -> Bool {
        typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
        var values = [Float](repeating: 0, count: 8 * 2048)
        var scores = [Float](repeating: 0, count: 8 * 256)
        for t in 0 ..< 8 {
            let i = t * 2048 + (t % 2) * 2
            values[i] = 1
            values[i + 1] = 0x1p-23
            for k in 0 ..< 8 { scores[t * 256 + k] = 4 + Float(k) * 0.5 }
        }
        let x = MLXArray(values).reshaped(2, 4, 2048).asType(.bfloat16)
        let logits = MLXArray(scores).reshaped(2, 4, 256).asType(.bfloat16)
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
        let r = bank([8, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        let w0 = contiguous(x[0 ..< 1])
        let w1 = contiguous(x[1 ..< 2])
        let l0 = contiguous(logits[0 ..< 1]).reshaped(4, 256)
        let l1 = contiguous(logits[1 ..< 2]).reshaped(4, 256)
        var baseInputs = [w0, w1]
        for q in [g, u, l, r] { baseInputs += [q.weight, q.scales, q.biases] }
        let want = stockFront(baseInputs + [l0, l1])
        let rc = routeCompact([l0, l1])
        guard want.count == 5, rc.count == 6 else { return false }
        let gotFront = dedupFront(baseInputs + [rc[2], rc[3], rc[4], rc[5]])
        guard gotFront.count == 3 else { return false }
        return try Qwen4ExpExpertFront.matches(
            want, [gotFront[0], gotFront[1], gotFront[2], rc[0], rc[1]])
    }

    // MARK: - Metal Kernels

    private static let routeCompactKernel = MLXFast.metalKernel(
        name: "qwen4_pair_route_compact8",
        inputNames: ["logits", "logits2"],
        outputNames: ["ids_out", "scores_out", "u_expert", "u_tok_mask", "u_tok_ranks", "u_count"],
        source: routeCompactSource,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let compactOnlyKernel = MLXFast.metalKernel(
        name: "qwen4_pair_compact_only8",
        inputNames: ["idx"],
        outputNames: ["u_expert", "u_tok_mask", "u_tok_ranks", "u_count"],
        source: compactOnlySource,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let dedupFrontKernel = MLXFast.metalKernel(
        name: "qwen4_pair_dedup_front8",
        inputNames: [
            "x", "x2",
            "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r",
            "u_expert", "u_tok_mask", "u_tok_ranks", "u_count",
        ],
        outputNames: ["y", "yl", "yr"],
        source: dedupFrontSource,
        header: Qwen4ExpExpertFront.lanesHeader + "\n"
            + Qwen4ExpExpertFront.pairHeader + "\n"
            + Qwen4ExpLaneSums.header + "\n"
            + frontQdotHeader,
        ensureRowContiguous: true)

    private static let dedupTailKernel = MLXFast.metalKernel(
        name: "qwen4_pair_dedup_tail8",
        inputNames: [
            "xs", "w_s", "s_s", "b_s",
            "xr", "u_expert", "u_tok_mask", "u_tok_ranks", "u_count",
            "w_r", "s_r", "b_r",
            "scores", "gate",
        ],
        outputNames: ["ys", "yr"],
        source: dedupTailSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n"
            + Qwen4ExpLaneSums.header + "\n"
            + Qwen4ExpExpertTail.tailVecHelpers + "\n"
            + tailDedupHeader,
        ensureRowContiguous: true)

    private static let combineKernel = MLXFast.metalKernel(
        name: "qwen4_pair_combine8",
        inputNames: ["ys", "yr"],
        outputNames: ["y", "y2"],
        source: combineSource,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    // MARK: - Metal Sources

    private static let routeCompactSource = """
        const uint b_idx = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uint tg_ids[64];
        threadgroup uint tg_sg_counts[8];

        // Phase 1: exact `scalarLaneRoute` per token (8 SGs = 8 tokens).
        {
          float v0[4];
          float v1[4];
          const device T* in = (b_idx < 4u ? logits : logits2) + size_t(b_idx % 4u) * 256u;
          for (int i = 0; i < 4; ++i) {
            v0[i] = float(in[int(lane) * 4 + i]);
            v1[i] = float(in[(32 + int(lane)) * 4 + i]);
          }
          float m0 = -metal::numeric_limits<float>::max();
          float m1 = -metal::numeric_limits<float>::max();
          for (int i = 0; i < 4; ++i) {
            m0 = (m0 < v0[i]) ? v0[i] : m0;
            m1 = (m1 < v1[i]) ? v1[i] : m1;
          }
          m0 = simd_max(m0);
          m1 = simd_max(m1);
          const float maxval = simd_max(
              lane == 0u ? m0 : (lane == 1u ? m1 : -metal::numeric_limits<float>::infinity()));
          float n0 = 0.0f;
          float n1 = 0.0f;
          for (int i = 0; i < 4; ++i) {
            float e0 = metal::fast::exp(v0[i] - maxval);
            v0[i] = e0;
            n0 += e0;
            float e1 = metal::fast::exp(v1[i] - maxval);
            v1[i] = e1;
            n1 += e1;
          }
          n0 = simd_sum(n0);
          n1 = simd_sum(n1);
          const float normalizer = 1.0f / simd_sum(lane == 0u ? n0 : (lane == 1u ? n1 : 0.0f));
          uint keys[8];
          for (int i = 0; i < 4; ++i) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
          }
          uint own = 0u;
          for (int rank = 0; rank < 8; ++rank) {
            uint best = 0u;
            for (int j = 0; j < 8; ++j) { best = max(best, keys[j]); }
            const uint winner = simd_max(best);
            for (int j = 0; j < 8; ++j) { if (keys[j] == winner) keys[j] = 0u; }
            if (int(lane) == 7 - rank) own = winner - 1u;
          }
          const float prob = as_type<float>(own & 0xFFFF0000u);
          bfloat denominator = bfloat(0.0f);
          for (int output = 0; output < 8; ++output) {
            denominator = bfloat(float(denominator) + simd_shuffle(prob, ushort(output)));
          }
          if (lane < 8u) {
            const uint eid = own & 0xFFFFu;
            ids_out[b_idx * 8u + lane] = eid;
            scores_out[b_idx * 8u + lane] = bfloat(prob / float(denominator));
            tg_ids[b_idx * 8u + lane] = eid;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: 256 threads = 256 experts. Thread `e` scans all 64 slots via TG broadcast.
        const uint e = b_idx * 32u + lane;
        uint mask = 0u;
        uint ranks = 0u;
        for (uint t = 0u; t < 8u; ++t) {
          #pragma unroll
          for (uint k = 0u; k < 8u; ++k) {
            if (tg_ids[t * 8u + k] == e) {
              mask |= (1u << t);
              ranks |= (k << (t * 4u));
            }
          }
        }
        const bool used = (mask != 0u);
        const uint sg_off = simd_prefix_exclusive_sum(uint(used));
        const uint sg_tot = simd_sum(uint(used));
        if (lane == 0u) tg_sg_counts[b_idx] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
          if (s < b_idx) base += tg_sg_counts[s];
        }
        if (used) {
          const uint out_idx = base + sg_off;
          u_expert[out_idx] = e;
          u_tok_mask[out_idx] = mask;
          u_tok_ranks[out_idx] = ranks;
        }
        if (b_idx == 7u && lane == 31u) {
          u_count[0] = base + sg_tot;
        }
        """

    private static let compactOnlySource = """
        const uint b_idx = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uint tg_ids[64];
        threadgroup uint tg_sg_counts[8];
        if (lane < 8u) {
          tg_ids[b_idx * 8u + lane] = idx[b_idx * 8u + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint e = b_idx * 32u + lane;
        uint mask = 0u;
        uint ranks = 0u;
        for (uint t = 0u; t < 8u; ++t) {
          #pragma unroll
          for (uint k = 0u; k < 8u; ++k) {
            if (tg_ids[t * 8u + k] == e) {
              mask |= (1u << t);
              ranks |= (k << (t * 4u));
            }
          }
        }
        const bool used = (mask != 0u);
        const uint sg_off = simd_prefix_exclusive_sum(uint(used));
        const uint sg_tot = simd_sum(uint(used));
        if (lane == 0u) tg_sg_counts[b_idx] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
          if (s < b_idx) base += tg_sg_counts[s];
        }
        if (used) {
          const uint out_idx = base + sg_off;
          u_expert[out_idx] = e;
          u_tok_mask[out_idx] = mask;
          u_tok_ranks[out_idx] = ranks;
        }
        if (b_idx == 7u && lane == 31u) {
          u_count[0] = base + sg_tot;
        }
        """

    private static let frontQdotHeader = """
        static_assert(alignof(packed_uint2) == 4, "packed weights need scalar alignment");

        inline float pair_front_qdot4(
            const thread uint2& packed, const thread float* xt, float scale, float bias,
            float sum) {
          const ushort4 ws = as_type<ushort4>(packed);
          float accum = 0.0f;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
        #if QWEN4_MAGIC_DECODE
            accum +=
                (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                 + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                 + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                 + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
        #else
            accum +=
                (xt[4 * i] * (ws[i] & 0x000fu)
                 + xt[4 * i + 1] * (ws[i] & 0x00f0u)
                 + xt[4 * i + 2] * (ws[i] & 0x0f00u)
                 + xt[4 * i + 3] * (ws[i] & 0xf000u));
        #endif
          }
          return scale * accum + sum * bias;
        }

        template <int N>
        inline float pair_front_qdot8(
            const thread uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
          float accum = 0.0f;
          #pragma unroll
          for (int i = 0; i < N; ++i) {
            accum += xt[i] * w[i];
          }
          return scale * accum + sum * bias;
        }
        """

    private static let dedupFrontSource = """
        constexpr int K_SIZE = 2048;
        constexpr int N_SIZE = 512;
        constexpr int I_SIZE = 512;
        const uint job = threadgroup_position_in_grid.y;
        const uint tile = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        // Job 0: shared expert gate + up (8-bit, GS=128), reading weights ONCE per 4-token chunk.
        if (job == 0u) {
          constexpr int VPT = 4 * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int STEP = 128 / VPT;
          const int out_row = int(tile) * 4 + int(sg) * 2;
          for (uint tBase = 0u; tBase < 8u; tBase += 4u) {
            float acc_g[4][2] = {};
            float acc_u[4][2] = {};
            if constexpr (PPT == 2) {
              const device uint8_t* g8 = (const device uint8_t*)w_g
                  + size_t(out_row) * 2048u + size_t(lane) * 8u;
              const device uint8_t* u8 = (const device uint8_t*)w_u
                  + size_t(out_row) * 2048u + size_t(lane) * 8u;
              const int gi = out_row * 16 + int(lane >> 4);
              for (int k = 0; k < K_SIZE; k += 256) {
                uint2 wg_w[2], wu_w[2];
                T sg_c[2], bg_c[2], su_c[2], bu_c[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                  const int o = r * 2048 + k;
                  const int og = gi + r * 16 + (k >> 7);
                  wg_w[r] = uint2(*(const device packed_uint2*)(g8 + o));
                  wu_w[r] = uint2(*(const device packed_uint2*)(u8 + o));
                  sg_c[r] = s_g[og]; bg_c[r] = b_g[og];
                  su_c[r] = s_u[og]; bu_c[r] = b_u[og];
                }
                #pragma unroll
                for (uint ti = 0u; ti < 4u; ++ti) {
                  const uint t = tBase + ti;
                  const device T* xp = (t < 4u ? x : x2) + int(t % 4u) * K_SIZE + k + int(lane) * 8;
                  float xv[8];
                  const float sum = pair_load_vector8<T>(xp, xv);
                  #pragma unroll
                  for (int r = 0; r < 2; ++r) {
                    acc_g[ti][r] += pair_qdot8(wg_w[r], xv, float(sg_c[r]), float(bg_c[r]), sum);
                    acc_u[ti][r] += pair_qdot8(wu_w[r], xv, float(su_c[r]), float(bu_c[r]), sum);
                  }
                }
              }
            } else {
              for (int k = 0; k < K_SIZE; k += BLOCK) {
                uint wg_w[2][PPT];
                uint wu_w[2][PPT];
                float sg_c[2], bg_c[2], su_c[2], bu_c[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                  const int ow = (out_row + r) * 512 + (k / 4) + int(lane) * PPT;
                  const int og = (out_row + r) * 16 + (k / 128) + int(lane) / STEP;
                  #pragma unroll
                  for (int p = 0; p < PPT; ++p) {
                    wg_w[r][p] = w_g[ow + p];
                    wu_w[r][p] = w_u[ow + p];
                  }
                  sg_c[r] = float(s_g[og]);
                  bg_c[r] = float(b_g[og]);
                  su_c[r] = float(s_u[og]);
                  bu_c[r] = float(b_u[og]);
                }
                #pragma unroll
                for (uint ti = 0u; ti < 4u; ++ti) {
                  const uint t = tBase + ti;
                  const device T* xp = (t < 4u ? x : x2) + int(t % 4u) * K_SIZE + k + int(lane) * VPT;
                  float xv[VPT];
                  const float sum = stock_load_vector<T, VPT, 8>(xp, xv);
                  #pragma unroll
                  for (int r = 0; r < 2; ++r) {
                    acc_g[ti][r] += pair_front_qdot8<VPT>(
                        (const thread uint8_t*)&wg_w[r][0], xv, sg_c[r], bg_c[r], sum);
                    acc_u[ti][r] += pair_front_qdot8<VPT>(
                        (const thread uint8_t*)&wu_w[r][0], xv, su_c[r], bu_c[r], sum);
                  }
                }
              }
            }
            #pragma unroll
            for (uint ti = 0u; ti < 4u; ++ti) {
              const uint t = tBase + ti;
              float v4[4] = {acc_g[ti][0], acc_g[ti][1], acc_u[ti][0], acc_u[ti][1]};
              const float s4 = qwen4_lane_sum<4>(v4, lane);
              const T g = T(s4);
              const T u_v = T(simd_shuffle_down(s4, ushort(2)));
              if (lane < 2u) {
                const T sv = Qwen4SharedSigmoid()(g);
                const T v = g * sv;
                y[t * uint(N_SIZE) + uint(out_row) + lane] = v * u_v;
              }
            }
          }
          return;
        }

        // Job 1: shared gateLogit (`1 x 2048 @ 8-bit, GS=64`), 1 SG handles all 8 tokens.
        if (job == 1u) {
          if (tile != 0u || sg != 0u) return;
          if constexpr (PPT2 == 1) {
            float acc[8] = {};
            for (int k = 0; k < K_SIZE; k += 128) {
              const uint word = w_l[(k >> 2) + int(lane)];
              const int q = (k >> 6) + int(lane >> 4);
              const float sc = float(s_l[q]);
              const float bs = float(b_l[q]);
              const half4 w4 = half4(as_type<uchar4>(word));
              #pragma unroll
              for (int t = 0; t < 8; ++t) {
                const device T* xp = (t < 4 ? x : x2) + size_t(t & 3) * 2048u + size_t(k) + size_t(lane) * 4u;
                const float4 vx = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)xp)));
                float sum = 0.0f;
                sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
                float accum = 0.0f;
                accum += vx[0] * float(w4[0]);
                accum += vx[1] * float(w4[1]);
                accum += vx[2] * float(w4[2]);
                accum += vx[3] * float(w4[3]);
                acc[t] += sc * accum + sum * bs;
              }
            }
            const float val = qwen4_lane_sum<8>(acc, lane);
            if (lane < 8u) yl[lane] = T(val);
          } else {
            for (uint t = 0u; t < 8u; ++t) {
              const device T* x_row = (t < 4u ? x : x2) + int(t % 4u) * K_SIZE;
              float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              qwen4_qmv_rows<T, 8, 64, PPT2, K_SIZE, 1>(x_row, w_l, s_l, b_l, 0, lane, logit);
              const float r = simd_sum(logit[0]);
              if (lane == 0u) yl[t] = T(r);
            }
          }
          return;
        }

        // Jobs 2..65: unique routed expert `u = job - 2`, QR=2 gate + 2 up rows per SG.
        const uint u = job - 2u;
        if (u >= u_count[0]) return;
        const uint expert = u_expert[u];
        const uint full_mask = u_tok_mask[u];
        const uint ranks = u_tok_ranks[u];
        const int out_row = int(tile) * 4 + int(sg) * 2;
        const size_t exp_base = size_t(expert) * size_t(2 * I_SIZE);
        const device uint32_t* we = w_r + exp_base * 256u;
        const device T* se = s_r + exp_base * 32u;
        const device T* be = b_r + exp_base * 32u;

        // Fast path: expert used by exactly 1 token (~45% of unique experts).
        if ((full_mask & (full_mask - 1u)) == 0u) {
          const uint t = ctz(full_mask);
          const uint k_rank = (ranks >> (t * 4u)) & 0xFu;
          const size_t slot = size_t(t * 8u + k_rank);
          const device T* x_row = (t < 4u ? x : x2) + int(t % 4u) * K_SIZE;
          float gate[2] = {0.0f, 0.0f};
          float up[2] = {0.0f, 0.0f};
          pair_rows<T, 4, 64, 2, K_SIZE, 2>(
              x_row, we, se, be,
              we + size_t(I_SIZE) * 256u, se + size_t(I_SIZE) * 32u, be + size_t(I_SIZE) * 32u,
              out_row, lane, gate, up);
          float v4[4] = {gate[0], gate[1], up[0], up[1]};
          const float s4 = qwen4_lane_sum<4>(v4, lane);
          const T g = T(s4);
          const T u_v = T(simd_shuffle_down(s4, ushort(2)));
          if (lane < 2u) {
            const T sv = Qwen4SharedSigmoid()(g);
            const T v = g * sv;
            yr[slot * size_t(I_SIZE) + size_t(out_row) + size_t(lane)] = v * u_v;
          }
          return;
        }

        // Deduplicated path: expert shared by 2..8 tokens. Process in register-safe chunks of <= 4.
        const device uint32_t* we_g = we + size_t(out_row) * 256u + size_t(lane) * 2u;
        const device T* se_g = se + size_t(out_row) * 32u + size_t(lane / 4u);
        const device T* be_g = be + size_t(out_row) * 32u + size_t(lane / 4u);
        const device uint32_t* we_u = we_g + size_t(I_SIZE) * 256u;
        const device T* se_u = se_g + size_t(I_SIZE) * 32u;
        const device T* be_u = be_g + size_t(I_SIZE) * 32u;

        uint rem = full_mask;
        while (rem != 0u) {
          uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
          uint ntok = 0u;
          if (rem != 0u) { t0 = ctz(rem); rem &= rem - 1u; ntok = 1u; }
          if (rem != 0u) { t1 = ctz(rem); rem &= rem - 1u; ntok = 2u; }
          if (rem != 0u) { t2 = ctz(rem); rem &= rem - 1u; ntok = 3u; }
          if (rem != 0u) { t3 = ctz(rem); rem &= rem - 1u; ntok = 4u; }
          const uint toks[4] = {t0, t1, t2, t3};
          float acc_g[4][2] = {};
          float acc_u[4][2] = {};
          for (int k = 0; k < K_SIZE; k += 512) {
            uint2 wg[2], wu[2];
            float sg_c[2], bg_c[2], su_c[2], bu_c[2];
            const size_t kw = size_t(k / 8);
            const size_t kg = size_t(k / 64);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
              const size_t rw = size_t(r) * 256u + kw;
              const size_t rg = size_t(r) * 32u + kg;
              wg[r] = uint2(*(const device packed_uint2*)(we_g + rw));
              wu[r] = uint2(*(const device packed_uint2*)(we_u + rw));
              sg_c[r] = float(se_g[rg]);
              bg_c[r] = float(be_g[rg]);
              su_c[r] = float(se_u[rg]);
              bu_c[r] = float(be_u[rg]);
            }
            #pragma unroll
            for (uint ti = 0u; ti < 4u; ++ti) {
              if (ti >= ntok) break;
              const uint t = toks[ti];
              const device T* xp = (t < 4u ? x : x2) + int(t % 4u) * K_SIZE + k + int(lane) * 16;
              float xv[16];
              const float sum = pair_load_vector4<T>(xp, xv);
              #pragma unroll
              for (int r = 0; r < 2; ++r) {
                acc_g[ti][r] += pair_front_qdot4(wg[r], xv, sg_c[r], bg_c[r], sum);
                acc_u[ti][r] += pair_front_qdot4(wu[r], xv, su_c[r], bu_c[r], sum);
              }
            }
          }
          #pragma unroll
          for (uint ti = 0u; ti < 4u; ++ti) {
            if (ti >= ntok) break;
            const uint t = toks[ti];
            const uint k_rank = (ranks >> (t * 4u)) & 0xFu;
            const size_t slot = size_t(t * 8u + k_rank);
            float v4[4] = {acc_g[ti][0], acc_g[ti][1], acc_u[ti][0], acc_u[ti][1]};
            const float s4 = qwen4_lane_sum<4>(v4, lane);
            const T g = T(s4);
            const T u_v = T(simd_shuffle_down(s4, ushort(2)));
            if (lane < 2u) {
              const T sv = Qwen4SharedSigmoid()(g);
              const T v = g * sv;
              yr[slot * size_t(I_SIZE) + size_t(out_row) + size_t(lane)] = v * u_v;
            }
          }
        }
        """

    private static let tailDedupHeader = Qwen4ExpMagicDecode.define + """
        static_assert(alignof(packed_uint2) == 4, "packed weights need scalar alignment");

        #if QWEN4_MAGIC_DECODE
        inline float pair_tail_qdot4(
            const thread uint2& packed, const thread float* xt, float scale, float bias,
            float sum) {
          const ushort4 ws = as_type<ushort4>(packed);
          float accum = 0.0f;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            accum +=
                (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                 + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                 + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                 + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
          }
          return scale * accum + sum * bias;
        }
        #endif

        """

    private static let dedupTailSource = """
        constexpr uint N = 2048u;
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * 16u + simdgroup_index_in_threadgroup * 4u;
        const uint lane = thread_index_in_simdgroup;

        // Job 0: shared expert down (8-bit, GS=128, K=512), 2 chunks of 4 tokens.
        if (job == 0u) {
          for (uint tBase = 0u; tBase < 8u; tBase += 4u) {
            float acc[4][4] = {};
            #pragma unroll
            for (uint col = 0u; col < 512u; col += 256u) {
              uint2 words[4];
              float s[4], b[4];
              #pragma unroll
              for (uint r = 0u; r < 4u; ++r) {
                const uint p = (n + r) * 128u + col / 4u + lane * 2u;
                const uint g = (n + r) * 4u + (col + lane * 8u) / 128u;
                words[r] = uint2(*(const device packed_uint2*)(w_s + p));
                s[r] = float(s_s[g]);
                b[r] = float(b_s[g]);
              }
              #pragma unroll
              for (uint ti = 0u; ti < 4u; ++ti) {
                const uint t = tBase + ti;
                float xv[8];
                const float sum = tail_load_vector<T, 8, 8>(
                    xs + t * 512u + col + lane * 8u, xv);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                  acc[ti][r] += tail_qdot8(words[r], xv, s[r], b[r], sum);
                }
              }
            }
            #pragma unroll
            for (uint ti = 0u; ti < 4u; ++ti) {
              const uint t = tBase + ti;
              const T val = T(qwen4_lane_sum<4>(acc[ti], lane));
              if (lane < 4u) {
                const T sg_gate = DedupSharedSigmoid()(gate[t]);
                ys[t * N + n + lane] = sg_gate * val;
              }
            }
          }
          return;
        }

        // Jobs 1..64: unique routed expert `u = job - 1`, single K=512 tile loaded ONCE.
        const uint u = job - 1u;
        if (u >= u_count[0]) return;
        const uint expert = u_expert[u];
        uint mask = u_tok_mask[u];
        const uint ranks = u_tok_ranks[u];
        const uint first = expert * N + n;

        uint2 words[4];
        float s[4], b[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
          const uint p = (first + r) * 64u + lane * 2u;
          const uint g = (first + r) * 8u + lane / 4u;
          words[r] = uint2(*(const device packed_uint2*)(w_r + p));
          s[r] = float(s_r[g]);
          b[r] = float(b_r[g]);
        }

        while (mask != 0u) {
          const uint t = ctz(mask);
          mask &= mask - 1u;
          const uint k = (ranks >> (t * 4u)) & 0xFu;
          const uint slot = t * 8u + k;
          float xv[16];
          const float sum = tail_load_vector<T, 16, 4>(
              xr + slot * 512u + lane * 16u, xv);
          float acc[4];
          #pragma unroll
          for (uint r = 0u; r < 4u; ++r) {
        #if QWEN4_MAGIC_DECODE
            acc[r] = pair_tail_qdot4(words[r], xv, s[r], b[r], sum);
        #else
            acc[r] = dedup_qmv_qdot_bytes<16, 4>(
                (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
        #endif
          }
          const T val = T(qwen4_lane_sum<4>(acc, lane));
          if (lane < 4u) {
            yr[slot * N + n + lane] = T(float(val) * float(scores[slot]));
          }
        }
        """

    private static let combineSource = """
        const uint c = thread_position_in_grid.x * 4u;
        const uint t = thread_position_in_grid.y;
        T a0 = T(0.0f), a1 = T(0.0f), a2 = T(0.0f), a3 = T(0.0f);
        const size_t base = size_t(t * 8u) * 2048u + size_t(c);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
          const device packed_ushort4* p = (const device packed_ushort4*)(yr + base + size_t(k) * 2048u);
          const vec<T, 4> v = as_type<vec<T, 4>>(ushort4(*p));
          a0 = T(float(a0) + float(v[0]));
          a1 = T(float(a1) + float(v[1]));
          a2 = T(float(a2) + float(v[2]));
          a3 = T(float(a3) + float(v[3]));
        }
        const device packed_ushort4* sp = (const device packed_ushort4*)(ys + size_t(t) * 2048u + size_t(c));
        const vec<T, 4> sv = as_type<vec<T, 4>>(ushort4(*sp));
        const vec<T, 4> out = vec<T, 4>(a0 + sv[0], a1 + sv[1], a2 + sv[2], a3 + sv[3]);
        device packed_ushort4* dst = (device packed_ushort4*)((t < 4u ? y : y2) + size_t(t & 3u) * 2048u + size_t(c));
        *dst = packed_ushort4(as_type<ushort4>(out));
        """
}
