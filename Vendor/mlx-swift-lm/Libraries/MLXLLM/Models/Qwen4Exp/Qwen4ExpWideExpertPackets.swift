// Copyright © 2026 Eigen Labs / Darkbloom.

import MLX

/// One work list for the wide routed front and down projections. An expert
/// with more than four assignments can reuse a weight tile across eight.
/// Short packets keep the existing projection routines. Long packets hold
/// fewer channels in registers at once and keep the original slot indices.
enum Qwen4ExpWideExpertPackets {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    struct Plan {
        let front: Qwen4ExpWideGroupFront.Launches
        let tail: Qwen4ExpWideGroupTail.Launches
    }

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_EXPERT_PACKETS8")
    static let splitEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_EXPERT_PACKETS8_SPLIT")

    /// An expert leaves at most seven padding entries in its final packet.
    static func capacity(rows: Int) -> Int { rows + 7 * 256 / 8 }

    static func routeLaunch(rows: Int, split: Bool) -> Launch {
        let capacity = Self.capacity(rows: rows)
        if split {
            return splitRoute.prepare(
                template: [("W", rows), ("CAP", capacity)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[2 * capacity], [8 * capacity], [2], [8 * rows]],
                outputDTypes: [.uint32, .uint32, .uint32, .uint32])
        }
        return route.prepare(
            template: [("W", rows)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: [[capacity], [4 * capacity], [1]],
            outputDTypes: [.uint32, .uint32, .uint32])
    }

    private static let route = MLXFast.metalKernel(
        name: "qwen4_wide_expert_route_eight", inputNames: ["idx"],
        outputNames: ["jobs", "slots", "job_count"], source: """
            constexpr uint ASSIGNMENTS = uint(W) * 8u;
            constexpr uint PASSES = (ASSIGNMENTS + 255u) / 256u;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tid = sg * 32u + lane;
            threadgroup atomic_uint counts[256];
            threadgroup uint starts[256], totals[8];
            threadgroup ushort sorted[ASSIGNMENTS + 7u * 256u];
            atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint experts[PASSES], positions[PASSES];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < PASSES; ++q) {
              const uint slot = tid + 256u * q;
              if (slot < ASSIGNMENTS) {
                const uint expert = idx[slot] & 255u;
                experts[q] = expert;
                positions[q] = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint count = atomic_load_explicit(counts + tid, memory_order_relaxed);
            const uint packets = (count + 7u) / 8u;
            const uint offset = simd_prefix_exclusive_sum(packets);
            if (lane == 31u) totals[sg] = offset + packets;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint prefix = simd_prefix_exclusive_sum(lane < 8u ? totals[lane] : 0u);
            const uint first = simd_broadcast(prefix, ushort(sg)) + offset;
            if (tid == 8u) job_count[0] = prefix;
            starts[tid] = first * 8u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < PASSES; ++q) {
              const uint slot = tid + 256u * q;
              if (slot < ASSIGNMENTS) sorted[starts[experts[q]] + positions[q]] = ushort(slot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0; j < packets; ++j) {
              const uint job = first + j;
              const uint live = min(8u, count - 8u * j);
              uint4 packed = uint4(0u);
              for (uint k = 0; k < live; ++k) {
                packed[k >> 1] |= uint(sorted[8u * job + k]) << (16u * (k & 1u));
              }
              jobs[job] = (tid << 8) | live;
              ((device uint4*)slots)[job] = packed;
            }
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    // The two dispatches share a counting sort. A full packet is always long,
    // and each expert can contribute at most one short packet. Preserve the
    // original slot-to-packet class so the reducer reads the rank in place.
    private static let splitRoute = MLXFast.metalKernel(
        name: "qwen4_wide_expert_route_partitioned", inputNames: ["idx"],
        outputNames: ["jobs", "slots", "job_count", "slot_kind"], source: """
            constexpr uint ASSIGNMENTS = uint(W) * 8u;
            constexpr uint PASSES = (ASSIGNMENTS + 255u) / 256u;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tid = sg * 32u + lane;
            threadgroup atomic_uint counts[256];
            threadgroup uint starts[256];
            threadgroup uint3 totals[8];
            threadgroup ushort sorted[ASSIGNMENTS];
            atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint experts[PASSES], positions[PASSES];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < PASSES; ++q) {
              const uint slot = tid + 256u * q;
              if (slot < ASSIGNMENTS) {
                const uint expert = idx[slot] & 255u;
                experts[q] = expert;
                positions[q] = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint count = atomic_load_explicit(counts + tid, memory_order_relaxed);
            const uint remainder = count % 8u;
            const uint shortCount = uint(remainder > 0u && remainder <= 4u);
            const uint longCount = count / 8u + uint(remainder > 4u);
            const uint3 localPrefix(simd_prefix_exclusive_sum(count),
                simd_prefix_exclusive_sum(shortCount), simd_prefix_exclusive_sum(longCount));
            if (lane == 31u) totals[sg] = localPrefix + uint3(count, shortCount, longCount);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint3 total = lane < 8u ? totals[lane] : uint3(0u);
            const uint3 before(simd_prefix_exclusive_sum(total.x),
                simd_prefix_exclusive_sum(total.y), simd_prefix_exclusive_sum(total.z));
            const uint3 begin = localPrefix + uint3(simd_broadcast(before.x, ushort(sg)),
                simd_broadcast(before.y, ushort(sg)), simd_broadcast(before.z, ushort(sg)));
            starts[tid] = begin.x;
            if (tid == 8u) { job_count[0] = before.y; job_count[1] = before.z; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < PASSES; ++q) {
              const uint slot = tid + 256u * q;
              if (slot < ASSIGNMENTS) sorted[starts[experts[q]] + positions[q]] = ushort(slot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0; j < longCount + shortCount; ++j) {
              const uint live = min(8u, count - 8u * j);
              const bool longPacket = live > 4u;
              const uint job = longPacket ? uint(CAP) + begin.z + j : begin.y;
              uint4 packed = uint4(0u);
              for (uint k = 0; k < live; ++k) {
                const uint slot = sorted[begin.x + 8u * j + k];
                packed[k >> 1] |= slot << (16u * (k & 1u));
                slot_kind[slot] = uint(longPacket);
              }
              jobs[job] = (tid << 8) | live;
              ((device uint4*)slots)[job] = packed;
            }
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let slotHeader = """

        inline void qwen4_packet8_slots(const device uint* slots, uint job, thread uint* ids) {
          const uint4 packed = ((const device uint4*)slots)[job];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 8u; ++j) ids[j] = (packed[j >> 1] >> (16u * (j & 1u))) & 65535u;
        }

        template <bool SCALED>
        inline float4 qwen4_packet8_nibbles(uint word) {
          if constexpr (SCALED) {
            return float4(half4(ushort4(ushort(word)) & ushort4(15u, 240u, 3840u, 61440u)));
          }
          return float4(half4((uint4(word) >> uint4(0u, 4u, 8u, 12u)) & 15u));
        }
        """

    /// One channel (gate and up) for up to eight slots. Keeping separate
    /// four-product FP32 expressions preserves the original dot order.
    static let frontHeader = slotHeader + """

        template <typename T, int C, bool PACKED>
        __attribute__((always_inline)) inline void qwen4_packet8_front(
            const device T* xs, const device float* sums, const device uint* w_r,
            const device T* s_r, const device T* b_r, const thread uint* sl,
            uint expert, uint channel, uint lane, device T* yr) {
          constexpr uint N = 512u, K = 2048u;
          const uint row = expert * 1024u + channel;
          float acc[16] = {};
          #pragma clang loop unroll(disable)
          for (uint k = 0; k < K; k += 512u) {
            const uint woff = row * 256u + (k >> 3) + 2u * lane;
            const uint2 gate = uint2(*(const device packed_uint2*)(w_r + woff));
            const uint2 up = uint2(*(const device packed_uint2*)(w_r + woff + N * 256u));
            float g[C] = {}, u[C] = {};
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 4u; ++h) {
              const uint shift = 16u * (h & 1u);
              const float4 wg = qwen4_packet8_nibbles<true>(gate[h >> 1] >> shift);
              const float4 wu = qwen4_packet8_nibbles<true>(up[h >> 1] >> shift);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j) {
                const uint at = (sl[j] >> 3) * K + k + lane * 16u + 4u * h;
                const ushort4 raw = ushort4(*(const device packed_ushort4*)(xs + at));
                const float4 x = float4(as_type<vec<T, 4>>(raw));
                g[j] += (x.x * wg.x + x.y * wg.y + x.z * wg.z + x.w * wg.w);
                u[j] += (x.x * wu.x + x.y * wu.y + x.z * wu.z + x.w * wu.w);
              }
            }
            float2 cg, cu;
            if constexpr (PACKED) {
              const uint tile = expert * 256u + channel / 2u;
              const uint pos = (tile * 4u + (k >> 9)) * 32u + (lane & ~3u) + (channel & 1u);
              const device uint* coeff = (const device uint*)s_r;
              cg = float2(as_type<vec<T, 2>>(coeff[pos]));
              cu = float2(as_type<vec<T, 2>>(coeff[pos + 2u]));
            } else {
              const uint pos = row * 32u + (lane >> 2) + (k >> 6);
              cg = float2(float(s_r[pos]), float(b_r[pos]));
              cu = float2(float(s_r[pos + N * 32u]), float(b_r[pos + N * 32u]));
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(C); ++j) {
              const float sum = sums[(sl[j] >> 3) * 128u + (k >> 4) + lane];
              acc[2u * j] += cg.x * g[j] + sum * cg.y;
              acc[2u * j + 1u] += cu.x * u[j] + sum * cu.y;
            }
          }
          const float reduced = qwen4_lane_sum<16>(acc, lane);
          const T a = T(reduced), b = T(simd_shuffle_down(reduced, ushort(1)));
          const uint j = lane / 2u;
          if (j < uint(C) && (lane & 1u) == 0u) {
            const T sv = Qwen4SharedSigmoid()(a);
            const T silu = a * sv;
            yr[sl[j] * N + channel] = silu * b;
          }
        }
        """

    static let frontSource = """
        const uint lane = thread_index_in_simdgroup;
        constexpr uint B = uint(BAND), F = uint(TILE_RUN);
        constexpr bool LONG = PART == 2, MIXED = PART == 0;
        constexpr uint TILES = (LONG ? 512u : 256u) / uint(SG);
        const uint tid = threadgroup_position_in_grid.z;
        const uint first = (tid / (B * TILES)) * B + (tid / F) % B;
        const uint stripe = ((tid / (B * F)) % (TILES / F)) * F + tid % F;
        const uint channel = (LONG ? 1u : 2u) * (stripe * uint(SG) + simdgroup_index_in_threadgroup);
        const uint countLimit = job_count[LONG ? 1u : 0u];
        for (uint p = first; p < countLimit; p += uint(JG)) {
          const uint job = p + (LONG ? uint(CAP) : 0u);
          const uint info = jobs[job], expert = info >> 8, count = info & 255u;
          uint sl[8];
          qwen4_packet8_slots(slots, job, sl);
          if constexpr (LONG || MIXED) {
            if (LONG || count > 4u) {
              #define QWEN4_GF_LONG(C) qwen4_packet8_front<T, C, QWEN4_GF_COEFF>( \\
                  xs, sums, w_r, s_r, b_r, sl, expert, channel + part, lane, yr)
              _Pragma("clang loop unroll(disable)")
              for (uint part = 0; part < (LONG ? 1u : 2u); ++part) {
                switch (count) {
                  case 5: QWEN4_GF_LONG(5); break;
                  case 6: QWEN4_GF_LONG(6); break;
                  case 7: QWEN4_GF_LONG(7); break;
                  default: QWEN4_GF_LONG(8); break;
                }
              }
              #undef QWEN4_GF_LONG
              continue;
            }
          }
          if constexpr (!LONG) {
            const uint base = expert * 1024u + channel;
            #define QWEN4_GF_SHORT(C) gf_packet<T, C>(xs, sums, w_r, s_r, b_r, sl, count, base, channel, lane, yr)
            switch (count) {
              case 1: QWEN4_GF_SHORT(1); break;
              case 2: QWEN4_GF_SHORT(2); break;
              case 3: QWEN4_GF_SHORT(3); break;
              default: QWEN4_GF_SHORT(4); break;
            }
            #undef QWEN4_GF_SHORT
          }
        }
        """

    /// Two down rows per step. Keeping rounded activations in packed registers
    /// bounds register pressure, and each decoded weight feeds all live slots.
    static let downHeader = slotHeader + """

        template <typename T, int C, int NR>
        __attribute__((always_inline)) inline void qwen4_packet8_down(
            const device T* xr, const device uint* w_r,
        #if GT_FORM == 0
            const device T* s_r, const device T* b_r,
        #elif GT_FORM == 1
            const device uint* sb_r,
        #else
            const device uint* pk_r, const device uint* mt_r,
        #endif
            const device T* scores, const thread uint* sl, uint first, uint lane, device T* yp) {
          constexpr uint R = 2u;
          ushort4 raw[C][4];
          float sums[C];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < uint(C); ++j) {
            sums[j] = gt_load_bf16<T>(xr + sl[j] * 512u + lane * 16u, raw[j]);
          }
          const uint slot = sl[min(lane / R, uint(C - 1))];
          const float score = float(scores[slot]);
        #if GT_FORM == 2
          const uint lut = mt_r[lane];
        #endif
          #pragma clang loop unroll(disable)
          for (uint i = 0; i < uint(NR); ++i) {
            const uint row = first + R * i;
            const uint2 w0 = uint2(*(const device packed_uint2*)(w_r + row * 64u + lane * 2u));
            const uint2 w1 = uint2(*(const device packed_uint2*)(w_r + (row + 1u) * 64u + lane * 2u));
            float q0[C] = {}, q1[C] = {};
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 4u; ++h) {
              const uint shift = 16u * (h & 1u);
              const float4 a = qwen4_packet8_nibbles<false>(w0[h >> 1] >> shift);
              const float4 b = qwen4_packet8_nibbles<false>(w1[h >> 1] >> shift);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j) {
                const float4 x = float4(as_type<vec<T, 4>>(raw[j][h]));
                q0[j] += (x.x * a.x + x.y * a.y + x.z * a.z + x.w * a.w);
                q1[j] += (x.x * b.x + x.y * b.y + x.z * b.z + x.w * b.w);
              }
            }
            float2 c0, c1;
        #if GT_FORM == 0
            const uint pos = row * 8u + (lane >> 2);
            c0 = float2(float(s_r[pos]), float(b_r[pos]));
            c1 = float2(float(s_r[pos + 8u]), float(b_r[pos + 8u]));
        #elif GT_FORM == 1
            const uint pos = row * 8u + (lane >> 2);
            c0 = float2(as_type<vec<T, 2>>(sb_r[pos]));
            c1 = float2(as_type<vec<T, 2>>(sb_r[pos + 8u]));
        #else
            const uint packed = lane < 10u ? pk_r[(row + lane / 5u) * 5u + lane % 5u] : 0u;
            c0 = sb20i_row(packed, 0, lane >> 2, lut, mt_r);
            c1 = sb20i_row(packed, 1, lane >> 2, lut, mt_r);
        #endif
            float acc[16] = {};
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(C); ++j) {
              acc[2u * j] = c0.x * q0[j] + sums[j] * c0.y;
              acc[2u * j + 1u] = c1.x * q1[j] + sums[j] * c1.y;
            }
            const T value = T(qwen4_lane_sum<16>(acc, lane));
            if (lane < 2u * uint(C)) {
              const uint channel = (row % 2048u) + (lane & 1u);
              yp[slot * 2048u + channel] = T(float(value) * score);
            }
          }
        }
        """

    static let downSource = """
        constexpr uint TILES = uint(N) / uint(S * R * NR), B = uint(BAND);
        constexpr bool LONG = PART == 2, MIXED = PART == 0;
        const uint z = threadgroup_position_in_grid.z;
        const uint tile = (z / B) % TILES;
        const uint firstJob = (z / (B * TILES)) * B + z % B;
        const uint nb = (tile * uint(S) + simdgroup_index_in_threadgroup) * uint(R * NR);
        const uint lane = thread_index_in_simdgroup;
        const uint countLimit = job_count[LONG ? 1u : 0u];
        for (uint p = firstJob; p < countLimit; p += uint(JG)) {
          const uint job = p + (LONG ? uint(CAP) : 0u);
          const uint info = jobs[job], count = info & 255u;
          const uint ebase = (info >> 8) * uint(N);
          uint sl[8];
          qwen4_packet8_slots(slots, job, sl);
        #if GT_FORM == 0
          #define QWEN4_DOWN_PARAMS s_r, b_r
        #elif GT_FORM == 1
          #define QWEN4_DOWN_PARAMS sb_r
        #else
          #define QWEN4_DOWN_PARAMS pk_r, mt_r
        #endif
          if constexpr (LONG || MIXED) {
            if (LONG || count > 4u) {
              #define QWEN4_GT_LONG(C, OFF) qwen4_packet8_down<T, C, NR>( \\
                  xr, w_r, QWEN4_DOWN_PARAMS, scores, sl, ebase + nb + OFF, lane, yp)
              // An R=4 tile keeps its grid position. Process two subtiles of
              // two rows with the same long-packet register footprint.
              _Pragma("clang loop unroll(disable)")
              for (uint part = 0; part < uint(R / 2); ++part) {
                const uint off = part * uint(2 * NR);
                switch (count) {
                  case 5: QWEN4_GT_LONG(5, off); break;
                  case 6: QWEN4_GT_LONG(6, off); break;
                  case 7: QWEN4_GT_LONG(7, off); break;
                  default: QWEN4_GT_LONG(8, off); break;
                }
              }
              #undef QWEN4_GT_LONG
              continue;
            }
          }
          if constexpr (!LONG) {
            #define QWEN4_GT_SHORT(C) gt_routed_packet<T, C, R, NR>( \\
                xr, w_r, QWEN4_DOWN_PARAMS, scores, sl, count, ebase, nb, lane, yp)
            switch (count) {
              case 1: QWEN4_GT_SHORT(1); break;
              case 2: QWEN4_GT_SHORT(2); break;
              case 3: QWEN4_GT_SHORT(3); break;
              default: QWEN4_GT_SHORT(4); break;
            }
            #undef QWEN4_GT_SHORT
          }
          #undef QWEN4_DOWN_PARAMS
        }
        """
}
