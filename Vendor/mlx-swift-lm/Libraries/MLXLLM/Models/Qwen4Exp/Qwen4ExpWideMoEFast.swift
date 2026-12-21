// Qwen4ExpWideMoEFast.swift
// Orthogonal 0-ULP wide-decode MoE upgrades for P2 (W=24+104) and P3 (W=128):
//  1. WideGroupFront routed packet projection (`gf_packet_fast_4x4` & `gf_packet_fast_2x2`):
//     - `4x4` doubles rows/SG from 2+2 -> 4+4 (128 vs 256 tiles/packet): -50% `xs` & `sums`
//       reads, -50% SG dispatches, 100% SIMD lane utilization at C=4 (`qwen4_lane_sum<32>`),
//       compact BF16 `uint4 xpk[C][2]` + row-at-a-time `q[C]` keeping peak regs ~98-102 (0-spill),
//       4-way parallel `uint2 pw[4]` loads preserving MLP, and hoisted coalesced 64B `s_r`/`b_r`
//       preload packed into `uint sb_pk[8]` (-75% scale/bias loads, 1 shuffle vs 2).
//     - `2x2` keeps 256 tiles/packet (~68 GPRs at C=4) with hoisted coalesced `sb_pk[4]` and
//       aligned `uint2` weight loads for occupancy-sensitive widths.
//  2. WideGroupTail fused `sharedReduce` (`ST=4,R=8,NR=4` & `ST=8,R=4,NR=8`):
//     - Expands active lanes during the 160 MiB `yp` reduction from 16/32 -> 32/32 (`qwen4_lane_sum<32>`).
//     - `ST=4,R=8,NR=4` (~84 GPRs) doubles contiguous `yp`/`y` coalescing (16B/token) and covers W=24/104/128.
//     - `ST=8,R=4,NR=8` halves `w_s` reads & 8-bit unpacks (-50%) and covers W=24/104/128.
//     - Extends fused `sharedReduce` to W=24 (eliminating 40 `reduce` launches + 40 `ys` DRAM trips on P2).
//
// Every candidate is 0-ULP bit-checked on all 3 real layers x 5 routes x all scales and raced
// across 6 mixed cold-bank cases (.copy + .mixed + .random, 18 trials, < 0.985 cutoff) with
// per-candidate `withError` isolation. Kill switch: `DARKBLOOM_QWEN4_WIDE_MOE_FAST=0`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideMoEFast {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_MOE_FAST")
    static let frontEnabled = enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_MOE_FRONT_FAST")
    static let tailEnabled = enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_MOE_TAIL_FAST")
    static let tailRoutedEnabled = tailEnabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_MOE_TAIL_ROUTED_FAST")
    static let tailSharedEnabled = tailEnabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_MOE_TAIL_SHARED_FAST")

    private static func report(_ scope: String, _ rows: Int, _ text: String) {
        FileHandle.standardError.write(Data("[qwen4-wide-moe-fast] \(scope) \(rows) rows: \(text)\n".utf8))
    }

    // MARK: - WideGroupFront routed packet projection (4+4 & 2+2 hoisted-scale)

    private static let frontPacketHeader = """
        // 4 gate + 4 up rows per SIMD group (128 tiles/packet), hoisted packed (s_r, b_r)
        // coalesced 64B cache-line loads (-75% scale/bias memory ops, 1 shuffle/row),
        // compact BF16 xpk[C][2] + 4-way pw[4] MLP + row-at-a-time q[C] (zero-spill),
        // and full 32-lane qwen4_lane_sum<32> at C=4. 0-ULP identical to gf_packet.
        template <typename T, int C>
        __attribute__((always_inline)) inline void gf_packet_fast_4x4(
            const device T* xs, const device float* sums, const device uint32_t* w_r,
            const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
            uint base, uint out_row, uint lane, device T* yr) {
          constexpr uint N = 512u, K = 2048u;
          constexpr int PAD = C == 1 ? 8 : (C == 2 ? 16 : 32);
          const device ushort* s_u = (const device ushort*)s_r;
          const device ushort* b_u = (const device ushort*)b_r;
          uint sb_pk[8];
          _Pragma("clang loop unroll(full)")
          for (uint a = 0u; a < 8u; ++a) {
            const uint row = base + (a & 3u) + (a >> 2u) * N;
            const uint idx = row * 32u + lane;
            sb_pk[a] = uint(s_u[idx]) | (uint(b_u[idx]) << 16u);
          }
          float acc[PAD] = {};
          #pragma clang loop unroll(disable)
          for (uint ki = 0u; ki < 4u; ++ki) {
            const uint k = ki * 512u;
            const ushort grp = ushort((ki << 3u) + (lane >> 2u));
            float sum[C];
            uint4 xpk[C][2];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < uint(C); ++j) {
              const uint tok = sl[j] >> 3u;
              sum[j] = sums[tok * 128u + (k >> 4u) + lane];
              const uint bx = tok * K + k + lane * 16u;
              xpk[j][0] = *(const device uint4*)(xs + bx);
              xpk[j][1] = *(const device uint4*)(xs + bx + 8u);
            }
            _Pragma("clang loop unroll(full)")
            for (uint partIdx = 0u; partIdx < 2u; ++partIdx) {
              uint2 pw[4];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 4u; ++r) {
                const uint row = base + r + partIdx * N;
                pw[r] = *(const device uint2*)(w_r + row * 256u + (k >> 3u) + lane * 2u);
              }
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 4u; ++r) {
                const uint a = partIdx * 4u + r;
                float q[C] = {};
                _Pragma("clang loop unroll(full)")
                for (uint widx = 0u; widx < 2u; ++widx) {
                  const uint w = pw[r][widx];
                  const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
                  const half2 dc = half2(as_type<ushort2>(w & 0x0f000f00u));
                  const half2 dd = half2(as_type<ushort2>(w & 0xf000f000u));
                  const float4 wd0(float(da.x), float(db.x), float(dc.x), float(dd.x));
                  const float4 wd1(float(da.y), float(db.y), float(dc.y), float(dd.y));
                  _Pragma("clang loop unroll(full)")
                  for (uint j = 0u; j < uint(C); ++j) {
                    const uint4 bits = xpk[j][widx];
                    const float4 xv0 = float4(as_type<vec<T, 4>>(bits.xy));
                    const float4 xv1 = float4(as_type<vec<T, 4>>(bits.zw));
                    q[j] += (xv0.x * wd0.x + xv0.y * wd0.y + xv0.z * wd0.z + xv0.w * wd0.w);
                    q[j] += (xv1.x * wd1.x + xv1.y * wd1.y + xv1.z * wd1.z + xv1.w * wd1.w);
                  }
                }
                const uint sb = simd_shuffle(sb_pk[a], grp);
                const ushort2 pr = as_type<ushort2>(sb);
                const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < uint(C); ++j)
                  acc[8u * j + a] += sc * q[j] + sum[j] * bi;
              }
            }
          }
          const float s = qwen4_lane_sum<PAD>(acc, lane);
          const T a = T(s);
          const T b = T(simd_shuffle_down(s, ushort(4)));
          const uint j = lane >> 3u, o = lane & 7u;
          if (j < cnt && o < 4u) {
            const T sv = Qwen4SharedSigmoid()(a);
            const T v = a * sv;
            yr[uint(sl[j]) * N + out_row + o] = v * b;
          }
        }

        // 2 gate + 2 up rows per SIMD group (256 tiles/packet) with hoisted coalesced
        // packed (s_r, b_r) preload (-75% scale/bias loads) and aligned uint2 weight loads.
        template <typename T, int C>
        __attribute__((always_inline)) inline void gf_packet_fast_2x2(
            const device T* xs, const device float* sums, const device uint32_t* w_r,
            const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
            uint base, uint out_row, uint lane, device T* yr) {
          constexpr uint N = 512u, K = 2048u;
          constexpr int PAD = C == 3 ? 16 : 4 * C;
          const device ushort* s_u = (const device ushort*)s_r;
          const device ushort* b_u = (const device ushort*)b_r;
          uint sb_pk[4];
          _Pragma("clang loop unroll(full)")
          for (uint a = 0u; a < 4u; ++a) {
            const uint row = base + (a & 1u) + (a >> 1u) * N;
            const uint idx = row * 32u + lane;
            sb_pk[a] = uint(s_u[idx]) | (uint(b_u[idx]) << 16u);
          }
          float acc[PAD] = {};
          #pragma clang loop unroll(disable)
          for (uint ki = 0u; ki < 4u; ++ki) {
            const uint k = ki * 512u;
            const ushort grp = ushort((ki << 3u) + (lane >> 2u));
            float q[4 * C] = {}, sum[C];
            uint2 pw[4];
            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 4u; ++a) {
              const uint row = base + (a & 1u) + (a >> 1u) * N;
              pw[a] = *(const device uint2*)(w_r + row * 256u + (k >> 3u) + lane * 2u);
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < uint(C); ++j)
              sum[j] = sums[(sl[j] >> 3u) * 128u + (k >> 4u) + lane];
            _Pragma("clang loop unroll(full)")
            for (uint widx = 0u; widx < 2u; ++widx) {
              float4 xv0[C], xv1[C];
              _Pragma("clang loop unroll(full)")
              for (uint j = 0u; j < uint(C); ++j) {
                const uint bx = uint(sl[j] >> 3u) * K + k + lane * 16u + widx * 8u;
                const uint4 bits = *(const device uint4*)(xs + bx);
                xv0[j] = float4(as_type<vec<T, 4>>(bits.xy));
                xv1[j] = float4(as_type<vec<T, 4>>(bits.zw));
              }
              _Pragma("clang loop unroll(full)")
              for (uint a = 0u; a < 4u; ++a) {
                const uint w = pw[a][widx];
                const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
                const half2 dc = half2(as_type<ushort2>(w & 0x0f000f00u));
                const half2 dd = half2(as_type<ushort2>(w & 0xf000f000u));
                const float4 wd0(float(da.x), float(db.x), float(dc.x), float(dd.x));
                const float4 wd1(float(da.y), float(db.y), float(dc.y), float(dd.y));
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < uint(C); ++j) {
                  q[4u * j + a] += (xv0[j].x * wd0.x + xv0[j].y * wd0.y + xv0[j].z * wd0.z + xv0[j].w * wd0.w);
                  q[4u * j + a] += (xv1[j].x * wd1.x + xv1[j].y * wd1.y + xv1[j].z * wd1.z + xv1[j].w * wd1.w);
                }
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 4u; ++a) {
              const uint sb = simd_shuffle(sb_pk[a], grp);
              const ushort2 pr = as_type<ushort2>(sb);
              const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
              _Pragma("clang loop unroll(full)")
              for (uint j = 0u; j < uint(C); ++j)
                acc[4u * j + a] += sc * q[4u * j + a] + sum[j] * bi;
            }
          }
          const float s = qwen4_lane_sum<PAD>(acc, lane);
          const T a = T(s);
          const T b = T(simd_shuffle_down(s, ushort(2)));
          const uint j = lane >> 2u, o = lane & 3u;
          if (j < cnt && o < 2u) {
            const T sv = Qwen4SharedSigmoid()(a);
            const T v = a * sv;
            yr[uint(sl[j]) * N + out_row + o] = v * b;
          }
        }

        """

    private static let frontProjSource = """
        const uint lane = thread_index_in_simdgroup;
        constexpr uint TILES_PER_PKT = uint(ROWS4 != 0 ? 128 : 256);
        constexpr uint B = uint(BAND);
        constexpr uint TILES = TILES_PER_PKT / uint(SG), F = uint(TILE_RUN);
        const uint tid = threadgroup_position_in_grid.z;
        const uint p = (tid / (B * TILES)) * B + (tid / F) % B;
        const uint v = ((tid / (B * F)) % (TILES / F)) * F + tid % F;
        const uint z = p * TILES_PER_PKT + v * uint(SG) + simdgroup_index_in_threadgroup;
        const uint tile = z % TILES_PER_PKT;
        for (uint job = z / TILES_PER_PKT; job < job_count[0]; job += uint(JG)) {
          const uint info = jobs[job], cnt = info & 255u;
          uint sl[4];
          if constexpr (TALL != 0) {
            const uint2 packed_slots = uint2(slots[2u * job], slots[2u * job + 1u]);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j)
              sl[j] = (packed_slots[j >> 1u] >> (16u * (j & 1u))) & 65535u;
          } else {
            const uint packed_slots = slots[job];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j)
              sl[j] = (packed_slots >> (8u * j)) & 255u;
          }
          if constexpr (ROWS4 != 0) {
            const uint out_row = tile * 4u, base = (info >> 8u) * 1024u + out_row;
            if (cnt == 4u) {
              gf_packet_fast_4x4<T, 4>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            } else if (cnt == 3u) {
              gf_packet_fast_4x4<T, 3>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            } else if (cnt == 2u) {
              gf_packet_fast_4x4<T, 2>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            } else {
              gf_packet_fast_4x4<T, 1>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            }
          } else {
            const uint out_row = tile * 2u, base = (info >> 8u) * 1024u + out_row;
            if (cnt == 4u) {
              gf_packet_fast_2x2<T, 4>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            } else if (cnt == 3u) {
              gf_packet_fast_2x2<T, 3>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            } else if (cnt == 2u) {
              gf_packet_fast_2x2<T, 2>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            } else {
              gf_packet_fast_2x2<T, 1>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
            }
          }
        }
        """

    private static func makeFrontProjLaunch(
        rows: Int, rows4: Bool, sg: Int, stride: Int, band: Int, runLength: Int, header: String
    ) -> Launch? {
        let tilesPerPkt = rows4 ? 128 : 256
        guard tilesPerPkt % sg == 0 else { return nil }
        let tiles = tilesPerPkt / sg
        guard stride % band == 0, tiles % runLength == 0 else { return nil }
        let tall = rows > 32
        let tag = (rows4 ? "4x4" : "2x2") + "_sg\(sg)" + (tall ? "_tall" : "_short")
        let kernel = MLXFast.metalKernel(
            name: "qwen4_wide_moe_front_\(tag)",
            inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
            outputNames: ["yr"], source: frontProjSource, header: header, ensureRowContiguous: true)
        return kernel.prepare(
            template: [
                ("T", DType.bfloat16), ("ROWS4", rows4 ? 1 : 0), ("TALL", tall ? 1 : 0),
                ("SG", sg), ("JG", stride), ("BAND", band), ("TILE_RUN", runLength),
            ],
            grid: (32, sg, tiles * stride), threadGroup: (32, sg, 1),
            outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16])
    }

    /// Races 0-ULP hoisted-scale 4+4 and 2+2 routed packet projections against `incumbent`
    /// on 6 mixed cold-bank cases (.copy + .mixed + .random across 3 layers' real banks).
    static func upgradeFront(
        _ incumbent: Qwen4ExpWideGroupFront.Launches,
        stock: ([MLXArray]) -> [MLXArray],
        banks: [[MLXArray]],
        rows: Int
    ) -> Qwen4ExpWideGroupFront.Launches {
        guard frontEnabled, rows >= 24, rows <= 128, rows % 4 == 0, banks.count == 3,
            let base = Qwen4ExpExpertFront.wideGroupedHeader()
        else { return incumbent }
        let header = base + "\n" + Qwen4ExpLaneSums.header + "\n" + frontPacketHeader
        let tall = rows > 32
        let configs: [(name: String, rows4: Bool, sg: Int, stride: Int, band: Int, run: Int)] = tall
            ? [
                ("4x4_sg8",  true,  8,  256, 128, 1),
                ("4x4_sg16", true,  16, 128, 64,  1),
                ("2x2_sg8",  false, 8,  256, 128, 1),
                ("2x2_sg16", false, 16, 128, 64,  1),
            ]
            : [
                ("4x4_sg8",  true,  8,  96,  32,  2),
                ("4x4_sg16", true,  16, 96,  32,  2),
                ("2x2_sg8",  false, 8,  96,  32,  2),
            ]
        // 6 cold-bank cases (2 per preferAlternative i in 0..<3):
        // 3x .copy + 2x .mixed + 1x .random across 3 distinct layers' real banks.
        let raceSpecs: [(bank: Int, route: Qwen4ExpWideGroupFront.Route, seed: Int)] = [
            (0, .copy,   0x4D46_0100), (1, .mixed,  0x4D46_0201),
            (1, .copy,   0x4D46_0101), (2, .mixed,  0x4D46_0202),
            (2, .copy,   0x4D46_0102), (0, .random, 0x4D46_0300),
        ]
        let cases = raceSpecs.map {
            Qwen4ExpWideGroupFront.frontInputs(banks[$0.bank], rows: rows, route: $0.route, seed: $0.seed)
        }
        guard ((try? withError { error -> Bool in
            try checkedEval(cases.flatMap { [$0[0], $0[13]] })
            try error.check()
            return true
        }) ?? false) else { return incumbent }
        var best = incumbent
        var winner = "incumbent"
        for cfg in configs {
            guard let proj = makeFrontProjLaunch(
                rows: rows, rows4: cfg.rows4, sg: cfg.sg, stride: cfg.stride,
                band: cfg.band, runLength: cfg.run, header: header)
            else { continue }
            var cand = best
            cand.proj = proj
            let prior = best
            let won = (try? withError { error -> Bool in
                guard try Qwen4ExpWideGroupFront.matches(cand, stock, banks, rows: rows) else {
                    report("front \(cfg.name)", rows, "MISMATCH, off")
                    return false
                }
                let ok = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide moe front \(cfg.name) rows \(rows)", outputs: 10,
                    timeGraphConstruction: false, trials: 14, cutoff: 0.985
                ) { alt, i in
                    let target = alt ? cand : prior
                    guard let a = Qwen4ExpWideGroupFront.run(target, cases[2 * i]),
                          let b = Qwen4ExpWideGroupFront.run(target, cases[2 * i + 1])
                    else { return [] }
                    return a + b
                }
                try error.check()
                return ok
            }) ?? false
            if won {
                best = cand
                winner = cfg.name
            }
        }
        report("front", rows, winner == "incumbent" ? "kept incumbent" : "bit-exact, selected \(winner)")
        return best
    }

    // MARK: - WideGroupTail routed down (R=8/4 + 128B coalesced sb_r + uint4 xpk + 4-way pw MLP)

    // 0-ULP bit-exact routed down projection across GT_FORM 0/1/2:
    // - Aligned uint4 xr loads packed into compact uint4 xpk[C][2] (32 GPRs at C=4 vs 64 float4),
    //   unlocking R=8 (32/32 active lanes in qwen4_lane_sum<32>, -50% butterflies, 16B yp stores)
    //   and NR=8 (64 output rows/SG -> -50% xr/scores/jobs reads and SG dispatches) with ~95 GPRs.
    // - Coalesced 128B scale/bias loads per 4 rows (4 rows x 8 groups = 32 words = 1 per lane ->
    //   -75% scale/bias load instructions on GT_FORM 0/1) paired with 4-way parallel uint2 pw[4].
    private static let tailRoutedFastHeader = """
        template <typename T>
        __attribute__((always_inline)) inline float gt_load_bf16_u4(
            const device T* x, thread uint4* xpk) {
          const uint4 pk0 = *(const device uint4*)(x);
          const uint4 pk1 = *(const device uint4*)(x + 8u);
          xpk[0] = pk0;
          xpk[1] = pk1;
          float sum = 0.0f;
          {
            const vec<T, 4> vx = as_type<vec<T, 4>>(pk0.xy);
            const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
            sum += float(s4);
          }
          {
            const vec<T, 4> vx = as_type<vec<T, 4>>(pk0.zw);
            const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
            sum += float(s4);
          }
          {
            const vec<T, 4> vx = as_type<vec<T, 4>>(pk1.xy);
            const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
            sum += float(s4);
          }
          {
            const vec<T, 4> vx = as_type<vec<T, 4>>(pk1.zw);
            const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
            sum += float(s4);
          }
          return sum;
        }

        template <typename T, int C, int R, int NR>
        __attribute__((always_inline)) inline void gt_routed_fast(
            const device T* xr, const device uint* w_r,
        #if GT_FORM == 0
            const device T* s_r, const device T* b_r,
        #elif GT_FORM == 1
            const device uint* sb_r,
        #else
            const device uint* pk_r, const device uint* mt_r,
        #endif
            const device T* scores, const thread uint* sl, uint cnt,
            uint ebase, uint nb, uint lane, device T* yp) {
          constexpr int PAD = (C == 3 ? 4 : C) * R;
          constexpr uint HALVES = uint(R) / 4u;
          uint4 xpk[C][2];
          float xsum[C];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0u; j < uint(C); ++j) {
            xsum[j] = gt_load_bf16_u4<T>(xr + sl[j] * 512u + lane * 16u, xpk[j]);
          }
        #if GT_FORM == 0
          const device ushort* s_u = (const device ushort*)s_r;
          const device ushort* b_u = (const device ushort*)b_r;
        #elif GT_FORM == 2
          const uint lut = mt_r[lane];
        #endif
          const uint owner = min(lane / uint(R), uint(C - 1));
          const uint slot = sl[owner];
          const float gate = float(scores[slot]);
          const uint grp = lane >> 2u;
          #pragma clang loop unroll(disable)
          for (uint i = 0u; i < uint(NR); ++i) {
            const uint n0 = nb + i * uint(R), first = ebase + n0;
            float acc[PAD] = {};
            _Pragma("clang loop unroll(full)")
            for (uint partIdx = 0u; partIdx < HALVES; ++partIdx) {
              const uint rbase = first + partIdx * 4u;
              uint2 pw[4];
              _Pragma("clang loop unroll(full)")
              for (uint r4 = 0u; r4 < 4u; ++r4) {
                pw[r4] = *(const device uint2*)(w_r + (rbase + r4) * 64u + lane * 2u);
              }
        #if GT_FORM == 0
              const uint sb_all = uint(s_u[rbase * 8u + lane]) | (uint(b_u[rbase * 8u + lane]) << 16u);
        #elif GT_FORM == 1
              const uint sb_all = sb_r[rbase * 8u + lane];
        #else
              const uint pw0 = lane < 20u ? pk_r[(rbase + lane / 5u) * 5u + (lane % 5u)] : 0u;
        #endif
              _Pragma("clang loop unroll(full)")
              for (uint r4 = 0u; r4 < 4u; ++r4) {
                const uint r = partIdx * 4u + r4;
        #if GT_FORM == 2
                const float2 sv = sb20i_row(pw0, r4, grp, lut, mt_r);
                const float sc = sv.x, bi = sv.y;
        #else
                const uint sb = simd_shuffle(sb_all, ushort(r4 * 8u + grp));
                const ushort2 pr = as_type<ushort2>(sb);
                const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
        #endif
                float q[C] = {};
                _Pragma("clang loop unroll(full)")
                for (uint widx = 0u; widx < 2u; ++widx) {
                  const uint w = pw[r4][widx];
                  const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const half2 db = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const half2 dc = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const half2 dd = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const float4 wd0(float(da.x), float(db.x), float(dc.x), float(dd.x));
                  const float4 wd1(float(da.y), float(db.y), float(dc.y), float(dd.y));
                  _Pragma("clang loop unroll(full)")
                  for (uint j = 0u; j < uint(C); ++j) {
                    const uint4 bits = xpk[j][widx];
                    const float4 vx0 = float4(as_type<vec<T, 4>>(bits.xy));
                    const float4 vx1 = float4(as_type<vec<T, 4>>(bits.zw));
                    q[j] += (vx0[0] * wd0.x + vx0[1] * wd0.y + vx0[2] * wd0.z + vx0[3] * wd0.w);
                    q[j] += (vx1[0] * wd1.x + vx1[1] * wd1.y + vx1[2] * wd1.z + vx1[3] * wd1.w);
                  }
                }
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < uint(C); ++j)
                  acc[j * uint(R) + r] = sc * q[j] + xsum[j] * bi;
              }
            }
            const T value = T(qwen4_lane_sum<PAD>(acc, lane));
            if (lane < uint(C * R)) {
              yp[slot * 2048u + n0 + lane % uint(R)] = T(float(value) * gate);
            }
          }
        }

        """

    private static let tailRoutedFastSource = """
        constexpr uint TILES = uint(N) / uint(S * R * NR);
        constexpr uint B = uint(BAND);
        const uint z = threadgroup_position_in_grid.z;
        const uint tile = (z / B) % TILES;
        const uint firstJob = (z / (B * TILES)) * B + z % B;
        for (uint job = firstJob; job < job_count[0]; job += uint(JG)) {
          const uint info = jobs[job], cnt = info & 255u;
          uint sl[4];
          if constexpr (TALL != 0) {
            const uint2 ps = uint2(slots[2u * job], slots[2u * job + 1u]);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) sl[j] = (ps[j >> 1u] >> (16u * (j & 1u))) & 65535u;
          } else {
            const uint ps = slots[job];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) sl[j] = (ps >> (8u * j)) & 255u;
          }
          const uint ebase = (info >> 8u) * uint(N);
          const uint nb = (tile * uint(S) + simdgroup_index_in_threadgroup) * uint(R * NR);
          const uint lane = thread_index_in_simdgroup;
        #if GT_FORM == 0
        #define GT_F_ARGS xr, w_r, s_r, b_r, scores, sl, cnt, ebase, nb, lane, yp
        #elif GT_FORM == 1
        #define GT_F_ARGS xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp
        #else
        #define GT_F_ARGS xr, w_r, pk_r, mt_r, scores, sl, cnt, ebase, nb, lane, yp
        #endif
          if (cnt == 4u) {
            gt_routed_fast<T, 4, R, NR>(GT_F_ARGS);
          } else if (cnt == 3u) {
            gt_routed_fast<T, 3, R, NR>(GT_F_ARGS);
          } else if (cnt == 2u) {
            gt_routed_fast<T, 2, R, NR>(GT_F_ARGS);
          } else {
            gt_routed_fast<T, 1, R, NR>(GT_F_ARGS);
          }
        #undef GT_F_ARGS
        }
        """

    private static func makeTailRoutedFastLaunch(
        rows: Int, form: Int, r: Int, s: Int, nr: Int, maxJobs: Int, band: Int
    ) -> Launch? {
        guard (r == 4 || r == 8), (1 ... 8).contains(s), nr >= 1,
            2048 % (r * s * nr) == 0, maxJobs % band == 0,
            let base = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: form == 2)
        else { return nil }
        let routed: [String]
        switch form {
        case 0: routed = ["s_r", "b_r"]
        case 1: routed = ["sb_r"]
        default: routed = ["pk_r", "mt_r"]
        }
        let suffix = ["", "_sb", "_sb20i"][form]
        let tall = rows > 32
        let tiles = 2048 / (r * s * nr)
        let header = base + "\n#define GT_FORM \(form)\n" + tailRoutedFastHeader
        let kernel = MLXFast.metalKernel(
            name: "qwen4_wide_moe_tail_routed_r\(r)s\(s)n\(nr)" + suffix + (tall ? "_tall" : "_short"),
            inputNames: ["xr", "w_r"] + routed + ["scores", "jobs", "slots", "job_count"],
            outputNames: ["yp"], source: tailRoutedFastSource, header: header,
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [
                ("T", DType.bfloat16), ("N", 2048), ("R", r), ("S", s), ("NR", nr),
                ("TALL", tall ? 1 : 0), ("JG", maxJobs), ("BAND", band),
            ],
            grid: (32, s, tiles * maxJobs), threadGroup: (32, s, 1),
            outputShapes: [[8 * rows, 2048]], outputDTypes: [.bfloat16])
    }

    // MARK: - WideGroupTail 32-lane fused sharedReduce (ST=4,R=8,NR=4 & ST=8,R=4,NR=8)

    // Full 32-lane active shared down + 8-rank routed reduction (ST * R == 32).
    // Aligned uint4 xs loads + aligned uint2 w_s loads + non-overlapping pw0/pw1 live ranges
    // (zero-spill), qwen4_lane_sum<32>, and exact BF16 rounded rank-order epilogue.
    private static let sharedReduce32Source = """
        constexpr uint ST = uint(T_ST), R = uint(T_R), NR = uint(T_NR);
        constexpr uint TILES = 2048u / (R * NR);
        const uint z = threadgroup_position_in_grid.z;
        const uint grp = z / TILES, tile = z % TILES;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint t0 = (grp * uint(SG) + sg) * ST;
        const uint nb = tile * (R * NR);
        uint4 xpk0[ST], xpk1[ST];
        float sum0[ST], sum1[ST];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < ST; ++j) {
          const uint4 pk0 = *(const device uint4*)(xs + (t0 + j) * 512u + lane * 8u);
          const uint4 pk1 = *(const device uint4*)(xs + (t0 + j) * 512u + 256u + lane * 8u);
          xpk0[j] = pk0;
          xpk1[j] = pk1;
          const float4 a0 = float4(as_type<vec<T, 4>>(pk0.xy));
          const float4 b0 = float4(as_type<vec<T, 4>>(pk0.zw));
          const float4 a1 = float4(as_type<vec<T, 4>>(pk1.xy));
          const float4 b1 = float4(as_type<vec<T, 4>>(pk1.zw));
          float s0 = 0.0f, s1 = 0.0f;
          s0 += a0[0]; s0 += a0[1]; s0 += a0[2]; s0 += a0[3];
          s0 += b0[0]; s0 += b0[1]; s0 += b0[2]; s0 += b0[3];
          s1 += a1[0]; s1 += a1[1]; s1 += a1[2]; s1 += a1[3];
          s1 += b1[0]; s1 += b1[1]; s1 += b1[2]; s1 += b1[3];
          sum0[j] = s0;
          sum1[j] = s1;
        }
        const uint token = t0 + lane / R;
        const uint ch_off = lane % R;
        const T scale = DedupSharedSigmoid()(gate[token]);
        #pragma clang loop unroll(disable)
        for (uint i = 0u; i < NR; ++i) {
          const uint n0 = nb + i * R;
          float acc[32];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0u; r < R; ++r) {
            const uint p0 = (n0 + r) * 128u + lane * 2u;
            const uint g0 = (n0 + r) * 4u + (lane >> 4u);
            float v[ST];
            {
              const uint2 pw0 = *(const device uint2*)(w_s + p0);
              const float sc0 = float(s_s[g0]), bi0 = float(b_s[g0]);
              const half4 even0 = as_type<half4>((pw0 & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const half4 odd0 = as_type<half4>(((pw0 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const float4 lo0f(even0.x, odd0.x, even0.y, odd0.y);
              const float4 hi0f(even0.z, odd0.z, even0.w, odd0.w);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0u; j < ST; ++j) {
                const float4 a0 = float4(as_type<vec<T, 4>>(xpk0[j].xy));
                const float4 b0 = float4(as_type<vec<T, 4>>(xpk0[j].zw));
                float q0 = 0.0f;
                _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q0 += a0[k] * lo0f[k];
                _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q0 += b0[k] * hi0f[k];
                float t = 0.0f;
                t += sc0 * q0 + sum0[j] * bi0;
                v[j] = t;
              }
            }
            {
              const uint2 pw1 = *(const device uint2*)(w_s + p0 + 64u);
              const float sc1 = float(s_s[g0 + 2u]), bi1 = float(b_s[g0 + 2u]);
              const half4 even1 = as_type<half4>((pw1 & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const half4 odd1 = as_type<half4>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const float4 lo1f(even1.x, odd1.x, even1.y, odd1.y);
              const float4 hi1f(even1.z, odd1.z, even1.w, odd1.w);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0u; j < ST; ++j) {
                const float4 a1 = float4(as_type<vec<T, 4>>(xpk1[j].xy));
                const float4 b1 = float4(as_type<vec<T, 4>>(xpk1[j].zw));
                float q1 = 0.0f;
                _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q1 += a1[k] * lo1f[k];
                _Pragma("clang loop unroll(full)") for (int k = 0; k < 4; ++k) q1 += b1[k] * hi1f[k];
                float t = v[j];
                t += sc1 * q1 + sum1[j] * bi1;
                acc[j * R + r] = t;
              }
            }
          }
          // All 32 lanes own a valid (token, c) pair: zero idle lanes in the yp reduction.
          const T value = T(qwen4_lane_sum<32>(acc, lane));
          const uint c = n0 + ch_off;
          T out = T(0.0f);
          _Pragma("clang loop unroll(full)")
          for (uint h = 0u; h < 8u; ++h) {
            out = T(float(out) + float(yp[(token * 8u + h) * 2048u + c]));
          }
          {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            const T weighted = scale * value;
            y[token * 2048u + c] = out + weighted;
          }
        }
        """

    private static func makeSharedReduce32Launch(rows: Int, st: Int, r: Int, nr: Int, sg: Int) -> Launch? {
        guard st * r == 32, 2048 % (r * nr) == 0, rows % (st * sg) == 0 else { return nil }
        let tiles = 2048 / (r * nr)
        let groups = rows / (st * sg)
        let kernel = MLXFast.metalKernel(
            name: "qwen4_wide_moe_tail_sr32_st\(st)r\(r)s\(sg)",
            inputNames: ["xs", "w_s", "s_s", "b_s", "yp", "gate"],
            outputNames: ["y"], source: sharedReduce32Source,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + Qwen4ExpLaneSums.header,
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [
                ("T", DType.bfloat16), ("T_ST", st), ("T_R", r), ("T_NR", nr), ("SG", sg),
            ],
            grid: (32, sg, groups * tiles), threadGroup: (32, sg, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
    }

    /// Races 32-lane active `sharedReduce` candidates (`ST=4,R=8,NR=4` and `ST=8,R=4,NR=8`)
    /// across all widths `rows >= 24` (including `W=24` where incumbent leaves `sharedProj + reduce` split)
    /// on 6 mixed cold-bank cases (.copy + .mixed + .random across 3 layers' real banks).
    static func upgradeTail(
        _ incumbent: Qwen4ExpWideGroupTail.Launches,
        stock: Launch,
        banks: [[MLXArray]],
        rows: Int,
        notes: inout [String]
    ) -> Qwen4ExpWideGroupTail.Launches {
        guard tailEnabled, incumbent.sharedProj != nil, rows >= 24, rows <= 128, rows % 4 == 0,
            banks.count == 3
        else { return incumbent }
        var configs: [(name: String, st: Int, r: Int, nr: Int, sg: Int)] = []
        if rows % 8 == 0 { configs.append(("sr32_st4r8_sg2", 4, 8, 4, 2)) }
        configs.append(("sr32_st4r8_sg1", 4, 8, 4, 1))
        if rows % 16 == 0 { configs.append(("sr32_st8r4_sg2", 8, 4, 8, 2)) }
        if rows % 8 == 0 { configs.append(("sr32_st8r4_sg1", 8, 4, 8, 1)) }
        let raceSpecs: [(bank: Int, route: Qwen4ExpWideGroupTail.Route, seed: Int)] = [
            (0, .copy,   0x4D54_0100), (1, .mixed,  0x4D54_0201),
            (1, .copy,   0x4D54_0101), (2, .mixed,  0x4D54_0202),
            (2, .copy,   0x4D54_0102), (0, .random, 0x4D54_0300),
        ]
        let cases = raceSpecs.map {
            Qwen4ExpWideGroupTail.tailInputs(banks[$0.bank], rows: rows, route: $0.route, seed: $0.seed)
        }
        var prePackets = [[MLXArray]]()
        let prepOK = (try? withError { error -> Bool in
            prePackets = cases.map { incumbent.route([$0[5]]) }
            try checkedEval(
                cases.flatMap { [$0[0], $0[4], $0[5], $0[$0.count - 2], $0[$0.count - 1]] }
                    + prePackets.flatMap { $0 })
            try error.check()
            return true
        }) ?? false
        guard prepOK else { return incumbent }

        var best = incumbent
        var routedWinner = "incumbent"
        if tailRoutedEnabled {
            let tall = rows > 32
            let maxJobs = tall ? 192 : 96
            let band = tall ? 64 : 16
            let routedConfigs: [(name: String, r: Int, s: Int, nr: Int)] = [
                ("rt_r8s2n4", 8, 2, 4),
                ("rt_r8s2n8", 8, 2, 8),
                ("rt_r8s4n4", 8, 4, 4),
                ("rt_r4s2n8", 4, 2, 8),
            ]
            for cfg in routedConfigs {
                guard let proj = makeTailRoutedFastLaunch(
                    rows: rows, form: best.form, r: cfg.r, s: cfg.s, nr: cfg.nr,
                    maxJobs: maxJobs, band: band)
                else { continue }
                var cand = best
                cand.proj = proj
                let prior = best
                let won = (try? withError { error -> Bool in
                    guard try Qwen4ExpWideGroupTail.matches(cand, stock, banks, rows: rows) else {
                        report("tail \(cfg.name)", rows, "MISMATCH, off")
                        return false
                    }
                    let ok = try Qwen4ExpKernelChoice.preferAlternative(
                        "wide moe tail \(cfg.name) rows \(rows)", outputs: 2,
                        timeGraphConstruction: false, trials: 16, cutoff: 0.985
                    ) { alt, i in
                        let target = alt ? cand : prior
                        guard let a = Qwen4ExpWideGroupTail.run(target, cases[2 * i], packets: prePackets[2 * i]),
                              let b = Qwen4ExpWideGroupTail.run(target, cases[2 * i + 1], packets: prePackets[2 * i + 1])
                        else { return [] }
                        return [a, b]
                    }
                    try error.check()
                    return ok
                }) ?? false
                if won {
                    best = cand
                    routedWinner = cfg.name
                }
            }
            if routedWinner != "incumbent" {
                notes.append("\(routedWinner) bit-exact selected")
                report("tail routed", rows, "bit-exact, selected \(routedWinner)")
            } else {
                report("tail routed", rows, "kept incumbent")
            }
        }

        var winner = "incumbent"
        if tailSharedEnabled {
            for cfg in configs {
                guard let sr = makeSharedReduce32Launch(
                    rows: rows, st: cfg.st, r: cfg.r, nr: cfg.nr, sg: cfg.sg)
                else { continue }
                var cand = best
                cand.sharedReduce = sr
                let prior = best
                let won = (try? withError { error -> Bool in
                    guard try Qwen4ExpWideGroupTail.matches(cand, stock, banks, rows: rows) else {
                        report("tail \(cfg.name)", rows, "MISMATCH, off")
                        return false
                    }
                    let ok = try Qwen4ExpKernelChoice.preferAlternative(
                        "wide moe tail \(cfg.name) rows \(rows)", outputs: 2,
                        timeGraphConstruction: false, trials: 16, cutoff: 0.985
                    ) { alt, i in
                        let target = alt ? cand : prior
                        guard let a = Qwen4ExpWideGroupTail.run(target, cases[2 * i], packets: prePackets[2 * i]),
                              let b = Qwen4ExpWideGroupTail.run(target, cases[2 * i + 1], packets: prePackets[2 * i + 1])
                        else { return [] }
                        return [a, b]
                    }
                    try error.check()
                    return ok
                }) ?? false
                if won {
                    best = cand
                    winner = cfg.name
                }
            }
            if winner != "incumbent" {
                notes.append("\(winner) bit-exact selected")
                report("tail shared", rows, "bit-exact, selected \(winner)")
            } else {
                report("tail shared", rows, "kept incumbent")
            }
        }
        return best
    }
}
