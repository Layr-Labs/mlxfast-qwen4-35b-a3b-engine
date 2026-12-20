// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// The Qwen4 shared expert's `silu(gate(x)) * up(x)` at prompt widths in one
// launch instead of five (two split-K tensor-unit matmuls, their two partition
// sums, the compiled SwiGLU). One threadgroup owns a tile of rows and 16
// outputs; SIMD group p computes partition p of K for both projections.
//
// Same bits: MLX's dequantization, its 16x32x16 multiply-accumulates in
// ascending K inside a partition, its partition sum (fp32, from 0, ascending),
// one rounding to T, then the SwiGLU at T. Fragment 0 of a tile holds gate
// rows and fragment 1 the up rows of the same 16 outputs.

import Foundation
import MLX

package enum CBv2Qwen4SharedGateUp {
    package typealias Bank = (weight: MLXArray, scales: MLXArray, biases: MLXArray)

    /// MLX's split of K for its tensor-unit quantized matmul (`quantized.cpp`,
    /// `use_qmm_nax_splitk` and `qmm_nax_k_partitions`), 1 where it does not split.
    package static func partitions(rows m: Int, outputs n: Int, inputs k: Int, groupSize: Int)
        -> Int
    {
        let tiles32 = (n / 64) * ((m + (m <= 32 ? 31 : 63)) / (m <= 32 ? 32 : 64))
        guard n % 64 == 0, k % 64 == 0, k % groupSize == 0, tiles32 * 2 <= 256,
            k % (2 * max(64, groupSize)) == 0
        else { return 1 }
        let tiles = (n / 64) * ((m + 63) / 64)
        var split = 1
        while split < 4, tiles * split * 2 <= 256, k % (split * 2 * max(64, groupSize)) == 0,
            k / (split * 2) >= 256
        { split *= 2 }
        return split
    }

    /// `x` `[M, K]`, two 8-bit banks `[N, K / 4]`; `[M, N]`.
    package static func launch(
        x: MLXArray, gate: Bank, up: Bank, groupSize: Int, partitions: Int, tileRows: Int
    ) -> MLXArray? {
        let (m, k) = (x.dim(0), x.dim(1))
        let n = gate.weight.dim(0)
        precondition(n % 16 == 0 && k % (64 * partitions) == 0 && tileRows % 16 == 0)
        return kernel(
            [x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases],
            template: [
                ("T", x.dtype), ("TM", tileRows / 16), ("P", partitions), ("N", n), ("K", k),
                ("GS", groupSize),
            ],
            grid: (n / 16 * 32 * partitions, (m + tileRows - 1) / tileRows, 1),
            threadGroup: (32 * partitions, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype]).first
    }

    /// Expand an 8-bit affine weight `[rows, cols / 4]` (`groupSize` 64 or 128)
    /// into resident BF16 `[rows, cols]` with the exact per-element dequantization.
    package static func expandBytes(
        weight: MLXArray, scales: MLXArray, biases: MLXArray,
        rows: Int, cols: Int, groupSize: Int
    ) -> MLXArray? {
        guard groupSize == 64 || groupSize == 128, cols > 0, cols % groupSize == 0,
            rows > 0, weight.dtype == .uint32, scales.dtype == .bfloat16,
            biases.dtype == .bfloat16
        else { return nil }
        let gShift: Int = groupSize == 128 ? 5 : 4
        let words: Int = rows * (cols / 4)
        let gridX: Int = ((words + 255) / 256) * 256
        return expandKernel(
            [weight, scales, biases],
            template: [("T", DType.bfloat16), ("GSHIFT", gShift), ("WORDS", words)],
            grid: (gridX, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, cols]], outputDTypes: [.bfloat16]
        ).first
    }

    /// Resident BF16 `silu(gate(x)) * up(x)`: `x` `[M, K]`, `gateBF16`/`upBF16`
    /// `[N, K]` -> `[M, N]`. ~64 live 32-bit GPRs (`TM=2`), 12 KiB TGP, 1 barrier.
    package static func launchBF16(
        x: MLXArray, gateBF16: MLXArray, upBF16: MLXArray, partitions: Int, tileRows: Int
    ) -> MLXArray? {
        let m: Int = x.dim(0)
        let k: Int = x.dim(1)
        let n: Int = gateBF16.dim(0)
        guard n > 0, n % 16 == 0, k > 0, k % (64 * partitions) == 0,
            tileRows > 0, tileRows % 16 == 0
        else { return nil }
        let tm: Int = tileRows / 16
        let tgX: Int = (n / 16) * 32 * partitions
        let tgY: Int = (m + tileRows - 1) / tileRows
        return bf16Kernel(
            [x, gateBF16, upBF16],
            template: [
                ("T", x.dtype), ("TM", tm), ("P", partitions), ("N", n), ("K", k),
            ],
            grid: (tgX, tgY, 1),
            threadGroup: (32 * partitions, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype]
        ).first
    }

    /// Resident BF16 `silu(gate(x)) * up(x)` fused with `shared_expert_gate(x)`
    /// (`[M, 2048] x [1, 2048]^T`, 32 split-K partitions of 64) in one launch.
    /// Gate/up branch: ~64 GPRs; sgate branch: ~22 GPRs; 12 KiB shared TGP, 1 barrier.
    package static func launchBF16WithSGate(
        x: MLXArray, gateBF16: MLXArray, upBF16: MLXArray, sgateBF16: MLXArray,
        partitions: Int, tileRows: Int
    ) -> (act: MLXArray, gate: MLXArray)? {
        let m: Int = x.dim(0)
        let k: Int = x.dim(1)
        let n: Int = gateBF16.dim(0)
        guard n > 0, n % 16 == 0, k == 2048, partitions == 4,
            tileRows > 0, tileRows % 16 == 0, sgateBF16.shape == [1, k]
        else { return nil }
        let tm: Int = tileRows / 16
        let sgateGroupsPerRowTile: Int = 2 * tm
        let totalGroupsX: Int = (n / 16) + sgateGroupsPerRowTile
        let tgX: Int = totalGroupsX * 32 * partitions
        let tgY: Int = (m + tileRows - 1) / tileRows
        let outs: [MLXArray] = bf16WithSGateKernel(
            [x, gateBF16, upBF16, sgateBF16],
            template: [
                ("T", x.dtype), ("TM", tm), ("P", partitions), ("N", n), ("K", k),
            ],
            grid: (tgX, tgY, 1),
            threadGroup: (32 * partitions, 1, 1),
            outputShapes: [[m, n], [m, 1]], outputDTypes: [x.dtype, x.dtype]
        )
        guard outs.count == 2 else { return nil }
        return (outs[0], outs[1])
    }

    /// Resident BF16 shared-expert down projection `[M, K] x [N, K]^T` -> `[M, N]`
    /// (unsplit `P = 1` NAX). ~58 live 32-bit GPRs, 0 B TGP, 0 barriers.
    package static func launchBF16Down(x: MLXArray, downBF16: MLXArray) -> MLXArray? {
        let m: Int = x.dim(0)
        let k: Int = x.dim(1)
        let n: Int = downBF16.dim(0)
        let sm: Int = 32
        let sn: Int = 32
        let sg: Int = 2
        let bm: Int = sm * sg
        guard m > 0, m % bm == 0, n > 0, n % sn == 0, k > 0, k % 16 == 0 else { return nil }
        let tgX: Int = 32 * sg * (n / sn)
        let tgY: Int = m / bm
        return bf16DownKernel(
            [x, downBF16],
            template: [
                ("T", x.dtype), ("K", k), ("N", n), ("SM", sm), ("SN", sn), ("SG", sg),
            ],
            grid: (tgX, tgY, 1),
            threadGroup: (32 * sg, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype]
        ).first
    }

    private static let expandKernel = MLXFast.metalKernel(
        name: "qwen4_shared_expand_bytes",
        inputNames: ["w", "s", "b"],
        outputNames: ["d"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= uint(WORDS)) return;
            const uint gi = i >> GSHIFT;
            const float scale = float(s[gi]);
            const float bias = float(b[gi]);
            const uchar4 bytes = as_type<uchar4>(w[i]);
            for (int j = 0; j < 4; ++j) {
              d[4u * i + uint(j)] = T(scale * float(bytes[j]) + bias);
            }
            """,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let bf16Kernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up_bf16",
        inputNames: ["x", "gw", "uw"],
        outputNames: ["y"],
        source: bf16Source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n",
        ensureRowContiguous: true)

    private static let bf16WithSGateKernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up_sgate_bf16",
        inputNames: ["x", "gw", "uw", "sgw"],
        outputNames: ["y", "sgate"],
        source: bf16WithSGateSource,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\n#include <metal_simdgroup_matrix>\n" + header + "\n",
        ensureRowContiguous: true)

    private static let bf16DownKernel = MLXFast.metalKernel(
        name: "qwen4_shared_down_bf16",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: bf16DownSource,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up_direct",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub"],
        outputNames: ["y"], source: source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n",
        ensureRowContiguous: true)

    private static let header = #"""
        using namespace metal;
        using namespace mlx::steel;

        struct HCDownSigmoid {
          template <typename T>
          T operator()(T x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """#

    private static let source = #"""
        typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
        const int M = int(x_shape[0]);
        const int col = int(threadgroup_position_in_grid.x) * 16;
        const int row = int(threadgroup_position_in_grid.y) * 16 * TM;
        const int part = int(simdgroup_index_in_threadgroup);
        const int rows = min(16 * TM, M - row);
        const short m_frags = short((rows + 15) / 16);
        const short2 sc = BaseNAXFrag::get_coord();
        constexpr int KP = K / P;
        const int k0 = part * KP;

        const device T* xp[TM][2];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < TM; i++) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const int r = min(int(i * 16 + sc.y + h * 8), rows - 1);
            xp[i][h] = x + size_t(row + r) * size_t(K) + k0 + sc.x;
          }
        }
        const device uint* wp[2][2];
        const device T* sp[2][2];
        const device T* bp[2][2];
        STEEL_PRAGMA_UNROLL
        for (short n = 0; n < 2; n++) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const size_t wr = size_t(col + sc.y + h * 8);
            const size_t wo = wr * size_t(K / 4) + (k0 + sc.x) / 4;
            const size_t go = wr * size_t(K / GS) + k0 / GS;
            wp[n][h] = (n == 0 ? (const device uint*)gw : (const device uint*)uw) + wo;
            sp[n][h] = (n == 0 ? gs : us) + go;
            bp[n][h] = (n == 0 ? gb : ub) + go;
          }
        }
        NAXTile<float, TM, 2> D;
        D.clear();
        STEEL_PRAGMA_NO_UNROLL
        for (int g = 0; g < KP / 64; g++) {
          float s[2][2];
          float b[2][2];
          STEEL_PRAGMA_UNROLL
          for (short n = 0; n < 2; n++) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; h++) {
              s[n][h] = float(sp[n][h][g / (GS / 64)]);
              b[n][h] = float(bp[n][h][g / (GS / 64)]);
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 4; kk++) {
            frag_t B[2];
            STEEL_PRAGMA_UNROLL
            for (short n = 0; n < 2; n++) {
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; h++) {
                const uint qw = wp[n][h][g * 16 + kk * 4];
                const half2 ev = as_type<half2>((qw & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                const half2 od = as_type<half2>(((qw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                const float sn = s[n][h], bn = b[n][h];
                B[n][h * 4 + 0] = static_cast<T>(sn * float(ev.x) + bn);
                B[n][h * 4 + 1] = static_cast<T>(sn * float(od.x) + bn);
                B[n][h * 4 + 2] = static_cast<T>(sn * float(ev.y) + bn);
                B[n][h * 4 + 3] = static_cast<T>(sn * float(od.y) + bn);
              }
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TM; i++) {
              if (i < m_frags) {
                frag_t A;
                static_assert(sizeof(T) == 2 && alignof(packed_ushort4) == 2,
                              "packed_ushort4 needs only 2-byte alignment");
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < 2; h++) {
                  // A row-contiguous slice can start at any BF16 element (2-byte aligned).
                  const ushort4 xv = ushort4(
                      *(const device packed_ushort4*)(xp[i][h] + g * 64 + kk * 16));
                  const vec<T, 4> av = as_type<vec<T, 4>>(xv);
                  STEEL_PRAGMA_UNROLL
                  for (short c = 0; c < 4; c++) {
                    A[h * 4 + c] = av[c];
                  }
                }
                BaseNAXFrag::mma(
                    D.frag_at(i, 0), D.frag_at(i, 1), A, metal::bool_constant<false>{},
                    B[0], B[1], metal::bool_constant<true>{});
              }
            }
          }
        }

        // Partition sums: lane-owned elements, so each partition parks its
        // registers and SIMD group 0 adds them in ascending order.
        constexpr int E = TM * 2 * 8;
        threadgroup float park[P > 1 ? P - 1 : 1][P > 1 ? 32 * E : 1];
        const uint lane = thread_index_in_simdgroup;
        if (P > 1) {
          if (part > 0) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < E; e++) {
              park[part - 1][int(lane) * E + e] = D.val_frags[e / 8][e % 8];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (part == 0) {
          NAXTile<T, TM, 1> Y;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < TM; i++) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 8; e++) {
              T value[2];
              STEEL_PRAGMA_UNROLL
              for (short n = 0; n < 2; n++) {
                const int at = (i * 2 + n) * 8 + e;
                float total = D.val_frags[i * 2 + n][e];
                if (P > 1) {
                  total = 0.0f + total;
                  STEEL_PRAGMA_UNROLL
                  for (short p = 1; p < P; p++) {
                    total += park[p - 1][int(lane) * E + at];
                  }
                }
                value[n] = static_cast<T>(total);
              }
              const T act = value[0] * HCDownSigmoid()(value[0]);
              Y.frag_at(i, 0)[e] = act * value[1];
            }
          }
          device T* yb = y + size_t(row) * size_t(N) + col;
          Y.store_safe(yb, N, short2(16, short(rows)));
        }
        """#

    private static let bf16Source = #"""
        typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
        const int M = int(x_shape[0]);
        const int col = int(threadgroup_position_in_grid.x) * 16;
        const int row = int(threadgroup_position_in_grid.y) * 16 * TM;
        const int part = int(simdgroup_index_in_threadgroup);
        const int rows = min(16 * TM, M - row);
        const short m_frags = short((rows + 15) / 16);
        const short2 sc = BaseNAXFrag::get_coord();
        constexpr int KP = K / P;
        const int k0 = part * KP;

        const device T* xb = x + size_t(k0 + sc.x);
        int xrow[TM][2];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < TM; i++) {
          STEEL_PRAGMA_UNROLL
          for (short hh = 0; hh < 2; hh++) {
            const int r = min(int(i * 16 + sc.y + hh * 8), rows - 1);
            xrow[i][hh] = (row + r) * K;
          }
        }
        const device T* gwb = gw + size_t(col + sc.y) * size_t(K) + size_t(k0 + sc.x);
        const device T* uwb = uw + size_t(col + sc.y) * size_t(K) + size_t(k0 + sc.x);

        NAXTile<float, TM, 2> D;
        D.clear();
        static_assert(sizeof(T) == 2 && alignof(packed_ushort4) == 2,
                      "packed_ushort4 needs only 2-byte alignment");
        #pragma clang loop unroll_count(4)
        for (int off = 0; off < KP; off += 16) {
          frag_t B[2];
          STEEL_PRAGMA_UNROLL
          for (short hh = 0; hh < 2; hh++) {
            const size_t wo = size_t(hh) * size_t(8 * K) + size_t(off);
            const vec<T, 4> gv = *(const device vec<T, 4>*)(gwb + wo);
            const vec<T, 4> uv = *(const device vec<T, 4>*)(uwb + wo);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              B[0][hh * 4 + c] = gv[c];
              B[1][hh * 4 + c] = uv[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < TM; i++) {
            if (i < m_frags) {
              frag_t A;
              STEEL_PRAGMA_UNROLL
              for (short hh = 0; hh < 2; hh++) {
                const ushort4 xv = ushort4(
                    *(const device packed_ushort4*)(xb + size_t(xrow[i][hh]) + size_t(off)));
                const vec<T, 4> av = as_type<vec<T, 4>>(xv);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  A[hh * 4 + c] = av[c];
                }
              }
              BaseNAXFrag::mma(
                  D.frag_at(i, 0), D.frag_at(i, 1), A, metal::bool_constant<false>{},
                  B[0], B[1], metal::bool_constant<true>{});
            }
          }
        }

        constexpr int E = TM * 2 * 8;
        threadgroup float park[P > 1 ? P - 1 : 1][P > 1 ? 32 * E : 1];
        const uint lane = thread_index_in_simdgroup;
        if (P > 1) {
          if (part > 0) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < E; e++) {
              park[part - 1][int(lane) * E + e] = D.val_frags[e / 8][e % 8];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (part == 0) {
          NAXTile<T, TM, 1> Y;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < TM; i++) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 8; e++) {
              T value[2];
              STEEL_PRAGMA_UNROLL
              for (short n = 0; n < 2; n++) {
                const int at = (i * 2 + n) * 8 + e;
                float total = D.val_frags[i * 2 + n][e];
                if (P > 1) {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  total = 0.0f + total;
                  STEEL_PRAGMA_UNROLL
                  for (short p = 1; p < P; p++) {
                    total += park[p - 1][int(lane) * E + at];
                  }
                }
                value[n] = static_cast<T>(total);
              }
              const T act = value[0] * HCDownSigmoid()(value[0]);
              Y.frag_at(i, 0)[e] = act * value[1];
            }
          }
          device T* yb = y + size_t(row) * size_t(N) + col;
          Y.store_safe(yb, N, short2(16, short(rows)));
        }
        """#

    private static let bf16WithSGateSource = #"""
        constexpr int E = TM * 2 * 8;
        constexpr int PARK_MAIN = (P > 1 ? (P - 1) * 32 * E : 1);
        constexpr int PARK_LEN = (PARK_MAIN > 256 ? PARK_MAIN : 256);
        threadgroup float park[PARK_LEN];
        const int tg_x = int(threadgroup_position_in_grid.x);
        const int M = int(x_shape[0]);
        const int row = int(threadgroup_position_in_grid.y) * 16 * TM;
        const int part = int(simdgroup_index_in_threadgroup);
        const uint lane = thread_index_in_simdgroup;

        if (tg_x >= N / 16) {
          typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
          const int sub = tg_x - N / 16;
          const int row0 = row + sub * 8;
          if (row0 >= M) return;
          const short sl = short(lane);
          const short qid = sl / 4;
          const short fm = (qid & 4) + ((sl / 2) % 4);
          const short fn = (qid & 2) * 2 + (sl % 2) * 2;
          const int r = row0 + int(fm);
          const bool live = r < M;
          const device T* xr = x + size_t(live ? r : 0) * size_t(K) + size_t(fn);
          constexpr int SGP = 32;
          constexpr int SGKP = K / SGP;
          constexpr int EACH = SGP / P;
          for (int e = 0; e < EACH; e++) {
            const int sp = part * EACH + e;
            const int k0 = sp * SGKP;
            float2 C = float2(0.0f);
            STEEL_PRAGMA_UNROLL
            for (int kk = 0; kk < SGKP; kk += 8) {
              const int k = k0 + kk;
              float2 A = float2(0.0f);
              if (live) {
                A = float2(float(xr[k]), float(xr[k + 1]));
              }
              float2 B = float2(0.0f);
              if (fn == 0) {
                B = float2(float(sgw[k + int(fm)]), 0.0f);
              }
              mat_t Am, Bm, Cm, Dm;
              reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
              reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
              reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
              simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
              C = reinterpret_cast<thread float2&>(Dm.thread_elements());
            }
            if (fn == 0) {
              park[sp * 8 + int(fm)] = C[0];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (part == 0 && lane < 8u) {
            const int out_r = row0 + int(lane);
            if (out_r < M) {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              float total = 0.0f;
              for (int sp = 0; sp < SGP; sp++) {
                total += park[sp * 8 + int(lane)];
              }
              sgate[out_r] = static_cast<T>(total);
            }
          }
          return;
        }

        typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
        const int col = tg_x * 16;
        const int rows = min(16 * TM, M - row);
        const short m_frags = short((rows + 15) / 16);
        const short2 sc = BaseNAXFrag::get_coord();
        constexpr int KP = K / P;
        const int k0 = part * KP;

        const device T* xb = x + size_t(k0 + sc.x);
        int xrow[TM][2];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < TM; i++) {
          STEEL_PRAGMA_UNROLL
          for (short hh = 0; hh < 2; hh++) {
            const int r = min(int(i * 16 + sc.y + hh * 8), rows - 1);
            xrow[i][hh] = (row + r) * K;
          }
        }
        const device T* gwb = gw + size_t(col + sc.y) * size_t(K) + size_t(k0 + sc.x);
        const device T* uwb = uw + size_t(col + sc.y) * size_t(K) + size_t(k0 + sc.x);

        NAXTile<float, TM, 2> D;
        D.clear();
        static_assert(sizeof(T) == 2 && alignof(packed_ushort4) == 2,
                      "packed_ushort4 needs only 2-byte alignment");
        #pragma clang loop unroll_count(4)
        for (int off = 0; off < KP; off += 16) {
          frag_t B[2];
          STEEL_PRAGMA_UNROLL
          for (short hh = 0; hh < 2; hh++) {
            const size_t wo = size_t(hh) * size_t(8 * K) + size_t(off);
            const vec<T, 4> gv = *(const device vec<T, 4>*)(gwb + wo);
            const vec<T, 4> uv = *(const device vec<T, 4>*)(uwb + wo);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              B[0][hh * 4 + c] = gv[c];
              B[1][hh * 4 + c] = uv[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < TM; i++) {
            if (i < m_frags) {
              frag_t A;
              STEEL_PRAGMA_UNROLL
              for (short hh = 0; hh < 2; hh++) {
                const ushort4 xv = ushort4(
                    *(const device packed_ushort4*)(xb + size_t(xrow[i][hh]) + size_t(off)));
                const vec<T, 4> av = as_type<vec<T, 4>>(xv);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  A[hh * 4 + c] = av[c];
                }
              }
              BaseNAXFrag::mma(
                  D.frag_at(i, 0), D.frag_at(i, 1), A, metal::bool_constant<false>{},
                  B[0], B[1], metal::bool_constant<true>{});
            }
          }
        }

        if (P > 1) {
          if (part > 0) {
            const int base_p = (part - 1) * (32 * E) + int(lane) * E;
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < E; e++) {
              park[base_p + e] = D.val_frags[e / 8][e % 8];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (part == 0) {
          NAXTile<T, TM, 1> Y;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < TM; i++) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 8; e++) {
              T value[2];
              STEEL_PRAGMA_UNROLL
              for (short n = 0; n < 2; n++) {
                const int at = (i * 2 + n) * 8 + e;
                float total = D.val_frags[i * 2 + n][e];
                if (P > 1) {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  total = 0.0f + total;
                  STEEL_PRAGMA_UNROLL
                  for (short p = 1; p < P; p++) {
                    total += park[(p - 1) * (32 * E) + int(lane) * E + at];
                  }
                }
                value[n] = static_cast<T>(total);
              }
              const T act = value[0] * HCDownSigmoid()(value[0]);
              Y.frag_at(i, 0)[e] = act * value[1];
            }
          }
          device T* yb = y + size_t(row) * size_t(N) + col;
          Y.store_safe(yb, N, short2(16, short(rows)));
        }
        """#

    private static let bf16DownSource = #"""
        typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
        constexpr uint BM = uint(SM * SG);
        const uint gy = threadgroup_position_in_grid.y;
        const uint gx = threadgroup_position_in_grid.x;
        const uint m0 = gy * BM + simdgroup_index_in_threadgroup * uint(SM);
        const uint n0 = gx * uint(SN);
        const short2 co = BaseNAXFrag::get_coord();
        NAXTile<float, SM / 16, SN / 16> tile;
        tile.clear();
        static_assert(sizeof(T) == 2 && alignof(packed_ushort4) == 2,
                      "packed_ushort4 needs only 2-byte alignment");
        #pragma clang loop unroll_count(4)
        for (uint off = 0; off < uint(K); off += 16u) {
          frag_t a[SM / 16];
          STEEL_PRAGMA_UNROLL
          for (int i = 0; i < SM / 16; i++) {
            STEEL_PRAGMA_UNROLL
            for (int v = 0; v < 2; v++) {
              const size_t base =
                  size_t(m0 + uint(i) * 16u + uint(co.y) + uint(v) * 8u) * size_t(K)
                  + size_t(off) + size_t(co.x);
              const ushort4 xv = ushort4(*(const device packed_ushort4*)(x + base));
              const vec<T, 4> av = as_type<vec<T, 4>>(xv);
              STEEL_PRAGMA_UNROLL
              for (int t = 0; t < 4; t++) {
                a[i][4 * v + t] = av[t];
              }
            }
          }
          STEEL_PRAGMA_UNROLL
          for (int j = 0; j < SN / 16; j += 2) {
            frag_t b[2];
            STEEL_PRAGMA_UNROLL
            for (int l = 0; l < 2; l++) {
              STEEL_PRAGMA_UNROLL
              for (int v = 0; v < 2; v++) {
                const size_t base =
                    size_t(n0 + uint(j + l) * 16u + uint(co.y) + uint(v) * 8u) * size_t(K)
                    + size_t(off) + size_t(co.x);
                const vec<T, 4> bv = *(const device vec<T, 4>*)(w + base);
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 4; t++) {
                  b[l][4 * v + t] = bv[t];
                }
              }
            }
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < SM / 16; i++) {
              BaseNAXFrag::mma(
                  tile.frag_at(i, j), tile.frag_at(i, j + 1), a[i],
                  metal::bool_constant<false>{}, b[0], b[1],
                  metal::bool_constant<true>{});
            }
          }
        }
        tile.store(y + size_t(m0) * size_t(N) + size_t(n0), N);
        """#
}
