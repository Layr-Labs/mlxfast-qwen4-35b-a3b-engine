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

    /// BCF `16 gate + 16 up` `P=4` kernels (`BM=64` 1-pass `16 KiB` TGP, `BM=128/256`
    /// double-buffered `8 KiB` TGP `0` park, `4x`/`8x` fewer W reloads vs `BM=32`).
    /// Exact bits: MLX dequant, ascending `16x32x16` MMA, `(((0+p0)+p1)+p2)+p3`, SwiGLU in `T`.
    package static func launchDB16(
        x: MLXArray, gate: Bank, up: Bank, groupSize: Int, partitions: Int, tileRows: Int
    ) -> MLXArray? {
        let (m, k) = (x.dim(0), x.dim(1))
        let n = gate.weight.dim(0)
        guard partitions == 4, groupSize == 128, k == 2048, n == 512,
            tileRows == 64 || tileRows == 128 || tileRows == 256
        else { return nil }
        let inputs = [x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases]
        if tileRows == 64 {
            return p4OnePassKernel(
                inputs, template: [("T", x.dtype)],
                grid: ((n / 16) * 512, (m + 63) / 64, 1), threadGroup: (512, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [x.dtype]).first
        }
        let nt = (tileRows / 16) * 32
        return p4SeqKernel(
            inputs, template: [("T", x.dtype), ("BM", tileRows)],
            grid: ((n / 16) * nt, (m + tileRows - 1) / tileRows, 1), threadGroup: (nt, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype]).first
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up_direct",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub"],
        outputNames: ["y"], source: source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n",
        ensureRowContiguous: true)

    private static let p4OnePassKernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up_p4_bm64",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub"],
        outputNames: ["y"], source: p4OnePassSource,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n" + db16Header + "\n",
        ensureRowContiguous: true)

    private static let p4SeqKernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_up_p4_seq",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub"],
        outputNames: ["y"], source: p4SeqSource,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n" + db16Header + "\n",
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

    private static let db16Header = #"""
template <typename T, int NW>
inline void sgu_stage_bcf(const device uint32_t* src, float scv, float bsv, threadgroup T* dst, int bi, int bj) {
  const int rb = (bi >> 2) * 64 + (bi & 3) * 8, sw = (bi >> 2) & 1;
  if constexpr (NW == 4) {
    const uint4 wv = *(const device uint4*)src; const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
      const int c = bj * 2 + i; vec<T, 8> v;
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 8; j++) v[j] = static_cast<T>(scv * float((ws[2*i+(j>>2)] >> (8*(j&3))) & 0xffu) + bsv);
      *(threadgroup vec<T, 8>*)(dst + (c>>2)*1024 + ((c>>1)&1)*512 + rb + (((c&1)^sw)*32)) = v;
    }
  } else if constexpr (NW == 2) {
    const uint2 wv = *(const device uint2*)src; vec<T, 8> v;
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 8; j++) v[j] = static_cast<T>(scv * float(((j<4?wv.x:wv.y) >> (8*(j&3))) & 0xffu) + bsv);
    const int c = bj; *(threadgroup vec<T, 8>*)(dst + (c>>2)*1024 + ((c>>1)&1)*512 + rb + (((c&1)^sw)*32)) = v;
  } else {
    const uint32_t wd = *src; vec<T, 4> v;
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) v[j] = static_cast<T>(scv * float((wd >> (8*j)) & 0xffu) + bsv);
    const int c = bj >> 1; *(threadgroup vec<T, 4>*)(dst + (c>>2)*1024 + ((c>>1)&1)*512 + rb + (((c&1)^sw)*32) + (bj&1)*4) = v;
  }
}
inline int sgu_bcf_lane_off(short2 fc) {
  return (int(fc.y)>>2)*64 + (((int(fc.x)>>3)^(int(fc.y)>>2))&1)*32 + (int(fc.y)&3)*8 + (int(fc.x)&7);
}
template <typename T>
inline vec<T, 8> sgu_load_b_bcf(const threadgroup T* p) {
  const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p), u1 = *(const threadgroup vec<T, 4>*)(p + 128);
  return vec<T, 8>(u0[0], u0[1], u0[2], u0[3], u1[0], u1[1], u1[2], u1[3]);
}
template <typename T>
inline void sgu_store_swiglu(device T* y, int yr, int sm, int c0, int rows, short2 sc, int N, vec<float, 8> tg, vec<float, 8> tu) {
  device T* yb = y + size_t(yr + sm) * N + c0 + int(sc.x); vec<T, 4> o0, o1;
  STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) {
    const T g0 = static_cast<T>(tg[c]), u0 = static_cast<T>(tu[c]), g1 = static_cast<T>(tg[4+c]), u1 = static_cast<T>(tu[4+c]);
    o0[c] = (g0 * HCDownSigmoid()(g0)) * u0; o1[c] = (g1 * HCDownSigmoid()(g1)) * u1;
  }
  if (int(sc.y) < rows) *(device vec<T, 4>*)(yb + int(sc.y) * N) = o0;
  if (int(sc.y) + 8 < rows) *(device vec<T, 4>*)(yb + (int(sc.y) + 8) * N) = o1;
}
"""#

    // BM=64, P=4 (512 thr, 16 SGs, NW=4 uint4, 16 KiB TGP, 2-wave park 12,288 B, 256 TGs/layer).
    private static let p4OnePassSource = #"""
static_assert(sizeof(T) == 2, "W8 SGU P4 BM64");
constexpr int TS = 32*64, N = 512, K = 2048, GS = 128, KP = 512;
threadgroup T Ws[4*TS];
const int M = int(x_shape[0]);
const uint sg = simdgroup_index_in_threadgroup, ln = thread_index_in_simdgroup;
const int part = int(sg)&3, rg = int(sg)>>2, lt = rg*32+int(ln), bi = lt>>2, bj = lt&3;
const int yr = int(threadgroup_position_in_grid.y)*64, c0 = int(threadgroup_position_in_grid.x)*16, k0 = part*KP;
const bool up = bi >= 16; const int wr = c0 + (bi&15);
const device uint32_t* lsrc = (const device uint32_t*)(up ? uw : gw) + size_t(wr)*(K/4) + k0/4 + bj*4;
const device T* lsc = (up ? us : gs) + size_t(wr)*(K/GS) + k0/GS, *lbs = (up ? ub : gb) + size_t(wr)*(K/GS) + k0/GS;
threadgroup T* wp = Ws + part*TS;
const int tr = min(64, M-yr), sm = rg*16, rows = min(16, tr-sm);
const short2 sc = BaseNAXFrag::get_coord(); const int loff = sgu_bcf_lane_off(sc);
const device T* x0 = x + size_t(yr+min(sm+int(sc.y), tr-1))*K + k0 + sc.x;
const device T* x1 = x + size_t(yr+min(sm+int(sc.y)+8, tr-1))*K + k0 + sc.x;
vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
STEEL_PRAGMA_NO_UNROLL for (int it = 0; it < KP/64; it++) {
  const int gi = it>>1; sgu_stage_bcf<T, 4>(lsrc+it*16, float(lsc[gi]), float(lbs[gi]), wp, bi, bj);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (rows > 0) {
    const threadgroup T* wc = wp + loff;
    STEEL_PRAGMA_NO_UNROLL for (short s = 0; s < 4; s++) {
      const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0+it*64+s*16), a1 = *(const device vec<T, 4>*)(x1+it*64+s*16);
      const vec<T, 8> a(a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
      const threadgroup T* ps = wc + s*512;
      BaseNAXFrag::mma(D0, D1, a, metal::bool_constant<false>{}, sgu_load_b_bcf<T>(ps), sgu_load_b_bcf<T>(ps+256), metal::bool_constant<true>{});
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup float* park = (threadgroup float*)Ws;
for (int wv = 0; wv < 2; wv++) {
  const int lrg = rg - wv*2;
  if (part > 0 && lrg >= 0 && lrg < 2 && rows > 0) {
    threadgroup float* d = park + ((part-1)*64 + lrg*32 + int(ln))*16;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) { d[e] = D0[e]; d[8+e] = D1[e]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (part == 0 && lrg >= 0 && lrg < 2 && rows > 0) {
    const int base = (lrg*32 + int(ln))*16;
    vec<float, 8> tg = vec<float, 8>(0.0f) + D0, tu = vec<float, 8>(0.0f) + D1;
    STEEL_PRAGMA_UNROLL for (int p = 0; p < 3; p++) STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      tg[e] += park[p*1024 + base + e]; tu[e] += park[p*1024 + base + 8 + e];
    }
    sgu_store_swiglu<T>(y, yr, sm, c0, rows, sc, N, tg, tu);
  }
  if (wv == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""#

    // BM=128 (256 thr, NW=2 uint2, 128 TGs) / BM=256 (512 thr, NW=1 uint, 64 TGs):
    // Double-buffered 8,192 B TGP, 0 park, 4x/8x fewer W reloads vs BM=32.
    private static let p4SeqSource = #"""
static_assert((BM == 128 || BM == 256) && sizeof(T) == 2, "W8 SGU P4 SEQ");
constexpr int TS = 32*64, N = 512, K = 2048, GS = 128, KP = 512, NT = (BM/16)*32, NW = 512/NT, SH = BM==128 ? 3 : 4;
threadgroup T Ws[2*TS];
const int M = int(x_shape[0]);
const uint sg = simdgroup_index_in_threadgroup, ln = thread_index_in_simdgroup;
const int lt = int(sg)*32+int(ln), bi = lt>>SH, bj = lt&((1<<SH)-1);
const int yr = int(threadgroup_position_in_grid.y)*BM, c0 = int(threadgroup_position_in_grid.x)*16;
const bool up = bi >= 16; const int wr = c0 + (bi&15);
const device uint32_t* wb = (const device uint32_t*)(up ? uw : gw) + size_t(wr)*(K/4) + bj*NW;
const device T* sb = (up ? us : gs) + size_t(wr)*(K/GS), *bb = (up ? ub : gb) + size_t(wr)*(K/GS);
const int tr = min(BM, M-yr), sm = int(sg)*16, rows = min(16, tr-sm);
const short2 sc = BaseNAXFrag::get_coord(); const int loff = sgu_bcf_lane_off(sc);
const device T* xb0 = x + size_t(yr+min(sm+int(sc.y), tr-1))*K + sc.x;
const device T* xb1 = x + size_t(yr+min(sm+int(sc.y)+8, tr-1))*K + sc.x;
vec<float, 8> S0 = vec<float, 8>(0.0f), S1 = vec<float, 8>(0.0f);
STEEL_PRAGMA_NO_UNROLL for (int p = 0; p < 4; p++) {
  const int k0 = p*KP;
  const device uint32_t* lsrc = wb + k0/4;
  const device T* lsc = sb + k0/GS, *lbs = bb + k0/GS, *x0 = xb0 + k0, *x1 = xb1 + k0;
  vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);
  sgu_stage_bcf<T, NW>(lsrc, float(lsc[0]), float(lbs[0]), Ws, bi, bj);
  STEEL_PRAGMA_NO_UNROLL for (int it = 0; it < KP/64; it++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (it+1 < KP/64) { const int gi = (it+1)>>1; sgu_stage_bcf<T, NW>(lsrc+(it+1)*16, float(lsc[gi]), float(lbs[gi]), Ws+((it+1)&1)*TS, bi, bj); }
    if (rows > 0) {
      const threadgroup T* wc = Ws + (it&1)*TS + loff;
      STEEL_PRAGMA_NO_UNROLL for (short s = 0; s < 4; s++) {
        const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0+it*64+s*16), a1 = *(const device vec<T, 4>*)(x1+it*64+s*16);
        const vec<T, 8> a(a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
        const threadgroup T* ps = wc + s*512;
        BaseNAXFrag::mma(D0, D1, a, metal::bool_constant<false>{}, sgu_load_b_bcf<T>(ps), sgu_load_b_bcf<T>(ps+256), metal::bool_constant<true>{});
      }
    }
  }
  S0 += D0; S1 += D1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (rows > 0) sgu_store_swiglu<T>(y, yr, sm, c0, rows, sc, N, S0, S1);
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
                const uint q = wp[n][h][g * 16 + kk * 4];
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  B[n][h * 4 + c] = static_cast<T>(
                      s[n][h] * float((q >> (8 * c)) & 0xffu) + b[n][h]);
                }
              }
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TM; i++) {
              if (i < m_frags) {
                frag_t A;
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < 2; h++) {
                  // A row-contiguous slice can start at any BF16 element.
                  STEEL_PRAGMA_UNROLL
                  for (short c = 0; c < 4; c++) {
                    A[h * 4 + c] = xp[i][h][g * 64 + kk * 16 + c];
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
}
