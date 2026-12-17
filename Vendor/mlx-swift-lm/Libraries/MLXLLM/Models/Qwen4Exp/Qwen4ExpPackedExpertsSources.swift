// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Metal sources copied verbatim from MLXLMCommon/Qwen4ExpAffineQMV.swift (the
// routed MoE front kernel's template, its router fold and their headers, which
// that file keeps private), for `Qwen4ExpPackedExperts`. MLX's qdot, load_vector
// and softmax helpers in them are Copyright © 2023 Apple Inc., MIT License.

import Foundation

// swiftlint:disable all

let pk_qwen4AffineQMVHeader = """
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
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    template <typename T, int N, int bits>
    inline float qmv_load_vector_bounded(
        const device T* x_row, int col, int K, thread float* xt) {
        T tmp[N];
        for (int i = 0; i < N; ++i) {
            tmp[i] = (col + i < K) ? x_row[col + i] : T(0);
        }
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 16.0f;
                xt[i + 2] = tmp[i + 2] / 256.0f;
                xt[i + 3] = tmp[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3]
                    + tmp[i + 4] + tmp[i + 5] + tmp[i + 6] + tmp[i + 7];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 32.0f;
                xt[i + 2] = tmp[i + 2] / 4.0f;
                xt[i + 3] = tmp[i + 3] / 128.0f;
                xt[i + 4] = tmp[i + 4] / 16.0f;
                xt[i + 5] = tmp[i + 5] / 2.0f;
                xt[i + 6] = tmp[i + 6] / 64.0f;
                xt[i + 7] = tmp[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 64.0f;
                xt[i + 2] = tmp[i + 2] / 16.0f;
                xt[i + 3] = tmp[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += tmp[i];
                xt[i] = tmp[i];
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
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const device uint8_t* wb = w + 5 * i;
                accum += (wb[0] & 0x1f) * x8[0];
                accum += (wb[0] & 0xe0) * x8[1];
                accum += (wb[1] & 0x3) * (x8[1] * 256.0f);
                accum += (wb[1] & 0x7c) * x8[2];
                accum += (wb[1] & 0x80) * x8[3];
                accum += (wb[2] & 0xf) * (x8[3] * 256.0f);
                accum += (wb[2] & 0xf0) * x8[4];
                accum += (wb[3] & 0x1) * (x8[4] * 256.0f);
                accum += (wb[3] & 0x3e) * x8[5];
                accum += (wb[3] & 0xc0) * x8[6];
                accum += (wb[4] & 0x7) * (x8[6] * 256.0f);
                accum += (wb[4] & 0xf8) * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const device uint8_t* wb = w + 3 * i;
                accum += (wb[0] & 0x3f) * x4[0];
                accum += (wb[0] & 0xc0) * x4[1];
                accum += (wb[1] & 0x0f) * (x4[1] * 256.0f);
                accum += (wb[1] & 0xf0) * x4[2];
                accum += (wb[2] & 0x03) * (x4[2] * 256.0f);
                accum += (wb[2] & 0xfc) * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
        }
        return scale * accum + sum * bias;
    }
    """

let pk_qwen4SharedFrontHeader = """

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
      if (k < K) {
        const int col = k + int(lane) * VPT;
        if (col < K) {
          float sum = qmv_load_vector_bounded<T, VPT, BITS>(x_row, col, K, xv);
          for (int row = 0; row < 4; ++row) {
            if (out_row + row >= N) break;
            result[row] += qmv_qdot<VPT, BITS>(
                ws + row * in_vec_size_w, xv,
                float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
          }
        }
      }
    }
    """

let pk_qwen4StockQMVHeader = """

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

    // `stock_qmv_fast_rows` over rows out_row, out_row + 1 (results 0, 1)
    // and UP + out_row, UP + out_row + 1 (results 2, 3) of one bank: an
    // expert's two gate rows and their two up rows share every x load. Each
    // row's arithmetic is `stock_qmv_fast_rows`'.
    template <typename T, int BITS, int GS, int K, int UP>
    inline void stock_qmv_fast_rows_gate_up(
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
          const int rr = row < 2 ? row : UP + row - 2;
          const device uint8_t* wl = ws + rr * in_vec_size_w;
          float s = sc[rr * in_vec_size_g];
          float b = bs[rr * in_vec_size_g];
          result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
        }
        ws += BLOCK * BP / PF;
        sc += BLOCK / GS;
        bs += BLOCK / GS;
        xp += BLOCK;
      }
    }
    """

let pk_qwen4MoEFrontSourceTemplate = """
    // SPLIT: one 4-row quad a threadgroup, SIMD group 0 its gate rows and
    // SIMD group 1 its up rows (the up values meet the gate's in
    // threadgroup memory); else two quads a threadgroup, each SIMD group
    // both projections of its quad.
    constexpr int BN = SPLIT ? 4 : 8;
    threadgroup T split_up[4];
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    if (int(n_tile) < N_TILES) {
      int out_row = int(n_tile) * BN + (SPLIT ? 0 : int(sg) * 4);
      if (out_row >= N_SIZE) {
        return;
      }
      float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (!SPLIT || sg == 0) {
        qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
            x_row, w_g, s_g, b_g, out_row, lane, gate);
      }
      if (!SPLIT || sg == 1) {
        qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
            x_row, w_u, s_u, b_u, out_row, lane, up);
      }
      if (SPLIT) {
        if (sg == 1) {
          for (int row = 0; row < 4; ++row) {
            T u = T(simd_sum(up[row]));
            if (lane == 0) {
              split_up[row] = u;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1) {
          return;
        }
      }
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        T g = T(simd_sum(gate[row]));
        T u;
        if (SPLIT) {
          u = split_up[row];
        } else {
          u = T(simd_sum(up[row]));
        }
        if (lane == 0 && n < N_SIZE) {
          const T s = Qwen4SharedSigmoid()(g);
          const T a = g * s;
          y[int(b_idx) * N_SIZE + n] = a * u;
        }
      }
    } else if (int(n_tile) == N_TILES) {
      int out_row = int(sg) * 4;
      if (out_row >= N2_SIZE) {
        return;
      }
      float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS2, GS2, PACKS_PER_THREAD2, K_SIZE, N2_SIZE>(
          x_row, w_l, s_l, b_l, out_row, lane, logit);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        float r = simd_sum(logit[row]);
        if (lane == 0 && n < N2_SIZE) {
          yl[int(b_idx) * N2_SIZE + n] = T(r);
        }
      }
    } else {
      const int t = int(n_tile) - N_TILES - 1;
      const int k = t / R_TILES;
      const int out_row = (t % R_TILES) * BN + (SPLIT ? 0 : int(sg) * 4);
      const int slot = int(b_idx) * TOPK + k;
    /*EXPERT*/
      constexpr int PF_R = qmv_pack_factor<BITS_R>();
      constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
      const size_t row_w = size_t(K_SIZE * BP_R / PF_R);
      const size_t row_g = size_t(K_SIZE / GS_R);
      const size_t expert_rows = size_t(2 * I_SIZE);
      const device uint32_t* we = (const device uint32_t*)(
          (const device uint8_t*)w_r + size_t(expert) * expert_rows * row_w);
      const device T* se = s_r + size_t(expert) * expert_rows * row_g;
      const device T* be = b_r + size_t(expert) * expert_rows * row_g;
      if (PAIRED) {
        // Two gate and the two matching up rows a SIMD group, sharing
        // the x loads; no exchange between SIMD groups.
        const int pair_row = (t % R_TILES) * 4 + int(sg) * 2;
        float gu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        stock_qmv_fast_rows_gate_up<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
            x_row, we, se, be, pair_row, lane, gu);
        for (int row = 0; row < 2; ++row) {
          T g = T(simd_sum(gu[row]));
          T u = T(simd_sum(gu[2 + row]));
          if (lane == 0) {
            const T s = Qwen4SharedSigmoid()(g);
            const T a = g * s;
            yr[size_t(slot) * I_SIZE + pair_row + row] = a * u;
          }
        }
        return;
      }
      float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (!SPLIT || sg == 0) {
        stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
            x_row, we, se, be, out_row, lane, gate);
      }
      if (!SPLIT || sg == 1) {
        stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
            x_row, (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),
            se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);
      }
      if (SPLIT) {
        if (sg == 1) {
          for (int row = 0; row < 4; ++row) {
            T u = T(simd_sum(up[row]));
            if (lane == 0) {
              split_up[row] = u;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1) {
          return;
        }
      }
      for (int row = 0; row < 4; ++row) {
        T g = T(simd_sum(gate[row]));
        T u;
        if (SPLIT) {
          u = split_up[row];
        } else {
          u = T(simd_sum(up[row]));
        }
        if (lane == 0) {
          const T s = Qwen4SharedSigmoid()(g);
          const T a = g * s;
          yr[size_t(slot) * I_SIZE + out_row + row] = a * u;
        }
      }
    }
    """

let pk_qwen4FrontRouteSource = """
              // MLX's block_softmax_precise of the 256-wide row runs on 64
              // threads (two SIMD groups, four values a thread). Each SIMD group
              // here plays both: lane l holds thread l's values (v0) and thread
              // 32 + l's (v1), so every simd_max / simd_sum sees MLX's values in
              // its lane order, and the two partials meet in lanes 0 and 1 as in
              // MLX's threadgroup step. No barrier, no threadgroup memory.
              uint route_ids[8];
              bfloat route_scores[8];
              {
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
