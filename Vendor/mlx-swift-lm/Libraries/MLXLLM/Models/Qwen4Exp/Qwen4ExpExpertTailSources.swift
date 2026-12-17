// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Verbatim copies of `qwen4AffineQMVHeader` and `qwen4SharedFrontHeader`
// (MLXLMCommon/Qwen4ExpAffineQMV.swift, not visible from this module) and the
// parallel MoE tail source with one change: the combine lanes' scores and gate
// are read at the top of the kernel, not after the threadgroup barrier.
// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.

let expertTailAffineHeader = """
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

let expertTailSharedHeader = """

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

let expertTailSource = """
    constexpr int PF_R = qmv_pack_factor<BITS_R>();
    constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
    uint quad = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int out_row = int(quad) * 4;
    threadgroup T routed_tg[TOPK * 4];
    threadgroup T shared_tg[4];
    // Prefetch (same values, earlier): the combine lanes' scores and gate are
    // read while the projections run, not after the barrier.
    T pf_score[TOPK];
    T pf_s = T(0.0f);
    if (sg == 0 && lane < 4) {
      for (int k = 0; k < TOPK; ++k) {
        pf_score[k] = scores[int(b_idx) * TOPK + k];
      }
      pf_s = Qwen4SharedSigmoid()(gate[b_idx]);
    }
    if (int(sg) < TOPK) {
      const int k = int(sg);
      const size_t expert_w_bytes = size_t(N_SIZE) * size_t(K_SIZE * BP_R / PF_R);
      const size_t expert_g = size_t(N_SIZE) * size_t(K_SIZE / GS_R);
      const int slot = int(b_idx) * TOPK + k;
      const uint expert = idx[slot];
      const device uint32_t* we = (const device uint32_t*)(
          (const device uint8_t*)w_r + size_t(expert) * expert_w_bytes);
      float rr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_R, GS_R, PPT_R, K_SIZE, N_SIZE>(
          xr + slot * K_SIZE, we, s_r + size_t(expert) * expert_g,
          b_r + size_t(expert) * expert_g, out_row, lane, rr);
      for (int row = 0; row < 4; ++row) {
        const T routed_v = T(simd_sum(rr[row]));
        if (lane == 0) {
          routed_tg[k * 4 + row] = routed_v;
        }
      }
    } else {
      float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_S, GS_S, PPT_S, K_SIZE, N_SIZE>(
          xs + int(b_idx) * K_SIZE, w_s, s_s, b_s, out_row, lane, sh);
      for (int row = 0; row < 4; ++row) {
        const T shared_v = T(simd_sum(sh[row]));
        if (lane == 0) {
          shared_tg[row] = shared_v;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      // One lane a row (LANE_COMBINE): each row's slot-order sum and
      // shared combine are the same operations in the same order.
      if (sg != 0 || lane >= 4) {
        return;
      }
      const int row = int(lane);
      T acc = T(0.0f);
      for (int k = 0; k < TOPK; ++k) {
        const T product = T(float(routed_tg[k * 4 + row]) * float(pf_score[k]));
        acc = T(float(acc) + float(product));
      }
      const T weighted = pf_s * shared_tg[row];
      y[int(b_idx) * N_SIZE + out_row + row] = acc + weighted;
      return;
    }
    """
