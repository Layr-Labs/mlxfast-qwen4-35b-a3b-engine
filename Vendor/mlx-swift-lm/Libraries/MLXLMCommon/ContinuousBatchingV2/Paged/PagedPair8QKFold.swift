// The paired 8-row verify SDPA with the q/k RMS norm and rope run first in the same launch. The queries
// use the first reduction buffer and the keys the second, so it needs no more threadgroup memory. The
// separate q/k launch stays unless this one matches it bit for bit at load (`preCheckPair8QK`).
// Kill: `DARKBLOOM_QWEN4_PAIR8_QK_FOLD=0`; the whole paired launch: `DARKBLOOM_QWEN4_QSA_PAIR8_SDPA=0`.

extension PagedDirectVectorSDPA {
    /// `pair8QKKernelSource` with each thread's eight columns of the four queries held in
    /// registers: the threadgroup copy is read once, after its barrier, not once per key.
    /// `type`: `float`, or `T` (exact for the 1/16 scale). Nil where the text is not as expected.
    static func pair8QKRegSource(_ type: String) -> String? {
        var text = pair8QKKernelSource
        for (old, new, count) in [
            (
                "float o[NQ][8], max_score[NQ], sum_exp_score[NQ];",
                "float o[NQ][8], max_score[NQ], sum_exp_score[NQ];\n\(type) qv[NQ][8];\n"
                    + "_Pragma(\"clang loop unroll(full)\") for (int qj = 0; qj < NQ * 8; ++qj)\n"
                    + "  qv[qj >> 3][qj & 7] = \(type)(q_tg[(qj >> 3) * D + (qj & 7) * 32 + int(simd_lid)]);", 1
            ),
            ("q_tg[qi * D + j * 32 + int(simd_lid)] * buf[j]", "float(qv[qi][j]) * buf[j]", 2),
        ] {
            guard text.components(separatedBy: old).count == count + 1 else { return nil }
            text = text.replacingOccurrences(of: old, with: new)
        }
        return text
    }

    static let pair8QKKernelSource = """
        constexpr int BN = 32, BD = 32, D = 256, S = 16, NQ = 2 * HPT;
        threadgroup float outputs[4][BN * BD];
        static_assert(NQ * D == BN * BD, "q_tg aliases outputs[0]");
        static_assert(8 * D * sizeof(T) <= BN * BD * sizeof(float), "krow aliases outputs[1]");
        threadgroup float* q_tg = &outputs[0][0];
        threadgroup T (*krow)[D] = reinterpret_cast<threadgroup T (*)[D]>(&outputs[1][0]);
        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int q_pair_idx = int(threadgroup_position_in_grid.y);
        const uint lin = thread_index_in_threadgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int pk = int(simd_gid) + 32 * int(simd_lid);
        const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
        const int frontier = meta[1], bound0 = meta[3];
        const size_t v_offset = size_t(vbase[0]);
        const int q_head_base = hg_idx * HPT, kv_head_idx = q_head_base / GQA;
        const int my_page = page_raw - bound0, d0 = int(simd_lid) * 8;
        const float q_scale = scale[0];
        {
          constexpr int N_READS = 4, BLOCKS = D / (32 * N_READS), HALF = ROT / 2;
          static_assert(HALF == 8 * N_READS, "the other half of a rope pair sits 8 lanes up");
          const int sgp = int(simd_gid);
          const bool is_q = sgp < NQ;
          if (is_q || sgp < NQ + 8) {
            const uint lane = simd_lid;
            const int l = is_q ? (q_pair_idx + (sgp / HPT) * 4) : sgp - NQ;
            const int64_t base = is_q
                ? int64_t(l) * xq_strides[1] + int64_t(q_head_base + (sgp % HPT)) * xq_strides[2]
                : int64_t(l) * xk_strides[1] + int64_t(kv_head_idx) * xk_strides[2];
            const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
            const float pos_l = static_cast<float>(l + int(offsets[0]));
            float costheta[N_READS], sintheta[N_READS];
            _Pragma("clang loop unroll(full)")
            for (int i2 = 0; i2 < N_READS; ++i2) {
              const int d = int(lane) * N_READS + i2;
              const float dd = static_cast<float>(d) / static_cast<float>(HALF);
              const float inv_freq = metal::precise::exp2(-dd * log_base[0]);
              const float theta = (1.0f * pos_l) * inv_freq;
              costheta[i2] = metal::fast::cos(theta);
              sintheta[i2] = metal::fast::sin(theta);
            }
            float values[BLOCKS * N_READS], wvs[BLOCKS * N_READS];
            _Pragma("clang loop unroll(full)")
            for (int blk = 0; blk < BLOCKS; ++blk) {
              _Pragma("clang loop unroll(full)")
              for (int i2 = 0; i2 < N_READS; ++i2) {
                const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
                wvs[blk * N_READS + i2] =
                    static_cast<float>(is_q ? wq[idx * wq_strides[0]] : wk[idx * wk_strides[0]]);
              }
            }
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i2 = 0; i2 < N_READS; ++i2) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
                  const float v0 = static_cast<float>(is_q ? xq[base + idx * step] : xk[base + idx * step]);
                  values[blk * N_READS + i2] = v0;
                  const float squared = v0 * v0;
                  total = squared + total;
                }
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            T nrm[BLOCKS * N_READS];
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int e = 0; e < BLOCKS * N_READS; ++e) {
                const float n = values[e] * inv;
                const float wscale = 1.0f + wvs[e];
                nrm[e] = static_cast<T>(n * wscale);
              }
            }
            T mate[N_READS];
            _Pragma("clang loop unroll(full)")
            for (int i2 = 0; i2 < N_READS; ++i2)
              mate[i2] = simd_shuffle_down(nrm[i2], ushort(HALF / N_READS));
            if (is_q) {
              threadgroup float* qr = q_tg + sgp * D;
              _Pragma("clang loop unroll(full)")
              for (int blk = 0; blk < BLOCKS; ++blk) {
                _Pragma("clang loop unroll(full)")
                for (int i2 = 0; i2 < N_READS; ++i2) {
                  const int d = blk * 32 * N_READS + int(lane) * N_READS + i2;
                  if (d >= ROT) {
                    qr[(d & 7) * 32 + (d >> 3)] = q_scale * static_cast<float>(nrm[blk * N_READS + i2]);
                  } else if (d < HALF) {
                    const float x1 = static_cast<float>(nrm[i2]), x2 = static_cast<float>(mate[i2]);
                    const float rx1 = x1 * costheta[i2] - x2 * sintheta[i2];
                    const float rx2 = x1 * sintheta[i2] + x2 * costheta[i2];
                    qr[(d & 7) * 32 + (d >> 3)] = q_scale * static_cast<float>(static_cast<T>(rx1));
                    const int d2 = d + HALF;
                    qr[(d2 & 7) * 32 + (d2 >> 3)] = q_scale * static_cast<float>(static_cast<T>(rx2));
                  }
                }
              }
            } else {
              threadgroup T* row = krow[sgp - NQ];
              _Pragma("clang loop unroll(full)")
              for (int blk = 0; blk < BLOCKS; ++blk) {
                _Pragma("clang loop unroll(full)")
                for (int i2 = 0; i2 < N_READS; ++i2) {
                  const int d = blk * 32 * N_READS + int(lane) * N_READS + i2;
                  if (d >= ROT) {
                    row[d] = nrm[blk * N_READS + i2];
                  } else if (d < HALF) {
                    const float x1 = static_cast<float>(nrm[i2]), x2 = static_cast<float>(mate[i2]);
                    const float rx1 = x1 * costheta[i2] - x2 * sintheta[i2];
                    const float rx2 = x1 * sintheta[i2] + x2 * costheta[i2];
                    row[d] = static_cast<T>(rx1);
                    row[d + HALF] = static_cast<T>(rx2);
                  }
                }
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q_pair_idx == 0 && q_head_base % GQA == 0) {
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          for (int vidx = int(lin); vidx < 8 * 32; vidx += 1024) {
            const int vec_d = vidx & 31, wt = vidx >> 5;
            const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
            const size_t dst = (((size_t)wpage * KVH + size_t(kv_head_idx)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
            for (int e = 0; e < 8; ++e) segment[dst + size_t(e)] = krow[wt][vec_d * 8 + e];
            paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                int64_t(kv_head_idx) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
          }
          if (hg_idx == 0 && lin == 0u) {
            fence[0] = previous[0] + 1;
            const int off0 = offsets[0];
            next_offsets_a[0] = off0 + 4;
            next_offsets_b[0] = off0 + 8;
          }
        }
        float o[NQ][8], max_score[NQ], sum_exp_score[NQ];
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) o[qi][j] = 0.0f;
          max_score[qi] = -metal::numeric_limits<float>::max();
          sum_exp_score[qi] = 0.0f;
        }
        const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
        const device T* vbase_p = kbase + v_offset;
        float buf[8];
        int i = int(simd_gid), it = 0;
        uint4 kp_cur = uint4(0), vp_cur = uint4(0);
        if (i < frontier) {
          const int lp0 = simd_shuffle(my_page, ushort(0));
          const size_t src0 = size_t(uint(lp0) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
          kp_cur = *((const device uint4*)(kbase + src0));
          vp_cur = *((const device uint4*)(vbase_p + src0));
        }
        for (; i < frontier; i += BN, ++it) {
          const int i_next = i + BN;
          const bool has_next = i_next < frontier;
          uint4 kp_next = uint4(0), vp_next = uint4(0);
          if (has_next) {
            const int lp_next = simd_shuffle(my_page, ushort(it + 1));
            const size_t src_next =
                size_t(uint(lp_next) * uint(KVH * S * D)) + size_t(uint(i_next & 15) * uint(D));
            kp_next = *((const device uint4*)(kbase + src_next));
            vp_next = *((const device uint4*)(vbase_p + src_next));
          }
          paged_direct_unpack8<T>(kp_cur, buf);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float s = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) s += q_tg[qi * D + j * 32 + int(simd_lid)] * buf[j];
            sc[qi] = simd_sum(s);
          }
          paged_direct_unpack8<T>(vp_cur, buf);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
          kp_cur = kp_next;
          vp_cur = vp_next;
        }
        const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + 5;
        if (i < limit_b) {
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          const int lt = i - frontier;
          const int64_t vb = int64_t(kv_head_idx) * v_s1 + int64_t(lt) * v_s2 + int64_t(d0) * v_s3;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(krow[lt][d0 + j]);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= HPT || i < limit_a) {
              float s = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) s += q_tg[qi * D + j * 32 + int(simd_lid)] * buf[j];
              sc[qi] = simd_sum(s);
            } else { sc[qi] = 0.0f; }
          }
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            if (qi >= HPT || i < limit_a)
              paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int out_d0 = int(simd_gid) * 8, jl = int(simd_lid & 7u);
        const int64_t g_s1 = gate_strides[1], g_s2 = gate_strides[2], g_s3 = gate_strides[3];
        T g_pre[NQ];
        if (simd_lid < 8u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
            g_pre[qi] = gate[int64_t(tok) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0 + jl) * g_s3];
          }
        }
        #if defined(CBV2_PAIR8_FOLD)
        // Only banks 0 and 1 hold the queries and keys. Bank 2 can take
        // statistics without fencing readers of those first two banks.
        constexpr uint STATS = 2;
        #else
        constexpr uint STATS = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #endif
        if (simd_lid == 0u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            outputs[STATS][qi * BN + int(simd_gid)] = max_score[qi];
            outputs[STATS][(NQ + qi) * BN + int(simd_gid)] = sum_exp_score[qi];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fac_all[NQ], sum_all[NQ];
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = outputs[STATS][qi * BN + int(simd_lid)];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          fac_all[qi] = fac;
          sum_all[qi] = simd_sum(outputs[STATS][(NQ + qi) * BN + int(simd_lid)] * fac);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #if defined(CBV2_PAIR8_FOLD) && CBV2_PAIR8_FOLD == 2
        const uint col = (simd_gid + simd_lid) & 31u;
        #else
        const uint col = simd_gid ^ simd_lid;
        #endif
        const uint xw = simd_lid * uint(BD) + col;
        const uint xr = simd_gid * uint(BD) + col;
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const float fac = fac_all[qi];
          const float total_sum = sum_all[qi];
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 8; c0 += 4) {
            #if defined(CBV2_PAIR8_FOLD)
            // Each thread overwrites the element it last read. The
            // transpose reverses direction on each four-channel chunk.
            const uint dst = c0 == 0 ? xw : xr;
            const uint src = c0 == 0 ? xr : xw;
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) outputs[b][dst] = o[qi][c0 + b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Each lane needs only component (lane mod 4). Follow the usual
            // XOR butterfly, sharing exchanges across the four reductions.
            const bool odd = (simd_lid & 1u) != 0u;
            const bool high = (simd_lid & 2u) != 0u;
            const float2 evens = float2(outputs[0][src], outputs[2][src]) * fac;
            const float2 odds = float2(outputs[1][src], outputs[3][src]) * fac;
            const float2 half_sums = (odd ? odds : evens)
              + simd_shuffle_xor(odd ? evens : odds, ushort(1));
            float val4 = (high ? half_sums.y : half_sums.x)
              + simd_shuffle_xor(high ? half_sums.x : half_sums.y, ushort(2));
            _Pragma("clang loop unroll(full)")
            for (int bit = 4; bit < 32; bit *= 2)
              val4 = val4 + simd_shuffle_xor(val4, ushort(bit));
            if ((jl & 4) == c0) acc = val4;
            #else
            if (qi > 0 || c0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) outputs[b][xw] = o[qi][c0 + b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) {
              const float total = simd_sum(outputs[b][xr] * fac);
              acc = jl == (c0 + b) ? total : acc;
            }
            #endif
          }
          const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
          float my_y = 0.0f;
          if (simd_lid < 8u) {
            const size_t o_base = (size_t(tok) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            PagedDirectSigmoid sig;
            const T y_val = static_cast<T>(val) * sig(g_pre[qi]);
            out[o_base + size_t(jl)] = y_val;
            my_y = static_cast<float>(y_val);
          }
          const float y1 = simd_shuffle(my_y, ushort(1));
          const float y2 = simd_shuffle(my_y, ushort(2));
          const float y3 = simd_shuffle(my_y, ushort(3));
          const float y4 = simd_shuffle(my_y, ushort(4));
          const float y5 = simd_shuffle(my_y, ushort(5));
          const float y6 = simd_shuffle(my_y, ushort(6));
          const float y7 = simd_shuffle(my_y, ushort(7));
          if (simd_lid == 0u) {
            float lane_sum = 0.0f;
            lane_sum += my_y; lane_sum += y1; lane_sum += y2; lane_sum += y3;
            lane_sum += y4; lane_sum += y5; lane_sum += y6; lane_sum += y7;
            out_sums[(size_t(tok) * size_t(HQ) + size_t(qh)) * (D / 8) + size_t(simd_gid)] = lane_sum;
          }
        }
        """
}
