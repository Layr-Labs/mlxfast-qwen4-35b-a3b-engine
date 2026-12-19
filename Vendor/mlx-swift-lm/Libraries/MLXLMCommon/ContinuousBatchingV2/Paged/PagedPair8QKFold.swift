// Paired 8-row verify SDPA (`cbv2_paged_verify_sdpa_pair8_pipe`) with q/k RMSNorm + RoPE folded
// in at exact `16,384 B` TGP (`q_tg` aliases `outputs[0]`, `krow` aliases `outputs[1]`; zero extra
// `qv[NQ][8]` GPRs, 0 B spill on `applegpu_g17s`). Eliminates the separate 8-row q/k launch when
// verified bit-exact at load time (`preCheckPair8QK`). Kill: `DARKBLOOM_QWEN4_PAIR8_QK_FOLD=0`.

extension PagedDirectVectorSDPA {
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
          static_assert(HALF == 8 * N_READS, "a rope partner sits 8 lanes up");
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
            T partner[N_READS];
            _Pragma("clang loop unroll(full)")
            for (int i2 = 0; i2 < N_READS; ++i2)
              partner[i2] = simd_shuffle_down(nrm[i2], ushort(HALF / N_READS));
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
                    const float x1 = static_cast<float>(nrm[i2]), x2 = static_cast<float>(partner[i2]);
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
                    const float x1 = static_cast<float>(nrm[i2]), x2 = static_cast<float>(partner[i2]);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            outputs[0][qi * BN + int(simd_gid)] = max_score[qi];
            outputs[0][(NQ + qi) * BN + int(simd_gid)] = sum_exp_score[qi];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fac_all[NQ], sum_all[NQ];
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = outputs[0][qi * BN + int(simd_lid)];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          fac_all[qi] = fac;
          sum_all[qi] = simd_sum(outputs[0][(NQ + qi) * BN + int(simd_lid)] * fac);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint xw = simd_lid * uint(BD) + (simd_gid ^ simd_lid);
        const uint xr = simd_gid * uint(BD) + (simd_gid ^ simd_lid);
        #pragma clang loop unroll(disable)
        for (int qi = 0; qi < NQ; ++qi) {
          const float fac = fac_all[qi];
          const float total_sum = sum_all[qi];
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 8; c0 += 4) {
            if (qi > 0 || c0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) outputs[b][xw] = o[qi][c0 + b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) {
              const float total = simd_sum(outputs[b][xr] * fac);
              acc = jl == (c0 + b) ? total : acc;
            }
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

    static let wideQKHeader = """
        #define ROT 64
        template <typename T>
        inline void paged_wide_qk_row(
            bool is_q, int l, int qh, int kv_head_idx, uint simd_lid,
            const device T* xq, const device T* xk,
            constant int64_t* xq_strides, constant int64_t* xk_strides,
            int off0, const device T* wq, const device T* wk,
            constant int64_t* wq_strides, constant int64_t* wk_strides,
            float eps0, float log_base0,
            thread T* r0, thread T* r1) {
          constexpr int D = 256, N_READS = 4, BLOCKS = D / (32 * N_READS), HALF = ROT / 2;
          const uint lane = simd_lid;
          const int64_t base = is_q
              ? int64_t(l) * xq_strides[1] + int64_t(qh) * xq_strides[2]
              : int64_t(l) * xk_strides[1] + int64_t(kv_head_idx) * xk_strides[2];
          const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
          const float pos_l = static_cast<float>(l + off0);
          float costheta[N_READS], sintheta[N_READS];
          _Pragma("clang loop unroll(full)")
          for (int i2 = 0; i2 < N_READS; ++i2) {
            const float dd = static_cast<float>(int(lane) * N_READS + i2) / static_cast<float>(HALF);
            const float theta = pos_l * metal::precise::exp2(-dd * log_base0);
            costheta[i2] = metal::fast::cos(theta);
            sintheta[i2] = metal::fast::sin(theta);
          }
          float values[BLOCKS * N_READS], wvs[BLOCKS * N_READS];
          _Pragma("clang loop unroll(full)")
          for (int blk = 0; blk < BLOCKS; ++blk)
            _Pragma("clang loop unroll(full)")
            for (int i2 = 0; i2 < N_READS; ++i2) {
              const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
              wvs[blk * N_READS + i2] = static_cast<float>(is_q ? wq[idx * wq_strides[0]] : wk[idx * wk_strides[0]]);
            }
          float total = 0.0f;
          {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            for (int blk = 0; blk < BLOCKS; ++blk)
              for (int i2 = 0; i2 < N_READS; ++i2) {
                const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
                const float v0 = static_cast<float>(is_q ? xq[base + idx * step] : xk[base + idx * step]);
                values[blk * N_READS + i2] = v0;
                total = (v0 * v0) + total;
              }
            total = 0.0f + total;
          }
          total = simd_sum(total);
          T nrm[BLOCKS * N_READS];
          {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            const float inv = metal::precise::rsqrt(total * (1.0f / float(D)) + eps0);
            for (int e = 0; e < BLOCKS * N_READS; ++e)
              nrm[e] = static_cast<T>((values[e] * inv) * (1.0f + wvs[e]));
          }
          _Pragma("clang loop unroll(full)")
          for (int i2 = 0; i2 < N_READS; ++i2) {
            const T partner = as_type<T>(simd_shuffle_down(as_type<ushort>(nrm[i2]), ushort(HALF / N_READS)));
            const float x1 = static_cast<float>(nrm[i2]), x2 = static_cast<float>(partner);
            const T rx1 = static_cast<T>(x1 * costheta[i2] - x2 * sintheta[i2]);
            const T rx2 = static_cast<T>(x1 * sintheta[i2] + x2 * costheta[i2]);
            const T up_rx2 = as_type<T>(simd_shuffle_up(as_type<ushort>(rx2), ushort(HALF / N_READS)));
            r0[i2] = lane < 8u ? rx1 : (lane < 16u ? up_rx2 : nrm[i2]);
            r1[i2] = nrm[N_READS + i2];
          }
        }
        """

    static func wideQKKernelSource(width: Int) -> String {
        let half = width / 2
        let marker = "float o[NQ][8], max_score[NQ], sum_exp_score[NQ];"
        guard let start = pair8QKKernelSource.range(of: marker) else { return "" }
        var tail = String(pair8QKKernelSource[start.lowerBound...])
        let kLoad = "_Pragma(\"clang loop unroll(full)\")\n  for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(krow[lt][d0 + j]);"
        let kWide = """
            T r0[4], r1[4];
            paged_wide_qk_row<T>(false, lt, 0, kv_head_idx, simd_lid, xq, xk, xq_strides, xk_strides, offsets[0], wq, wk, wq_strides, wk_strides, eps[0], log_base[0], r0, r1);
            const uint p0_lo = as_type<uint>(vec<T, 2>(r0[0], r0[1])), p0_hi = as_type<uint>(vec<T, 2>(r0[2], r0[3]));
            const uint p1_lo = as_type<uint>(vec<T, 2>(r1[0], r1[1])), p1_hi = as_type<uint>(vec<T, 2>(r1[2], r1[3]));
            const ushort sl0 = ushort((simd_lid & 15u) * 2u), sl1 = sl0 | 1u;
            const uint q00 = simd_shuffle(p0_lo, sl0), q01 = simd_shuffle(p0_hi, sl0);
            const uint q02 = simd_shuffle(p0_lo, sl1), q03 = simd_shuffle(p0_hi, sl1);
            const uint q10 = simd_shuffle(p1_lo, sl0), q11 = simd_shuffle(p1_hi, sl0);
            const uint q12 = simd_shuffle(p1_lo, sl1), q13 = simd_shuffle(p1_hi, sl1);
            const vec<T, 2> b0 = as_type<vec<T, 2>>(simd_lid < 16u ? q00 : q10);
            const vec<T, 2> b1 = as_type<vec<T, 2>>(simd_lid < 16u ? q01 : q11);
            const vec<T, 2> b2 = as_type<vec<T, 2>>(simd_lid < 16u ? q02 : q12);
            const vec<T, 2> b3 = as_type<vec<T, 2>>(simd_lid < 16u ? q03 : q13);
            buf[0] = float(b0[0]); buf[1] = float(b0[1]); buf[2] = float(b1[0]); buf[3] = float(b1[1]);
            buf[4] = float(b2[0]); buf[5] = float(b2[1]); buf[6] = float(b3[0]); buf[7] = float(b3[1]);
            """
        let stepEnd = "      paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);\n}"
        var edits: [(String, String, Int)] = [
            ("const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + 5;",
             "const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + \(half + 1);", 1),
            (kLoad, kWide, 1),
            ("q_pair_idx + (qi / HPT) * 4", "q_pair_idx + (qi / HPT) * \(half)", 2),
        ]
        if width == 64 {
            edits.append(("if (i < limit_b) {", "#pragma clang loop unroll(disable)\nfor (int _p2 = 0; _p2 < 2; ++_p2) {\n  if (i < limit_b) {", 1))
            edits.append((stepEnd, stepEnd + "\n  i += BN;\n}", 1))
        }
        for (from, to, count) in edits {
            guard tail.components(separatedBy: from).count == count + 1 else { return "" }
            tail = tail.replacingOccurrences(of: from, with: to)
        }
        return """
        constexpr int BN = 32, BD = 32, D = 256, S = 16, NQ = 2 * HPT, W = \(width), HALF_W = \(half);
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
        if (simd_gid < uint(NQ)) {
          const int sgp = int(simd_gid);
          const int l = q_pair_idx + (sgp / HPT) * HALF_W;
          const int qh = q_head_base + (sgp % HPT);
          T r0[4], r1[4];
          paged_wide_qk_row<T>(true, l, qh, kv_head_idx, simd_lid, xq, xk, xq_strides, xk_strides, offsets[0], wq, wk, wq_strides, wk_strides, eps[0], log_base[0], r0, r1);
          threadgroup float* qr = q_tg + sgp * D;
          _Pragma("clang loop unroll(full)")
          for (int i2 = 0; i2 < 4; ++i2) {
            const int d0i = int(simd_lid) * 4 + i2, d1i = 128 + d0i;
            qr[(d0i & 7) * 32 + (d0i >> 3)] = q_scale * static_cast<float>(r0[i2]);
            qr[(d1i & 7) * 32 + (d1i >> 3)] = q_scale * static_cast<float>(r1[i2]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q_pair_idx == 0 && q_head_base % GQA == 0) {
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          for (int ch = 0; ch < W; ch += 8) {
            if (ch > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_gid < 8u) {
              T r0[4], r1[4];
              paged_wide_qk_row<T>(false, ch + int(simd_gid), 0, kv_head_idx, simd_lid, xq, xk, xq_strides, xk_strides, offsets[0], wq, wk, wq_strides, wk_strides, eps[0], log_base[0], r0, r1);
              _Pragma("clang loop unroll(full)")
              for (int i2 = 0; i2 < 4; ++i2) {
                krow[simd_gid][int(simd_lid) * 4 + i2] = r0[i2];
                krow[simd_gid][128 + int(simd_lid) * 4 + i2] = r1[i2];
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int vidx = int(lin); vidx < 8 * 32; vidx += 1024) {
              const int vec_d = vidx & 31, row8 = vidx >> 5, wt = ch + row8;
              const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
              const size_t dst = (((size_t)wpage * KVH + size_t(kv_head_idx)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
              for (int e = 0; e < 8; ++e) segment[dst + size_t(e)] = krow[row8][vec_d * 8 + e];
              paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                  int64_t(kv_head_idx) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
            }
          }
          if (hg_idx == 0 && lin == 0u) {
            fence[0] = previous[0] + 1;
            const int off0 = offsets[0];
            next_offsets_a[0] = off0 + HALF_W;
            next_offsets_b[0] = off0 + W;
          }
        }
        \(tail)
        """
    }
}
