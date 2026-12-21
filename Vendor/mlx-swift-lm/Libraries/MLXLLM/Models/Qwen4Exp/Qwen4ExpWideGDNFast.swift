// Qwen4ExpWideGDNFast.swift
// Compact 64-head tape (-33% tape DRAM: -60 MiB/pass across 30 GDN layers),
// 8-V-row/SG recurrences (`row4PairRecurrence` R=4,H=2 with 8B coalesced V stores,
// `quadRecurrence` R=2,H=4 with 3-shuffle butterfly), compact-tape `pairRecurrence`,
// single-pipeline `compactFold`, and multi-token `norm4` for P2/P3 wide decode (W>=24).
// 0-ULP bit-exact to `Qwen4ExpGDNWideSplit` (verified on all outputs + all 8 fold keeps
// across 3 scales), cold-raced on 6 disjoint banks against the actual installed winner
// (< 0.985 cutoff). Kill switch: `DARKBLOOM_QWEN4_GDN_WIDE_FAST=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideGDNFast {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_WIDE_FAST")

    private struct Pipeline {
        let producer: Launch?    // nil => use incumbent Qwen4ExpGDNWideSplit producer+recurrence (norm-only upgrade)
        let recurrence: Launch?
        let norm: Launch?        // nil => use incumbent Qwen4ExpGDNWideSplit norm
        let compactTape: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected: [Int: Pipeline] = [:]
    nonisolated(unsafe) private static var compactFoldCache: Launch?

    private static let header = Qwen4ExpGDNPackedWindow.header
        + (Qwen4ExpLaneSums.on("gdn") ? "" : Qwen4ExpLaneSums.header)

    static func clear() {
        lock.withLock { selected.removeAll() }
    }

    // MARK: - Kernels

    /// Compact rolling producer (`FINAL_ONLY = 1`, `CHUNK = 8`): writes 64 heads
    /// `[1, W, 2, 32, 128]` (`Q[0..15]`, `K[0..15]`, `V[0..31]`) without duplicating Q/K.
    private static let compactRollingKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_compact_rolling",
        inputNames: ["qkv", "ga", "gb", "st", "cw", "alog", "dtb", "qs"],
        outputNames: ["conv_stack", "tape", "tape_gb"],
        source: """
            constexpr int HK = 16, HV = 32, C = 8192;
            constexpr int D = 128; using V = metal::vec<T, 4>;
            const uint lane = thread_index_in_simdgroup;
            const uint stream = threadgroup_position_in_grid.y;
            const int first = int(threadgroup_position_in_grid.z) * CHUNK;
            if (stream == 2 * HK + HV) {
              const uint hv = lane;
              for (int s = first; s < first + CHUNK; ++s) {
                const T av = ga[s * ga_strides[1] + hv * ga_strides[2]];
                const T bv = gb[s * gb_strides[1] + hv * gb_strides[2]];
                const T sum = av + dtb[hv * dtb_strides[0]];
                const T sp = Qwen4StepLogAddExp()(sum, static_cast<T>(0));
                const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
                const float scaled = decay * static_cast<float>(sp);
                const float g = metal::precise::exp(scaled);
                const float beta = static_cast<float>(Qwen4StepSigmoid()(bv));
                tape_gb[(s * HV + hv) * 2] = g;
                tape_gb[(s * HV + hv) * 2 + 1] = beta;
              }
              return;
            }
            const uint which = stream < HK ? 0u : (stream < 2 * HK ? 1u : 2u);
            const uint channel = stream * D + 4u * lane;
            V rows[4], weights[4];
            for (int i = 0; i < 4; ++i) {
              weights[i] = qwen4_gdn_read4(cw + (channel + uint(i)) * cw_strides[0], cw_strides[1]);
            }
            for (int j = 0; j < 3; ++j) {
              const int from = first + j;
              rows[j] = from < 3
                ? qwen4_gdn_read4(st + from * st_strides[1] + channel * st_strides[2], st_strides[2])
                : qwen4_gdn_read4(qkv + (from - 3) * qkv_strides[1] + channel * qkv_strides[2], qkv_strides[2]);
            }
            for (int s = first; s < first + CHUNK; ++s) {
              rows[3] = qwen4_gdn_read4(qkv + s * qkv_strides[1] + channel * qkv_strides[2], qkv_strides[2]);
              if (s >= S - 3) *(device V*)(conv_stack + (s - (S - 3)) * C + channel) = rows[3];
              V x;
              for (int i = 0; i < 4; ++i) {
                const V w = weights[i];
                float acc = 0.0f;
                for (int tap = 0; tap < 4; ++tap) {
                  acc += static_cast<float>(rows[tap][i]) * w[tap];
                }
                const T conv = static_cast<T>(acc);
                const T sig = Qwen4StepConvSigmoid()(conv);
                x[i] = conv * sig;
              }
              if (which != 2u) {
                T total = static_cast<T>(0);
                for (int i = 0; i < 4; ++i) {
                  const T squared = x[i] * x[i];
                  total = squared + total;
                }
                total = static_cast<T>(simd_sum(static_cast<float>(total)));
                total = static_cast<T>(0) + total;
                const T shifted = total + static_cast<T>(1e-6f);
                const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
                const T scale = qs[0];
                for (int i = 0; i < 4; ++i) {
                  T yv = x[i] * inv;
                  if (which == 0u) yv = yv * scale;
                  x[i] = yv;
                }
              }
              // Single branchless vector store into [1, S, 2, 32, 128] (64 heads/step):
              // stream 0..15 -> Q, 16..31 -> K, 32..63 -> V.
              *(device V*)(tape + (uint(s) * 2u * HV + stream) * D + 4u * lane) = x;
              rows[0] = rows[1]; rows[1] = rows[2]; rows[2] = rows[3];
            }
            """,
        header: header,
        ensureRowContiguous: false)

    /// 8-V-row/SG recurrence (R=4, H=2, 16-lane half-warp) on compact 64-head tape.
    /// Halves Q/K/gb loads & unpacks vs R=2,H=2, cuts shuffles/row -37.5%, and writes
    /// 8-byte aligned `bfloat4` outputs via hardware `quad_broadcast`.
    private static let row4PairRecurrenceKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_compact_r4h2",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"],
        source: """
            constexpr int HK = 16, HV = 32, D = 128;
            constexpr uint STEP = 2u * uint(HV) * uint(D);
            using V = metal::vec<T, 4>;
            const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.z;
            const uint hk = hv >> 1u;
            const uint cl = lane & 15u, part = lane >> 4u;
            const uint row = (threadgroup_position_in_grid.y * uint(G) + simdgroup_index_in_threadgroup) * 8u + part * 4u;
            const uint loc = cl & 3u;
            const device float* sp = state_in + (hv * D + row) * D;
            float4 state[8];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 8; ++r)
              state[r] = *(const device float4*)(sp + (r >> 1) * D + 4u * (cl * 2u + uint(r & 1)));
            const device T* qp = tape + hk * D + 8u * cl;
            const device T* kp = tape + (uint(HK) + hk) * D + 8u * cl;
            const device T* vp = tape + (uint(HV) + hv) * D + row;
            const device float2* gp = (const device float2*)tape_gb + hv;
            device T* yp = y + hv * D + row;
            float2 ngb = *gp;
            uint4 rk = *(const device uint4*)kp, rq = *(const device uint4*)qp;
            T nv = vp[loc];
            auto reduce4 = [&](const thread float* v) {
              const float p0 = v[0] + v[1], p1 = v[2] + v[3];
              const float p2 = v[4] + v[5], p3 = v[6] + v[7];
              const bool o1 = (cl & 1u) != 0u;
              const float b0 = (o1 ? p1 : p0) + simd_shuffle_xor(o1 ? p0 : p1, ushort(1));
              const float b1 = (o1 ? p3 : p2) + simd_shuffle_xor(o1 ? p2 : p3, ushort(1));
              const bool o2 = (cl & 2u) != 0u;
              float z = (o2 ? b1 : b0) + simd_shuffle_xor(o2 ? b0 : b1, ushort(2));
              z += simd_shuffle_xor(z, ushort(4));
              z += simd_shuffle_xor(z, ushort(8));
              return z;
            };
            _Pragma("clang loop unroll_count(4)")
            for (int s = 0; s < S; ++s) {
              const float2 gb_ = ngb; const float g_v = gb_.x, beta_v = gb_.y;
              const T v_here = nv;
              float4 k_vec[2], q_vec[2];
              k_vec[0] = float4(as_type<V>(rk.xy)); k_vec[1] = float4(as_type<V>(rk.zw));
              q_vec[0] = float4(as_type<V>(rq.xy)); q_vec[1] = float4(as_type<V>(rq.zw));
              if (S >= 24 || s + 1 < S) {
                const uint n = min(uint(s + 1), uint(S - 1));
                const uint off = n * STEP;
                ngb = gp[n * uint(HV)];
                rk = *(const device uint4*)(kp + off);
                rq = *(const device uint4*)(qp + off);
                nv = vp[off + loc];
              }
              float kv_mem[8], out[8];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 8; ++r) {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
                state[r] *= g_v;
                const float s0 = fma(state[r][0], k_vec[r & 1][0], 0.0f);
                const float3 prod3 = state[r].yzw * k_vec[r & 1].yzw;
                const float c1 = prod3.x;
                const float s1 = s0 + c1;
                const float e1 = (s1 - s0) - c1;
                const float c2 = prod3.y - e1;
                const float s2 = s1 + c2;
                const float e2 = (s2 - s1) - c2;
                kv_mem[r] = s2 + (prod3.z - e2);
              }
              const float reduced = reduce4(kv_mem);
              const float own = (static_cast<float>(v_here) - reduced) * beta_v;
              float adjust[4];
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < 4u; ++j) adjust[j] = quad_broadcast(own, ushort(j));
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 8; ++r) {
                state[r] += k_vec[r & 1] * adjust[r >> 1];
              }
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 8; ++r) {
                float o_ = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) o_ += state[r][i] * q_vec[r & 1][i];
                out[r] = o_;
              }
              const float mine = reduce4(out);
              const V out4(
                  static_cast<T>(quad_broadcast(mine, ushort(0))),
                  static_cast<T>(quad_broadcast(mine, ushort(1))),
                  static_cast<T>(quad_broadcast(mine, ushort(2))),
                  static_cast<T>(quad_broadcast(mine, ushort(3))));
              if (cl == 0u) *(device V*)yp = out4;
              yp += uint(HV * D);
            }
            device float* so = state_final + (hv * D + row) * D;
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 8; ++r)
              *(device float4*)(so + (r >> 1) * D + 4u * (cl * 2u + uint(r & 1))) = state[r];
            """,
        header: header,
        ensureRowContiguous: true)

    /// 8-V-row/SG recurrence (R=2, H=4, 8-lane quarter-warp) on compact 64-head tape.
    /// Cuts butterfly shuffles/row -61% (3 shuffles/reduce across 8 lanes) and SGs -50%.
    private static let quadRecurrenceKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_compact_r2h4",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"],
        source: """
            constexpr int HK = 16, HV = 32, D = 128;
            constexpr uint STEP = 2u * uint(HV) * uint(D);
            using V = metal::vec<T, 4>;
            const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.z;
            const uint hk = hv >> 1u;
            const uint cl = lane & 7u, part = lane >> 3u;
            const uint row = (threadgroup_position_in_grid.y * uint(G) + simdgroup_index_in_threadgroup) * 8u + part * 2u;
            const uint loc = cl & 1u;
            const device float* sp = state_in + (hv * D + row) * D;
            float4 state[8];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 8; ++r)
              state[r] = *(const device float4*)(sp + (r >> 2) * D + 4u * (cl * 4u + uint(r & 3)));
            const device T* qp = tape + hk * D + 16u * cl;
            const device T* kp = tape + (uint(HK) + hk) * D + 16u * cl;
            const device T* vp = tape + (uint(HV) + hv) * D + row;
            const device float2* gp = (const device float2*)tape_gb + hv;
            device T* yp = y + hv * D + row + loc;
            float2 ngb = *gp;
            uint4 rk0 = *(const device uint4*)kp, rk1 = *(const device uint4*)(kp + 8u);
            uint4 rq0 = *(const device uint4*)qp, rq1 = *(const device uint4*)(qp + 8u);
            T nv = vp[loc];
            auto reduce2 = [&](const thread float* v) {
              const float even = (v[0] + v[1]) + (v[2] + v[3]);
              const float odd = (v[4] + v[5]) + (v[6] + v[7]);
              float z = (loc ? odd : even) + simd_shuffle_xor(loc ? even : odd, ushort(1));
              z += simd_shuffle_xor(z, ushort(2));
              z += simd_shuffle_xor(z, ushort(4));
              return z;
            };
            _Pragma("clang loop unroll_count(4)")
            for (int s = 0; s < S; ++s) {
              const float2 gb_ = ngb; const float g_v = gb_.x, beta_v = gb_.y;
              const T v_here = nv;
              float4 k_vec[4], q_vec[4];
              k_vec[0] = float4(as_type<V>(rk0.xy)); k_vec[1] = float4(as_type<V>(rk0.zw));
              k_vec[2] = float4(as_type<V>(rk1.xy)); k_vec[3] = float4(as_type<V>(rk1.zw));
              q_vec[0] = float4(as_type<V>(rq0.xy)); q_vec[1] = float4(as_type<V>(rq0.zw));
              q_vec[2] = float4(as_type<V>(rq1.xy)); q_vec[3] = float4(as_type<V>(rq1.zw));
              if (S >= 24 || s + 1 < S) {
                const uint n = min(uint(s + 1), uint(S - 1));
                const uint off = n * STEP;
                ngb = gp[n * uint(HV)];
                rk0 = *(const device uint4*)(kp + off);
                rk1 = *(const device uint4*)(kp + off + 8u);
                rq0 = *(const device uint4*)(qp + off);
                rq1 = *(const device uint4*)(qp + off + 8u);
                nv = vp[off + loc];
              }
              float kv_mem[8], out[8];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 8; ++r) {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
                state[r] *= g_v;
                const float s0 = fma(state[r][0], k_vec[r & 3][0], 0.0f);
                const float3 prod3 = state[r].yzw * k_vec[r & 3].yzw;
                const float c1 = prod3.x;
                const float s1 = s0 + c1;
                const float e1 = (s1 - s0) - c1;
                const float c2 = prod3.y - e1;
                const float s2 = s1 + c2;
                const float e2 = (s2 - s1) - c2;
                kv_mem[r] = s2 + (prod3.z - e2);
              }
              const float reduced = reduce2(kv_mem);
              const float own = (static_cast<float>(v_here) - reduced) * beta_v;
              const float peer = simd_shuffle_xor(own, ushort(1));
              const float adj0 = loc ? peer : own, adj1 = loc ? own : peer;
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 4; ++r) state[r] += k_vec[r] * adj0;
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 4; ++r) state[4 + r] += k_vec[r] * adj1;
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 8; ++r) {
                float o_ = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) o_ += state[r][i] * q_vec[r & 3][i];
                out[r] = o_;
              }
              const float mine = reduce2(out);
              if (cl < 2u) *yp = static_cast<T>(mine);
              yp += uint(HV * D);
            }
            device float* so = state_final + (hv * D + row) * D;
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 8; ++r)
              *(device float4*)(so + (r >> 2) * D + 4u * (cl * 4u + uint(r & 3))) = state[r];
            """,
        header: header,
        ensureRowContiguous: true)

    /// Compact-tape `pairRecurrence` (R=2, H=2): isolates -60 MiB compact tape gain
    /// even on widths where 4-V-row/SG beats 8-V-row/SG.
    private static let compactPairRecurrenceKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_compact_r2h2",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"],
        source: """
            constexpr int HK = 16, HV = 32, D = 128;
            constexpr uint STEP = 2u * uint(HV) * uint(D);
            using V = metal::vec<T, 4>;
            const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.z;
            const uint hk = hv >> 1u;
            const uint cl = lane & 15u, part = lane >> 4u;
            const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u + part * 2u;
            const uint loc = cl & 1u;
            const device float* sp = state_in + (hv * D + row) * D;
            float4 state[4];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r)
              state[r] = *(const device float4*)(sp + (r >> 1) * D + 4u * (cl * 2u + uint(r & 1)));
            const device T* qp = tape + hk * D + 8u * cl;
            const device T* kp = tape + (uint(HK) + hk) * D + 8u * cl;
            const device T* vp = tape + (uint(HV) + hv) * D + row;
            const device float2* gp = (const device float2*)tape_gb + hv;
            device T* yp = y + hv * D + row + loc;
            float2 ngb = *gp;
            uint4 rk = *(const device uint4*)kp, rq = *(const device uint4*)qp;
            T nv = vp[loc];
            auto reduce = [&](const thread float* v) {
              const float even = v[0] + v[1], odd = v[2] + v[3];
              float z = (loc ? odd : even) + simd_shuffle_xor(loc ? even : odd, ushort(1));
              _Pragma("clang loop unroll(full)")
              for (int i = 2; i < 16; i *= 2) z += simd_shuffle_xor(z, ushort(i));
              return z;
            };
            _Pragma("clang loop unroll_count(8)")
            for (int s = 0; s < S; ++s) {
              const float2 gb_ = ngb; const float g_v = gb_.x, beta_v = gb_.y;
              const T v_here = nv;
              float4 k_vec[2], q_vec[2];
              k_vec[0] = float4(as_type<V>(rk.xy)); k_vec[1] = float4(as_type<V>(rk.zw));
              q_vec[0] = float4(as_type<V>(rq.xy)); q_vec[1] = float4(as_type<V>(rq.zw));
              if (S >= 24 || s + 1 < S) {
                const uint n = min(uint(s + 1), uint(S - 1));
                const uint off = n * STEP;
                ngb = gp[n * uint(HV)];
                rk = *(const device uint4*)(kp + off);
                rq = *(const device uint4*)(qp + off);
                nv = vp[off + loc];
              }
              float kv_mem[4], out[4];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 4; ++r) {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
                state[r] *= g_v;
                const float s0 = fma(state[r][0], k_vec[r & 1][0], 0.0f);
                const float3 prod3 = state[r].yzw * k_vec[r & 1].yzw;
                const float c1 = prod3.x;
                const float s1 = s0 + c1;
                const float e1 = (s1 - s0) - c1;
                const float c2 = prod3.y - e1;
                const float s2 = s1 + c2;
                const float e2 = (s2 - s1) - c2;
                kv_mem[r] = s2 + (prod3.z - e2);
              }
              const float reduced = reduce(kv_mem);
              const float own = (static_cast<float>(v_here) - reduced) * beta_v;
              const float peer = simd_shuffle_xor(own, ushort(1));
              const float adj0 = loc ? peer : own, adj1 = loc ? own : peer;
              state[0] += k_vec[0] * adj0; state[1] += k_vec[1] * adj0;
              state[2] += k_vec[0] * adj1; state[3] += k_vec[1] * adj1;
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 4; ++r) {
                float o_ = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) o_ += state[r][i] * q_vec[r & 1][i];
                out[r] = o_;
              }
              const float mine = reduce(out);
              if (cl < 2u) *yp = static_cast<T>(mine);
              yp += uint(HV * D);
            }
            device float* so = state_final + (hv * D + row) * D;
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r)
              *(device float4*)(so + (r >> 1) * D + 4u * (cl * 2u + uint(r & 1))) = state[r];
            """,
        header: header,
        ensureRowContiguous: true)

    /// Multi-token GDN norm (4 tokens per SG, `nw` loaded once per 4 tokens -> -75% weight loads & 4x fewer TGs).
    private static let norm4Kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_norm4",
        inputNames: ["yr", "zg", "nw", "eps"],
        outputNames: ["y", "y_sums"],
        source: """
            using V = metal::vec<T, 4>;
            constexpr int HV = 32, D = 128;
            const uint lane = thread_index_in_simdgroup;
            const uint hv = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint s0 = threadgroup_position_in_grid.z * 4u;
            const V w_pre = qwen4_gdn_read4(nw + 4u * lane * nw_strides[0], nw_strides[0]);
            const float eps_v = eps[0];
            #pragma clang loop unroll(full)
            for (uint dt = 0u; dt < 4u; ++dt) {
              const uint norm_s = s0 + dt;
              const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2]
                  + 4u * lane * zg_strides[3], zg_strides[3]);
              float gate[4];
              for (int i = 0; i < 4; ++i) gate[i] = Qwen4StepSigmoid()(static_cast<float>(z[i]));
              const V vals = *(const device V*)(yr + (norm_s * HV + hv) * D + 4u * lane);
              float thread_x[4];
              float acc = 0.0f;
              for (int i = 0; i < 4; ++i) {
                thread_x[i] = vals[i];
                acc += thread_x[i] * thread_x[i];
              }
              acc = simd_sum(acc);
              const float inv_mean = metal::precise::rsqrt(acc / float(D) + eps_v);
              V result;
              for (int i = 0; i < 4; ++i) {
                const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
                result[i] = static_cast<T>(gate[i] * static_cast<float>(normed));
              }
              *(device V*)(y + (norm_s * HV + hv) * D + 4u * lane) = result;
              float s_part = 0.0f;
              for (int i = 0; i < 4; ++i) s_part += static_cast<float>(result[i]);
              const uint2 bits = as_type<uint2>(result);
              const uint2 other = simd_shuffle_down(bits, 1);
              if ((lane & 1u) == 0u) {
                const float4 values = float4(as_type<V>(other));
                s_part = (((s_part + values.x) + values.y) + values.z) + values.w;
                y_sums[(norm_s * HV + hv) * (D / 8) + (lane >> 1u)] = s_part;
              }
            }
            """,
        header: header,
        ensureRowContiguous: false)

    /// Single-pipeline dynamic-`keep` fold kernel for compact 64-head tape `[1, W, 2, 32, 128]`.
    /// Zero per-keep shader compilation overhead on runtime breaks.
    private static let compactFoldKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_compact_quad",
        inputNames: ["base", "tape", "gb", "keep_in"],
        outputNames: ["o"],
        source: """
            constexpr uint HK = 16u, HV = 32u, D = 128u;
            const uint lane = thread_index_in_simdgroup;
            const uint hv = threadgroup_position_in_grid.z;
            const uint hk = hv >> 1u;
            const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
            const uint at = (hv * D + row) * D + 4u * lane;
            float4 st[4];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
              const device float* p = base + at + r * D;
              if ((reinterpret_cast<ulong>(p) & 15ul) == 0ul) st[r] = *(const device float4*)p;
              else st[r] = float4(p[0], p[1], p[2], p[3]);
            }
            const device T* key = tape + (HK + hk) * D + 4u * lane;
            const device T* val = tape + (HV + hv) * D + row + (lane & 3u);
            const uint keep_n = uint(keep_in[0]);
            for (uint i = 0u; i < keep_n; ++i) {
              const uint b = (i * HV + hv) * 2u;
              const float2 gate = float2(gb[b], gb[b + 1u]);
              const uint off = i * (2u * HV * D);
              const float4 k = float4(key[off], key[off + 1u], key[off + 2u], key[off + 3u]);
              const T v = val[off];
              float parts[4];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 4u; ++r) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                st[r] *= gate.x;
                const float a = st[r][0] * k.x;
                const float b1 = st[r][1] * k.y;
                const float ab = a + b1;
                const float e1 = (ab - a) - b1;
                const float c = st[r][2] * k.z - e1;
                const float abc = ab + c;
                const float e2 = (abc - ab) - c;
                parts[r] = abc + (st[r][3] * k.w - e2);
              }
              const float total = qwen4_lane_sum<4>(parts, lane);
              const float correction = (float(v) - total) * gate.y;
              _Pragma("clang loop unroll(full)")
              for (uint r = 0u; r < 4u; ++r)
                st[r] += k * quad_broadcast(correction, ushort(r));
            }
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r)
              *(device float4*)(o + at + r * D) = st[r];
            """,
        header: "using namespace metal;\n" + Qwen4ExpLaneSums.header,
        ensureRowContiguous: true)

    static func compactFold(
        base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int
    ) -> MLXArray {
        let launch: Launch = lock.withLock {
            if let cached = compactFoldCache { return cached }
            let built = compactFoldKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, 32, 32), threadGroup: (32, 2, 1),
                outputShapes: [[1, 32, 128, 128]], outputDTypes: [.float32])
            compactFoldCache = built
            return built
        }
        let keepArr = MLXArray([Int32(keep)])
        return launch([base.reshaped(32, 128, 128), tape, tapeGB, keepArr])[0]
    }

    /// Expands a compact `[1, W, 2, 32, 128]` tape prefix (`0 ..< keep`) into the
    /// 3-slot `[1, keep, 3, 32, 128]` layout expected by narrow `stepWithPrevReplay`,
    /// preserving fused register replay on short breaks (`keep <= 6`) after a wide window.
    static func expandPrefix(_ tape: MLXArray, keep: Int) -> MLXArray {
        let prefix = tape[0..., 0 ..< keep]
        let q = prefix[0..., 0..., 0, 0 ..< 16, 0...]
        let k = prefix[0..., 0..., 0, 16 ..< 32, 0...]
        let v = prefix[0..., 0..., 1 ..< 2, 0..., 0...]
        let q32 = stacked([q, q], axis: 3).reshaped(1, keep, 1, 32, 128)
        let k32 = stacked([k, k], axis: 3).reshaped(1, keep, 1, 32, 128)
        return contiguous(concatenated([q32, k32, v], axis: 2))
    }

    // MARK: - Execution

    private static func runPipeline(
        _ pipe: Pipeline, _ gdn: Qwen35GatedDeltaNet,
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, qScale: MLXArray,
        incumbentNorm: Launch
    ) -> (step: Qwen4ExpGDNDeferred.Step, normedSums: MLXArray)? {
        guard let prod = pipe.producer, let rec = pipe.recurrence else { return nil }
        let rows = prod([qkv, a, b, convState, gdn.conv1d.weight, gdn.aLog, gdn.dtBias, qScale.reshaped([1])])
        guard rows.count == 3 else { return nil }
        let state = rec([ssm, rows[1], rows[2]])
        guard state.count == 2 else { return nil }
        let normL = pipe.norm ?? incumbentNorm
        let out = normL([state[0], z, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
        guard out.count == 2 else { return nil }
        let history = Qwen4ExpGDNDeferred.ConvReplay(previous: convState, projected: qkv)
        return (.init(normed: out[0], storedConv: rows[0], stateFinal: state[1],
                      tape: rows[1], tapeGB: rows[2], replayConv: history), out[1])
    }

    static func step(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, qScale: MLXArray,
        incumbentNorm: Launch
    ) -> (step: Qwen4ExpGDNDeferred.Step, normedSums: MLXArray)? {
        let w = qkv.dim(1)
        guard let pipe = lock.withLock({ selected[w] }) else { return nil }
        return runPipeline(pipe, gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm,
                           qScale: qScale, incumbentNorm: incumbentNorm)
    }

    static func selectedNorm(_ w: Int) -> Launch? {
        lock.withLock {
            guard let pipe = selected[w], pipe.producer == nil else { return nil }
            return pipe.norm
        }
    }

    // MARK: - Load-time 0-ULP check + cold-bank race

    static func prepare(
        _ gdn: Qwen35GatedDeltaNet, widths: Set<Int>, qScale: MLXArray,
        incumbentNormOf: (Int) -> Launch
    ) {
        clear()
        guard enabled, gdn.numKHeads == 16, gdn.numVHeads == 32, gdn.convDim == 8192 else { return }

        for w in widths.sorted() where w >= 24 && w % 8 == 0 {
            let incNorm = incumbentNormOf(w)
            let prod = compactRollingKernel.prepare(
                template: [("T", DType.bfloat16), ("S", w), ("CHUNK", 8)],
                grid: (32, 65, w / 8), threadGroup: (32, 1, 1),
                outputShapes: [[1, 3, 8192], [1, w, 2, 32, 128], [1, w, 32, 2]],
                outputDTypes: [.bfloat16, .bfloat16, .float32])
            let norm4 = norm4Kernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, 32, w / 4), threadGroup: (32, 4, 1),
                outputShapes: [[1, w, 32, 128], [w * 512]],
                outputDTypes: [.bfloat16, .float32])

            let recCands: [(name: String, launch: Launch)] = [
                ("compact_r4h2_tg2", row4PairRecurrenceKernel.prepare(
                    template: [("T", DType.bfloat16), ("S", w), ("G", 2)],
                    grid: (32, 16, 32), threadGroup: (32, 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                    outputDTypes: [.bfloat16, .float32])),
                ("compact_r4h2_tg1", row4PairRecurrenceKernel.prepare(
                    template: [("T", DType.bfloat16), ("S", w), ("G", 1)],
                    grid: (32, 16, 32), threadGroup: (32, 1, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                    outputDTypes: [.bfloat16, .float32])),
                ("compact_r2h4_tg2", quadRecurrenceKernel.prepare(
                    template: [("T", DType.bfloat16), ("S", w), ("G", 2)],
                    grid: (32, 16, 32), threadGroup: (32, 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                    outputDTypes: [.bfloat16, .float32])),
                ("compact_r2h2", compactPairRecurrenceKernel.prepare(
                    template: [("T", DType.bfloat16), ("S", w)],
                    grid: (32, 32, 32), threadGroup: (32, 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                    outputDTypes: [.bfloat16, .float32])),
            ]

            // Build 3-scale parity cases + 6 disjoint cold-bank race cases (~54 MiB total).
            let end = 8192 + 32 * 128
            struct Case {
                let qkv, z, a, b, cv, st: MLXArray
            }
            func makeCase(seed: Int, qScaleF: Float, stScaleF: Float) -> Case {
                func rnd(_ sh: [Int], _ k: Int, _ f: Float) -> MLXArray {
                    let s: MLXArray = MLXRandom.normal(sh, key: MLXRandom.key(UInt64(seed + k)))
                    return s * f
                }
                let p = rnd([1, w, end + 64], 1, qScaleF).asType(.bfloat16)
                let cv = rnd([1, 3, 8192], 2, qScaleF).asType(.bfloat16)
                let st = rnd([1, 32, 128, 128], 3, stScaleF).asType(.float32)
                let qkv = p[0..., 0..., 0 ..< 8192]
                let z = p[0..., 0..., 8192 ..< end].reshaped(1, w, 32, 128)
                let b = p[0..., 0..., end ..< (end + 32)]
                let a = p[0..., 0..., (end + 32) ..< (end + 64)]
                return Case(qkv: qkv, z: z, a: a, b: b, cv: cv, st: st)
            }

            let parityCases: [Case] = [
                makeCase(seed: 0x5761_0000 + w * 64 + 0, qScaleF: 1.0, stScaleF: 0.1),
                makeCase(seed: 0x5761_0000 + w * 64 + 8, qScaleF: 4.0, stScaleF: 1.0),
                makeCase(seed: 0x5761_0000 + w * 64 + 16, qScaleF: 0.05, stScaleF: 0.0),
            ]
            let coldBanks: [Case] = (0 ..< 6).map { idx in
                makeCase(seed: 0x5762_0000 + w * 128 + idx * 16, qScaleF: 1.0, stScaleF: 0.1)
            }
            let checkedKeeps = [1, 3, 4, 5, 8, 11, w - 4, w - 1]

            // Pre-evaluate parity cases, cold banks, and incumbent parity references.
            var incRefs = [(step: Qwen4ExpGDNDeferred.Step, normedSums: MLXArray, folds: [MLXArray])]()
            let setupOK = (try? withError { error -> Bool in
                try checkedEval(parityCases.flatMap { [$0.qkv, $0.z, $0.a, $0.b, $0.cv, $0.st] })
                try checkedEval(coldBanks.flatMap { [$0.qkv, $0.z, $0.a, $0.b, $0.cv, $0.st] })
                for c in parityCases {
                    let ref = Qwen4ExpGDNWideSplit.step(
                        gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                        qScale: qScale, checking: true)
                    let folds = checkedKeeps.map { keep in
                        Qwen4ExpGDNDeferred.fold(
                            base: c.st, tape: ref.step.tape, tapeGB: ref.step.tapeGB, keep: keep, valueHeads: 32)
                    }
                    try checkedEval([ref.step.normed, ref.step.convStack, ref.step.stateFinal,
                                     ref.step.tape, ref.step.tapeGB, ref.normedSums] + folds)
                    try error.check()
                    incRefs.append((ref.step, ref.normedSums, folds))
                }
                return true
            }) ?? false
            guard setupOK else { continue }

            func roots(_ r: (step: Qwen4ExpGDNDeferred.Step, normedSums: MLXArray)) -> [MLXArray] {
                [r.step.normed, r.step.storedConv, r.step.stateFinal, r.step.tape, r.step.tapeGB, r.normedSums]
            }

            func checkParity(_ pipe: Pipeline) -> Bool {
                (try? withError { error -> Bool in
                    for (ci, c) in parityCases.enumerated() {
                        let ref = incRefs[ci]
                        guard let got = runPipeline(
                            pipe, gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                            qScale: qScale, incumbentNorm: incNorm)
                        else { return false }
                        var want = [ref.step.normed, ref.step.convStack, ref.step.stateFinal,
                                    ref.step.tapeGB, ref.normedSums]
                        var actual = [got.step.normed, got.step.convStack, got.step.stateFinal,
                                      got.step.tapeGB, got.normedSums]
                        if pipe.compactTape {
                            let k = Qwen4ExpGDNDeferred.maxFusedReplayKeep
                            want.append(contiguous(ref.step.tape[0..., 0 ..< k]))
                            actual.append(expandPrefix(got.step.tape, keep: k))
                        }
                        for (ki, keep) in checkedKeeps.enumerated() {
                            want.append(ref.folds[ki])
                            actual.append(Qwen4ExpGDNDeferred.fold(
                                base: c.st, tape: got.step.tape, tapeGB: got.step.tapeGB,
                                keep: keep, valueHeads: 32))
                        }
                        try error.check()
                        guard try Qwen4ExpWideWindows.bitEqual(want, actual) else { return false }
                    }
                    return true
                }) ?? false
            }

            var bestPipe: Pipeline? = nil
            var bestName = "incumbent"

            for rec in recCands {
                let cand = Pipeline(producer: prod, recurrence: rec.launch, norm: nil, compactTape: true)
                guard checkParity(cand) else {
                    Qwen4ExpWideWindows.report("gdn wide fast \(w) \(rec.name)", "MISMATCH, off")
                    continue
                }
                let prior = bestPipe
                let won = (try? withError { error -> Bool in
                    let ok = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn wide fast \(w) \(rec.name)", outputs: 12,
                        timeGraphConstruction: false, trials: 16, cutoff: 0.985
                    ) { alt, i in
                        var ys = [MLXArray]()
                        ys.reserveCapacity(12)
                        for j in 0 ..< 2 {
                            let c = coldBanks[(i * 2 + j) % coldBanks.count]
                            if alt {
                                guard let r = runPipeline(
                                    cand, gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                                    qScale: qScale, incumbentNorm: incNorm)
                                else { return [] }
                                ys += roots(r)
                            } else if let prior {
                                guard let r = runPipeline(
                                    prior, gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                                    qScale: qScale, incumbentNorm: incNorm)
                                else { return [] }
                                ys += roots(r)
                            } else {
                                let r = Qwen4ExpGDNWideSplit.step(
                                    gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                                    qScale: qScale, checking: true)
                                ys += roots(r)
                            }
                        }
                        return ys
                    }
                    try error.check()
                    return ok
                }) ?? false
                if won {
                    bestPipe = cand
                    bestName = rec.name
                }
            }

            // Verify interrupted-break path (compactFold + lazy expandPrefix for short keeps)
            // does not regress vs incumbent step + stock fold on cold banks.
            if let bp = bestPipe {
                let breakKeep = w <= 32 ? Qwen4ExpGDNDeferred.maxFusedReplayKeep : w / 2
                let includeExpand = w <= 32
                let breakOK = (try? withError { error -> Bool in
                    let ok = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn wide fast \(w) break keep\(breakKeep)", outputs: includeExpand ? 16 : 14,
                        timeGraphConstruction: false, trials: 12, cutoff: 0.995
                    ) { alt, i in
                        var ys = [MLXArray]()
                        ys.reserveCapacity(includeExpand ? 16 : 14)
                        for j in 0 ..< 2 {
                            let c = coldBanks[(i * 2 + j) % coldBanks.count]
                            if alt {
                                guard let r = runPipeline(
                                    bp, gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                                    qScale: qScale, incumbentNorm: incNorm)
                                else { return [] }
                                ys += roots(r)
                                ys.append(compactFold(base: c.st, tape: r.step.tape, tapeGB: r.step.tapeGB, keep: breakKeep))
                                if includeExpand {
                                    ys.append(expandPrefix(r.step.tape, keep: breakKeep))
                                }
                            } else {
                                let r = Qwen4ExpGDNWideSplit.step(
                                    gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                                    qScale: qScale, checking: true)
                                ys += roots(r)
                                ys.append(Qwen4ExpGDNDeferred.fold(
                                    base: c.st, tape: r.step.tape, tapeGB: r.step.tapeGB, keep: breakKeep, valueHeads: 32))
                                if includeExpand {
                                    ys.append(r.step.tape[0..., 0 ..< breakKeep])
                                }
                            }
                        }
                        return ys
                    }
                    try error.check()
                    return ok
                }) ?? false
                if !breakOK {
                    Qwen4ExpWideWindows.report("gdn wide fast \(w)", "dropped \(bestName): break fold gate")
                    bestPipe = nil
                    bestName = "incumbent"
                }
            }

            // Race multi-token norm4 on top of whichever producer+recurrence won (or incumbent).
            let normCand: Pipeline
            let normParityOK: Bool
            var normYrParity = [MLXArray]()
            var normYrCold = [MLXArray]()
            if let bp = bestPipe {
                normCand = Pipeline(producer: bp.producer, recurrence: bp.recurrence, norm: norm4, compactTape: bp.compactTape)
                normParityOK = checkParity(normCand)
            } else {
                normCand = Pipeline(producer: nil, recurrence: nil, norm: norm4, compactTape: false)
                let pScales: [Float] = [0.05, 1.0, 4.0]
                normYrParity = (0 ..< parityCases.count).map { idx in
                    let k = MLXRandom.key(UInt64(0x6E34_1000 + w * 32 + idx))
                    return (MLXRandom.normal([1, w, 32, 128], key: k) * pScales[idx % pScales.count]).asType(.bfloat16)
                }
                normYrCold = (0 ..< coldBanks.count).map { idx in
                    let k = MLXRandom.key(UInt64(0x6E34_2000 + w * 32 + idx))
                    return MLXRandom.normal([1, w, 32, 128], key: k).asType(.bfloat16)
                }
                // Verify norm4 bit-for-bit against incNorm on all 3 parity cases (independent yr != z).
                normParityOK = (try? withError { error -> Bool in
                    try checkedEval(normYrParity + normYrCold)
                    for (ci, c) in parityCases.enumerated() {
                        let refOut = incNorm([normYrParity[ci], c.z, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
                        let gotOut = norm4([normYrParity[ci], c.z, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
                        try error.check()
                        guard try Qwen4ExpWideWindows.bitEqual(refOut, gotOut) else { return false }
                    }
                    return true
                }) ?? false
            }
            if normParityOK {
                let prior = bestPipe
                let yrCold = normYrCold
                let normWon = (try? withError { error -> Bool in
                    let ok = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn wide fast \(w) norm4", outputs: prior == nil ? 4 : 12,
                        timeGraphConstruction: false, trials: 16, cutoff: 0.985
                    ) { alt, i in
                        var ys = [MLXArray]()
                        for j in 0 ..< 2 {
                            let idx = (i * 2 + j) % coldBanks.count
                            let c = coldBanks[idx]
                            if let prior {
                                let pipe = alt ? normCand : prior
                                guard let r = runPipeline(
                                    pipe, gdn, qkv: c.qkv, z: c.z, a: c.a, b: c.b, convState: c.cv, ssm: c.st,
                                    qScale: qScale, incumbentNorm: incNorm)
                                else { return [] }
                                ys += roots(r)
                            } else {
                                let nl = alt ? norm4 : incNorm
                                ys += nl([yrCold[idx], c.z, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
                            }
                        }
                        return ys
                    }
                    try error.check()
                    return ok
                }) ?? false
                if normWon {
                    bestPipe = normCand
                    bestName += "+norm4"
                }
            }

            if let bestPipe {
                lock.withLock { selected[w] = bestPipe }
                Qwen4ExpWideWindows.report("gdn wide fast \(w)", "bit-exact, selected \(bestName)")
            } else {
                Qwen4ExpWideWindows.report("gdn wide fast \(w)", "kept incumbent")
            }
        }
    }
}
