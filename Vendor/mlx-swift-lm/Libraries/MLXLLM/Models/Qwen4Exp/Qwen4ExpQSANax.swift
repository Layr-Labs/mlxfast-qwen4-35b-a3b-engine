// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0
//
// Tensor-unit (NAX) QSA main attention for prefill query tiles: the kernel
// of oMLX `qsa_nax.py` (jundot/omlx, Apache-2.0, the qwen4_exp vendored
// mlx_vlm model; #5921 adds the GQA 8 geometry), unchanged. One
// threadgroup per (query, KV head): the query's 8 or 12 grouped heads are
// the rows of a 16-row tensor-unit tile and two simdgroups split the head
// dim. The threadgroup walks the query's ascending selection 8 blocks
// (32 keys) per step, then its tail block. K/V are read in place through
// their strides (no copy of a capacity view).
//
// Numerics: bf16 x bf16 products accumulated in fp32 by the tensor unit,
// an fp32 online softmax, and P @ V with the fp32 probabilities as fp16
// hi and lo pieces (their sum is P within 2^-24). Only the fp32 summation
// grouping differs from the Steel kernel, so an output can differ from it
// in its last bfloat16 bit: a measured rounding change, opt-in with
// DARKBLOOM_QWEN4_QSA_NAX=1 on GPUs with Neural Accelerators.

import Foundation
import MLX
import MLXLMCommon

public enum Qwen4ExpQSANaxInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    static func record() { lock.withLock { calls += 1 } }
    public static func snapshot() -> Int { lock.withLock { calls } }
}

enum Qwen4ExpQSANax {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_NAX"
    static let headDim = 256
    static let topK = 512

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        Qwen4ExpInexactOptIn.isEnabled(envFlag, environment: environment)
    }

    /// Neural Accelerators (MLX's NAX probe: OS, architecture and build).
    static let available: Bool = {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return GPU.gemma4ExpertQMMDiagnostics().naxAvailable
        #else
        return false
        #endif
    }()

    /// `[1, qL, H, 256]` for queries `[1, H, qL, 256]` (H = 8 or 12 per KV
    /// head) at absolute rows `qOffset ..< qOffset + qL`, bf16 K/V
    /// `[1, 2, kL, 256]` and chronological `selectedBlocks` `[1, qL, 512]`;
    /// nil where the kernel does not apply.
    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, selectedBlocks: MLXArray,
        qOffset: Int, scale: Float
    ) -> MLXArray? {
        guard isEnabled(), available,
            queries.ndim == 4, queries.dim(0) == 1, queries.dim(3) == headDim,
            keys.ndim == 4, keys.dim(0) == 1, keys.dim(3) == headDim, values.shape == keys.shape,
            queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16,
            keys.dim(1) > 0, queries.dim(1) % keys.dim(1) == 0,
            [8, 12].contains(queries.dim(1) / keys.dim(1)),
            selectedBlocks.size == queries.dim(2) * topK
        else { return nil }
        let qL = queries.dim(2)
        let kL = keys.dim(2)
        guard qL > 0, qOffset >= 0, qOffset + qL <= kL else { return nil }
        let selected = selectedBlocks.reshaped([qL, topK]).asType(.int32).contiguous()
        let params = MLXArray([Int32(clamping: qOffset), Int32(clamping: kL)])
        let output = kernel(
            [queries, keys, values, selected, params, MLXArray([scale])],
            template: [
                ("GQA", queries.dim(1) / keys.dim(1)), ("TOPK", topK),
                ("PT", DType.float16), ("PV_TERMS", 2),
            ],
            grid: (qL * 128, keys.dim(1), 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, qL, queries.dim(1), headDim]],
            outputDTypes: [queries.dtype])[0]
        Qwen4ExpQSANaxInvocation.record()
        return output
    }

    private static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_qsa_nax_query_attention",
        inputNames: ["q", "k", "v", "sel", "params", "scale"],
        outputNames: ["out"],
        source: source,
        // MLX appends the kernel's template line right after the header,
        // which ends in a #define: keep its trailing newline.
        header: header,
        ensureRowContiguous: false)

    private static let header = #"""
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        #define UNROLL _Pragma("clang loop unroll(full)")
        #define NO_UNROLL _Pragma("clang loop unroll(disable)")

        """#

    // 4 simdgroups/TG (64 head dims per SG -> 2 O accumulators instead of 4):
    // 0 B stack spill on applegpu_g17s for both GQA=8 (108 GPR) and GQA=12 (124 GPR).
    private static let source = #"""
static_assert(PV_TERMS == 2, "two-term fp16 PV");
constexpr int D = 256, SB = 8;
threadgroup float xchg[4][8 * 32];
const int tq = int(threadgroup_position_in_grid.x), kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const short qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4;
const int q_offset = params[0], kL = params[1], p = q_offset + tq, complete = (p + 1) >> 2;
const float scale2 = scale[0] * 1.44269504089f;
const int nsel = min(TOPK, complete), ntail = p + 1 - (complete << 2);
const int U = nsel + (ntail > 0 ? 1 : 0), nsteps = (U + SB - 1) / SB;
const bool r1_ok = fm + 8 < GQA;
const int h0 = kvh * GQA + fm, h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);
const int64_t sqh = q_strides[1], sql = q_strides[2];
const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
const short fcol = 2 * fn;
const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + dh * 64 + fcol;
const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + dh * 64 + fcol;
const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 64 + fcol;
const device bfloat* qp1 = (const device bfloat*)q + h1 * sqh + tq * sql + dh * 64 + fcol;
const device int* blk = sel + size_t(tq) * TOPK;
constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
auto pa_tmp = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
auto vb_tmp = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
using pa_t = metal::remove_addrspace_t<decltype(pa_tmp)>;
using vb_t = metal::remove_addrspace_t<decltype(vb_tmp)>;
auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
UNROLL for (short i = 0; i < 16; ++i) { of0[i] = 0.0f; of1[i] = 0.0f; }
float max_s0 = -FLT_MAX, max_s1 = -FLT_MAX, sum_s0 = 0.0f, sum_s1 = 0.0f;
NO_UNROLL for (int step = 0; step < nsteps; ++step) {
  const int u0 = step * SB;
  auto get_krow = [&](int r_off) -> uint {
    const int u = u0 + ((r_off + fm) >> 2);
    const int nb = u < U ? (u < nsel ? blk[u] : complete) : 0;
    return uint(min(nb * 4 + (fm & 3), kL - 1));
  };
  auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto s_ct = qk_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(qa_ct)>, metal::remove_addrspace_t<decltype(kb_ct)>, float>();
  UNROLL for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
  {
    const uint kr0 = get_krow(0), kr1 = get_krow(8), kr2 = get_krow(16), kr3 = get_krow(24);
    NO_UNROLL for (short jj = 0; jj < 2; ++jj) {
      const int off = 32 * jj;
      const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + off);
      const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + off) : vec<bfloat, 8>(0);
      const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (kr0 * skl + off));
      const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (kr1 * skl + off));
      const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (kr2 * skl + off));
      const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (kr3 * skl + off));
      UNROLL for (short j = 0; j < 4; ++j) {
        qa_ct[j]=qa[j]; qa_ct[4+j]=qb[j]; qa_ct[8+j]=qa[4+j]; qa_ct[12+j]=qb[4+j];
        kb_ct[j]=a0[j]; kb_ct[4+j]=a1[j]; kb_ct[8+j]=a2[j]; kb_ct[12+j]=a3[j];
        kb_ct[16+j]=a0[4+j]; kb_ct[20+j]=a1[4+j]; kb_ct[24+j]=a2[4+j]; kb_ct[28+j]=a3[4+j];
      }
      qk_op.run(qa_ct, kb_ct, s_ct);
    }
  }
  vec<float, 8> s0, s1;
  {
    auto red = [&](int base_i, int u_off, thread vec<float, 8>& dst) {
      UNROLL for (short i = 0; i < 8; ++i) xchg[dh][lane * 8 + i] = s_ct[base_i + i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int u = u0 + u_off + (fn >> 2);
      const int nv = u < nsel ? 4 : (u < U ? ntail : 0);
      UNROLL for (short j = 0; j < 4; ++j) {
        const bool ok = j < nv;
        const float v0 = (xchg[0][lane*8+j]+xchg[1][lane*8+j])+(xchg[2][lane*8+j]+xchg[3][lane*8+j]);
        const float v1 = (xchg[0][lane*8+4+j]+xchg[1][lane*8+4+j])+(xchg[2][lane*8+4+j]+xchg[3][lane*8+4+j]);
        dst[j] = ok ? v0 * scale2 : -INFINITY;
        dst[4 + j] = ok ? v1 * scale2 : -INFINITY;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    red(0, 0, s0); red(8, 4, s1);
  }
  float fac0, fac1;
  {
    float m = max(max(max(s0[0],s0[1]),max(s0[2],s0[3])), max(max(s1[0],s1[1]),max(s1[2],s1[3])));
    m = max(m, simd_shuffle_xor(m, ushort(1))); m = max(m, simd_shuffle_xor(m, ushort(8)));
    const float nm = max(max_s0, m);
    float rs = 0.0f;
    UNROLL for (short j = 0; j < 4; ++j) { s0[j]=fast::exp2(s0[j]-nm); rs+=s0[j]; s1[j]=fast::exp2(s1[j]-nm); rs+=s1[j]; }
    rs += simd_shuffle_xor(rs, ushort(1)); rs += simd_shuffle_xor(rs, ushort(8));
    fac0 = fast::exp2(max_s0 - nm); max_s0 = nm; sum_s0 = sum_s0 * fac0 + rs;
  }
  if (GQA > 8) {
    float m = max(max(max(s0[4],s0[5]),max(s0[6],s0[7])), max(max(s1[4],s1[5]),max(s1[6],s1[7])));
    m = max(m, simd_shuffle_xor(m, ushort(1))); m = max(m, simd_shuffle_xor(m, ushort(8)));
    const float nm = max(max_s1, m);
    float rs = 0.0f;
    UNROLL for (short j = 0; j < 4; ++j) { s0[4+j]=fast::exp2(s0[4+j]-nm); rs+=s0[4+j]; s1[4+j]=fast::exp2(s1[4+j]-nm); rs+=s1[4+j]; }
    rs += simd_shuffle_xor(rs, ushort(1)); rs += simd_shuffle_xor(rs, ushort(8));
    fac1 = fast::exp2(max_s1 - nm); max_s1 = nm; sum_s1 = sum_s1 * fac1 + rs;
  } else {
    fac1 = 1.0f;
    UNROLL for (short j = 0; j < 4; ++j) { s0[4 + j] = 0.0f; s1[4 + j] = 0.0f; }
  }
  if (simd_any(fac0 != 1.0f || fac1 != 1.0f)) {
    UNROLL for (short h = 0; h < 2; ++h)
      UNROLL for (short j = 0; j < 4; ++j) {
        of0[8*h+j]*=fac0; of0[8*h+4+j]*=fac1; of1[8*h+j]*=fac0; of1[8*h+4+j]*=fac1;
      }
  }
  UNROLL for (short i = 0; i < 8; ++i) xchg[dh][lane * 8 + i] = s1[i];
  NO_UNROLL for (short f = 0; f < 2; ++f) {
    vec<float, 8> sv;
    if (f == 0) { sv = s0; } else { UNROLL for (short i = 0; i < 8; ++i) sv[i] = xchg[dh][lane * 8 + i]; }
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    UNROLL for (short i = 0; i < 8; ++i) { const PT p0 = PT(sv[i]); pa_ct[i] = p0; pa_ct[8 + i] = PT(sv[i] - float(p0)); }
    const uint ra_row = get_krow(f * 16), rb_row = get_krow(f * 16 + 8);
    auto step_id = [&](int off, thread auto& acc) {
      const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (ra_row * svl + off));
      const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (rb_row * svl + off));
      UNROLL for (short j = 0; j < 4; ++j) {
        vb_ct[j]=ra[j]; vb_ct[4+j]=rb[j]; vb_ct[8+j]=ra[4+j]; vb_ct[12+j]=rb[4+j];
        vb_ct[16+j]=ra[j]; vb_ct[20+j]=rb[j]; vb_ct[24+j]=ra[4+j]; vb_ct[28+j]=rb[4+j];
      }
      pv_op.run(pa_ct, vb_ct, acc);
    };
    step_id(0, of0); step_id(32, of1);
  }
}
UNROLL for (short i = 0; i < 2; ++i) {
  if (i == 1 && !r1_ok) continue;
  const float rr = 1.0f / (i == 0 ? sum_s0 : sum_s1);
  device bfloat* o = (device bfloat*)out + (size_t(tq) * size_t(out_shape[2]) + size_t(i == 0 ? h0 : h1)) * D + dh * 64 + fcol;
  auto st = [&](int off, thread const auto& acc) {
    vec<bfloat, 8> w;
    UNROLL for (short j = 0; j < 4; ++j) { w[j] = bfloat(acc[4*i+j] * rr); w[4+j] = bfloat(acc[8+4*i+j] * rr); }
    *(device vec<bfloat, 8>*)(o + off) = w;
  };
  st(0, of0); st(32, of1);
}
"""#
}
