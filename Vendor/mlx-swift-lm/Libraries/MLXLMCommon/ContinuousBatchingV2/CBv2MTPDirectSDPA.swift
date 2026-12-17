// Copyright © 2026 Eigen Labs / Darkbloom.
//
// MTP drafter dense attention in one launch (`MTP_DIRECT_SDPA`).
//
// The drafter's layer cache is a `CBv2LayerCache` over a `CBv2FullSequenceKV`
// row, so each drafter forward ran `FullSequenceKV.update`, MLX SDPA (the
// one-pass `sdpa_vector` kernel: L <= 4, GQA 8, fewer than 1024 keys), a
// transpose copy (L > 1) and `sigmoidGate`. This kernel replaces the last
// three with one launch over the views `update` returns. It only reads: the
// stock `update` still writes the K/V, so copy-on-write is unchanged.
//
// Arithmetic: `sdpa_vector`'s, key for key (lane d covers dims 8d..8d+7,
// SIMD group g takes keys g, g + 32, ...; `fast::exp`, `simd_sum`,
// `simd_max`, the same causal bound), then `PagedDirectVectorSDPA`'s
// reduction and sigmoid gate epilogue. HPT query heads share a threadgroup's
// K/V reads; UNR keys' loads issue before their scores. Neither changes any
// value. Served per width after a load-time bit check against the stock call
// and a fence-chained `< 0.98` race (`Qwen4ExpMTPDirectSDPA`).
// Kill: `DARKBLOOM_QWEN4_MTP_DIRECT_SDPA=0`.

import Foundation
import MLX
import MLXFast

public enum CBv2MTPDirectSDPA {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DIRECT_SDPA"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let headDim = 256
    /// MLX switches to the two-pass kernel at 1024 keys on `d` / `s` GPUs.
    public static let maximumKeys = 1023

    /// Query heads per threadgroup and keys per load batch.
    static func shape(width: Int) -> (hpt: Int, unr: Int) {
        width >= 3 ? (2, 2) : (1, 2)
    }

    /// Whether serving takes this call: `queries` `[1, HQ, L, 256]`, the
    /// window's new `keys` / `values` `[1, KVH, L, 256]`, `gate`
    /// `[1, L, HQ, 256]`, with `history` keys already in the row.
    static func covers(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, history: Int
    ) -> Bool {
        guard queries.ndim == 4, keys.ndim == 4, values.ndim == 4, gate.ndim == 4 else {
            return false
        }
        let width = queries.dim(2)
        let heads = queries.dim(1)
        let kvHeads = keys.dim(1)
        guard (1 ... 4).contains(width), queries.dim(0) == 1, keys.dim(0) == 1,
            values.dim(0) == 1, gate.dim(0) == 1, kvHeads > 0, values.dim(1) == kvHeads,
            heads % kvHeads == 0, keys.dim(2) == width, values.dim(2) == width,
            queries.dim(3) == headDim, keys.dim(3) == headDim, values.dim(3) == headDim,
            gate.dim(1) == width, gate.dim(2) == heads, gate.dim(3) == headDim,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype, history >= 0, history + width <= maximumKeys,
            queries.dtype == .bfloat16, heads == 16, kvHeads == 2, isEnabled
        else { return false }
        let gqa = heads / kvHeads
        // MLX's vector kernel needs L * GQA <= 32; HPT heads share a K/V head.
        return gqa * width <= 32 && gqa % shape(width: width).hpt == 0
    }

    private struct LaunchKey: Hashable {
        let dtype: DType
        let heads: Int
        let kvHeads: Int
        let width: Int
        let selected: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var scales: [UInt32: MLXArray] = [:]

    /// The gated attention of `queries` `[1, HQ, L, 256]` over a row's K/V
    /// views `[1, KVH, N, 256]` (N >= L, the window's keys last) with `gate`
    /// `[1, L, HQ, 256]`: `[1, L, HQ * 256]`. Any strides with the last one 1
    /// for K/V. No bounds or table checks: callers check `covers` first.
    public static func launch(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float,
        selectedRow: MLXArray? = nil
    ) -> MLXArray? {
        let outRows: Int = selectedRow == nil ? queries.dim(2) : 1
        let heads = queries.dim(1)
        let kvHeads = keys.dim(1)
        let width = queries.dim(2)
        let dtype = queries.dtype
        let key = LaunchKey(dtype: dtype, heads: heads, kvHeads: kvHeads, width: width, selected: selectedRow != nil)
        let (prepared, scaleArray) = lock.withLock {
            () -> (MLXFast.MLXFastKernel.Launch, MLXArray) in
            let prepared: MLXFast.MLXFastKernel.Launch
            if let cached = launches[key] {
                prepared = cached
            } else {
                let (hpt, unr) = shape(width: width)
                let template: [(String, any KernelTemplateArg)] = [
                    ("T", dtype),
                    ("HQ", heads),
                    ("GQA", heads / kvHeads),
                    ("HPT", hpt),
                    ("DO_CAUSAL", width > 1),
                    ("UNR", unr), ("SELECT", selectedRow != nil),
                ]
                prepared = kernel.prepare(
                    template: template,
                    grid: (1024 * heads / hpt, outRows, 1),
                    threadGroup: (1024, 1, 1),
                    outputShapes: [[1, outRows, heads * headDim]],
                    outputDTypes: [dtype])
                if launches.count < 32 { launches[key] = prepared }
            }
            let bits = scale.bitPattern
            let scaleArray = scales[bits] ?? MLXArray([scale])
            if scales[bits] == nil, scales.count < 8 { scales[bits] = scaleArray }
            return (prepared, scaleArray)
        }
        return try? withError { error -> MLXArray? in
            let output = prepared([queries, keys, values, gate, scaleArray, selectedRow ?? unusedRow])
            try error.check()
            return output.first
        }
    }

    nonisolated(unsafe) private static let unusedRow = MLXArray([Int32(0)])
    private static let kernel = MLXFast.metalKernel(
        name: "cbv2_mtp_direct_sdpa_gated",
        inputNames: ["q", "k", "v", "gate", "scale", "selection"],
        outputNames: ["out"],
        source: source,
        header: header,
        ensureRowContiguous: false)

    private static let header = """
        struct MTPDirectSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    private static let source = """
        constexpr int BN = 32;
        constexpr int BD = 32;
        constexpr int D = 256;

        threadgroup float outputs[4][BN * BD];
        threadgroup float max_scores[BN];
        threadgroup float sum_exp_scores[BN];

        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int out_row = int(threadgroup_position_in_grid.y);
        const int q_seq_idx = SELECT ? clamp(int(selection[0]), 0, int(q_shape[2]) - 1) : out_row;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;

        const int N = int(k_shape[2]);
        const int qL = int(q_shape[2]);
        const int q_head_base = hg_idx * HPT;
        const int kv_head_idx = q_head_base / GQA;
        const int d0 = int(simd_lid) * 8;
        const float q_scale = scale[0];

        float qv[HPT][8];
        float o[HPT][8];
        float max_score[HPT];
        float sum_exp_score[HPT];

        const int64_t q_s1 = q_strides[1];
        const int64_t q_s2 = q_strides[2];
        const int64_t q_s3 = q_strides[3];
        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < HPT; ++h) {
          const int qh = q_head_base + h;
          const int64_t qb =
              int64_t(qh) * q_s1 + int64_t(q_seq_idx) * q_s2 + int64_t(d0) * q_s3;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) {
            qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
            o[h][j] = 0.0f;
          }
          max_score[h] = -metal::numeric_limits<float>::max();
          sum_exp_score[h] = 0.0f;
        }

        const int limit = DO_CAUSAL ? (N - qL + q_seq_idx + 1) : N;
        const int64_t k_s3 = k_strides[3];
        const int64_t v_s3 = v_strides[3];
        const int64_t k_s2 = k_strides[2];
        const int64_t v_s2 = v_strides[2];
        const device T* kp = k + int64_t(kv_head_idx) * k_strides[1] + int64_t(d0) * k_s3 + int64_t(simd_gid) * k_s2;
        const device T* vp = v + int64_t(kv_head_idx) * v_strides[1] + int64_t(d0) * v_s3 + int64_t(simd_gid) * v_s2;
        const int64_t k_step = int64_t(BN) * k_s2;
        const int64_t v_step = int64_t(BN) * v_s2;
        int i = int(simd_gid);
        for (; i + (UNR - 1) * BN < limit; i += UNR * BN) {
          float kv[UNR][8];
          float vv[UNR][8];
          _Pragma("clang loop unroll(full)")
          for (int u = 0; u < UNR; ++u) {
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) {
              kv[u][j] = static_cast<float>(kp[int64_t(u) * k_step + j * k_s3]);
              vv[u][j] = static_cast<float>(vp[int64_t(u) * v_step + j * v_s3]);
            }
          }
          _Pragma("clang loop unroll(full)")
          for (int u = 0; u < UNR; ++u) {
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              float score = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                score += qv[h][j] * kv[u][j];
              }
              score = simd_sum(score);
              float new_max = max(max_score[h], score);
              float factor = metal::fast::exp(max_score[h] - new_max);
              float exp_score = metal::fast::exp(score - new_max);
              max_score[h] = new_max;
              sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                o[h][j] = o[h][j] * factor + exp_score * vv[u][j];
              }
            }
          }
          kp += int64_t(UNR) * k_step;
          vp += int64_t(UNR) * v_step;
        }
        for (; i < limit; i += BN) {
          float kv[8];
          float vv[8];
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) {
            kv[j] = static_cast<float>(kp[j * k_s3]);
            vv[j] = static_cast<float>(vp[j * v_s3]);
          }
          _Pragma("clang loop unroll(full)")
          for (int h = 0; h < HPT; ++h) {
            float score = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) {
              score += qv[h][j] * kv[j];
            }
            score = simd_sum(score);
            float new_max = max(max_score[h], score);
            float factor = metal::fast::exp(max_score[h] - new_max);
            float exp_score = metal::fast::exp(score - new_max);
            max_score[h] = new_max;
            sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) {
              o[h][j] = o[h][j] * factor + exp_score * vv[j];
            }
          }
          kp += k_step;
          vp += v_step;
        }

        const int64_t g_s1 = gate_strides[1];
        const int64_t g_s2 = gate_strides[2];
        const int64_t g_s3 = gate_strides[3];
        const int out_d0 = int(simd_gid) * 8;

        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < HPT; ++h) {
          if (h > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (simd_lid == 0) {
            max_scores[simd_gid] = max_score[h];
            sum_exp_scores[simd_gid] = sum_exp_score[h];
          }
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 4; ++j) {
            outputs[j][simd_lid * BD + simd_gid] = o[h][j];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float ms = max_scores[simd_lid];
          float new_max = simd_max(ms);
          float factor = metal::fast::exp(ms - new_max);
          float total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);
          float out_vals[8];
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 4; ++j) {
            float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
            out_vals[j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 4; ++j) {
            outputs[j][simd_lid * BD + simd_gid] = o[h][4 + j];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 4; ++j) {
            float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
            out_vals[4 + j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          }
          if (simd_lid == 0) {
            const int qh = q_head_base + h;
            const size_t o_base =
                (size_t(out_row) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            const int64_t gb =
                int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
            MTPDirectSigmoid sig;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) {
              const T attn_val = static_cast<T>(out_vals[j]);
              const T g_val = gate[gb + int64_t(j) * g_s3];
              out[o_base + size_t(j)] = attn_val * sig(g_val);
            }
          }
        }
        """
}
