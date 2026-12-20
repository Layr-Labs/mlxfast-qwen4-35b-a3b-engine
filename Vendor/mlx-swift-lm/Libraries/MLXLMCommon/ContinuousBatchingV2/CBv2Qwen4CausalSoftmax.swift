// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Qwen4 QSA prompt blocks (head_dim 256, 9 to 1023 queries, `.causal`) take
// MLX's composed SDPA fallback: scale, GEMM, two `arange`s, `greater_equal`,
// `where`, precise softmax, GEMM. This runs the same ops with the four mask
// launches and the softmax in one launch: each row's scores are read with the
// fallback's mask value (the lowest finite score) in place, then MLX's
// `softmax_single_row` (float accumulation, the same threadgroup size) runs
// unchanged. The GEMMs are MLX's own calls on the same arrays.
// A load-time check compares it with `MLXFast.scaledDotProductAttention`;
// any mismatch or launch error keeps MLX's call.
// Kill: DARKBLOOM_QWEN4_QSA_MASKED_SOFTMAX=0.
//
// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License; the
// softmax body is mlx/backend/metal/kernels/softmax.h.

import Foundation
import MLX

public enum CBv2Qwen4CausalSoftmax {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_MASKED_SOFTMAX"

    /// The switch, read once. A lab process may flip it between requests.
    nonisolated(unsafe) public static var enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Multiply all prompt query rows by `scale` once before the block loop
    /// instead of once per 128-row block. Off: with the strided gate it made the
    /// prompt pass 0.3 % slower on our box (`DARKBLOOM_QWEN4_PROMPT_Q_SCALE_ONCE=1`).
    public static let prescaleEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_Q_SCALE_ONCE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    /// Set by `preCheck` when every probe matched MLX's call bit for bit.
    nonisolated(unsafe) private static var verified = false
    public static var isVerified: Bool { enabled && lock.withLock { verified } }

    public static let headDim = 256
    public static let maxKeys = 4096

    /// MLX's call for these arrays takes the composed fallback (see
    /// `ScaledDotProductAttention::use_fallback`): head_dim 256, more than 8
    /// and fewer than 1024 queries, no array mask, no sinks.
    static func covers(queries: MLXArray, keys: MLXArray, values: MLXArray) -> Bool {
        guard queries.ndim == 4, keys.ndim == 4, values.ndim == 4,
            queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16,
            queries.dim(0) == 1, keys.dim(0) == 1, values.dim(0) == 1,
            queries.dim(3) == headDim, keys.dim(3) == headDim, values.dim(3) == headDim,
            keys.dim(1) == values.dim(1), keys.dim(2) == values.dim(2),
            keys.dim(1) > 0, queries.dim(1) % keys.dim(1) == 0
        else { return false }
        let qL = queries.dim(2)
        let kL = keys.dim(2)
        return qL > 8 && qL < 1024 && kL >= qL && kL <= maxKeys
    }

    /// `MLXFast.scaledDotProductAttention(queries:keys:values:scale:mask: .causal)`
    /// for a covered call; nil otherwise (the caller then makes that call).
    /// When `prescaled == true`, `queries` has already been multiplied by
    /// `MLXArray(scale, dtype: queries.dtype)` across the full chunk.
    public static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        prescaled: Bool = false
    ) -> MLXArray? {
        guard enabled, lock.withLock({ verified }),
            covers(queries: queries, keys: keys, values: values)
        else { return nil }
        return composed(
            queries: queries, keys: keys, values: values, scale: scale, prescaled: prescaled)
    }

    /// The fallback's ops (mlx/fast.cpp) with the mask and softmax fused.
    static func composed(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        prescaled: Bool = false
    ) -> MLXArray {
        let heads = queries.dim(1)
        let kvHeads = keys.dim(1)
        let repeats = heads / kvHeads
        let qL = queries.dim(2)
        let kL = keys.dim(2)
        var q = prescaled ? queries : multiply(MLXArray(scale, dtype: queries.dtype), queries)
        var k = keys
        var v = values
        if repeats > 1 {
            q = q.reshaped(1, kvHeads, repeats, qL, headDim)
            k = k.expandedDimensions(axis: 2)
            v = v.expandedDimensions(axis: 2)
        }
        let scores = matmul(q, k.swappedAxes(-1, -2))
        let rows = scores.size / kL
        let simds = ((kL + 3) / 4 + 31) / 32
        let probabilities = kernel(
            [scores],
            template: [("T", DType.bfloat16), ("QL", qL), ("KL", kL)],
            grid: (rows * 32 * simds, 1, 1),
            threadGroup: (32 * simds, 1, 1),
            outputShapes: [scores.shape],
            outputDTypes: [.bfloat16])[0]
        var out = matmul(probabilities, v)
        if repeats > 1 {
            out = out.reshaped(1, heads, qL, headDim)
        }
        return out
    }

    /// Load-time check against MLX's own call on random blocks: whole and
    /// partial query blocks, key counts that are and are not multiples of 4
    /// and 128. Inside `withError`; any mismatch or error keeps MLX's call.
    @discardableResult
    public static func preCheck(heads: Int = 16, kvHeads: Int = 2) -> Bool {
        lock.withLock { verified = false }
        guard enabled, Device.defaultDevice().deviceType == .gpu, heads % kvHeads == 0 else {
            return false
        }
        let shapes = [(128, 128), (128, 256), (128, 384), (128, 512), (77, 333), (9, 9), (128, 1025)]
        let start = DispatchTime.now().uptimeNanoseconds
        var failed = 0
        let ok: Bool? = try? withError { error -> Bool in
            for (index, (qL, kL)) in shapes.enumerated() {
                for (trial, magnitude) in [Float(1), 6].enumerated() {
                    let key = MLXRandom.split(
                        key: MLXRandom.key(UInt64(0x51A5_0000 + index * 16 + trial)), into: 3)
                    let q = (MLXRandom.normal([1, heads, qL, headDim], key: key[0]) * magnitude)
                        .asType(.bfloat16)
                    let k = (MLXRandom.normal([1, kvHeads, kL, headDim], key: key[1]) * magnitude)
                        .asType(.bfloat16)
                    let v = MLXRandom.normal([1, kvHeads, kL, headDim], key: key[2])
                        .asType(.bfloat16)
                    guard covers(queries: q, keys: k, values: v) else { continue }
                    let scale = 1 / Float(headDim).squareRoot()
                    let want = MLXFast.scaledDotProductAttention(
                        queries: q, keys: k, values: v, scale: scale, mask: .causal)
                    let got = composed(queries: q, keys: k, values: v, scale: scale)
                    try error.check()
                    let same =
                        got.shape == want.shape && got.dtype == want.dtype
                        ? all(got.view(dtype: .uint16) .== want.view(dtype: .uint16))
                        : MLXArray(false)
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(same)
                    if !same.item(Bool.self) { failed += 1 }
                }
            }
            return failed == 0
        }
        let passed = ok == true
        lock.withLock { verified = passed }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                ("[qwen4-qsa-masked-softmax] load-time check: "
                    + (passed
                        ? "\(shapes.count * 2) probes matched"
                        : (ok == nil ? "launch error" : "\(failed) probes mismatched")
                            + ", MLX's call kept")
                    + String(format: ", %.0f ms\n", ms)).utf8))
        return passed
    }

    // `softmax_single_row<T, float, 4>` with each score read through the
    // causal mask: key j of query row r (r = gid % QL) is visible when
    // r + KL - QL >= j, else it uses the fallback's `finfo(T).min`. Masked
    // lanes take the constant without a global load, so the score tile's
    // upper triangle is never read; the value written for every lane is
    // bit-identical to the ternary select.
    private static let kernel = MLXFast.metalKernel(
        name: "cbv2_qwen4_causal_softmax_precise",
        inputNames: ["inp"],
        outputNames: ["out"],
        source: """
            constexpr int N_READS = 4;
            constexpr int SIMD_SIZE = 32;
            const int axis_size = KL;
            const uint gid = threadgroup_position_in_grid.x;
            const int lid = int(thread_position_in_threadgroup.x);
            const uint simd_lane_id = thread_index_in_simdgroup;
            const uint simd_group_id = simdgroup_index_in_threadgroup;
            const int q_pos = int(gid % uint(QL)) + (KL - QL);
            const T masked = as_type<T>(ushort(0xFF7F));

            threadgroup float local_max[SIMD_SIZE];
            threadgroup float local_normalizer[SIMD_SIZE];

            float ld[N_READS];

            const device T* in = inp + gid * size_t(axis_size) + lid * N_READS;
            if (lid * N_READS + N_READS <= axis_size) {
              for (int i = 0; i < N_READS; i++) {
                const int j = lid * N_READS + i;
                if (q_pos >= j) {
                  ld[i] = float(in[i]);
                } else {
                  ld[i] = float(masked);
                }
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                const int j = lid * N_READS + i;
                if (j < axis_size) {
                  if (q_pos >= j) {
                    ld[i] = float(in[i]);
                  } else {
                    ld[i] = float(masked);
                  }
                } else {
                  ld[i] = Limits<float>::min;
                }
              }
            }
            if (simd_group_id == 0) {
              local_max[simd_lane_id] = Limits<float>::min;
              local_normalizer[simd_lane_id] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float maxval = Limits<float>::finite_min;
            for (int i = 0; i < N_READS; i++) {
              maxval = (maxval < ld[i]) ? ld[i] : maxval;
            }
            maxval = simd_max(maxval);
            if (simd_lane_id == 0) {
              local_max[simd_group_id] = maxval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group_id == 0) {
              maxval = simd_max(local_max[simd_lane_id]);
              if (simd_lane_id == 0) {
                local_max[0] = maxval;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            maxval = local_max[0];

            float normalizer = 0;
            for (int i = 0; i < N_READS; i++) {
              float exp_x = fast::exp(ld[i] - maxval);
              ld[i] = exp_x;
              normalizer += exp_x;
            }
            normalizer = simd_sum(normalizer);
            if (simd_lane_id == 0) {
              local_normalizer[simd_group_id] = normalizer;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group_id == 0) {
              normalizer = simd_sum(local_normalizer[simd_lane_id]);
              if (simd_lane_id == 0) {
                local_normalizer[0] = normalizer;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            normalizer = 1 / local_normalizer[0];

            device T* o = out + gid * size_t(axis_size) + lid * N_READS;
            if (lid * N_READS + N_READS <= axis_size) {
              for (int i = 0; i < N_READS; i++) {
                o[i] = T(ld[i] * normalizer);
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                if ((lid * N_READS + i) < axis_size) {
                  o[i] = T(ld[i] * normalizer);
                }
              }
            }
            """,
        ensureRowContiguous: true)
}
