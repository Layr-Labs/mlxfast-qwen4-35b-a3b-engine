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
    // r + KL - QL >= j, else it reads the fallback's `finfo(T).min`.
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
                ld[i] = float(q_pos >= j ? in[i] : masked);
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                const int j = lid * N_READS + i;
                ld[i] = (j < axis_size) ? float(q_pos >= j ? in[i] : masked)
                                        : Limits<float>::min;
              }
            }
            // Lane i reads the partial belonging to SIMD group i.
            // Each SIMD group finishes the identical second reduction.
            // Pad the unused entries in registers, so there is no startup
            // barrier or subsequent broadcast through threadgroup memory.
            constexpr uint groups = (KL + 127u) / 128u;
            float maxval = Limits<float>::finite_min;
            for (int i = 0; i < N_READS; i++) {
              maxval = (maxval < ld[i]) ? ld[i] : maxval;
            }
            maxval = simd_max(maxval);
            if (simd_lane_id == 0) {
              local_max[simd_group_id] = maxval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            maxval = simd_max(simd_lane_id < groups ? local_max[simd_lane_id] : Limits<float>::min);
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
            normalizer = 1 / simd_sum(simd_lane_id < groups ? local_normalizer[simd_lane_id] : 0.0f);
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

// Copyright © 2026 Eigen Labs.
//
// A prompt's causal attention (Qwen4 QSA, 512 rows, 16 query heads on 2 key heads, head_dim 256) and its output gate in one launch.
//
// The engine makes four blocks of 128 rows, each a scale, a product Q K^T, a masked softmax (`CBv2Qwen4CausalSoftmax`) and a product P V,
// then joins them and applies the gate. Here a threadgroup takes 16 rows of one head from the queries to
// the gated output, the last rows first; scores and probabilities stay in its memory, and each SIMD group does the softmax of four rows.
//
// Same bits: both products are MLX's own 16 x 32 x 16 matrix-unit steps in its order over K, the scale 1/16 is exact, and the softmax is
// `softmax_single_row`: lane l adds its keys 4 l .. 4 l + 3 of each 128, then one sum over the lanes and one over the 128s. A key past the
// rows of a threadgroup has probability +0 in every row, so its product adds zeros: those keys are left out. Checked at load against the engine's path, bit for bit.
//
// `DARKBLOOM_QWEN4_PROMPT_ATTENTION_ONE=0`: the blocks, as before. Load log: `[qwen4-prompt-attention]`.

public enum CBv2Qwen4PromptAttention {
    public static let rows = 512
    static let heads = 16, keyHeads = 2, headDim = 256
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_ATTENTION_ONE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    private static let lock = NSLock()
    nonisolated(unsafe) private static var chosen = false
    public static var isServed: Bool { lock.withLock { chosen } }

    /// `queries` `[1, 16, 512, 256]`, `keys` and `values` `[1, 2, 512, 256]`, `gate` `[1, 512, 16, 256]` -> `[1, 16, 512, 256]`, gated with a
    /// gate. Nil where this launch does not serve the call.
    static func attend(queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray?, scale: Float) -> MLXArray? {
        guard isServed, scale == 0.0625, CBv2AttentionV1.queryBlockSize == 128, queries.shape == [1, heads, rows, headDim],
            keys.shape == [1, keyHeads, rows, headDim], values.shape == keys.shape, gate == nil || gate!.shape == [1, rows, heads, headDim],
            queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16, gate == nil || gate!.dtype == .bfloat16
        else { return nil }
        return launch(queries, keys, values, gate)
    }

    private static func launch(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ gate: MLXArray?) -> MLXArray {
        kernel(
            [q, k, v, gate ?? q],
            template: [("T", DType.bfloat16), ("L", rows), ("HQ", heads), ("HK", keyHeads), ("R", 16), ("SG", 4), ("ORDER", 1), ("GATE", gate == nil ? 0 : 1)],
            grid: (heads * rows / 16 * 128, 1, 1), threadGroup: (128, 1, 1), outputShapes: [[1, rows, heads, headDim]],
            outputDTypes: [.bfloat16])[0].transposed(0, 2, 1, 3)
    }

    /// The engine's blocks and gate (`PagedLayerCache.prefillAttend`, `Qwen35DecodeFusions.sigmoidGate`).
    private static func blocks(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ gate: MLXArray?) -> MLXArray {
        let parts = stride(from: 0, to: rows, by: 128).map { at in
            CBv2Qwen4CausalSoftmax.composed(
                queries: q[0..., 0..., at ..< at + 128, 0...], keys: k[0..., 0..., 0 ..< at + 128, 0...],
                values: v[0..., 0..., 0 ..< at + 128, 0...], scale: 0.0625)
        }
        let whole = concatenated(parts, axis: 2)
        guard let gate else { return whole }
        return sigmoidGate([whole.transposed(0, 2, 1, 3), gate])[0].transposed(0, 2, 1, 3)
    }
    private static let sigmoidGate: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { [$0[0] * sigmoid($0[1])] }

    /// At load: random inputs in the engine's own views, small and large, with and without the gate, against the blocks; then a race of
    /// three layers, each waiting for the one before it.
    public static func prepare(heads: Int, kvHeads: Int) {
        lock.withLock { chosen = false }
        guard enabled, heads == Self.heads, kvHeads == keyHeads, CBv2Qwen4CausalSoftmax.isVerified, Device.defaultDevice().deviceType == .gpu
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        func inputs(_ seed: UInt64, _ size: Float) -> [MLXArray] {
            let key = MLXRandom.split(key: MLXRandom.key(0x51B0_0000 + seed), into: 4)
            func normal(_ shape: [Int], _ i: Int, _ s: Float) -> MLXArray { (MLXRandom.normal(shape, key: key[i]) * s).asType(.bfloat16) }
            let gates = normal([1, rows, Self.heads, 2 * headDim], 3, 2).split(parts: 2, axis: -1)[1]
            return [
                normal([1, Self.heads, rows, headDim], 0, size), normal([1, keyHeads, rows, headDim], 1, size),
                normal([1, rows, keyHeads, headDim], 2, 1).transposed(0, 2, 1, 3), gates,
            ]
        }
        var probes = 0, same = 0
        let result = try? withError { fault -> (won: Bool, ratio: Double) in
            for (i, size) in [Float(0.25), 1, 1, 2, 6].enumerated() {
                let x = inputs(UInt64(i), size)
                for gate in [x[3], nil] {
                    let a = launch(x[0], x[1], x[2], gate), b = blocks(x[0], x[1], x[2], gate)
                    let equal = arrayEqual(contiguous(a).view(dtype: .uint16), contiguous(b).view(dtype: .uint16))
                    try checkedEval(equal)
                    probes += 1
                    if equal.item(Bool.self) { same += 1 }
                }
            }
            try fault.check()
            guard same == probes else { return (false, 1) }
            let sets = (0 ..< 3).map { inputs(UInt64(20 + $0), 1) }, zero = MLXArray(Float(0)).asType(.bfloat16)
            try checkedEval(sets.flatMap { $0 } + [zero])
            func pass(_ one: Bool) throws -> UInt64 {
                var last = sets[0][0]
                for x in sets { last = x[0] + (one ? launch(last, x[1], x[2], x[3]) : blocks(last, x[1], x[2], x[3])) * zero }
                let t = DispatchTime.now().uptimeNanoseconds
                try checkedEval(last)
                return DispatchTime.now().uptimeNanoseconds - t
            }
            var ratios = [Double]()
            for i in 0 ..< 12 {
                let one = i % 2 == 0, a = try pass(one), b = try pass(!one)
                if i >= 2 { ratios.append(one ? Double(a) / Double(b) : Double(b) / Double(a)) }
            }
            try fault.check()
            let ratio = ratios.sorted()[ratios.count / 2]
            return (ratio <= 0.97, ratio)
        }
        lock.withLock { chosen = result?.won == true }
        FileHandle.standardError.write(
            Data(
                String(
                    format: "[qwen4-prompt-attention] %d of %d probes same bits, one launch against the blocks %.4f: %@, %.0f ms\n", same, probes,
                    result?.ratio ?? 0, result == nil ? "launch error, blocks kept" : (isServed ? "served" : "blocks kept"),
                    Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
                ).utf8))
    }

    private static let kernel = MLXFast.metalKernel(
        name: "cbv2_qwen4_prompt_attention", inputNames: ["q", "kk", "vv", "gate"], outputNames: ["out"], source: source, header: header,
        ensureRowContiguous: false)

    private static let header = """
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        // MLX's fragment of a 16 x 16 tile (steel/gemm/nax.h): columns fn .. fn + 3 of rows fm and fm + 8.
        inline short2 hcn_frag_coord(ushort lane) { const short q = short(lane >> 2); return short2(((q & 2) | (short(lane) & 1)) * 4, (q & 4) | ((short(lane) >> 1) & 3)); }
        typedef vec<float, 8> hcn_acc;
        template <typename T>
        inline void hcn_mma(thread hcn_acc& c0, thread hcn_acc& c1, thread const vec<T, 8>& a, thread const vec<T, 8>& b0, thread const vec<T, 8>& b1) {
          constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
          mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
          auto ca = op.template get_left_input_cooperative_tensor<T, T, float>(); auto cb = op.template get_right_input_cooperative_tensor<T, T, float>();
          auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
          _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) { ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i]; }
          op.run(ca, cb, cc);
          _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) { c0[i] = cc[i]; c1[i] = cc[8 + i]; } }
        // MLX's Sigmoid functor on T.
        template <typename T> inline T hcn_sigmoid(T x) { auto y = 1 / (1 + metal::precise::exp(metal::abs(x))); return (x < 0) ? y : 1 - y; }
        """

    private static let source = """
        constexpr int D = 256, F = R / 16, CW = D / SG;
        const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
        const int tg = ORDER == 1 ? HQ * L / R - 1 - int(threadgroup_position_in_grid.x) : int(threadgroup_position_in_grid.x);
        const int head = tg % HQ, row0 = tg / HQ * R;
        const int live = row0 + R > 32 ? row0 + R : 32;                         // keys past this are masked in every row here
        const short2 fc = hcn_frag_coord(ushort(lane));
        threadgroup T sc[R * L];
        const size_t qs = size_t(q_strides[2]), ks = size_t(kk_strides[2]), vs = size_t(vv_strides[2]);
        const device T* q0 = q + size_t(head) * size_t(q_strides[1]) + size_t(row0 + fc.y) * qs + fc.x;
        const device T* k0 = kk + size_t(head / (HQ / HK)) * size_t(kk_strides[1]) + size_t(fc.y) * ks + fc.x;
        const device T* v0 = vv + size_t(head / (HQ / HK)) * size_t(vv_strides[1]) + size_t(fc.y) * vs + fc.x;
        auto two = [](vec<T, 4> a, vec<T, 4> b) { return vec<T, 8>(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]); };
        auto ld = [&](const device T* p, size_t st) { return two(*(const device vec<T, 4>*)p, *(const device vec<T, 4>*)(p + 8 * st)); };
        auto cut = [](thread const hcn_acc& c, int r) { return vec<T, 4>(T(c[4 * r]), T(c[4 * r + 1]), T(c[4 * r + 2]), T(c[4 * r + 3])); };
        // ---- scores: a SIMD group takes tiles of R rows x 32 keys
        for (int kt = sg * 32; kt < live; kt += 32 * SG) {
          hcn_acc C[2 * F];
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 2 * F; ++i) C[i] = hcn_acc(0);
          const device T* kr = k0 + size_t(kt) * ks;
          for (int s = 0; s < D; s += 16) {
            const vec<T, 8> b0 = ld(kr + s, ks), b1 = ld(kr + 16 * ks + s, ks);
            _Pragma("clang loop unroll(full)") for (int i = 0; i < F; ++i) hcn_mma<T>(C[2 * i], C[2 * i + 1], ld(q0 + size_t(i * 16) * qs + s, qs) * T(0.0625f), b0, b1); }
          _Pragma("clang loop unroll(full)") for (int i = 0; i < F; ++i) _Pragma("clang loop unroll(full)") for (int r = 0; r < 2; ++r) {
            threadgroup T* o = sc + (i * 16 + fc.y + 8 * r) * L + kt + fc.x;
            *(threadgroup vec<T, 4>*)o = cut(C[2 * i], r); *(threadgroup vec<T, 4>*)(o + 16) = cut(C[2 * i + 1], r); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- MLX's softmax_single_row: lane l holds keys 4 l ... of each 128, sums them, then the segments' sums. One SIMD group does a row.
        for (int r = sg * (R / SG); r < (sg + 1) * (R / SG); ++r) {
          const int row = row0 + r, segs = row / 128 + 1;
          threadgroup vec<T, 4>* at = (threadgroup vec<T, 4>*)(sc + r * L) + lane;
          float4 e[4]; float m = -FLT_MAX;
          _Pragma("clang loop unroll(full)") for (int g = 0; g < 4; ++g) if (g < segs) {
            const int4 j = int4(0, 1, 2, 3) + g * 128 + lane * 4;
            e[g] = select(float4(-INFINITY), float4(at[g * 32]), j <= row);
            m = max(m, max(max(e[g].x, e[g].y), max(e[g].z, e[g].w))); }
          m = simd_max(m);
          float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          _Pragma("clang loop unroll(full)") for (int g = 0; g < 4; ++g) if (g < segs) {
            const int4 j = int4(0, 1, 2, 3) + g * 128 + lane * 4;
            e[g] = select(float4(0.0f), fast::exp(e[g] - m), j <= row);
            float n = 0; n += e[g].x; n += e[g].y; n += e[g].z; n += e[g].w; part[g] = simd_sum(n); }
          const float norm = 1 / simd_sum(lane < 4 ? part[lane & 3] : 0.0f);
          _Pragma("clang loop unroll(full)") for (int g = 0; g < 4; ++g) if (g < segs) { const float4 p = e[g] * norm; at[g * 32] = vec<T, 4>(T(p.x), T(p.y), T(p.z), T(p.w)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- P V: CW of the 256 columns a SIMD group
        { constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
          mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
          constexpr int W = CW / 32;
          hcn_acc C[F * W * 2];
          _Pragma("clang loop unroll(full)") for (int i = 0; i < F * W * 2; ++i) C[i] = hcn_acc(0);
          for (int kt = 0; kt < live; kt += 16) {
            vec<T, 8> pa[F];
            _Pragma("clang loop unroll(full)") for (int i = 0; i < F; ++i) { threadgroup T* p = sc + (i * 16 + fc.y) * L + kt + fc.x; pa[i] = two(*(threadgroup vec<T, 4>*)p, *(threadgroup vec<T, 4>*)(p + 8 * L)); }
            _Pragma("clang loop unroll(full)") for (int w = 0; w < W; ++w) {
              const device T* vr = v0 + size_t(kt) * vs + sg * CW + w * 32;
              const vec<T, 8> b0 = ld(vr, vs), b1 = ld(vr + 16, vs);
              _Pragma("clang loop unroll(full)") for (int i = 0; i < F; ++i) {
                auto ca = op.template get_left_input_cooperative_tensor<T, T, float>(); auto cb = op.template get_right_input_cooperative_tensor<T, T, float>();
                auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
                thread hcn_acc& c0 = C[(i * W + w) * 2]; thread hcn_acc& c1 = C[(i * W + w) * 2 + 1];
                _Pragma("clang loop unroll(full)") for (short t = 0; t < 8; ++t) { ca[t] = pa[i][t]; cb[t] = b0[t]; cb[8 + t] = b1[t]; cc[t] = c0[t]; cc[8 + t] = c1[t]; }
                op.run(ca, cb, cc);
                _Pragma("clang loop unroll(full)") for (short t = 0; t < 8; ++t) { c0[t] = cc[t]; c1[t] = cc[8 + t]; } } } }
          _Pragma("clang loop unroll(full)") for (int i = 0; i < F; ++i) _Pragma("clang loop unroll(full)") for (int w = 0; w < 2 * W; ++w) _Pragma("clang loop unroll(full)") for (int r = 0; r < 2; ++r) {
            const int row = row0 + i * 16 + fc.y + 8 * r, col = sg * CW + w * 16 + fc.x;
            vec<T, 4> y = cut(C[i * W * 2 + w], r);
            if (GATE) { const vec<T, 4> g = *(const device vec<T, 4>*)(gate + size_t(row) * size_t(gate_strides[1]) + size_t(head) * size_t(gate_strides[2]) + col); _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t) y[t] = y[t] * hcn_sigmoid(g[t]); }
            *(device vec<T, 4>*)(out + size_t(row) * (HQ * D) + head * D + col) = y; } }
        """
}
