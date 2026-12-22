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
import Foundation
import MLX

public enum CBv2Qwen4PromptAttention {
    public static let rows = 512
    static let heads = 16, keyHeads = 2, headDim = 256
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_ATTENTION_ONE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    private static let lock = NSLock()
    nonisolated(unsafe) private static var chosen = false
    nonisolated(unsafe) private static var chosenConfig: (r: Int, sg: Int) = (16, 4)
    private static let tileRaceEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PROMPT_ATTENTION_TILES"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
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

    private static func launch(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ gate: MLXArray?, r: Int? = nil, sg: Int? = nil) -> MLXArray {
        let cfg = (r: r ?? chosenConfig.r, sg: sg ?? chosenConfig.sg)
        let tg = cfg.sg * 32
        return kernel(
            [q, k, v, gate ?? q],
            template: [("T", DType.bfloat16), ("L", rows), ("HQ", heads), ("HK", keyHeads), ("R", cfg.r), ("SG", cfg.sg), ("ORDER", 1), ("GATE", gate == nil ? 0 : 1)],
            grid: (heads * (rows / cfg.r) * tg, 1, 1), threadGroup: (tg, 1, 1), outputShapes: [[1, rows, heads, headDim]],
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
        lock.withLock { chosen = false; chosenConfig = (16, 4) }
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
        let result = try? withError { fault -> (won: Bool, ratio: Double, cfg: (r: Int, sg: Int)) in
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
            guard same == probes else { return (false, 1, (16, 4)) }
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
            var bestCfg = (r: 16, sg: 4)
            if ratio <= 0.97, tileRaceEnabled {
                func passCfg(_ cfg: (r: Int, sg: Int)) throws -> UInt64 {
                    var last = sets[0][0]
                    for x in sets { last = x[0] + launch(last, x[1], x[2], x[3], r: cfg.r, sg: cfg.sg) * zero }
                    let t = DispatchTime.now().uptimeNanoseconds
                    try checkedEval(last)
                    return DispatchTime.now().uptimeNanoseconds - t
                }
                for cand in [(r: 32, sg: 4), (r: 32, sg: 8), (r: 16, sg: 8)] {
                    var ok = true
                    for (i, size) in [Float(0.25), 1, 1, 2, 6].enumerated() where ok {
                        let x = inputs(UInt64(i), size)
                        for gate in [x[3], nil] {
                            let a = launch(x[0], x[1], x[2], gate, r: cand.r, sg: cand.sg), b = blocks(x[0], x[1], x[2], gate)
                            let equal = arrayEqual(contiguous(a).view(dtype: .uint16), contiguous(b).view(dtype: .uint16))
                            try checkedEval(equal)
                            if !equal.item(Bool.self) { ok = false; break }
                        }
                    }
                    guard ok else { continue }
                    var cRatios = [Double]()
                    for i in 0 ..< 12 {
                        let firstCand = i % 2 == 0
                        let a = try passCfg(firstCand ? cand : bestCfg)
                        let b = try passCfg(firstCand ? bestCfg : cand)
                        if i >= 2 { cRatios.append(firstCand ? Double(a) / Double(b) : Double(b) / Double(a)) }
                    }
                    if cRatios.sorted()[cRatios.count / 2] <= 0.99 { bestCfg = cand }
                }
            }
            return (ratio <= 0.97, ratio, bestCfg)
        }
        lock.withLock {
            chosen = result?.0 == true
            if let cfg = result?.2 { chosenConfig = cfg }
        }
        FileHandle.standardError.write(
            Data(
                String(
                    format: "[qwen4-prompt-attention] %d of %d probes same bits, one launch against the blocks %.4f: %@, %.0f ms\n", same, probes,
                    result?.ratio ?? 0, result == nil ? "launch error, blocks kept" : (isServed ? "served R=\(chosenConfig.r) SG=\(chosenConfig.sg)" : "blocks kept"),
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
