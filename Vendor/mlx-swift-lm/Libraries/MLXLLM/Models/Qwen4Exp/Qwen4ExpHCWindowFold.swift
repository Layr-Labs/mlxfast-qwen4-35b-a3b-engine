// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// The verify window's mixer norm and down/inject projection in one launch.
///
/// `Qwen4ExpHCWindow` runs `qwen4_hc_norm` (16 threadgroups, hardly any bytes)
/// and then, behind a barrier, `qwen4_hc_window_projection`. The norm has to
/// see every value of a stream before it can scale one of them, so nothing of
/// the projection can start early; but each projection threadgroup reads
/// every value of the window anyway. Here it forms the four streams' sums of
/// squares itself from the values in its registers, so the separate launch
/// and its barrier go away, and the weight reads are issued before that
/// reduction instead of behind it. Threadgroup 4 + g writes `hidden` and
/// `normed` for the eight groups of eight values starting at 64 * g.
///
/// The same bits: a lane's chain of four squares is one norm thread's, each
/// `simd_sum` gets the same 32 chains in the same lanes (an eight-value lane
/// holds two norm threads, so a shuffle puts them in order), and scaling,
/// products, staging and the closing sums are those of the two launches.
///
/// All four outputs are compared bit for bit with the two launches at load,
/// on three mixers' banks and per width (`matches`); a difference or a
/// launch error keeps the two launches for that width.
/// `DARKBLOOM_QWEN4_HC_WINDOW_FOLD`: `0` off; digits from 2 to 4 (`4`, `34`)
/// only those widths; otherwise every width.
enum Qwen4ExpHCWindowFold {
    static let widths: Set<Int> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_WINDOW_FOLD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "off"].contains(raw) { return [] }
        let listed = Set((2 ... 4).filter { raw.contains(String($0)) })
        return listed.isEmpty ? [2, 3, 4] : listed
    }()

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_hc_window_fold",
        inputNames: [
            "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s", "down_b",
            "inject_w", "inject_s", "inject_b",
        ],
        outputNames: ["hidden", "normed", "combined", "act"], source: source,
        header: qwen4HCActHeader + Qwen4ExpLaneSums.header + header,
        ensureRowContiguous: true)

    static func launch(tokens: Int, weightType: DType) -> MLXFast.MLXFastKernel.Launch? {
        guard widths.contains(tokens) else { return nil }
        let x = [1, tokens, 8192]
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("WT", weightType), ("TOKENS", tokens)],
            grid: (512, 132, 1), threadGroup: (512, 1, 1),
            outputShapes: [x, x, [1, tokens, 260], [1, tokens, 256]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
    }

    /// `launch` where it reproduces `reference` on every sample at four
    /// activation scales; nil (the two launches stay) otherwise.
    static func verified(
        tokens: Int, weightType: DType, samples: [[MLXArray]],
        reference: ([MLXArray]) -> [MLXArray]
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard let candidate = launch(tokens: tokens, weightType: weightType) else { return nil }
        let matched = qwen4PromptLaunchMatches("qwen4-hc-window-fold rows=\(tokens)") {
            var differing = 0
            for inputs in samples {
                for scale: Float in [1, 0.02, 37, 900] {
                    var x = inputs
                    x[0] = (inputs[0] * scale).asType(.bfloat16)
                    x[1] = (inputs[1] * scale).asType(.bfloat16)
                    let want = reference(x)
                    let got = candidate(x)
                    guard want.count == 4, got.count == 4 else { return -1 }
                    for (a, b) in zip(want, got) {
                        guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16
                        else { return -1 }
                        differing += notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                            .asType(.int32).sum().item(Int.self)
                    }
                }
            }
            return differing
        }
        return matched ? candidate : nil
    }

    private static let header = """

        template <typename T, typename WT, int W, int N, int R>
        inline void hc_window_fold(
            const device T* hyper, const device T* branch, const device T* inject,
            const device WT* weight, float eps, float inv,
            const device uint* w, const device T* scales, const device T* biases,
            device T* hidden, device T* normed, device T* combined, device T* act,
            threadgroup float* partial, threadgroup float* squares,
            uint row0, uint writer, uint sg, uint lane) {
            constexpr int blocks = 8192 / (32 * N);
            constexpr int step = blocks / 16;
            constexpr int pitch = blocks - step + 1;
            constexpr int Q = N / 4;
            constexpr int SUMS = W == 2 ? 8 : 16;
            static_assert(W >= 2 && W <= 4 && R * pitch <= 62, "HC window staging");
            static_assert(step * Q == 4, "four norm SIMD groups a SIMD group");
            static_assert(alignof(packed_ushort4) == 2, "unaligned BF16 views");
            // This SIMD group's 512 values lie in one stream.
            const uint s = sg / 4;
            uchar4 q[step][R][Q];
            float sc[step][R], bi[step][R];
            vec<WT, 4> nw[step][Q];
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < step; ++u) {
                const uint col = ((sg * step + u) * 32 + lane) * N;
                for (int r = 0; r < R; ++r) {
                    const uint p = (row0 + r) * 8192 + col;
                    for (int j = 0; j < Q; ++j) q[u][r][j] = as_type<uchar4>(w[p / 4 + j]);
                    sc[u][r] = float(scales[p / 64]);
                    bi[u][r] = float(biases[p / 64]);
                }
                for (int j = 0; j < Q; ++j) {
                    for (int k = 0; k < 4; ++k) nw[u][j][k] = weight[col + 4 * j + k];
                }
            }
            // qwen4_hc_norm's injection and its threads' sums of squares.
            vec<T, 4> h[W][step][Q];
            float chain[SUMS] = {};
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < W; ++t) {
                const T g = inject[t * 4 + s];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < step; ++u) {
                    const uint col = ((sg * step + u) * 32 + lane) * N;
                    const device packed_ushort4* hp =
                        (const device packed_ushort4*)(hyper + t * 8192 + col);
                    const device packed_ushort4* bp =
                        (const device packed_ushort4*)(branch + t * 2048 + (col - s * 2048));
                    float total[Q];
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < Q; ++j) {
                        const vec<T, 4> hv = as_type<vec<T, 4>>(ushort4(hp[j]));
                        const vec<T, 4> bv = as_type<vec<T, 4>>(ushort4(bp[j]));
                        total[j] = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            T weighted = bv[k] * g;
                            T value = hv[k] + weighted;
                            h[t][u][j][k] = value;
                            float y = static_cast<float>(value);
                            float sq = y * y;
                            total[j] = sq + total[j];
                        }
                    }
                    // Lane l of an eight-value block holds norm threads 2l and
                    // 2l + 1; a four-value block's lane l is thread l.
                    if (Q == 1) {
                        chain[t * 4 + u] = total[0];
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (int v = 0; v < 2; ++v) {
                            const ushort from = ushort(16 * v) + ushort(lane / 2);
                            const float even = simd_shuffle(total[0], from);
                            const float odd = simd_shuffle(total[Q - 1], from);
                            chain[t * 4 + u * 2 + v] = (lane & 1u) == 0u ? even : odd;
                        }
                    }
                }
            }
            const float square = qwen4_lane_sum<SUMS>(chain, lane);
            if (lane < uint(W * 4)) {
                squares[(lane / 4) * 64 + sg * 4 + lane % 4] = square;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rms[4] = {};
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < W; ++t) rms[t] = lane < 16u ? squares[t * 64 + s * 16 + lane] : 0.0f;
            qwen4_all_sum4(rms, lane);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < W; ++t) {
                float mean = rms[t] * inv;
                float shifted = mean + eps;
                rms[t] = metal::precise::rsqrt(shifted);
            }

            float lead[W * R] = {};
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < step; ++u) {
                const uint b = sg * step + u;
                const uint group = b * 32 + lane;
                const uint col = group * N;
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < W; ++t) {
                    float4 xv[Q];
                    float sum = 0.0f;
                    vec<T, 4> x[Q];
                    for (int j = 0; j < Q; ++j) {
                        for (int k = 0; k < 4; ++k) {
                            float scaled = static_cast<float>(h[t][u][j][k]) * rms[t];
                            float factor = 1.0f + static_cast<float>(nw[u][j][k]);
                            float out = scaled * factor;
                            x[j][k] = static_cast<T>(out);
                        }
                        xv[j] = float4(x[j]);
                        for (int k = 0; k < 4; ++k) sum += xv[j][k];
                    }
                    // One writer for each 128-byte line.
                    if (N == 8 && group / 8 == writer) {
                        for (int j = 0; j < Q; ++j) {
                            *(device vec<T, 4>*)(hidden + t * 8192 + col + 4 * j) = h[t][u][j];
                            *(device vec<T, 4>*)(normed + t * 8192 + col + 4 * j) = x[j];
                        }
                    }
                    for (int r = 0; r < R; ++r) {
                        float dot = 0.0f;
                        for (int j = 0; j < Q; ++j) {
                            for (int k = 0; k < 4; ++k) dot += xv[j][k] * q[u][r][j][k];
                        }
                        const float value = sc[u][r] * dot + sum * bi[u][r];
                        const int output = t * R + r;
                        if (sg == 0) lead[output] += value;
                        else partial[(output * pitch + b - step + 1) * 32 + lane] = value;
                    }
                }
            }
            if (sg == 0) {
                for (int i = 0; i < W * R; ++i) partial[i * pitch * 32 + lane] = lead[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= W * R) return;
            float acc = partial[sg * pitch * 32 + lane];
            _Pragma("clang loop unroll(full)")
            for (int i = 1; i < pitch; ++i) acc += partial[(sg * pitch + i) * 32 + lane];
            acc = simd_sum(acc);
            if (lane == 0) {
                const uint token = sg / R;
                const uint row = row0 + sg % R;
                const T value = T(acc);
                combined[token * 260 + (N == 8 ? 0 : 256) + row] = value;
                if (N == 8) act[token * 256 + row] = hca_activate(value);
            }
        }
        """

    private static let source = """
        const uint tg = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup float partial[TOKENS * 62 * 32];
        threadgroup float squares[TOKENS * 64];
        // Give the four longer, 64-block chains the first group indices.
        if (tg < 4) {
            hc_window_fold<T, WT, TOKENS, 4, 1>(hyper, branch, inject, weight, eps[0], inv[0],
                inject_w, inject_s, inject_b, hidden, normed, combined, act, partial, squares,
                tg, 0, sg, lane);
        } else {
            hc_window_fold<T, WT, TOKENS, 8, 2>(hyper, branch, inject, weight, eps[0], inv[0],
                down_w, down_s, down_b, hidden, normed, combined, act, partial, squares,
                2 * (tg - 4), tg - 4, sg, lane);
        }
        """
}
