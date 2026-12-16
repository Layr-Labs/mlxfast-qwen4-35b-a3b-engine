// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact Metal fusions for Qwen4-Exp Per-Layer Embedding (PLE, layer 1):
//   1. `Qwen4ExpPLEMixFusion` (`qwen4_ple_mix_fused`):
//      Replaces 13 launches in `Qwen4ExpPLELayer.mix` (normKey, normQuery,
//      keys*queries, row sum, /sqrt(D), abs, maximum, sqrt, sign, *, sigmoid,
//      *values, normConv) with ONE exact 512-thread Metal launch matching both
//      `Qwen4ExpRMSNormKernel.simdGroupsKernel` and MLX `row_reduce` bit-for-bit.
//      Kill switch: `DARKBLOOM_QWEN4_PLE_MIX_FUSION=0`.
//   2. `Qwen4ExpPLEConvFusion` (`qwen4_ple_dilated_conv_silu_add`):
//      Replaces `concatenated([convState, normed])` + MLX `implicit_gemm_conv_2d`
//      (which launches 8,192 1x1 groups on decode and 131,072 on prefill due to
//      dilation=3) + `silu` + `gated + convOut` + duplicate state concat /
//      captured `convStack` assembly with ONE coalesced Metal launch using the
//      exact same `simdgroup_matrix<float, 8, 8>` `simdgroup_multiply_accumulate`
//      operands as `steel_conv.h` (8 channels per simdgroup, diagonal MMA).
//      Kill switch: `DARKBLOOM_QWEN4_PLE_CONV_FUSION=0`.
//
// Both fusions self-check bit-for-bit against the exact stock operations at
// model load (`preCheck`) or first use, falling back cleanly on any mismatch.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEMixFusion {
    static let environmentKey = "DARKBLOOM_QWEN4_PLE_MIX_FUSION"

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    static let supportedHiddenSize = 2048
    static let supportedHCCount = 4
    /// The stock norms run `Qwen4ExpRMSNormKernel` (what the self-check compares
    /// against) only up to its row cap; larger rows keep the stock mix.
    static let maxRows = Qwen4ExpRMSNormKernel.maxRows

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Int: Bool] = [:]

    static func apply(
        keyOut: MLXArray,
        valueOut: MLXArray,
        hidden: MLXArray,
        normKey: Qwen4ExpRMSNorm,
        normQuery: Qwen4ExpRMSNorm,
        normConv: Qwen4ExpRMSNorm,
        hcCount: Int,
        hiddenSize: Int
    ) -> (gated: MLXArray, normed: MLXArray)? {
        guard isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            hcCount == supportedHCCount,
            hiddenSize == supportedHiddenSize,
            hidden.ndim == 3, keyOut.shape == hidden.shape, valueOut.ndim == 3,
            hidden.dim(2) == hcCount * hiddenSize,
            valueOut.dim(0) == hidden.dim(0), valueOut.dim(1) == hidden.dim(1),
            valueOut.dim(2) == hiddenSize,
            hidden.dtype == .bfloat16, keyOut.dtype == .bfloat16, valueOut.dtype == .bfloat16,
            normKey.eps == normQuery.eps, normKey.eps == normConv.eps,
            normKey.weight.shape == [hcCount * hiddenSize],
            normQuery.weight.shape == [hcCount * hiddenSize],
            normConv.weight.shape == [hcCount * hiddenSize]
        else { return nil }
        let rows = hidden.dim(0) * hidden.dim(1) * hcCount
        guard rows >= 1, rows <= maxRows else { return nil }
        let looped = rows < 32 ? 1 : 0
        guard ensureVerdict(
            looped: looped, normKey: normKey, normQuery: normQuery, normConv: normConv,
            when: "first use")
        else { return nil }
        return launch(
            keyOut: keyOut, valueOut: valueOut, hidden: hidden,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            looped: looped)
    }

    static func preCheck(
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm
    ) -> (checked: Int, failed: Int) {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            normKey.eps == normQuery.eps, normKey.eps == normConv.eps,
            normKey.weight.shape == [supportedHCCount * supportedHiddenSize],
            normQuery.weight.shape == [supportedHCCount * supportedHiddenSize],
            normConv.weight.shape == [supportedHCCount * supportedHiddenSize]
        else { return (0, 0) }
        var checked = 0
        var failed = 0
        for looped in [1, 0] {
            if lock.withLock({ verdicts[looped] }) != nil { continue }
            checked += 1
            if !ensureVerdict(
                looped: looped, normKey: normKey, normQuery: normQuery, normConv: normConv,
                when: "load")
            {
                failed += 1
            }
        }
        return (checked, failed)
    }

    private static func ensureVerdict(
        looped: Int,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        when: String
    ) -> Bool {
        if let known = lock.withLock({ verdicts[looped] }) { return known }
        let ok = selfCheck(
            looped: looped, normKey: normKey, normQuery: normQuery, normConv: normConv)
        lock.withLock { verdicts[looped] = ok }
        let msg =
            "[qwen4-ple-mix] "
            + (ok ? "self-check ok (\(when)) looped=\(looped)\n"
                : "self-check MISMATCH (\(when)) looped=\(looped): keeps stock mix\n")
        FileHandle.standardError.write(Data(msg.utf8))
        return ok
    }

    private static func selfCheck(
        looped: Int,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm
    ) -> Bool {
        let width = looped == 1 ? 4 : 8
        let kProbe =
            (MLXRandom.normal([1, width, 8192], key: MLXRandom.key(UInt64(6_101 + width)))
            * Float(0.5)).asType(.bfloat16)
        let vProbe =
            (MLXRandom.normal([1, width, 2048], key: MLXRandom.key(UInt64(6_201 + width)))
            * Float(0.5)).asType(.bfloat16)
        let hProbe =
            (MLXRandom.normal([1, width, 8192], key: MLXRandom.key(UInt64(6_301 + width)))
            * Float(0.5)).asType(.bfloat16)
        let got = launch(
            keyOut: kProbe, valueOut: vProbe, hidden: hProbe,
            normKey: normKey, normQuery: normQuery, normConv: normConv, looped: looped)
        // Exact reference matching `Qwen4ExpPLELayer.mix`.
        let keys = normKey(kProbe).reshaped(1, width, 4, 2048)
        let queries = normQuery(hProbe).reshaped(1, width, 4, 2048)
        var gate = (keys * queries).sum(axis: -1, keepDims: true)
        gate = gate / sqrt(Float(2048))
        let floor = MLXArray(Float(1e-6)).asType(gate.dtype)
        gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), floor))
        let wantGated = (sigmoid(gate) * vProbe.expandedDimensions(axis: -2)).reshaped(hProbe.shape)
        let wantNormed = normConv(wantGated)
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got.gated, got.normed, wantGated, wantNormed)
        guard got.gated.shape == wantGated.shape, got.normed.shape == wantNormed.shape,
            got.gated.dtype == .bfloat16, wantGated.dtype == .bfloat16,
            got.normed.dtype == .bfloat16, wantNormed.dtype == .bfloat16
        else { return false }
        let diffG = notEqual(got.gated.view(dtype: .uint16), wantGated.view(dtype: .uint16))
            .asType(.int32).sum().item(Int.self)
        let diffN = notEqual(got.normed.view(dtype: .uint16), wantNormed.view(dtype: .uint16))
            .asType(.int32).sum().item(Int.self)
        return diffG == 0 && diffN == 0
    }

    private nonisolated(unsafe) static let sqrtDConst: MLXArray = {
        let arr = MLXArray(sqrt(Float(2048))).asType(.bfloat16).reshaped([1])
        eval(arr)
        return arr
    }()
    private nonisolated(unsafe) static let floorConst: MLXArray = {
        let arr = MLXArray(Float(1e-6)).asType(.bfloat16).reshaped([1])
        eval(arr)
        return arr
    }()

    private static func launch(
        keyOut: MLXArray,
        valueOut: MLXArray,
        hidden: MLXArray,
        normKey: Qwen4ExpRMSNorm,
        normQuery: Qwen4ExpRMSNorm,
        normConv: Qwen4ExpRMSNorm,
        looped: Int
    ) -> (gated: MLXArray, normed: MLXArray) {
        let rows = hidden.dim(0) * hidden.dim(1) * supportedHCCount
        let outputs = kernel(
            [
                keyOut, valueOut, hidden,
                normKey.weight, normQuery.weight, normConv.weight,
                MLXArray([normKey.eps]), sqrtDConst, floorConst,
            ],
            template: [
                ("T", hidden.dtype),
                ("D", supportedHiddenSize),
                ("HC", supportedHCCount),
                ("LOOPED", looped),
            ],
            grid: (512, 1, rows),
            threadGroup: (512, 1, 1),
            outputShapes: [hidden.shape, hidden.shape],
            outputDTypes: [hidden.dtype, hidden.dtype])
        return (outputs[0], outputs[1])
    }

    private static let kernelHeader = """
        struct PleFusionSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_mix_fused",
        inputNames: [
            "k_in", "v_in", "q_in", "wk", "wq", "wc", "eps", "sqrt_d", "floor_val",
        ],
        outputNames: ["gated_out", "normed_out"],
        source: """
            constexpr int N_READS = 4;
            constexpr int NS = 16;
            threadgroup float partials_k[NS];
            threadgroup float partials_q[NS];
            threadgroup float partials_c[NS];
            threadgroup T dot_partials[NS];

            const uint lane = thread_index_in_simdgroup;
            const uint v = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.z;
            const uint g = row % uint(HC);
            const uint tok = row / uint(HC);
            const int t = int(v) * 32 + int(lane);
            const size_t row_base = size_t(row) * D;
            const size_t w_base = size_t(g) * D;

            float kv[N_READS];
            float qv[N_READS];
            float total_k = 0.0f;
            float total_q = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int idx = t * N_READS + i;
                const float kf = static_cast<float>(k_in[row_base + size_t(idx)]);
                const float qf = static_cast<float>(q_in[row_base + size_t(idx)]);
                kv[i] = kf;
                qv[i] = qf;
                const float ksq = kf * kf;
                const float qsq = qf * qf;
                total_k = ksq + total_k;
                total_q = qsq + total_q;
              }
              total_k = 0.0f + total_k;
              total_q = 0.0f + total_q;
            }
            const float partial_k = simd_sum(total_k);
            const float partial_q = simd_sum(total_q);
            if (lane == 0) {
              partials_k[v] = partial_k;
              partials_q[v] = partial_q;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sum_k = simd_sum(int(lane) < NS ? partials_k[lane] : 0.0f);
            const float sum_q = simd_sum(int(lane) < NS ? partials_q[lane] : 0.0f);
            float inv_k;
            float inv_q;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean_k = sum_k * (1.0f / float(D));
              const float mean_q = sum_q * (1.0f / float(D));
              inv_k = metal::precise::rsqrt(mean_k + eps[0]);
              inv_q = metal::precise::rsqrt(mean_q + eps[0]);
            }

            T k_norm[N_READS];
            T q_norm[N_READS];
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int idx = t * N_READS + i;
                const float kn = kv[i] * inv_k;
                const float qn = qv[i] * inv_q;
                const float ks = 1.0f + static_cast<float>(wk[w_base + size_t(idx)]);
                const float qs = 1.0f + static_cast<float>(wq[w_base + size_t(idx)]);
                k_norm[i] = static_cast<T>(kn * ks);
                q_norm[i] = static_cast<T>(qn * qs);
              }
            }

            // Exact MLX `(keys * queries).sum(axis: -1)` in T (bfloat16) with
            // threadgroup_size = 512, N_READS = 4.
            T dsum = static_cast<T>(0);
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const T prod = k_norm[i] * q_norm[i];
                dsum = prod + dsum;
              }
              if (LOOPED != 0) {
                dsum = static_cast<T>(0) + dsum;
              }
            }
            const T d_partial = static_cast<T>(simd_sum(static_cast<float>(dsum)));
            if (lane == 0) {
              dot_partials[v] = d_partial;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            T gate = static_cast<T>(
                simd_sum(int(lane) < NS ? static_cast<float>(dot_partials[lane]) : 0.0f));
            gate = gate / sqrt_d[0];
            const T sgn = static_cast<T>((gate > static_cast<T>(0)) - (gate < static_cast<T>(0)));
            const T ag = metal::abs(gate);
            const T fl = floor_val[0];
            const T clamped = metal::isnan(static_cast<float>(ag)) ? ag : (ag > fl ? ag : fl);
            const T sq = metal::precise::sqrt(clamped);
            gate = sgn * sq;
            const T sig_gate = PleFusionSigmoid()(gate);

            const size_t v_base = size_t(tok) * D;
            float gv[N_READS];
            float total_c = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int idx = t * N_READS + i;
                const T g_val = sig_gate * v_in[v_base + size_t(idx)];
                gated_out[row_base + size_t(idx)] = g_val;
                const float gf = static_cast<float>(g_val);
                gv[i] = gf;
                const float gsq = gf * gf;
                total_c = gsq + total_c;
              }
              total_c = 0.0f + total_c;
            }
            const float partial_c = simd_sum(total_c);
            if (lane == 0) {
              partials_c[v] = partial_c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sum_c = simd_sum(int(lane) < NS ? partials_c[lane] : 0.0f);
            float inv_c;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean_c = sum_c * (1.0f / float(D));
              inv_c = metal::precise::rsqrt(mean_c + eps[0]);
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int idx = t * N_READS + i;
                const float cn = gv[i] * inv_c;
                const float cs = 1.0f + static_cast<float>(wc[w_base + size_t(idx)]);
                normed_out[row_base + size_t(idx)] = static_cast<T>(cn * cs);
              }
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)
}

enum Qwen4ExpPLEConvFusion {
    static let environmentKey = "DARKBLOOM_QWEN4_PLE_CONV_FUSION"

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    static let supportedChannels = 8192
    static let supportedKernelSize = 4
    static let supportedDilation = 3
    static let supportedStateLen = 9

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdict: Bool?

    /// Fused dilated depthwise `conv1d` + `silu` + `gated + convOut` for
    /// single-stream PLE (`B == 1, C == 8192, K == 4, dilation == 3, state == 9`).
    ///
    /// - `mode == 0`: `output` only (`L >= 9`; caller takes `normed[(-9)...]` as new state).
    /// - `mode == 1`: `output` + `newConvState [1, 9, 8192]` (`L < 9`, non-captured).
    /// - `mode == 2`: `output` + `convStack [L, 9, 8192]` (captured MTP verify).
    static func apply(
        convState: MLXArray,
        normed: MLXArray,
        gated: MLXArray,
        conv1d: Conv1d,
        mode: Int
    ) -> (output: MLXArray, stateOut: MLXArray?)? {
        guard isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            (0 ... 2).contains(mode),
            conv1d.bias == nil,
            conv1d.stride == 1, conv1d.padding == 0,
            conv1d.dilation == supportedDilation,
            conv1d.groups == supportedChannels,
            conv1d.weight.shape == [supportedChannels, supportedKernelSize, 1],
            conv1d.weight.dtype == .bfloat16,
            convState.shape == [1, supportedStateLen, supportedChannels],
            normed.ndim == 3, normed.dim(0) == 1, normed.dim(2) == supportedChannels,
            gated.shape == normed.shape,
            convState.dtype == .bfloat16, normed.dtype == .bfloat16, gated.dtype == .bfloat16
        else { return nil }
        let length = normed.dim(1)
        guard length >= 1 else { return nil }
        if mode == 1 { guard length < supportedStateLen else { return nil } }
        guard ensureVerdict(conv1d: conv1d, when: "first use") else { return nil }
        return launch(
            convState: convState, normed: normed, gated: gated,
            weight: conv1d.weight, length: length, mode: mode)
    }

    static func preCheck(conv1d: Conv1d) -> (checked: Int, failed: Int) {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            conv1d.bias == nil, conv1d.stride == 1, conv1d.padding == 0,
            conv1d.dilation == supportedDilation, conv1d.groups == supportedChannels,
            conv1d.weight.shape == [supportedChannels, supportedKernelSize, 1],
            conv1d.weight.dtype == .bfloat16
        else { return (0, 0) }
        if lock.withLock({ verdict }) != nil { return (0, 0) }
        let ok = ensureVerdict(conv1d: conv1d, when: "load")
        return (1, ok ? 0 : 1)
    }

    private static func ensureVerdict(conv1d: Conv1d, when: String) -> Bool {
        if let known = lock.withLock({ verdict }) { return known }
        let ok = selfCheck(conv1d: conv1d)
        lock.withLock { verdict = ok }
        let msg =
            "[qwen4-ple-conv] "
            + (ok ? "self-check ok (\(when)) dilated-mma\n"
                : "self-check MISMATCH (\(when)) dilated-mma: keeps stock conv1d\n")
        FileHandle.standardError.write(Data(msg.utf8))
        return ok
    }

    private static func selfCheck(conv1d: Conv1d) -> Bool {
        let width = 8
        let stProbe =
            (MLXRandom.normal([1, supportedStateLen, supportedChannels], key: MLXRandom.key(7_101))
            * Float(0.5)).asType(.bfloat16)
        let xProbe =
            (MLXRandom.normal([1, width, supportedChannels], key: MLXRandom.key(7_201))
            * Float(0.5)).asType(.bfloat16)
        let gProbe =
            (MLXRandom.normal([1, width, supportedChannels], key: MLXRandom.key(7_301))
            * Float(0.5)).asType(.bfloat16)
        let got = launch(
            convState: stProbe, normed: xProbe, gated: gProbe,
            weight: conv1d.weight, length: width, mode: 2)
        let convIn = concatenated([stProbe, xProbe], axis: 1)
        let wantOut = gProbe + silu(conv1d(convIn))
        let wantStack = concatenated(
            (0 ..< width).map { pos in
                convIn[0 ..< 1, (pos + 1) ..< (pos + 1 + supportedStateLen), 0...]
            }, axis: 0)
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got.output, got.stateOut!, wantOut, wantStack)
        guard got.output.shape == wantOut.shape, got.stateOut!.shape == wantStack.shape,
            got.output.dtype == .bfloat16, wantOut.dtype == .bfloat16
        else { return false }
        let diffOut = notEqual(got.output.view(dtype: .uint16), wantOut.view(dtype: .uint16))
            .asType(.int32).sum().item(Int.self)
        let diffStack = notEqual(
            got.stateOut!.view(dtype: .uint16), wantStack.view(dtype: .uint16)
        ).asType(.int32).sum().item(Int.self)
        return diffOut == 0 && diffStack == 0
    }

    private static func launch(
        convState: MLXArray,
        normed: MLXArray,
        gated: MLXArray,
        weight: MLXArray,
        length: Int,
        mode: Int
    ) -> (output: MLXArray, stateOut: MLXArray?) {
        // 8 channels per simdgroup, 4 simdgroups (128 threads) per threadgroup
        // -> 256 threadgroups along X cover all 8192 channels; each simdgroup
        // processes up to 8 tokens along Y, reusing weight matrix B in registers.
        let tTiles = (length + 7) / 8
        let stateShape: [Int]
        switch mode {
        case 1: stateShape = [1, supportedStateLen, supportedChannels]
        case 2: stateShape = [length, supportedStateLen, supportedChannels]
        default: stateShape = [1]
        }
        let outputs = kernel(
            [convState, normed, gated, weight, MLXArray(Int32(length))],
            template: [
                ("T", normed.dtype),
                ("C", supportedChannels),
                ("STATE_LEN", supportedStateLen),
                ("DIL", supportedDilation),
                ("MODE", mode),
            ],
            grid: (128 * (supportedChannels / 32), tTiles, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, length, supportedChannels], stateShape],
            outputDTypes: [normed.dtype, normed.dtype])
        return (outputs[0], mode == 0 ? nil : outputs[1])
    }

    private static let kernelHeader = """
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>

        struct PleConvSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_dilated_conv_silu_add",
        inputNames: ["st", "xin", "gated", "w", "len"],
        outputNames: ["out", "state_out"],
        source: """
            const uint sg_global = threadgroup_position_in_grid.x * 4
                + simdgroup_index_in_threadgroup;
            const uint c0 = sg_global * 8;
            if (c0 >= uint(C)) { return; }

            const uint simd_lid = thread_index_in_simdgroup;
            const short qid = short(simd_lid) / 4;
            const short fm = (qid & 4) + ((short(simd_lid) / 2) % 4);
            const short fn = (qid & 2) * 2 + (short(simd_lid) % 2) * 2;
            const bool is_diag0 = (fm == fn);
            const bool is_diag1 = (fm == fn + 1);

            // Load 4x8 channel weights into 8x8 simdgroup_matrix B once for the
            // whole 8-token tile: B[k][ch] = w[(c0 + ch) * 4 + k] for k < 4, 0 else.
            metal::simdgroup_matrix<float, 8, 8> B_mat;
            if (fm < 4) {
              B_mat.thread_elements()[0] =
                  static_cast<float>(w[(size_t(c0) + size_t(fn)) * 4 + size_t(fm)]);
              B_mat.thread_elements()[1] =
                  static_cast<float>(w[(size_t(c0) + size_t(fn + 1)) * 4 + size_t(fm)]);
            } else {
              B_mat.thread_elements()[0] = 0.0f;
              B_mat.thread_elements()[1] = 0.0f;
            }

            const int L = int(len);
            const int t0 = int(threadgroup_position_in_grid.y) * 8;
            const int t_end = min(t0 + 8, L);
            const size_t ch_a = size_t(c0) + size_t(fm);

            for (int t = t0; t < t_end; ++t) {
              metal::simdgroup_matrix<float, 8, 8> A_mat;
              if (fn < 4) {
                const int r0 = t + int(fn) * DIL;
                const int r1 = t + int(fn + 1) * DIL;
                const T v0 = (r0 < STATE_LEN)
                    ? st[size_t(r0) * C + ch_a]
                    : xin[size_t(r0 - STATE_LEN) * C + ch_a];
                const T v1 = (r1 < STATE_LEN)
                    ? st[size_t(r1) * C + ch_a]
                    : xin[size_t(r1 - STATE_LEN) * C + ch_a];
                A_mat.thread_elements()[0] = static_cast<float>(v0);
                A_mat.thread_elements()[1] = static_cast<float>(v1);
              } else {
                A_mat.thread_elements()[0] = 0.0f;
                A_mat.thread_elements()[1] = 0.0f;
              }

              metal::simdgroup_matrix<float, 8, 8> C_mat;
              C_mat.thread_elements()[0] = 0.0f;
              C_mat.thread_elements()[1] = 0.0f;
              metal::simdgroup_multiply_accumulate(C_mat, A_mat, B_mat, C_mat);

              if (is_diag0 || is_diag1) {
                #pragma clang fp contract(off)
                const float acc = is_diag0
                    ? C_mat.thread_elements()[0]
                    : C_mat.thread_elements()[1];
                const T conv_val = static_cast<T>(acc);
                const T silu_val = conv_val * PleConvSigmoid()(conv_val);
                const size_t o_idx = size_t(t) * C + ch_a;
                out[o_idx] = gated[o_idx] + silu_val;
              }

              if (MODE == 2) {
                for (int elem = int(simd_lid); elem < STATE_LEN * 8; elem += 32) {
                  const int s = elem >> 3;
                  const int ch = elem & 7;
                  const int r = t + 1 + s;
                  const size_t c_idx = size_t(c0) + size_t(ch);
                  const T sv = (r < STATE_LEN)
                      ? st[size_t(r) * C + c_idx]
                      : xin[size_t(r - STATE_LEN) * C + c_idx];
                  state_out[(size_t(t) * STATE_LEN + size_t(s)) * C + c_idx] = sv;
                }
              }
            }

            if (MODE == 1 && t0 == 0) {
              for (int elem = int(simd_lid); elem < STATE_LEN * 8; elem += 32) {
                const int s = elem >> 3;
                const int ch = elem & 7;
                const int r = L + s;
                const size_t c_idx = size_t(c0) + size_t(ch);
                const T sv = (r < STATE_LEN)
                    ? st[size_t(r) * C + c_idx]
                    : xin[size_t(r - STATE_LEN) * C + c_idx];
                state_out[size_t(s) * C + c_idx] = sv;
              }
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)
}
