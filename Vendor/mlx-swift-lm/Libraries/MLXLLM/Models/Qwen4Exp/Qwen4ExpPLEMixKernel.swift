// Copyright © 2026 Eigen Labs.
//
// Fused PLE post-projection mixer (`normKey` + `normQuery` + dot + gate +
// `normConv`) in ONE launch for both decode/verify windows and prefill chunks.
//
// Each `(token, stream)` slice is an independent `hiddenSize`-wide row (`2048`
// for A3B, `TG = 512`, `NS = 16` SIMD groups, `N_READS = 4` consecutive values
// per thread):
//   1. `normKey(rawKeys)` and `normQuery(hidden)` run in registers with
//      `Qwen4ExpRMSNormKernel.simdGroupsKernel`'s exact FP32 sum-of-squares and
//      two-stage `simd_sum`, sharing a single threadgroup barrier;
//   2. `prod = kn * qn` in BF16, reduced with MLX's `row_reduce` BF16 sum order
//      (`N_READS = 4` per thread, BF16 `simd_sum`, threadgroup partials, BF16
//      `simd_sum` + `+0` fold);
//   3. `gate = sigmoid(sign(g) * sqrt(max(|g|, floor)))`, `g = dot / divisor`,
//      using MLX's exact `Divide`, `Abs`, `Maximum`, `Sqrt`, `Sign`, `Sigmoid`,
//      and `Multiply` functors in BF16;
//   4. `gated = gate * values` written to `out_gated` while accumulating
//      `normConv(gated)`'s FP32 sum of squares in registers, writing
//      `out_normed` after one barrier.
//
// Eliminates 5 kernel launches per PLE call and all intermediate `keys`,
// `queries`, `keys * queries`, `dot` DRAM reads/writes (~400 MB saved on a 4K
// prompt). Enabled only after `preCheck` matches the reference graph bit for
// bit at load time across `< 32` and `>= 32` row counts.
// Kill switch: `DARKBLOOM_QWEN4_PLE_FUSED_MIX=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEMixKernel {
    static let envFlag = "DARKBLOOM_QWEN4_PLE_FUSED_MIX"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct GeometryKey: Hashable {
        let hiddenSize: Int
        let hcCount: Int
        let weightDType: DType
        let epsBits: UInt32
    }

    private struct LaunchKey: Hashable {
        let hiddenSize: Int
        let hcCount: Int
        let weightDType: DType
        let batch: Int
        let tokens: Int
    }

    private struct Constants {
        let eps: MLXArray
        let divisor: MLXArray
        let floor: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [GeometryKey: Bool] = [:]
    nonisolated(unsafe) private static var pair8Verdicts: [GeometryKey: Bool] = [:]
    nonisolated(unsafe) private static var constantsCache: [GeometryKey: Constants] = [:]
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var pair8LaunchCache:
        [GeometryKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func constants(for key: GeometryKey, eps: Float) -> Constants {
        lock.withLock {
            if let cached = constantsCache[key] { return cached }
            let epsArr = MLXArray([eps])
            let divArr = MLXArray([Float32(sqrt(Float(key.hiddenSize)))]).asType(.bfloat16)
            let flrArr = MLXArray([Float(1e-6)]).asType(.bfloat16)
            eval(epsArr, divArr, flrArr)
            let made = Constants(eps: epsArr, divisor: divArr, floor: flrArr)
            constantsCache[key] = made
            return made
        }
    }

    static func covers(
        hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> Bool {
        let width = hcCount * hiddenSize
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            hcCount == 4, hiddenSize == 2_048,
            hidden.ndim == 3, rawKeys.shape == hidden.shape,
            hidden.dim(2) == width,
            values.ndim == 3, values.dim(0) == hidden.dim(0),
            values.dim(1) == hidden.dim(1), values.dim(2) == hiddenSize,
            hidden.dtype == .bfloat16, rawKeys.dtype == .bfloat16, values.dtype == .bfloat16,
            normKey.groupSize == hiddenSize, normQuery.groupSize == hiddenSize,
            normConv.groupSize == hiddenSize,
            normKey.weight.shape == [width], normQuery.weight.shape == [width],
            normConv.weight.shape == [width],
            normKey.weight.dtype == normQuery.weight.dtype,
            normKey.weight.dtype == normConv.weight.dtype,
            [.bfloat16, .float32].contains(normKey.weight.dtype),
            normKey.eps == normQuery.eps, normKey.eps == normConv.eps
        else { return false }
        let totalRows = hidden.dim(0) * hidden.dim(1) * hcCount
        return totalRows >= 1 && totalRows <= 65_535
    }

    static func apply(
        hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> (gated: MLXArray, normed: MLXArray)? {
        guard covers(
            hidden: hidden, rawKeys: rawKeys, values: values,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            hcCount: hcCount, hiddenSize: hiddenSize),
            Qwen4ExpDecodeProfile.dumpDirectory == nil
        else { return nil }
        let gKey = GeometryKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            epsBits: normKey.eps.bitPattern)
        guard lock.withLock({ verdicts[gKey] == true }) else { return nil }
        return launchUnchecked(
            hidden: hidden, rawKeys: rawKeys, values: values,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
    }

    static func isPair8Ready(
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> Bool {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            hcCount == 4, hiddenSize == 2_048,
            normKey.weight.dtype == normQuery.weight.dtype,
            normKey.weight.dtype == normConv.weight.dtype,
            normKey.eps == normQuery.eps, normKey.eps == normConv.eps
        else { return false }
        let gKey = GeometryKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            epsBits: normKey.eps.bitPattern)
        return lock.withLock { pair8Verdicts[gKey] == true }
    }

    /// Fused 8-token PLE mix taking `hiddenA [1, 4, 8192]` and `hiddenB [1, 4, 8192]`
    /// directly (zero concat) alongside paired `[1, 8, *]` `rawKeys` and `values`.
    static func applyPair8(
        hiddenA: MLXArray, hiddenB: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> (gated: MLXArray, normed: MLXArray)? {
        let width = hcCount * hiddenSize
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            hcCount == 4, hiddenSize == 2_048,
            hiddenA.shape == [1, 4, width], hiddenB.shape == [1, 4, width],
            rawKeys.shape == [1, 8, width], values.shape == [1, 8, hiddenSize],
            hiddenA.dtype == .bfloat16, hiddenB.dtype == .bfloat16,
            rawKeys.dtype == .bfloat16, values.dtype == .bfloat16
        else { return nil }
        let gKey = GeometryKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            epsBits: normKey.eps.bitPattern)
        guard lock.withLock({ pair8Verdicts[gKey] == true }) else { return nil }
        return launchPair8Unchecked(
            hiddenA: hiddenA, hiddenB: hiddenB, rawKeys: rawKeys, values: values,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
    }

    private static func launchPair8Unchecked(
        hiddenA: MLXArray, hiddenB: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int, gKey: GeometryKey
    ) -> (gated: MLXArray, normed: MLXArray) {
        let width = hcCount * hiddenSize
        let consts = constants(for: gKey, eps: normKey.eps)
        let launch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let cached = pair8LaunchCache[gKey] { return cached }
            let built = pair8Kernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("WT", normKey.weight.dtype),
                    ("D", hiddenSize), ("HC", hcCount), ("TG", 512),
                ],
                grid: (512, 1, 8 * hcCount),
                threadGroup: (512, 1, 1),
                outputShapes: [[1, 8, width], [1, 8, width]],
                outputDTypes: [.bfloat16, .bfloat16])
            if pair8LaunchCache.count < 32 { pair8LaunchCache[gKey] = built }
            return built
        }
        let outputs = launch([
            hiddenA, hiddenB, rawKeys, values,
            normKey.weight, normQuery.weight, normConv.weight,
            consts.eps, consts.divisor, consts.floor,
        ])
        return (outputs[0], outputs[1])
    }

    private static func launchUnchecked(
        hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int, gKey: GeometryKey
    ) -> (gated: MLXArray, normed: MLXArray) {
        let batch = hidden.dim(0)
        let tokens = hidden.dim(1)
        let width = hcCount * hiddenSize
        let totalRows = batch * tokens * hcCount
        let consts = constants(for: gKey, eps: normKey.eps)
        let lKey = LaunchKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            batch: batch, tokens: tokens)
        let launch: MLXFast.MLXFastKernel.Launch
        if let cached = lock.withLock({ launchCache[lKey] }) {
            launch = cached
        } else {
            let built = kernel.prepare(
                template: [
                    ("T", DType.bfloat16),
                    ("WT", normKey.weight.dtype),
                    ("D", hiddenSize),
                    ("HC", hcCount),
                    ("TG", 512),
                ],
                grid: (512, 1, totalRows),
                threadGroup: (512, 1, 1),
                outputShapes: [[batch, tokens, width], [batch, tokens, width]],
                outputDTypes: [.bfloat16, .bfloat16])
            lock.withLock {
                if launchCache.count < 128 {
                    launchCache[lKey] = built
                }
            }
            launch = built
        }
        let outputs = launch([
            hidden, rawKeys, values,
            normKey.weight, normQuery.weight, normConv.weight,
            consts.eps, consts.divisor, consts.floor,
        ])
        return (outputs[0], outputs[1])
    }

    @discardableResult
    static func preCheck(
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> Bool {
        let width = hcCount * hiddenSize
        let probeZero = MLXArray.zeros([1, 1, width], dtype: .bfloat16)
        let probeValZero = MLXArray.zeros([1, 1, hiddenSize], dtype: .bfloat16)
        guard covers(
            hidden: probeZero, rawKeys: probeZero, values: probeValZero,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            hcCount: hcCount, hiddenSize: hiddenSize)
        else { return false }
        let gKey = GeometryKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            epsBits: normKey.eps.bitPattern)
        if let cached = lock.withLock({ verdicts[gKey] }) { return cached }
        var ok = true
        // Test decode/verify widths (< 32 rows) and prefill width (>= 32 rows, 33*4 = 132 rows).
        let widthsAndScales: [(Int, Float)] = [(1, 0.7), (2, 0.001), (4, 12.0), (33, 1.5)]
        for (idx, (w, scale)) in widthsAndScales.enumerated() where ok {
            let h = (MLXRandom.normal(
                [1, w, width], key: MLXRandom.key(UInt64(0x504C_4530 + idx * 3))) * scale)
                .asType(.bfloat16)
            let rk = (MLXRandom.normal(
                [1, w, width], key: MLXRandom.key(UInt64(0x504C_4531 + idx * 3))) * scale)
                .asType(.bfloat16)
            let val = (MLXRandom.normal(
                [1, w, hiddenSize], key: MLXRandom.key(UInt64(0x504C_4532 + idx * 3))) * scale)
                .asType(.bfloat16)
            let keys = normKey(rk).reshaped(1, w, hcCount, hiddenSize)
            let queries = normQuery(h).reshaped(1, w, hcCount, hiddenSize)
            var gate = (keys * queries).sum(axis: -1, keepDims: true)
            gate = gate / sqrt(Float(hiddenSize))
            let floor = MLXArray(Float(1e-6)).asType(gate.dtype)
            gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), floor))
            let refGated = (sigmoid(gate) * val.expandedDimensions(axis: -2)).reshaped(1, w, width)
            let refNormed = normConv(refGated)
            let cand = launchUnchecked(
                hidden: h, rawKeys: rk, values: val,
                normKey: normKey, normQuery: normQuery, normConv: normConv,
                hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
            eval(refGated, refNormed, cand.gated, cand.normed)
            let sameGated = all(refGated.view(dtype: .uint16) .== cand.gated.view(dtype: .uint16))
                .item(Bool.self)
            let sameNormed = all(
                refNormed.view(dtype: .uint16) .== cand.normed.view(dtype: .uint16)
            ).item(Bool.self)
            if !sameGated || !sameNormed {
                ok = false
            }
        }
        var pair8Ok = ok
        if pair8Ok {
            let hA = (MLXRandom.normal([1, 4, width], key: MLXRandom.key(0x504C_4580)) * 1.3)
                .asType(.bfloat16)
            let hB = (MLXRandom.normal([1, 4, width], key: MLXRandom.key(0x504C_4581)) * 0.6)
                .asType(.bfloat16)
            let rk = (MLXRandom.normal([1, 8, width], key: MLXRandom.key(0x504C_4582)) * 1.1)
                .asType(.bfloat16)
            let val = (MLXRandom.normal([1, 8, hiddenSize], key: MLXRandom.key(0x504C_4583)) * 0.9)
                .asType(.bfloat16)
            let refA = launchUnchecked(
                hidden: hA, rawKeys: rk[0..., 0 ..< 4, 0...], values: val[0..., 0 ..< 4, 0...],
                normKey: normKey, normQuery: normQuery, normConv: normConv,
                hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
            let refB = launchUnchecked(
                hidden: hB, rawKeys: rk[0..., 4 ..< 8, 0...], values: val[0..., 4 ..< 8, 0...],
                normKey: normKey, normQuery: normQuery, normConv: normConv,
                hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
            let cand8 = launchPair8Unchecked(
                hiddenA: hA, hiddenB: hB, rawKeys: rk, values: val,
                normKey: normKey, normQuery: normQuery, normConv: normConv,
                hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
            let refG = concatenated([refA.gated, refB.gated], axis: 1)
            let refN = concatenated([refA.normed, refB.normed], axis: 1)
            eval(refG, refN, cand8.gated, cand8.normed)
            pair8Ok =
                all(refG.view(dtype: .uint16) .== cand8.gated.view(dtype: .uint16)).item(Bool.self)
                && all(refN.view(dtype: .uint16) .== cand8.normed.view(dtype: .uint16)).item(Bool.self)
        }
        lock.withLock {
            verdicts[gKey] = ok
            pair8Verdicts[gKey] = pair8Ok
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-ple-mix] load-time self-check: \(ok ? "ok" : "mismatched (off)"), pair8: \(pair8Ok ? "ok" : "off")\n"
                    .utf8))
        return ok
    }

    private static let header = """
        struct Qwen4PLEMixSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4PLEMixSign {
          template <typename U>
          U operator()(U x) thread {
            return static_cast<U>((x > U(0)) - (x < U(0)));
          }
        };
        struct Qwen4PLEMixMax {
          template <typename U>
          U operator()(U x, U y) thread {
            if (metal::isnan(x)) { return x; }
            return x > y ? x : y;
          }
        };
        """

    private static let kernelSource = """
            constexpr int N_READS = 4;
            constexpr int NS = TG / 32;
            constexpr int BLOCKS = D / (TG * N_READS);
            constexpr int PER_THREAD = BLOCKS * N_READS;
            threadgroup float part_k[NS];
            threadgroup float part_q[NS];
            threadgroup T part_dot[NS];
            const uint lane = thread_index_in_simdgroup;
            const uint v = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.z;
            const uint bt = row / uint(HC);
            const uint hc = row % uint(HC);
            const int t = int(v) * 32 + int(lane);

            const device T* h_row = h + size_t(row) * D;
            const device T* rk_row = rk + size_t(row) * D;
            const device T* val_row = val + size_t(bt) * D;
            const size_t w_off = size_t(hc) * D;

            float q_vals[PER_THREAD];
            float k_vals[PER_THREAD];
            float tot_q = 0.0f;
            float tot_k = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float qv = static_cast<float>(h_row[idx]);
                  const float kv = static_cast<float>(rk_row[idx]);
                  q_vals[blk * N_READS + i] = qv;
                  k_vals[blk * N_READS + i] = kv;
                  tot_q = (qv * qv) + tot_q;
                  tot_k = (kv * kv) + tot_k;
                }
              }
              tot_q = 0.0f + tot_q;
              tot_k = 0.0f + tot_k;
            }
            const float pq = simd_sum(tot_q);
            const float pk = simd_sum(tot_k);
            if (lane == 0) {
              part_q[v] = pq;
              part_k[v] = pk;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sum_q = simd_sum(int(lane) < NS ? part_q[lane] : 0.0f);
            const float sum_k = simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
            float inv_q;
            float inv_k;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              inv_q = metal::precise::rsqrt(sum_q * (1.0f / float(D)) + eps[0]);
              inv_k = metal::precise::rsqrt(sum_k * (1.0f / float(D)) + eps[0]);
            }

            T dot_tot = static_cast<T>(0);
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float sq = 1.0f + static_cast<float>(wq[w_off + idx]);
                  const float sk = 1.0f + static_cast<float>(wk[w_off + idx]);
                  const T qn = static_cast<T>((q_vals[blk * N_READS + i] * inv_q) * sq);
                  const T kn = static_cast<T>((k_vals[blk * N_READS + i] * inv_k) * sk);
                  const T prod = kn * qn;
                  dot_tot = prod + dot_tot;
                }
              }
              dot_tot = static_cast<T>(0) + dot_tot;
            }
            const T pdot = static_cast<T>(simd_sum(static_cast<float>(dot_tot)));
            if (lane == 0) {
              part_dot[v] = pdot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const T dot = static_cast<T>(
                simd_sum(static_cast<float>(int(lane) < NS ? part_dot[lane] : static_cast<T>(0))));
            T s_gate;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              T g = dot / div_c[0];
              const T ag = metal::abs(g);
              const T mg = Qwen4PLEMixMax()(ag, flr_c[0]);
              const T sqg = static_cast<T>(metal::precise::sqrt(static_cast<float>(mg)));
              const T sg = Qwen4PLEMixSign()(g);
              g = sg * sqg;
              s_gate = Qwen4PLEMixSigmoid()(g);
            }

            device T* dst_gated = out_gated + size_t(row) * D;
            device T* dst_normed = out_normed + size_t(row) * D;
            float g_vals[PER_THREAD];
            float tot_c = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const T gv = s_gate * val_row[idx];
                  dst_gated[idx] = gv;
                  const float gf = static_cast<float>(gv);
                  g_vals[blk * N_READS + i] = gf;
                  tot_c = (gf * gf) + tot_c;
                }
              }
              tot_c = 0.0f + tot_c;
            }
            const float pc = simd_sum(tot_c);
            if (lane == 0) {
              part_k[v] = pc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sum_c = simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
            float inv_c;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              inv_c = metal::precise::rsqrt(sum_c * (1.0f / float(D)) + eps[0]);
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float sc = 1.0f + static_cast<float>(wc[w_off + idx]);
                  dst_normed[idx] = static_cast<T>((g_vals[blk * N_READS + i] * inv_c) * sc);
                }
              }
            }
            """

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_mix_fused",
        inputNames: ["h", "rk", "val", "wk", "wq", "wc", "eps", "div_c", "flr_c"],
        outputNames: ["out_gated", "out_normed"],
        source: kernelSource,
        header: header,
        ensureRowContiguous: true)

    private static let pair8Kernel = MLXFast.metalKernel(
        name: "qwen4_ple_mix_fused_pair8",
        inputNames: ["h_a", "h_b", "rk", "val", "wk", "wq", "wc", "eps", "div_c", "flr_c"],
        outputNames: ["out_gated", "out_normed"],
        source: kernelSource.replacingOccurrences(
            of: "const device T* h_row = h + size_t(row) * D;",
            with:
                "const device T* h_row = bt < 4u ? (h_a + size_t(row) * D) : (h_b + size_t(row - 4u * uint(HC)) * D);"
        ),
        header: header,
        ensureRowContiguous: true)
}

/// Fused 8-row 2-bank 8-bit g64 K=2048 projection for paired Layer 1 PLE
/// (`keyProj [8192, 2048]` + `valueProj [2048, 2048]` = 21.0 MB read ONCE
/// across Window A + Window B instead of twice). Uses `PairSums` precomputed
/// lane sums + `8x3x2` vs `8x2x2` raced at load (0-ULP `.uint16` bit-checked).
/// Kill switches: `DARKBLOOM_QWEN4_PLE_PAIR8=0`, `DARKBLOOM_QWEN4_PLE_PAIR8_SUMS=0`,
/// `DARKBLOOM_QWEN4_PLE_PAIR8_ROWS=2|3`.
enum Qwen4ExpPLEPairProj {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    private struct Plan {
        let sums: Launch?
        let main: Launch
    }

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_PAIR8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let sumsEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_PAIR8_SUMS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let rowsOverride: Int? = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_PAIR8_ROWS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw), v == 2 || v == 3
        else { return nil }
        return v
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cachedPlan: Plan?
    nonisolated(unsafe) private static var checked = false

    static func isReady(keyProj: Linear, valueProj: Linear) -> Bool {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            lock.withLock({ cachedPlan != nil }),
            let p0 = Qwen4ExpMoEDecodeFolds.qmvPacking(keyProj, rows: 1),
            let p1 = Qwen4ExpMoEDecodeFolds.qmvPacking(valueProj, rows: 1)
        else { return false }
        return validate(p0, p1)
    }

    static func apply(
        _ x: MLXArray, keyProj: Linear, valueProj: Linear
    ) -> (MLXArray, MLXArray)? {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            x.shape == [1, 8, 2_048], x.dtype == .bfloat16,
            let plan = lock.withLock({ cachedPlan }),
            let p0 = Qwen4ExpMoEDecodeFolds.qmvPacking(keyProj, rows: 1),
            let p1 = Qwen4ExpMoEDecodeFolds.qmvPacking(valueProj, rows: 1),
            validate(p0, p1)
        else { return nil }
        let banks = [p0.weight, p0.scales, p0.biases, p1.weight, p1.scales, p1.biases]
        guard let out = run(plan, x, banks), out.count == 2 else { return nil }
        return (out[0], out[1])
    }

    private static func validate(
        _ p0: Qwen4ExpTileProjection, _ p1: Qwen4ExpTileProjection
    ) -> Bool {
        func ok(_ p: Qwen4ExpTileProjection, _ n: Int) -> Bool {
            p.bits == 8 && p.groupSize == 64 && p.weight.dtype == .uint32
                && p.weight.shape == [n, 512]
                && p.scales.dtype == .bfloat16 && p.biases.dtype == .bfloat16
                && p.scales.shape == [n, 32] && p.biases.shape == [n, 32]
        }
        return ok(p0, 8_192) && ok(p1, 2_048)
    }

    private static func run(_ plan: Plan, _ x: MLXArray, _ banks: [MLXArray]) -> [MLXArray]? {
        if let sums = plan.sums {
            let s = sums([x])
            guard s.count == 1 else { return nil }
            let out = plan.main([x, s[0]] + banks)
            return out.count == 2 ? out : nil
        }
        let out = plan.main([x] + banks)
        return out.count == 2 ? out : nil
    }

    @discardableResult
    static func preCheck(keyProj: Linear, valueProj: Linear) -> Bool {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            let p0 = Qwen4ExpMoEDecodeFolds.qmvPacking(keyProj, rows: 1),
            let p1 = Qwen4ExpMoEDecodeFolds.qmvPacking(valueProj, rows: 1),
            validate(p0, p1)
        else { return false }
        if lock.withLock({ checked }) { return lock.withLock({ cachedPlan != nil }) }
        let projections = [p0, p1]
        let banks = [p0.weight, p0.scales, p0.biases, p1.weight, p1.scales, p1.biases]
        var probes: [MLXArray] = []
        for (i, scale) in [Float(0.5), Float(4.0), Float(0.01)].enumerated() {
            probes.append(
                (MLXRandom.normal([1, 8, 2_048], key: MLXRandom.key(UInt64(0x504C_3800 + i)))
                    * scale).asType(.bfloat16))
        }
        let minSub = Float(bitPattern: 0x0001_0000)
        let pat: [Float] = [
            0, -0, 1, -1, 0.0625, -0.25, 64, -64, minSub, -minSub, 128, -128, 0.5, -0.5, 3.75, -3.75,
        ]
        var edge = [Float](repeating: 0, count: 8 * 2_048)
        for row in 0 ..< 8 {
            for col in 0 ..< 2_048 { edge[row * 2_048 + col] = pat[(col + row * 5) % pat.count] }
        }
        probes.append(MLXArray(edge, [1, 8, 2_048]).asType(.bfloat16))

        var refs: [[MLXArray]] = []
        for probe in probes {
            var perRow: [[MLXArray]] = []
            for row in 0 ..< 8 {
                guard let one = Qwen4ExpAffineQMV.tryMulti(
                    x: probe[0..., row ..< row + 1, 0...], projections: projections, tile: false),
                    one.count == 2
                else {
                    lock.withLock { checked = true }
                    return false
                }
                perRow.append(one)
            }
            let r0 = concatenated(perRow.map { $0[0].reshaped(1, 1, 8_192) }, axis: 1)
            let r1 = concatenated(perRow.map { $0[1].reshaped(1, 1, 2_048) }, axis: 1)
            refs.append([r0, r1])
        }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(refs.flatMap { $0 })

        let sharedSums: Launch? = sumsEnabled
            ? laneSumsKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (2_048, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2_048]], outputDTypes: [.float32])
            : nil

        func bitExact(_ plan: Plan) -> Bool {
            for (probe, ref) in zip(probes, refs) {
                guard let got = run(plan, probe, banks), got.count == 2 else { return false }
                eval(got)
                for j in 0 ..< 2 {
                    guard got[j].shape == ref[j].shape, got[j].dtype == .bfloat16,
                        all(got[j].view(dtype: .uint16) .== ref[j].view(dtype: .uint16))
                            .item(Bool.self)
                    else { return false }
                }
            }
            return true
        }

        func qualify(rows: Int) -> (plan: Plan, summed: Bool)? {
            let span = 2 * rows
            let t0 = (8_192 + span - 1) / span
            let t1 = (2_048 + span - 1) / span
            let template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("ROWS", rows), ("T0", t0),
            ]
            if let sharedSums {
                let main = projectSummedKernel.prepare(
                    template: template,
                    grid: (32, 2, t0 + t1), threadGroup: (32, 2, 1),
                    outputShapes: [[1, 8, 8_192], [1, 8, 2_048]],
                    outputDTypes: [.bfloat16, .bfloat16])
                let plan = Plan(sums: sharedSums, main: main)
                if bitExact(plan) { return (plan, true) }
            }
            let main = projectInlineKernel.prepare(
                template: template,
                grid: (32, 2, t0 + t1), threadGroup: (32, 2, 1),
                outputShapes: [[1, 8, 8_192], [1, 8, 2_048]],
                outputDTypes: [.bfloat16, .bfloat16])
            let plan = Plan(sums: nil, main: main)
            if bitExact(plan) { return (plan, false) }
            return nil
        }

        var chosen: (rows: Int, plan: Plan, summed: Bool)?
        if let fixed = rowsOverride {
            if let q = qualify(rows: fixed) { chosen = (fixed, q.plan, q.summed) }
        } else {
            let base = qualify(rows: 2)
            let wide = qualify(rows: 3)
            if let base, let wide {
                let preferWide = (try? withError { fault -> Bool in
                    let won = try Qwen4ExpKernelChoice.preferAlternative(
                        "PLE pair proj 8x3x2 vs 8x2x2", outputs: 2, trials: 16, cutoff: 0.99
                    ) { alternative, i in
                        let p = probes[i % probes.count]
                        return run(alternative ? wide.plan : base.plan, p, banks) ?? []
                    }
                    try fault.check()
                    return won
                }) ?? false
                chosen = preferWide ? (3, wide.plan, wide.summed) : (2, base.plan, base.summed)
            } else if let wide {
                chosen = (3, wide.plan, wide.summed)
            } else if let base {
                chosen = (2, base.plan, base.summed)
            }
        }
        lock.withLock {
            checked = true
            cachedPlan = chosen?.plan
        }
        if let chosen {
            FileHandle.standardError.write(Data(
                "[qwen4-ple-pair8] key+val 8x\(chosen.rows)x2\(chosen.summed ? " + pair sums" : "") bit-exact, used\n"
                    .utf8))
            return true
        }
        FileHandle.standardError.write(
            Data("[qwen4-ple-pair8] key+val self-check failed, keeping unpaired\n".utf8))
        return false
    }

    private static let laneSumsKernel = MLXFast.metalKernel(
        name: "qwen4_ple_pair_lane_sums",
        inputNames: ["x"],
        outputNames: ["sums"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= 2048u) return;
            const uint t = i >> 8u;
            const uint step = (i >> 5u) & 7u;
            const uint lane = i & 31u;
            const device packed_ushort4* a =
                (const device packed_ushort4*)(x + ulong(t) * 2048ul + step * 256u + lane * 8u);
            const float4 v0 = float4(as_type<vec<T, 4>>(ushort4(a[0])));
            const float4 v1 = float4(as_type<vec<T, 4>>(ushort4(a[1])));
            float sum = 0.0f;
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) sum += v0[j];
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) sum += v1[j];
            sums[i] = sum;
            """,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let projHeader = Qwen4ExpLaneSums.header + """
        using namespace metal;
        template <typename T, int ROWS, bool HAS_SUMS>
        inline void ple_pair_project_bank(
            const device T* x, const device float* sums,
            const device uint* w, const device T* scales, const device T* biases,
            device T* y, uint n_size, uint n_tile, uint sg, uint lane) {
            constexpr int TC = 8;
            constexpr int NV = TC * ROWS;
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                          "packed loads need only scalar alignment");
            const uint start = (n_tile * 2u + sg) * uint(ROWS);
            const uint base = min(start, n_size - uint(ROWS));
            uint factors[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) {
                const uint gi = (base + uint(r)) * 32u + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
            }
            float result[TC][ROWS] = {};
            for (uint step = 0u; step < 8u; ++step) {
                const uint col = step * 256u + lane * 8u;
                const ushort owner = ushort(step * 4u + (lane >> 3));
                uint2 pw[ROWS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    pw[r] = uint2(*(const device packed_uint2*)(w + (base + uint(r)) * 512u + (col >> 2)));
                }
                half4 bytes[ROWS][2];
                float s[ROWS], b[ROWS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    bytes[r][0] = half4(as_type<uchar4>(pw[r].x));
                    bytes[r][1] = half4(as_type<uchar4>(pw[r].y));
                    const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                    s[r] = float(as_type<T>(sb.x));
                    b[r] = float(as_type<T>(sb.y));
                }
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                    const device packed_ushort4* a =
                        (const device packed_ushort4*)(x + ulong(t) * 2048ul + col);
                    float sum = HAS_SUMS ? sums[(uint(t) << 8u) + (step << 5u) + lane] : 0.0f;
                    float dots[ROWS] = {};
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; ++h) {
                        const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            if (!HAS_SUMS) sum += v[j];
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < ROWS; ++r) dots[r] += v[j] * float(bytes[r][h][j]);
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < ROWS; ++r) result[t][r] += s[r] * dots[r] + sum * b[r];
                }
            }
            constexpr int NA0 = NV < 16 ? NV : 16;
            float flat[16];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 16; ++i) flat[i] = i < NA0 ? result[i / ROWS][i % ROWS] : 0.0f;
            const float value = qwen4_lane_sum<16>(flat, lane);
            if (lane < uint(NA0)) {
                const uint r = lane % uint(ROWS);
                if (base + r >= start) {
                    y[ulong(lane / uint(ROWS)) * ulong(n_size) + ulong(base + r)] = T(value);
                }
            }
            if (NV > 16) {
                constexpr int NR = NV > 16 ? NV - 16 : 1;
                constexpr int NQ = NR <= 8 ? 8 : 16;
                float rest[NQ];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NQ; ++i) {
                    rest[i] = i < (NV - 16) ? result[(16 + i) / ROWS][(16 + i) % ROWS] : 0.0f;
                }
                const float tail = qwen4_lane_sum<NQ>(rest, lane);
                if (lane < uint(NV - 16)) {
                    const uint r = (16u + lane) % uint(ROWS);
                    if (base + r >= start) {
                        y[ulong((16u + lane) / uint(ROWS)) * ulong(n_size) + ulong(base + r)] = T(tail);
                    }
                }
            }
        }
        """

    private static func projectSource(hasSums: Bool) -> String {
        let flag = hasSums ? "true" : "false"
        let sumArg = hasSums ? "sums" : "nullptr"
        return """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (z < uint(T0)) {
                ple_pair_project_bank<T, ROWS, \(flag)>(
                    x, \(sumArg), w0, scales0, biases0, y0, 8192u, z, sg, lane);
            } else {
                ple_pair_project_bank<T, ROWS, \(flag)>(
                    x, \(sumArg), w1, scales1, biases1, y1, 2048u, z - uint(T0), sg, lane);
            }
            """
    }

    private static let projectSummedKernel = MLXFast.metalKernel(
        name: "qwen4_ple_pair_proj_summed",
        inputNames: ["x", "sums", "w0", "scales0", "biases0", "w1", "scales1", "biases1"],
        outputNames: ["y0", "y1"],
        source: projectSource(hasSums: true),
        header: projHeader,
        ensureRowContiguous: true)

    private static let projectInlineKernel = MLXFast.metalKernel(
        name: "qwen4_ple_pair_proj_inline",
        inputNames: ["x", "w0", "scales0", "biases0", "w1", "scales1", "biases1"],
        outputNames: ["y0", "y1"],
        source: projectSource(hasSums: false),
        header: projHeader,
        ensureRowContiguous: true)
}
