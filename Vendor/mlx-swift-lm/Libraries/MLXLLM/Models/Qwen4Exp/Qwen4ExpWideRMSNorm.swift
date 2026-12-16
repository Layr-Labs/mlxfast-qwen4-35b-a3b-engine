// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// `Qwen4ExpRMSNorm` (no groups) for rows of 8,192 values in one launch.
///
/// `Qwen4ExpRMSNormKernel.covers` stops at 4,096, so the MTP head's
/// `pre_fc_norm_hidden` (`hc_count * hidden_size` = 8,192, no group size)
/// runs the module's expression: about eleven launches on every draft step.
///
/// MLX reduces an 8,192-wide row with `threadgroup_size_from_row_size` = 1,024
/// threads (32 SIMD groups) and two whole 4,096-value blocks, no tail. That is
/// `Qwen4ExpRMSNormKernel.simdGroupsKernel`'s arithmetic at TG = 1,024 (its
/// 4,096 case) with BLOCKS = 2 (its 1,024 case), so the source below is that
/// kernel's, without the group index. `1 / 8192` is exact.
///
/// Used only after `preCheck` matched the expression bit for bit.
enum Qwen4ExpWideRMSNorm {
    static let flag = "DARKBLOOM_QWEN4_RMSNORM_WIDE"
    static let dimensions = 8_192
    /// MLX's `threadgroup_size_from_row_size(8192)`.
    static let threads = 1_024

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[flag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        // OFF by default: 547322bc, which carries it, measured slower than b0628428 on the judge.
        return !["0", "false", "off", "no"].contains(raw ?? "0")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]
    nonisolated(unsafe) private static var calls = 0

    private static func key(_ x: DType, _ weight: DType) -> String { "\(x)|\(weight)" }

    static func verdict(x: DType, weight: DType) -> Bool? {
        lock.withLock { verdicts[key(x, weight)] }
    }

    /// Launches served (tests).
    static func snapshot() -> Int { lock.withLock { calls } }
    /// Tests only: forget the verdicts.
    static func resetForTesting() {
        lock.withLock {
            verdicts.removeAll()
            calls = 0
        }
    }

    static func covers(_ x: MLXArray, weight: MLXArray) -> Bool {
        x.ndim >= 1 && x.dim(-1) == dimensions && weight.shape == [dimensions]
            && [.bfloat16, .float16, .float32].contains(x.dtype)
            && [.bfloat16, .float16, .float32].contains(weight.dtype)
            && x.size / dimensions >= 1
            && x.size / dimensions <= Qwen4ExpRMSNormKernel.maxRows
            && Device.defaultDevice().deviceType == .gpu
    }

    /// The norm, or nil where not covered or not self-checked.
    static func apply(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray? {
        guard isEnabled, Qwen4ExpRMSNormKernel.isEnabled, covers(x, weight: weight),
            verdict(x: x.dtype, weight: weight.dtype) == true
        else { return nil }
        lock.withLock { calls += 1 }
        return launch(x, weight: weight, eps: eps)
    }

    static func launch(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let rows = x.size / dimensions
        return kernel(
            [x, weight, MLXArray([eps])],
            template: [("T", x.dtype), ("D", dimensions), ("TG", threads)],
            grid: (threads, 1, rows), threadGroup: (threads, 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype])[0]
    }

    /// Load-time self-check against `norm.expression` on 1, 3 and 40 rows
    /// (40 rows take MLX's `row_reduce_simple`, fewer `row_reduce_looped`) at
    /// three magnitudes. Records and returns the verdict.
    @discardableResult
    static func preCheck(_ norm: Qwen4ExpRMSNorm, dtype: DType = .bfloat16) -> Bool {
        guard isEnabled, Qwen4ExpRMSNormKernel.isEnabled, norm.groupSize == nil,
            norm.dimensions == dimensions, dtype.size == 2,
            covers(MLXArray.zeros([1, 1, dimensions], dtype: dtype), weight: norm.weight)
        else { return false }
        var ok = true
        for (index, probe) in [(1, Float(3)), (3, Float(0.001)), (40, Float(200))].enumerated() {
            let x = (MLXRandom.normal([1, probe.0, dimensions], key: MLXRandom.key(UInt64(9_100 + index)))
                * probe.1).asType(dtype)
            let reference = norm.expression(x)
            let candidate = launch(x, weight: norm.weight, eps: norm.eps)
            eval(reference, candidate)
            guard reference.shape == candidate.shape, reference.dtype == candidate.dtype else {
                ok = false
                break
            }
            let differing = notEqual(
                reference.view(dtype: .uint16), candidate.view(dtype: .uint16)
            ).asType(.int32).sum().item(Int.self)
            if differing != 0 {
                ok = false
                break
            }
        }
        lock.withLock { verdicts[key(dtype, norm.weight.dtype)] = ok }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-rmsnorm-wide] self-check "
                    + (ok ? "ok" : "MISMATCH: keeps the expression") + "\n").utf8))
        return ok
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_rms_norm_wide_sg",
        inputNames: ["x", "w", "eps"],
        outputNames: ["y"],
        source: """
            constexpr int N_READS = 4;
            constexpr int NS = TG / 32;
            constexpr int BLOCKS = D / (TG * N_READS);
            constexpr int PER_THREAD = BLOCKS * N_READS;
            threadgroup float partials[NS];
            const uint lane = thread_index_in_simdgroup;
            const uint v = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.z;
            const int64_t base = elem_to_loc(int64_t(row) * D, x_shape, x_strides, x_ndim);
            const int64_t step = x_strides[x_ndim - 1];
            const int t = int(v) * 32 + int(lane);
            float values[PER_THREAD];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float xv = static_cast<float>(x[base + idx * step]);
                  values[blk * N_READS + i] = xv;
                  const float squared = xv * xv;
                  total = squared + total;
                }
              }
              // `row_reduce_looped`'s aggregation over its one row.
              total = 0.0f + total;
            }
            const float partial = simd_sum(total);
            if (lane == 0) {
              partials[v] = partial;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Every SIMD group sums the same NS partials in the same lanes.
            const float sum = simd_sum(int(lane) < NS ? partials[lane] : 0.0f);
            float inv;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = sum * (1.0f / float(D));
              const float shifted = mean + eps[0];
              inv = metal::precise::rsqrt(shifted);
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float normed = values[blk * N_READS + i] * inv;
                  const float scale = 1.0f + static_cast<float>(w[idx * w_strides[0]]);
                  y[size_t(row) * D + idx] = static_cast<T>(normed * scale);
                }
              }
            }
            """,
        ensureRowContiguous: false)
}
