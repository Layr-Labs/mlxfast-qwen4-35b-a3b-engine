// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Adapted from akki-rock05's 6ec6e613 (PR 116). The reduction follows MLX
// softmax_single_row, Copyright © 2023-2024 Apple Inc. (MIT).

import Foundation
import MLX

/// Only MLX's composed, causal SDPA with 128 queries, no sinks and no window.
/// The four aligned prefixes have one to four SIMD groups per row. Keep the
/// two original MLX products and their BF16 inputs, including the scale.
package struct CBv2Qwen4CausalSoftmax: Sendable {
    package static let widths = [128, 256, 384, 512]
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_MASKED_SOFTMAX"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    private static let lock = NSLock()
    nonisolated(unsafe) private static var generation: UInt = 0
    nonisolated(unsafe) private static var checked: Self?

    private let stream: StreamOrDevice
    private let factor: MaterializedArray
    private let launches: [Int: MLXFast.MLXFastKernel.Launch]

    /// No probe data or model state survives preparation. A later reset
    /// supersedes an overlapping check, including one that eventually passes.
    package static func prepare(_ accept: (Self, ErrorBox) throws -> Bool) {
        let ticket = lock.withLock {
            generation &+= 1
            checked = nil
            return generation
        }
        guard enabled, CBv2AttentionV1.queryBlockSize == 128,
            Device.defaultDevice().deviceType == .gpu, MiMoV26NAXGatherQMM.gpuStream(.default)
        else { return }
        let plan = try? withError { fault -> Self? in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let scale = MLXArray(bfloat16: 0.0625)
            try fault.check()
            try checkedEval(scale)
            let factor = scale.materialized()
            try fault.check()
            guard factor.ndim == 0, factor.dtype == .bfloat16 else { return nil }
            let kernel = MLXFast.metalKernel(
                name: "cbv2_qwen4_causal_block_128", inputNames: ["inp"], outputNames: ["out"],
                source: source, ensureRowContiguous: true, mathMode: .safe)
            try fault.check()
            var launches = [Int: MLXFast.MLXFastKernel.Launch]()
            for n in widths {
                let threads = n / 4
                launches[n] = kernel.prepare(
                    template: [("T", DType.bfloat16)], grid: (16 * 128 * threads, 1, 1),
                    threadGroup: (threads, 1, 1), outputShapes: [[1, 2, 8, 128, n]],
                    outputDTypes: [.bfloat16])
                try fault.check()
            }
            let candidate = Self(stream: .default, factor: factor, launches: launches)
            return try accept(candidate, fault) ? candidate : nil
        }
        let published = lock.withLock { () -> Bool in
            guard generation == ticket else { return false }
            checked = plan
            return true
        }
        if published, plan == nil {
            FileHandle.standardError.write(Data("[qwen4-qsa-softmax] kept MLX causal SDPA\n".utf8))
        }
    }

    package static var isPrepared: Bool {
        let stream = StreamOrDevice.default
        return lock.withLock { checked?.stream == stream }
    }

    package static func attend(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float
    ) -> MLXArray? {
        guard scale == 0.0625, let plan = lock.withLock({ checked }) else { return nil }
        return plan.apply(q, k, v)
    }

    /// The caller can still issue the original SDPA on a construction
    /// error. No evaluation, device read or cache write occurs here.
    package func apply(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray? {
        guard q.ndim == 4, k.ndim == 4, v.ndim == 4, q.shape4 == (1, 16, 128, 256),
            q.dtype == .bfloat16, k.dtype == .bfloat16, v.dtype == .bfloat16, stream == .default
        else { return nil }
        let (batch, heads, count, width) = k.shape4
        guard batch == 1, heads == 2, width == 256, v.shape4 == (batch, heads, count, width),
            let launch = launches[count]
        else { return nil }
        return try? withError { fault -> MLXArray? in
            let scaled = multiply(factor, q)
            try fault.check()
            let grouped = scaled.reshaped(1, 2, 8, 128, 256)
            let keys = k.expandedDimensions(axis: 2)
            let values = v.expandedDimensions(axis: 2)
            try fault.check()
            let kt = keys.swappedAxes(-1, -2)
            try fault.check()
            let scores = matmul(grouped, kt)
            try fault.check()
            guard let p = try probabilities(scores, keys: count, launch: launch, fault: fault)
            else { return nil }
            let product = matmul(p, values)
            try fault.check()
            guard product.shape == [1, 2, 8, 128, 256], product.dtype == q.dtype else { return nil }
            let y = product.reshaped(1, 16, 128, 256)
            try fault.check()
            return y.ndim == 4 && y.shape4 == q.shape4 && y.dtype == q.dtype ? y : nil
        }
    }

    package func probe(_ x: MLXArray, keys: Int, fault: ErrorBox) throws -> MLXArray? {
        guard let launch = launches[keys] else { return nil }
        return try probabilities(x, keys: keys, launch: launch, fault: fault)
    }

    private func probabilities(
        _ x: MLXArray, keys: Int, launch: MLXFast.MLXFastKernel.Launch, fault: ErrorBox
    ) throws -> MLXArray? {
        guard x.dtype == .bfloat16, x.shape == [1, 2, 8, 128, keys] else { return nil }
        let results = launch([x])
        try fault.check()
        guard results.count == 1, results[0].shape == x.shape, results[0].dtype == x.dtype
        else { return nil }
        return results[0]
    }

    // One compiled source. All lanes own exactly four keys. Masked scores
    // use BF16 finfo.min, including when a visible score is -inf or that
    // same minimum. Only absent SIMD groups start at negative infinity.
    private static let source = """
        const uint gid = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint n = 4 * threads_per_threadgroup.x;
        const uint j = 4 * thread_position_in_threadgroup.x;
        const uint last = (gid % 128) + n - 128;
        const uint base = gid * n + j;
        const T masked = as_type<T>(ushort(0xff7f));
        threadgroup float local_max[32];
        threadgroup float local_normalizer[32];
        float ld[4];
        for (int i = 0; i < 4; ++i) {
          ld[i] = float(j + i <= last ? inp[base + i] : masked);
        }
        if (sg == 0) {
          local_max[lane] = -metal::numeric_limits<float>::infinity();
          local_normalizer[lane] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maxval = -metal::numeric_limits<float>::max();
        for (int i = 0; i < 4; ++i) {
          maxval = (maxval < ld[i]) ? ld[i] : maxval;
        }
        maxval = simd_max(maxval);
        if (lane == 0) local_max[sg] = maxval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          maxval = simd_max(local_max[lane]);
          if (lane == 0) local_max[0] = maxval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = local_max[0];
        float normalizer = 0;
        for (int i = 0; i < 4; ++i) {
          float exp_x = metal::fast::exp(ld[i] - maxval);
          ld[i] = exp_x;
          normalizer += exp_x;
        }
        normalizer = simd_sum(normalizer);
        if (lane == 0) local_normalizer[sg] = normalizer;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          normalizer = simd_sum(local_normalizer[lane]);
          if (lane == 0) local_normalizer[0] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = 1 / local_normalizer[0];
        for (int i = 0; i < 4; ++i) {
          out[base + i] = T(ld[i] * normalizer);
        }
        """
}
