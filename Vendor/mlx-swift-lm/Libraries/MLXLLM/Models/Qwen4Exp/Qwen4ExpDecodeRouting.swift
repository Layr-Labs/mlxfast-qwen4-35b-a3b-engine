// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Qwen4 MoE blocks at the Qwen 3.6 A3B router geometry (E256/K8, normalized,
/// hidden 2048: the Qwen4 35B-A3B) finalize BF16 probability rows with the
/// A3B row-owned top-8 kernel (`qwen35A3BRowOwnedRoute`) for 1...16 rows:
/// decode, batched decode and MTP verify columns. One launch replaces
/// `argPartition`, the slice, `takeAlong`, the sum and the divide, with the
/// stock route's ids, order and BF16 scores (`Qwen35A3BConstructionTests`,
/// `Qwen4DecodeMoEGDNTests`). Qwen4 has no A3B artifact contract, so the
/// closure checks the dtype itself; other dtypes, wider prefill windows and
/// other geometries (Flash-Next E512/K10) keep the stock ops.
/// Diagnostic only: `DARKBLOOM_QWEN4_ROW_OWNED_ROUTER=0` keeps the stock ops.
enum Qwen4ExpRowOwnedRouter {
    static let flag = "DARKBLOOM_QWEN4_ROW_OWNED_ROUTER"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }
}

func qwen4ExpRouterFinalizer(
    hidden: Int, experts: Int, topK: Int, normalize: Bool, rowOwned: Bool? = nil
) -> Qwen35A3BRouterFinalizer {
    let stock: Qwen35A3BRouterFinalizer = { probabilities in
        qwen35A3BStockRoute(probabilities, topK: topK, normalize: normalize)
    }
    guard rowOwned ?? Qwen4ExpRowOwnedRouter.enabled(),
        hidden == 2_048, experts == 256, topK == 8, normalize
    else { return stock }
    return { probabilities in
        let rows = probabilities.size / 256
        if rows >= 1, rows <= 16, probabilities.dtype == .bfloat16,
            probabilities.dim(-1) == 256
        {
            return qwen35A3BRowOwnedRoute(probabilities, rows: rows)
        }
        return stock(probabilities)
    }
}

/// Qwen4 sparse MoE blocks replay one `compile` trace per decode / short
/// verify width (`Qwen35SparseMoeBlock.qwen4CompiledDecodeEligible`).
/// Diagnostic only: `DARKBLOOM_QWEN4_COMPILED_MOE=0` builds the graph
/// node by node each call (the same values).
enum Qwen4ExpCompiledMoE {
    static let flag = "DARKBLOOM_QWEN4_COMPILED_MOE"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard MLXHardwareInfo.isCompiledDecodeSupported else { return false }
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
}

/// The E256/K8 router's precise softmax and the row-owned top-8 finalizer in
/// one launch for 1...16 BF16 logit rows. The softmax is MLX's
/// `block_softmax_precise` for a 256-wide row (64 threads, four values a
/// lane in float, `fast::exp`, two SIMD reductions, `T(e * (1 / sum))`),
/// written to threadgroup memory at the activation dtype; the selection
/// then takes the 8 largest probabilities (ties to the larger expert id,
/// MLX argPartition's stable order) and the BF16 denominator and scores of
/// `qwen35A3BRowOwnedRoute`. Two launches become one, the same ids, order
/// and scores. Widths 2 and 4 that passed the load-time uint16 compare and
/// the unpinned timing race share that 64-thread group
/// (`qwen4_a3b_softmax_top8_bf16_shared`): each lane keeps its four experts
/// and walks the rows in order, so the per-row max, exp, cast, top-8 and
/// denominator are the one-row kernel's. Threadgroup is 2,304 bytes at two
/// rows and 4,352 at four (`float probs[R][256]` plus the two 32-float
/// reductions). Kill: `DARKBLOOM_QWEN4_FUSED_ROUTER=0` drops both;
/// `DARKBLOOM_QWEN4_FUSED_ROUTER_SHARED=0` keeps the one-row launch.
enum Qwen4ExpFusedRouter {
    static let flag = "DARKBLOOM_QWEN4_FUSED_ROUTER"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// `(ids, scores)` `[..., 8]` from router logits `[..., 256]`; nil where
    /// not covered.
    /// Widths whose shared-row launch matched the one-row kernel bit for bit
    /// and won the unpinned timing race. Empty until `preCheckShared` runs
    /// on a GPU; a CPU prepare never fills it.
    private static let sharedLock = NSLock()
    nonisolated(unsafe) private static var sharedRows: Set<Int> = []

    static let sharedFlag = "DARKBLOOM_QWEN4_FUSED_ROUTER_SHARED"
    static let sharedByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[sharedFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Rows the shared launch covers. Eight rows would be 8,448 bytes and
    /// still under 16 KB, but the serving window that misses the folded
    /// front is the 2- and 4-row verify, so the race stops there.
    static let sharedCandidates = [2, 4]
    /// `32 * 4` reduction scratch plus `R * 256` staged probabilities.
    static func sharedThreadgroupBytes(rows: Int) -> Int { (64 + rows * 256) * 4 }

    static let sg32Flag = "DARKBLOOM_QWEN4_FUSED_ROUTER_SG32"
    static let sg32EnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[sg32Flag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var sg32Override: Bool?
    static var isSg32Enabled: Bool { sg32Override ?? sg32EnabledByEnvironment }
    private static let sg32Lock = NSLock()
    nonisolated(unsafe) private static var sg32PreCheckAttempted = false
    nonisolated(unsafe) private static var sg32AllowedByBucket: [Int: Bool] = [:]

    static func apply(_ logits: MLXArray) -> (expertIDs: MLXArray, routeScores: MLXArray)? {
        guard isEnabled, logits.dtype == .bfloat16, logits.ndim >= 1, logits.dim(-1) == 256
        else { return nil }
        let rows = logits.size / 256
        guard rows >= 1, rows <= 16 else { return nil }
        let bucket = rows <= 4 ? rows : 8
        let useSg32 =
            isSg32Enabled
            && (sg32Override == true
                || sg32Lock.withLock { sg32AllowedByBucket[bucket] == true })
        let outputs: [MLXArray]
        if useSg32 {
            outputs = sg32Kernel(
                [logits],
                grid: (rows * 32, 1, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]],
                outputDTypes: [.uint32, .bfloat16])
        } else {
            let shared = sharedLaunch(rows: rows)
            outputs = shared?(
                [logits],
                template: [("R", rows)],
                grid: (64, 1, 1),
                threadGroup: (64, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]],
                outputDTypes: [.uint32, .bfloat16])
                ?? kernel(
                    [logits],
                    grid: (rows * 64, 1, 1),
                    threadGroup: (64, 1, 1),
                    outputShapes: [[rows, 8], [rows, 8]],
                    outputDTypes: [.uint32, .bfloat16])
        }
        guard outputs.count == 2 else { return nil }
        let shape = Array(logits.shape.dropLast()) + [8]
        return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
    }

    /// Load-time bit-exact check and timing gate for `sg32Kernel` against the
    /// active 64-thread baseline (`sharedKernel` where won, else `kernel`)
    /// across row buckets `[1, 2, 3, 4, 8]`.
    static func preCheckSg32() -> (checked: Int, failed: Int) {
        guard isEnabled, isSg32Enabled, Device.defaultDevice().deviceType == .gpu else {
            return (0, 0)
        }
        let shouldRun = sg32Lock.withLock { () -> Bool in
            if sg32PreCheckAttempted { return false }
            sg32PreCheckAttempted = true
            return true
        }
        guard shouldRun else { return (0, 0) }
        var checked = 0
        var failed = 0
        for bucket in [1, 2, 3, 4, 8] {
            checked += 1
            let exact = (try? withError { fault -> Bool in
                for probe in 0 ..< 3 {
                    let scale = [Float(0.7), Float(2.5), Float(0.02)][probe]
                    let logits =
                        (MLXRandom.normal(
                            [1, bucket, 256],
                            key: MLXRandom.key(UInt64(0x5231_7000 + bucket * 8 + probe)))
                        * scale).asType(.bfloat16)
                    let got = sg32Kernel(
                        [logits],
                        grid: (bucket * 32, 1, 1),
                        threadGroup: (32, 1, 1),
                        outputShapes: [[bucket, 8], [bucket, 8]],
                        outputDTypes: [.uint32, .bfloat16])
                    let want = kernel(
                        [logits],
                        grid: (bucket * 64, 1, 1),
                        threadGroup: (64, 1, 1),
                        outputShapes: [[bucket, 8], [bucket, 8]],
                        outputDTypes: [.uint32, .bfloat16])
                    try fault.check()
                    guard got.count == 2, want.count == 2 else { return false }
                    try checkedEval(got[0], got[1], want[0], want[1])
                    try fault.check()
                    if !Qwen4ExpPrefillMoE.sameBits(got[0], want[0]) { return false }
                    if !Qwen4ExpPrefillMoE.sameBits(
                        got[1].view(dtype: .uint16), want[1].view(dtype: .uint16))
                    {
                        return false
                    }
                }
                return true
            }) ?? false
            if !exact {
                failed += 1
                sg32Lock.withLock { sg32AllowedByBucket[bucket] = false }
                continue
            }
            let opponentShared = sharedLaunch(rows: bucket)
            let sampleInputs = (0 ..< 3).map { idx in
                (MLXRandom.normal(
                    [1, bucket, 256], key: MLXRandom.key(UInt64(0x5231_7100 + bucket * 8 + idx)))
                * Float(1.1)).asType(.bfloat16)
            }
            let won = (try? Qwen4ExpKernelChoice.preferAlternative(
                "fused router sg32 rows=\(bucket)", outputs: 2, cutoff: 0.96
            ) { alternative, i in
                if alternative {
                    return sg32Kernel(
                        [sampleInputs[i]],
                        grid: (bucket * 32, 1, 1),
                        threadGroup: (32, 1, 1),
                        outputShapes: [[bucket, 8], [bucket, 8]],
                        outputDTypes: [.uint32, .bfloat16])
                } else if let opponentShared {
                    return opponentShared(
                        [sampleInputs[i]],
                        template: [("R", bucket)],
                        grid: (64, 1, 1),
                        threadGroup: (64, 1, 1),
                        outputShapes: [[bucket, 8], [bucket, 8]],
                        outputDTypes: [.uint32, .bfloat16])
                } else {
                    return kernel(
                        [sampleInputs[i]],
                        grid: (bucket * 64, 1, 1),
                        threadGroup: (64, 1, 1),
                        outputShapes: [[bucket, 8], [bucket, 8]],
                        outputDTypes: [.uint32, .bfloat16])
                }
            }) ?? false
            sg32Lock.withLock { sg32AllowedByBucket[bucket] = won }
        }
        return (checked, failed)
    }

    /// 1-SIMD-group (32 threads, zero threadgroup memory, zero barriers)
    /// fused BF16 softmax + top-8 selection. Preserves `kernel`'s exact
    /// per-half `simd_sum` order (`norm0 + norm1`), `fast::exp`, BF16
    /// probability rounding, `(prob desc, id desc)` tie-breaking, and
    /// sequential BF16 denominator accumulation.
    private static let sg32Kernel = MLXFast.metalKernel(
        name: "qwen4_a3b_softmax_top8_bf16_sg32_exact",
        inputNames: ["logits"],
        outputNames: ["expert_ids", "route_scores"],
        source: """
            constexpr int N = 256;
            constexpr int TOPK = 8;
            static_assert(alignof(packed_ushort4) == 2, "unaligned BF16 router logits");
            const uint row = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;

            const device packed_ushort4* in =
                (const device packed_ushort4*)(logits + size_t(row) * N);
            const metal::vec<bfloat, 4> b0 = as_type<metal::vec<bfloat, 4>>(ushort4(in[lane]));
            const metal::vec<bfloat, 4> b1 = as_type<metal::vec<bfloat, 4>>(ushort4(in[32 + lane]));

            float ld0[4];
            float ld1[4];
            float m0 = -metal::numeric_limits<float>::max();
            float m1 = -metal::numeric_limits<float>::max();
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) {
              ld0[i] = float(b0[i]);
              ld1[i] = float(b1[i]);
              m0 = (m0 < ld0[i]) ? ld0[i] : m0;
              m1 = (m1 < ld1[i]) ? ld1[i] : m1;
            }
            const float maxval0 = simd_max(m0);
            const float maxval1 = simd_max(m1);
            const float maxval = (maxval0 < maxval1) ? maxval1 : maxval0;

            float n0 = 0.0f;
            float n1 = 0.0f;
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) {
              const float e0 = metal::fast::exp(ld0[i] - maxval);
              const float e1 = metal::fast::exp(ld1[i] - maxval);
              ld0[i] = e0;
              ld1[i] = e1;
              n0 += e0;
              n1 += e1;
            }
            const float norm0 = simd_sum(n0);
            const float norm1 = simd_sum(n1);
            const float normalizer = 1.0f / (norm0 + norm1);

            float cand[8];
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) {
              cand[i] = float(bfloat(ld0[i] * normalizer));
              cand[4 + i] = float(bfloat(ld1[i] * normalizer));
            }

            float merged_probabilities[TOPK];
            int merged_indices[TOPK];
            _Pragma("unroll")
            for (int rank = 0; rank < TOPK; ++rank) {
              float best = -INFINITY;
              int best_index = -1;
              _Pragma("unroll")
              for (int i = 0; i < 4; ++i) {
                const int idx0 = int(lane) * 4 + i;
                if (cand[i] > best || (cand[i] == best && idx0 > best_index)) {
                  best = cand[i];
                  best_index = idx0;
                }
                const int idx1 = 128 + int(lane) * 4 + i;
                if (cand[4 + i] > best || (cand[4 + i] == best && idx1 > best_index)) {
                  best = cand[4 + i];
                  best_index = idx1;
                }
              }
              const float winner_probability = simd_max(best);
              const float winner_index_value = simd_max(
                  best == winner_probability ? float(best_index) : -1.0f);
              const int winner_index = int(winner_index_value);
              merged_probabilities[rank] = winner_probability;
              merged_indices[rank] = winner_index;
              if (best_index == winner_index) {
                _Pragma("unroll")
                for (int i = 0; i < 4; ++i) {
                  if (int(lane) * 4 + i == winner_index) { cand[i] = -INFINITY; }
                  if (128 + int(lane) * 4 + i == winner_index) { cand[4 + i] = -INFINITY; }
                }
              }
            }

            float denom_f = 0.0f;
            if (lane == 0) {
              bfloat rounded_denominator = bfloat(0.0f);
              _Pragma("unroll")
              for (int output = 0; output < TOPK; ++output) {
                rounded_denominator = bfloat(
                    float(rounded_denominator) + merged_probabilities[TOPK - 1 - output]);
              }
              denom_f = float(rounded_denominator);
            }
            denom_f = simd_broadcast_first(denom_f);
            if (lane < TOPK) {
              const int source = TOPK - 1 - int(lane);
              const int destination = int(row) * TOPK + int(lane);
              expert_ids[destination] = uint(merged_indices[source]);
              route_scores[destination] = bfloat(merged_probabilities[source] / denom_f);
            }
            """,
        ensureRowContiguous: true)

    /// The shared launch for a width that passed both gates, or nil.
    private static func sharedLaunch(rows: Int) -> MLXFast.MLXFastKernel? {
        guard sharedByEnvironment, sharedCandidates.contains(rows) else { return nil }
        let won = sharedLock.withLock { sharedRows.contains(rows) }
        return won ? sharedKernel : nil
    }

    /// Three probes per width against the one-row kernel, then an unpinned
    /// `preferAlternative`. A miss, a CPU device, or a lost race leaves that
    /// width on the one-row launch. Does not touch `applyPair`.
    static func preCheckShared() {
        guard isEnabled, sharedByEnvironment, Device.defaultDevice().deviceType == .gpu
        else { return }
        var won: Set<Int> = []
        for rows in sharedCandidates {
            guard sharedThreadgroupBytes(rows: rows) < 16_384 else { continue }
            let matched = (try? withError { fault -> Bool in
                for probe in 0 ..< 3 {
                    let scale = [Float(0.7), Float(2.5), Float(0.02)][probe]
                    let logits = (
                        MLXRandom.normal(
                            [1, rows, 256], key: MLXRandom.key(UInt64(0x5231_6000 + probe)))
                        * scale
                    ).asType(.bfloat16)
                    let cand = sharedKernel(
                        [logits],
                        template: [("R", rows)],
                        grid: (64, 1, 1),
                        threadGroup: (64, 1, 1),
                        outputShapes: [[rows, 8], [rows, 8]],
                        outputDTypes: [.uint32, .bfloat16])
                    let want = kernel(
                        [logits],
                        grid: (rows * 64, 1, 1),
                        threadGroup: (64, 1, 1),
                        outputShapes: [[rows, 8], [rows, 8]],
                        outputDTypes: [.uint32, .bfloat16])
                    try fault.check()
                    guard cand.count == 2, want.count == 2 else { return false }
                    try checkedEval(cand[0], cand[1], want[0], want[1])
                    if !Qwen4ExpPrefillMoE.sameBits(cand[0], want[0]) { return false }
                    if !Qwen4ExpPrefillMoE.sameBits(
                        cand[1].view(dtype: .uint16), want[1].view(dtype: .uint16))
                    {
                        return false
                    }
                }
                return true
            }) ?? false
            guard matched else { continue }
            let faster = (try? Qwen4ExpKernelChoice.preferAlternative(
                "fused router shared rows=\(rows)", outputs: 2
            ) { alternative, trial -> [MLXArray] in
                let logits = (
                    MLXRandom.normal(
                        [1, rows, 256], key: MLXRandom.key(UInt64(0x5231_6100 + trial)))
                    * Float(1.1)
                ).asType(.bfloat16)
                let launch = alternative ? sharedKernel : kernel
                let gridX = alternative ? 64 : rows * 64
                let out = launch(
                    [logits],
                    template: alternative ? [("R", rows)] : [],
                    grid: (gridX, 1, 1),
                    threadGroup: (64, 1, 1),
                    outputShapes: [[rows, 8], [rows, 8]],
                    outputDTypes: [.uint32, .bfloat16])
                guard out.count == 2 else { return [] }
                return out
            }) ?? false
            if faster { won.insert(rows) }
        }
        sharedLock.withLock { sharedRows = won }
        let ids = won.sorted().map(String.init).joined(separator: ",")
        FileHandle.standardError.write(
            Data("[qwen4-fused-router-shared] rows \(ids)\n".utf8))
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_a3b_softmax_top8_bf16_exact",
        inputNames: ["logits"],
        outputNames: ["expert_ids", "route_scores"],
        source: """
            constexpr int N = 256;
            constexpr int N_READS = 4;
            constexpr int TOPK = 8;
            uint row = threadgroup_position_in_grid.x;
            uint lid = thread_position_in_threadgroup.x;
            uint simd_gid = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;

            threadgroup float local_max[32];
            threadgroup float local_normalizer[32];
            threadgroup float probs[N];

            // block_softmax_precise (AccT = float), axis 256, 64 threads.
            float ld[N_READS];
            const device bfloat* in = logits + size_t(row) * N + lid * N_READS;
            for (int i = 0; i < N_READS; i++) {
              ld[i] = float(in[i]);
            }
            if (simd_gid == 0) {
              local_max[lane] = -metal::numeric_limits<float>::infinity();
              local_normalizer[lane] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float maxval = -metal::numeric_limits<float>::max();
            for (int i = 0; i < N_READS; i++) {
              maxval = (maxval < ld[i]) ? ld[i] : maxval;
            }
            maxval = simd_max(maxval);
            if (lane == 0) {
              local_max[simd_gid] = maxval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_gid == 0) {
              maxval = simd_max(local_max[lane]);
              if (lane == 0) {
                local_max[0] = maxval;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            maxval = local_max[0];
            float normalizer = 0;
            for (int i = 0; i < N_READS; i++) {
              float exp_x = metal::fast::exp(ld[i] - maxval);
              ld[i] = exp_x;
              normalizer += exp_x;
            }
            normalizer = simd_sum(normalizer);
            if (lane == 0) {
              local_normalizer[simd_gid] = normalizer;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_gid == 0) {
              normalizer = simd_sum(local_normalizer[lane]);
              if (lane == 0) {
                local_normalizer[0] = normalizer;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            normalizer = 1 / local_normalizer[0];
            for (int i = 0; i < N_READS; i++) {
              probs[lid * N_READS + i] = float(bfloat(ld[i] * normalizer));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Top-8 by (probability desc, expert id desc), one SIMD group.
            if (simd_gid == 0) {
              float cand[8];
              _Pragma("unroll")
              for (int j = 0; j < 8; ++j) {
                cand[j] = probs[j * 32 + int(lane)];
              }
              float merged_probabilities[TOPK];
              int merged_indices[TOPK];
              _Pragma("unroll")
              for (int rank = 0; rank < TOPK; ++rank) {
                float best = -INFINITY;
                int best_index = -1;
                _Pragma("unroll")
                for (int j = 0; j < 8; ++j) {
                  int index = j * 32 + int(lane);
                  if (cand[j] > best || (cand[j] == best && index > best_index)) {
                    best = cand[j];
                    best_index = index;
                  }
                }
                float winner_probability = simd_max(best);
                float winner_index_value = simd_max(
                    best == winner_probability ? float(best_index) : -1.0f);
                int winner_index = int(winner_index_value);
                merged_probabilities[rank] = winner_probability;
                merged_indices[rank] = winner_index;
                if (best_index == winner_index) {
                  _Pragma("unroll")
                  for (int j = 0; j < 8; ++j) {
                    if (j * 32 + int(lane) == winner_index) { cand[j] = -INFINITY; }
                  }
                }
              }
              if (lane == 0) {
                bfloat rounded_denominator = bfloat(0.0f);
                _Pragma("unroll")
                for (int output = 0; output < TOPK; ++output) {
                  rounded_denominator = bfloat(
                      float(rounded_denominator) + merged_probabilities[TOPK - 1 - output]);
                }
                _Pragma("unroll")
                for (int output = 0; output < TOPK; ++output) {
                  int source = TOPK - 1 - output;
                  int destination = int(row) * TOPK + output;
                  expert_ids[destination] = uint(merged_indices[source]);
                  route_scores[destination] = bfloat(
                      merged_probabilities[source] / float(rounded_denominator));
                }
              }
            }
            """,
        ensureRowContiguous: true)

    /// One 64-thread group for `R` logit rows. Lane `lid` still owns experts
    /// `lid*4 ..< lid*4+4` of every row, and the top-8 still runs in SIMD
    /// group 0 after that row's probabilities are staged. `R` is 2 or 4.
    /// Threadgroup: `float local_max[32]`, `float local_normalizer[32]`,
    /// `float probs[R][256]` — 2,304 bytes at R=2, 4,352 at R=4.
    private static let sharedKernel = MLXFast.metalKernel(
        name: "qwen4_a3b_softmax_top8_bf16_shared",
        inputNames: ["logits"],
        outputNames: ["expert_ids", "route_scores"],
        source: """
            constexpr int N = 256;
            constexpr int N_READS = 4;
            constexpr int TOPK = 8;
            constexpr int R = {{R}};
            uint lid = thread_position_in_threadgroup.x;
            uint simd_gid = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;

            threadgroup float local_max[32];
            threadgroup float local_normalizer[32];
            threadgroup float probs[R][N];

            for (int row = 0; row < R; ++row) {
              float ld[N_READS];
              const device bfloat* in = logits + size_t(row) * N + lid * N_READS;
              for (int i = 0; i < N_READS; i++) {
                ld[i] = float(in[i]);
              }
              if (simd_gid == 0) {
                local_max[lane] = -metal::numeric_limits<float>::infinity();
                local_normalizer[lane] = 0;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              float maxval = -metal::numeric_limits<float>::max();
              for (int i = 0; i < N_READS; i++) {
                maxval = (maxval < ld[i]) ? ld[i] : maxval;
              }
              maxval = simd_max(maxval);
              if (lane == 0) {
                local_max[simd_gid] = maxval;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (simd_gid == 0) {
                maxval = simd_max(local_max[lane]);
                if (lane == 0) {
                  local_max[0] = maxval;
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              maxval = local_max[0];
              float normalizer = 0;
              for (int i = 0; i < N_READS; i++) {
                float exp_x = metal::fast::exp(ld[i] - maxval);
                ld[i] = exp_x;
                normalizer += exp_x;
              }
              normalizer = simd_sum(normalizer);
              if (lane == 0) {
                local_normalizer[simd_gid] = normalizer;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (simd_gid == 0) {
                normalizer = simd_sum(local_normalizer[lane]);
                if (lane == 0) {
                  local_normalizer[0] = normalizer;
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              normalizer = 1 / local_normalizer[0];
              for (int i = 0; i < N_READS; i++) {
                probs[row][lid * N_READS + i] = float(bfloat(ld[i] * normalizer));
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);

              if (simd_gid == 0) {
                float cand[8];
                _Pragma("unroll")
                for (int j = 0; j < 8; ++j) {
                  cand[j] = probs[row][j * 32 + int(lane)];
                }
                float merged_probabilities[TOPK];
                int merged_indices[TOPK];
                _Pragma("unroll")
                for (int rank = 0; rank < TOPK; ++rank) {
                  float best = -INFINITY;
                  int best_index = -1;
                  _Pragma("unroll")
                  for (int j = 0; j < 8; ++j) {
                    int index = j * 32 + int(lane);
                    if (cand[j] > best || (cand[j] == best && index > best_index)) {
                      best = cand[j];
                      best_index = index;
                    }
                  }
                  float winner_probability = simd_max(best);
                  float winner_index_value = simd_max(
                      best == winner_probability ? float(best_index) : -1.0f);
                  int winner_index = int(winner_index_value);
                  merged_probabilities[rank] = winner_probability;
                  merged_indices[rank] = winner_index;
                  if (best_index == winner_index) {
                    _Pragma("unroll")
                    for (int j = 0; j < 8; ++j) {
                      if (j * 32 + int(lane) == winner_index) { cand[j] = -INFINITY; }
                    }
                  }
                }
                if (lane == 0) {
                  bfloat rounded_denominator = bfloat(0.0f);
                  _Pragma("unroll")
                  for (int output = 0; output < TOPK; ++output) {
                    rounded_denominator = bfloat(
                        float(rounded_denominator) + merged_probabilities[TOPK - 1 - output]);
                  }
                  _Pragma("unroll")
                  for (int output = 0; output < TOPK; ++output) {
                    int source = TOPK - 1 - output;
                    int destination = row * TOPK + output;
                    expert_ids[destination] = uint(merged_indices[source]);
                    route_scores[destination] = bfloat(
                        merged_probabilities[source] / float(rounded_denominator));
                  }
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """,
        ensureRowContiguous: true)
}

/// The unquantized BF16 router projection `x @ W^T` of one request's 1...16
/// token rows with one SIMD group per (expert, row) instead of MLX's four
/// experts per SIMD group. Each SIMD group runs MLX's one-row `gemv` arithmetic
/// for its row (`gemv_bfloat16_bm4_bn1_sm1_sn32_tm4_tn4`: lane l takes four
/// consecutive inputs of every 128-wide block, `result += T(w) * float(x)`
/// in block order, then the `simd_shuffle_down` tree), so every logit keeps
/// its bits while the weight read spreads over 4x the SIMD groups. A window's
/// rows of one expert are adjacent, so the expert's weight row is fetched
/// once. Diagnostic only: `DARKBLOOM_QWEN4_ROUTER_GEMV=0`.
enum Qwen4ExpRouterGEMV {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUTER_GEMV"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Exact multirow router rows (several requests' decode rows `[B, 1, K]`
    /// or cohort verify windows `[B, S, K]`, at most 16 vectors) take this
    /// launch as one request's rows: every vector keeps its one-row GEMV bits
    /// (the bits one request's decode gets here), with each expert's weight
    /// row read once for all vectors instead of one gathered GEMV slice per
    /// vector. `DARKBLOOM_QWEN4_MULTIROW_ROUTER_GEMV=0` keeps the gathered GEMV.
    static let multirowByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_ROUTER_GEMV"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var multirowOverride: Bool?

    /// `linear(x)` for exact multirow `x [B, S, K]` as `[B, S, N]`, or nil.
    static func applyRows(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard multirowOverride ?? multirowByEnvironment, x.ndim == 3 else { return nil }
        let vectors = x.dim(0) * x.dim(1)
        guard vectors <= 16 else { return nil }
        return apply(linear, x.reshaped(1, vectors, x.dim(2)))?
            .reshaped(x.dim(0), x.dim(1), -1)
    }

    static let multiTokenFlag = "MLXFAST_QWEN4_ROUTER_MT"
    static let multiTokenEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[multiTokenFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal static var multiTokenOverride: Bool?
    /// Rows the load-time check covers; wider calls keep `kernel`.
    static let multiTokenMaxRows = 8
    private static let multiTokenLock = NSLock()
    private struct MultiTokenKey: Hashable {
        let dtype: DType
        let inputs: Int
        let outputs: Int
    }
    private struct LaunchKey: Hashable {
        let multiToken: Bool
        let dtype: DType
        let inputs: Int
        let outputs: Int
        let rows: Int
    }
    /// Set by `preCheck` per `(dtype, K, N)` when every checked row count matched bit for bit.
    nonisolated(unsafe) private static var multiTokenVerifiedShapes: [MultiTokenKey: Bool] = [:]
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func isMultiTokenEnabled(dtype: DType, inputs: Int, outputs: Int) -> Bool {
        if let multiTokenOverride { return multiTokenOverride }
        guard multiTokenEnabledByEnvironment else { return false }
        let key = MultiTokenKey(dtype: dtype, inputs: inputs, outputs: outputs)
        return multiTokenLock.withLock { multiTokenVerifiedShapes[key] == true }
    }

    /// `linear(x)` for `x [1, S, K]` (each row as its own one-row call), or
    /// nil where MLX's one-row kernel is not the `bm4/tm4/tn4` gemv.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard isEnabled, ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let weight = linear.weight
        guard weight.ndim == 2, [.bfloat16, .float16, .float32].contains(weight.dtype),
            x.dtype == weight.dtype, x.ndim == 3, x.dim(0) == 1, (1 ... 16).contains(x.dim(1)),
            x.dim(2) == weight.dim(1)
        else { return nil }
        let outputs = weight.dim(0)
        let inputs = weight.dim(1)
        // MLX's choice for M = 1: bm 4 (out < 4096), K > 64, K < 16 x out;
        // whole 128-wide blocks and whole 16-row tiles (no tail adjustment).
        guard outputs % 16 == 0, outputs < 4096, inputs % 128 == 0, inputs > 64,
            inputs < 16 * outputs
        else { return nil }
        let rows = x.dim(1)
        let useMT =
            rows <= multiTokenMaxRows
            && isMultiTokenEnabled(dtype: x.dtype, inputs: inputs, outputs: outputs)
        let lkey = LaunchKey(
            multiToken: useMT, dtype: x.dtype, inputs: inputs, outputs: outputs, rows: rows)
        let launch = multiTokenLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = launchCache[lkey] { return cached }
            let built: MLXFast.MLXFastKernel.Launch
            if useMT {
                built = multiTokenKernel.prepare(
                    template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                    grid: (32, outputs, 1), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype])
            } else {
                built = kernel.prepare(
                    template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                    grid: (32, outputs * rows, 1), threadGroup: (32, 4, 1),
                    outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype])
            }
            if launchCache.count < 64 { launchCache[lkey] = built }
            return built
        }
        return launch([x, weight]).first
    }

    /// Load-time bit-exact check of `multiTokenKernel` against `kernel` for
    /// every row count up to `multiTokenMaxRows` on `linear`. Unchecked, or
    /// any mismatch, keeps `kernel`.
    static func preCheck(_ linear: Linear) -> (checked: Int, failed: Int) {
        // Widths 2 and 4 of the fused softmax/top-8. Its own GPU and flag
        // guards leave the one-row launch on a CPU prepare or a lost race.
        // Independent of the GEMV multi-token check below.
        Qwen4ExpFusedRouter.preCheckShared()
        let _ = Qwen4ExpFusedRouter.preCheckSg32()
        Qwen4ExpDecodePV.preCheckWM1(dtype: linear.weight.dtype)
        guard isEnabled, multiTokenEnabledByEnvironment,
            ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, Device.defaultDevice().deviceType == .gpu
        else { return (0, 0) }
        let weight = linear.weight
        guard weight.ndim == 2, [.bfloat16, .float16, .float32].contains(weight.dtype) else {
            return (0, 0)
        }
        let outputs = weight.dim(0)
        let inputs = weight.dim(1)
        guard outputs % 16 == 0, outputs < 4096, inputs % 128 == 0, inputs > 64,
            inputs < 16 * outputs
        else { return (0, 0) }
        let key = MultiTokenKey(dtype: weight.dtype, inputs: inputs, outputs: outputs)
        if multiTokenLock.withLock({ multiTokenVerifiedShapes[key] != nil }) {
            return (0, 0)
        }
        var checked = 0
        var failed = 0
        for rows in 1 ... multiTokenMaxRows {
            let x = (MLXRandom.normal([1, rows, inputs], key: MLXRandom.key(UInt64(9_100 + rows)))
                * Float(0.5)).asType(weight.dtype)
            checked += 1
            let ok = (try? withError { fault -> Bool in
                let got = multiTokenKernel(
                    [x, weight],
                    template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                    grid: (32, outputs, 1), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype]).first
                let want = kernel(
                    [x, weight],
                    template: [("T", x.dtype), ("K", inputs), ("N", outputs), ("R", rows)],
                    grid: (32, outputs * rows, 1), threadGroup: (32, 4, 1),
                    outputShapes: [[1, rows, outputs]], outputDTypes: [x.dtype]).first
                try fault.check()
                guard let got, let want else { return false }
                try checkedEval(got, want)
                let bits: DType = weight.dtype.size == 2 ? .uint16 : .uint32
                let a = got.view(dtype: bits)
                let b = want.view(dtype: bits)
                try fault.check()
                return Qwen4ExpPrefillMoE.sameBits(a, b)
            }) ?? false
            if !ok { failed += 1 }
        }
        multiTokenLock.withLock { multiTokenVerifiedShapes[key] = (failed == 0) }
        return (checked, failed)
    }

    /// The row loop unrolled by four: the same reads and sums in the same
    /// order. Bench (cold, us a launch at 2 / 3 / 4 rows): 4.81 / 4.31 / 4.39
    /// to 4.90 / 3.64 / 3.70. Kill: `DARKBLOOM_QWEN4_ROUTER_MT_UNROLL=0`.
    private static let multiTokenUnroll: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ROUTER_MT_UNROLL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let multiTokenSource = """
            constexpr int TN = 4;
            constexpr int BLOCK_N = 32 * TN;
            const uint lane = thread_index_in_simdgroup;
            const uint n = threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup;
            if (n >= uint(N)) {
              return;
            }
            const device T* mat = w + size_t(n) * K;
            float result[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
              result[r] = 0.0f;
            }
            int bn = int(lane) * TN;
            \(multiTokenUnroll ? "_Pragma(\"clang loop unroll_count(4)\")" : "")
            for (int i = 0; i < K / BLOCK_N; ++i) {
              const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(mat + bn);
              #pragma unroll
              for (int r = 0; r < R; ++r) {
                const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(x + size_t(r) * K + bn);
                result[r] += wv[0] * float(xv[0]);
                result[r] += wv[1] * float(xv[1]);
                result[r] += wv[2] * float(xv[2]);
                result[r] += wv[3] * float(xv[3]);
              }
              bn += BLOCK_N;
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
              float acc = result[r];
              for (ushort sn = 16; sn >= 1; sn >>= 1) {
                acc += simd_shuffle_down(acc, sn);
              }
              if (lane == 0) {
                y[size_t(r) * N + n] = static_cast<T>(acc);
              }
            }
            """

    private static let multiTokenKernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: multiTokenSource,
        ensureRowContiguous: true)

    /// `multiTokenKernel` reading rows `0 ..< R / 2` from `x` and the others
    /// from `x2`: the paired round's two windows in one launch, each weight
    /// row read once for both. Only the row address differs, so every row
    /// keeps its sums in their order. nil if the source no longer has that
    /// one address.
    private static let pairKernel: MLXFast.MLXFastKernel? = {
        let row = "(x + size_t(r) * K + bn)"
        guard multiTokenSource.components(separatedBy: row).count == 2 else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_router_gemv_mt_pair",
            inputNames: ["x", "x2", "w"],
            outputNames: ["y"],
            source: multiTokenSource.replacingOccurrences(
                of: row, with: "((r < R / 2 ? x : x2) + size_t(r % (R / 2)) * K + bn)"),
            ensureRowContiguous: true)
    }()
    nonisolated(unsafe) private static var pairLaunch: MLXFast.MLXFastKernel.Launch?

    /// The router scores of two four-row windows `[1, 4, 2048]` from one
    /// launch of `pairKernel`, split by window, or nil. Unchecked here:
    /// `Qwen4ExpPairExperts` compares it with two `apply` launches and times
    /// it at load before it serves.
    static func applyPair(_ linear: Linear, _ first: MLXArray, _ second: MLXArray)
        -> (MLXArray, MLXArray)?
    {
        guard isEnabled, let pairKernel,
            ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let weight = linear.weight
        guard weight.dtype == .bfloat16, weight.shape == [256, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            first.shape == [1, 4, 2048], second.shape == first.shape
        else { return nil }
        let launch = multiTokenLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let pairLaunch { return pairLaunch }
            let built = pairKernel.prepare(
                template: [("T", DType.bfloat16), ("K", 2048), ("N", 256), ("R", 8)],
                grid: (32, 256, 1), threadGroup: (32, 2, 1),
                outputShapes: [[1, 8, 256]], outputDTypes: [.bfloat16])
            pairLaunch = built
            return built
        }
        guard let y = launch([first, second, weight]).first, y.shape == [1, 8, 256] else {
            return nil
        }
        return (y[0..., 0 ..< 4, 0...], y[0..., 4 ..< 8, 0...])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_sg",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: """
            constexpr int TN = 4;
            constexpr int BLOCK_N = 32 * TN;
            const uint lane = thread_index_in_simdgroup;
            const uint g = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
            const uint n = g / uint(R);
            const uint row = g % uint(R);
            const device T* mat = w + size_t(n) * K;
            const device T* in_vec = x + size_t(row) * K;
            float result = 0.0f;
            thread T inter[TN];
            thread float v_coeff[TN];
            int bn = int(lane) * TN;
            for (int i = 0; i < K / BLOCK_N; ++i) {
              for (int tn = 0; tn < TN; tn++) {
                v_coeff[tn] = static_cast<float>(in_vec[bn + tn]);
              }
              for (int tn = 0; tn < TN; tn++) {
                inter[tn] = mat[bn + tn];
              }
              for (int tn = 0; tn < TN; tn++) {
                result += inter[tn] * v_coeff[tn];
              }
              bn += BLOCK_N;
            }
            for (ushort sn = 16; sn >= 1; sn >>= 1) {
              result += simd_shuffle_down(result, sn);
            }
            if (lane == 0) {
              y[size_t(row) * N + n] = static_cast<T>(result);
            }
            """,
        ensureRowContiguous: true)
}
