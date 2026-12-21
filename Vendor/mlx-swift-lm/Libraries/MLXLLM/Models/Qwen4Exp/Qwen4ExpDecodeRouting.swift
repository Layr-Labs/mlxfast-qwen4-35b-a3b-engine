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
/// and scores. Diagnostic only: `DARKBLOOM_QWEN4_FUSED_ROUTER=0`.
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
    static func apply(_ logits: MLXArray) -> (expertIDs: MLXArray, routeScores: MLXArray)? {
        guard isEnabled, logits.dtype == .bfloat16, logits.ndim >= 1, logits.dim(-1) == 256
        else { return nil }
        let rows = logits.size / 256
        guard rows >= 1, rows <= 16 else { return nil }
        let outputs = kernel(
            [logits],
            grid: (rows * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[rows, 8], [rows, 8]],
            outputDTypes: [.uint32, .bfloat16])
        guard outputs.count == 2 else { return nil }
        let shape = Array(logits.shape.dropLast()) + [8]
        return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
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
                let mt = rows >= 4 ? multiTokenKernelU2 : multiTokenKernel
                built = mt.prepare(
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
                let mt = rows >= 4 ? multiTokenKernelU2 : multiTokenKernel
                let got = mt(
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

    private static func makeMultiTokenSource(
        unrollCount: Int, pair: Bool = false, grouped: Bool = false
    ) -> String {
        let pragma = multiTokenUnroll ? "_Pragma(\"clang loop unroll_count(\(unrollCount))\")" : ""
        // A wide launch has four independent eight-row groups. The expert
        // index and the reduction tree within each SIMD group are unchanged.
        let row = grouped ? "(size_t(threadgroup_position_in_grid.z) * R + r)" : "size_t(r)"
        let xAddr = pair
            ? "((r < R / 2 ? x : x2) + size_t(r % (R / 2)) * K + bn)"
            : "(x + \(row) * K + bn)"
        return """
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
            \(pragma)
            for (int i = 0; i < K / BLOCK_N; ++i) {
              const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(mat + bn);
              #pragma unroll
              for (int r = 0; r < R; ++r) {
                const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)\(xAddr);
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
                y[\(row) * N + n] = static_cast<T>(acc);
              }
            }
            """
    }

    private static let multiTokenKernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: makeMultiTokenSource(unrollCount: 4),
        ensureRowContiguous: true)

    private static let multiTokenKernelU2 = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt_u2",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: makeMultiTokenSource(unrollCount: 2),
        ensureRowContiguous: true)

    /// `multiTokenKernelU2` reading rows `0 ..< R / 2` from `x` and the others
    /// from `x2`: the paired round's two windows in one launch, each weight
    /// row read once for both (unroll 2 keeps g17s at 62 GPR vs 98 GPR).
    private static let pairKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt_pair",
        inputNames: ["x", "x2", "w"],
        outputNames: ["y"],
        source: makeMultiTokenSource(unrollCount: 2, pair: true),
        ensureRowContiguous: true)
    nonisolated(unsafe) private static var pairLaunch: MLXFast.MLXFastKernel.Launch?

    private static let wideRouter = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt_wide",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: makeMultiTokenSource(unrollCount: 2, grouped: true),
        ensureRowContiguous: true)

    /// `DARKBLOOM_QWEN4_WIDE_ROUTER_FOLD=0` keeps the cached 1-row `wideRouter`.
    private static let wideFoldEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_ROUTER_FOLD")
    nonisolated(unsafe) private static var wideLaunchCache: [Int: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var wideFoldSelected: [Int: MLXFast.MLXFastKernel.Launch] = [:]

    // Top-down butterfly (`16 -> 8 -> 4 -> 2 -> 1`, 5 shuffles for 32 outputs vs
    // 40 shuffles for 8) preserving `makeMultiTokenSource`'s exact per-lane FP32
    // accumulation order and bit-identical BF16 outputs.
    private static let wideRouterTDHeader = """
        using namespace metal;
        template <int M, int STRIDE>
        struct Qwen4RouterHalveTD {
          __attribute__((always_inline)) static inline float run(const thread float* v, uint lane) {
            const bool upper = (lane & uint(STRIDE)) != 0u;
            float next[M / 2];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < M / 2; ++i) {
              const float va = v[2 * i], vb = v[2 * i + 1];
              next[i] = select(va, vb, upper) + simd_shuffle_xor(select(vb, va, upper), ushort(STRIDE));
            }
            return Qwen4RouterHalveTD<M / 2, STRIDE / 2>::run(next, lane);
          }
        };
        template <int STRIDE>
        struct Qwen4RouterHalveTD<1, STRIDE> {
          __attribute__((always_inline)) static inline float run(const thread float* v, uint) {
            float x = v[0];
            _Pragma("clang loop unroll(full)")
            for (int s = STRIDE; s >= 1; s >>= 1) x = x + simd_shuffle_xor(x, ushort(s));
            return x;
          }
        };
        """

    private static let wideRouterTDKernel = MLXFast.metalKernel(
        name: "qwen4_router_gemv_mt_wide_td",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: """
            static_assert(RN * RT == 32 && K == 2048 && N == 256, "wide router tile");
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint n_tile = STRIPE ? (threadgroup_position_in_grid.y * uint(SG) + sg) : threadgroup_position_in_grid.z;
            const uint t_tile = STRIPE ? threadgroup_position_in_grid.z : (threadgroup_position_in_grid.y * uint(SG) + sg);
            const uint n0 = n_tile * uint(RN), t0 = t_tile * uint(RT);
            float acc[32] = {};
            int bn = int(lane) * 4;
            _Pragma("clang loop unroll_count(2)")
            for (int i = 0; i < 16; ++i) {
              float4 xv[RT];
              _Pragma("clang loop unroll(full)")
              for (int rt = 0; rt < RT; ++rt) {
                xv[rt] = float4(*(const device metal::vec<T, 4>*)(x + size_t(t0 + uint(rt)) * 2048u + bn));
              }
              _Pragma("clang loop unroll(full)")
              for (int rn = 0; rn < RN; ++rn) {
                const float4 wv = float4(*(const device metal::vec<T, 4>*)(w + size_t(n0 + uint(rn)) * 2048u + bn));
                _Pragma("clang loop unroll(full)")
                for (int rt = 0; rt < RT; ++rt) {
                  float a = acc[rn * RT + rt];
                  a += wv[0] * xv[rt][0];
                  a += wv[1] * xv[rt][1];
                  a += wv[2] * xv[rt][2];
                  a += wv[3] * xv[rt][3];
                  acc[rn * RT + rt] = a;
                }
              }
              bn += 128;
            }
            const float val = Qwen4RouterHalveTD<32, 16>::run(acc, lane);
            const uint idx = ((lane & 1u) << 4u) | ((lane & 2u) << 2u) | (lane & 4u)
                | ((lane & 8u) >> 2u) | ((lane & 16u) >> 4u);
            y[size_t(t0 + (idx % uint(RT))) * 256u + (n0 + (idx / uint(RT)))] = static_cast<T>(val);
            """,
        header: wideRouterTDHeader, ensureRowContiguous: true)

    private static func cachedStockWideLaunch(rows: Int) -> MLXFast.MLXFastKernel.Launch {
        multiTokenLock.withLock {
            if let cached = wideLaunchCache[rows] { return cached }
            let built = wideRouter.prepare(
                template: [("T", DType.bfloat16), ("K", 2048), ("N", 256), ("R", 8)],
                grid: (32, 256, rows / 8), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 256]], outputDTypes: [.bfloat16])
            wideLaunchCache[rows] = built
            return built
        }
    }

    /// Load-time bit-check and cold race of folded top-down wide router tiles
    /// across three real router banks per active wide window width.
    static func prepareWide(_ layers: [Qwen4ExpDecoderLayer]) {
        multiTokenLock.withLock { wideFoldSelected.removeAll() }
        guard isEnabled, wideFoldEnabled, Device.defaultDevice().deviceType == .gpu,
            layers.count >= 3
        else { return }
        let picks = [layers[0].mlp.gate, layers[layers.count / 2].mlp.gate, layers[layers.count - 1].mlp.gate]
        guard picks.allSatisfy({
            ObjectIdentifier(type(of: $0)) == ObjectIdentifier(Linear.self)
                && $0.bias == nil && $0.weight.dtype == .bfloat16 && $0.weight.shape == [256, 2048]
        }) else { return }
        let weights = picks.map(\.weight)
        let specs: [(label: String, rn: Int, rt: Int, sg: Int, stripe: Int)] = [
            ("rn8_rt4_sg2_st0", 8, 4, 2, 0),
            ("rn8_rt4_sg4_st1", 8, 4, 4, 1),
            ("rn8_rt4_sg8_st1", 8, 4, 8, 1),
            ("rn4_rt8_sg4_st1", 4, 8, 4, 1),
        ]
        var summary = [String]()
        for rows in CBv2CopiedWide.widths.sorted() where rows >= 24 && rows % 8 == 0 {
            let stock = cachedStockWideLaunch(rows: rows)
            let scales: [Float] = [0.125, 0.5, 2.0, 8.0]
            let xs: [MLXArray] = scales.enumerated().map { idx, sc in
                (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x5254_0000 + rows * 16 + idx))) * sc)
                    .asType(.bfloat16)
            }
            guard (try? checkedEval(xs)) != nil else { continue }
            var bestLaunch: MLXFast.MLXFastKernel.Launch?
            var bestLabel = "stock"
            for spec in specs {
                if spec.stripe == 0 && (rows / spec.rt) % spec.sg != 0 { continue }
                if spec.stripe == 1 && (256 / spec.rn) % spec.sg != 0 { continue }
                let gridY = spec.stripe == 1 ? (256 / spec.rn) : (rows / spec.rt)
                let gridZ = spec.stripe == 1 ? (rows / spec.rt) : (256 / spec.rn)
                let cand = wideRouterTDKernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("K", 2048), ("N", 256),
                        ("RN", spec.rn), ("RT", spec.rt), ("SG", spec.sg), ("STRIPE", spec.stripe),
                    ],
                    grid: (32, gridY, gridZ), threadGroup: (32, spec.sg, 1),
                    outputShapes: [[rows, 256]], outputDTypes: [.bfloat16])
                let exact = (try? withError { fault -> Bool in
                    for (wi, w) in weights.enumerated() {
                        for (xi, x) in xs.enumerated() where wi == 0 || xi < 2 {
                            guard let want = stock([x, w]).first, let got = cand([x, w]).first else {
                                return false
                            }
                            try checkedEval(want, got)
                            try fault.check()
                            if !Qwen4ExpPrefillMoE.sameBits(want.view(dtype: .uint16), got.view(dtype: .uint16)) {
                                return false
                            }
                        }
                    }
                    return true
                }) ?? false
                guard exact else { continue }
                let incumbent = bestLaunch ?? stock
                let wins = (try? withError { _ -> Bool in
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "wide router \(spec.label) rows \(rows)", outputs: 3,
                        timeGraphConstruction: false, trials: 12, cutoff: bestLaunch == nil ? 0.97 : 0.985
                    ) { alt, i in
                        let x = xs[i % xs.count]
                        let fn = alt ? cand : incumbent
                        return weights.compactMap { fn([x, $0]).first }
                    }
                }) ?? false
                if wins {
                    bestLaunch = cand
                    bestLabel = spec.label
                }
            }
            if let bestLaunch {
                multiTokenLock.withLock { wideFoldSelected[rows] = bestLaunch }
            }
            summary.append("W=\(rows):\(bestLabel)")
        }
        FileHandle.standardError.write(
            Data("[qwen4-wide-router-td] \(summary.joined(separator: ", "))\n".utf8))
    }

    /// Load-time wideMatches checks all scores against the four-row reference.
    static func applyWide(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
            linear.bias == nil, linear.weight.dtype == .bfloat16,
            linear.weight.shape == [256, 2048], x.ndim == 3, x.dim(1) >= 24, x.dim(1) % 8 == 0,
            x.shape == [1, x.dim(1), 2048], x.dtype == .bfloat16
        else { return nil }
        let rows = x.dim(1)
        let launch = multiTokenLock.withLock { wideFoldSelected[rows] } ?? cachedStockWideLaunch(rows: rows)
        return launch([x, linear.weight]).first
    }

    /// The router scores of two four-row windows `[1, 4, 2048]` from one
    /// launch of `pairKernel`, split by window, or nil. Unchecked here:
    /// `Qwen4ExpPairExperts` compares it with two `apply` launches and times
    /// it at load before it serves.
    static func applyPair(_ linear: Linear, _ first: MLXArray, _ second: MLXArray)
        -> (MLXArray, MLXArray)?
    {
        guard isEnabled,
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
